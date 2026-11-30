"""Offline, reproducible 3-task expert-complexity benchmark.

Runs on synthetic data by default. To use actual KuaiRand-Pure:
 python benchmark_expert_complexity.py --data /path/to/log_standard_4_08_to_4_21_pure.csv --rows 200000

Synthetic results are illustrations of a controlled data-generating process, NOT empirical evidence about KuaiRand.
Requirements: torch pandas numpy scikit-learn
"""
import argparse, copy, csv, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, average_precision_score

TASKS = ('is_click','is_like','long_view')


def make_synthetic(n, seed, regime):
    """Fixed heterogeneous interactions; intentionally not tailored to an individual architecture.
    All targets depend on ground-truth user/movie latent representations; the likelihood is
    a mixture of linear dot products and non-linear cross-feature interactions.
    """
    r = np.random.default_rng(seed)
    nu,nv,d = 320,240,8
    user = r.normal(0,0.9,(nu,d)).astype('float32')
    video = r.normal(0,0.9,(nv,d)).astype('float32')
    ui = r.integers(nu,size=n)
    vi = r.integers(nv,size=n)
    u,v=user[ui],video[vi]
    dot=(u*v).sum(axis=1)/np.sqrt(d)
    # Segment difficulty depends on user-item interaction rather than hardcoded user-frequency bins.
    interaction=np.tanh(1.25*u[:,0]*v[:,1] - 0.9*u[:,2]*v[:,3])
    nonlinear=np.tanh(u[:,4]*v[:,5])*np.tanh(u[:,1]+v[:,2])
    logit_click = -0.18 + 0.85*dot + 0.9*interaction + 0.3*nonlinear
    logit_like = -4.15 + 0.55*dot + 1.5*interaction + 0.75*nonlinear
    logit_view = -0.95 + 0.9*dot - 0.75*interaction + 0.5*nonlinear
    if regime == "nonlinear":
        logit_click = -0.18 + 0.12*dot + 2.1*interaction + 1.3*nonlinear
        logit_like = -4.15 + 0.10*dot + 2.7*interaction + 1.5*nonlinear
        logit_view = -0.95 + 0.12*dot - 2.0*interaction + 1.3*nonlinear
    logits=np.stack([logit_click,logit_like,logit_view],axis=1)
    probs=1/(1+np.exp(-np.clip(logits,-20,20)))
    y=(r.random((n,3))<probs).astype('float32')
    return np.stack([ui,vi],axis=1).astype('int64'),y,nu,nv,'synthetic'


def make_real(path, rows, seed):
    df=pd.read_csv(path,usecols=['user_id','video_id','time_ms',*TASKS])
    df=df.dropna(subset=['user_id','video_id','time_ms',*TASKS])
    for task in TASKS: df=df[df[task].isin((0,1))]
    if rows and len(df)>rows: df=df.sample(n=rows,random_state=seed)
    df=df.sort_values('time_ms',kind='stable')
    us=pd.factorize(df.user_id,sort=True)[0]
    vs=pd.factorize(df.video_id,sort=True)[0]
    x=np.stack([us,vs],axis=1).astype('int64')
    y=df[list(TASKS)].to_numpy('float32')
    return x,y,int(us.max()+1),int(vs.max()+1),'KuaiRand-Pure'


class Expert(nn.Module):
    def __init__(self,nu,nv,dim,kind):
        super().__init__(); self.kind=kind;self.dim=dim
        self.u=nn.Embedding(nu,dim);self.v=nn.Embedding(nv,dim)
        nn.init.normal_(self.u.weight,std=.15);nn.init.normal_(self.v.weight,std=.15)
        # Give every expert family the same user/item bias paths for fairer comparison.
        self.ub=nn.Embedding(nu,3);self.vb=nn.Embedding(nv,3)
        nn.init.zeros_(self.ub.weight);nn.init.zeros_(self.vb.weight)
        self.bias=nn.Parameter(torch.zeros(3))
        if kind=='low':
            # Task-specific weighted dot products + biases; NOT an MLP.
            self.weights=nn.Parameter(torch.ones(3,dim))
        elif kind=='medium':
            self.net=nn.Sequential(nn.Linear(dim*2,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
        elif kind=='high':
            self.net=nn.Sequential(nn.Linear(dim*4,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3))
        else: raise ValueError(kind)

    def forward(self,ids):
        u=self.u(ids[:,0]);v=self.v(ids[:,1])
        common_bias=self.ub(ids[:,0])+self.vb(ids[:,1])+self.bias
        if self.kind=='low': return (u[:,None,:]*v[:,None,:]*self.weights[None,:,:]).sum(-1)+common_bias
        if self.kind=='medium': return self.net(torch.cat((u,v),dim=1))+common_bias
        return self.net(torch.cat((u,v,u*v,torch.abs(u-v)),dim=1))+common_bias


def dense_macs(dim, kind):
    # Approximate per-example multiply-adds for the neural interaction layers,
    # excluding embedding lookup and activations. Low counts 3 dot products.
    return {'low':3*dim, 'medium':(2*dim)*64+64*32+32*3,
            'high':4*dim*128+128*128+128*64+64*3}[kind]


def evaluate(model,x,y,batch=8192):
    model.eval(); outs=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch): outs.append(model(x[start:start+batch]).cpu())
    logits=torch.cat(outs).float()
    per=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none').mean(0).numpy()
    p=logits.sigmoid().numpy();yy=y.numpy()
    return {t:{'auc':float(roc_auc_score(yy[:,i],p[:,i])) if len(np.unique(yy[:,i]))==2 else None,
               'prauc':float(average_precision_score(yy[:,i],p[:,i])),
               'bce':float(per[i]),'positive':float(yy[:,i].mean())} for i,t in enumerate(TASKS)}


def latency(model,ids,reps=60):
    model.eval();x=ids[:min(1024,len(ids))]
    with torch.inference_mode():
        for _ in range(10):model(x)
        durations=[]
        for _ in range(reps):
            a=time.perf_counter();model(x);durations.append((time.perf_counter()-a)*1000)
    return float(np.median(durations)),int(len(x))


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    if args.data: x,y,nu,nv,source=make_real(args.data,args.rows,args.seed)
    else:x,y,nu,nv,source=make_synthetic(args.rows or 100000,args.seed,args.synthetic_regime);source+='-'+args.synthetic_regime
    n=len(x); a=int(.7*n); b=int(.85*n)
    splits={key:(torch.from_numpy(x[s:e]),torch.from_numpy(y[s:e])) for key,(s,e) in
            {'train':(0,a),'val':(a,b),'test':(b,n)}.items()}
    print(f'Dataset={source} rows={n} users={nu} videos={nv} split={a}/{b-a}/{n-b}',flush=True)
    print('Rates:',{t:round(float(y[:a,i].mean()),4) for i,t in enumerate(TASKS)},flush=True)
    output=[]
    for kind in ('low','medium','high'):
        # Same initialization seed, training data, optimizer family, and validation checkpoint criterion.
        torch.manual_seed(args.seed)
        model=Expert(nu,nv,args.dim,kind)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=args.decay)
        train_x,train_y=splits['train'];val_x,val_y=splits['val']
        best_val=float('inf'); best_state=None;best_ep=0
        t0=time.perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train();order=torch.randperm(a)
            for inds in order.split(args.batch):
                logits=model(train_x[inds]);loss=nn.functional.binary_cross_entropy_with_logits(logits,train_y[inds],reduction='none').mean(dim=0).sum()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            v=evaluate(model,val_x,val_y)
            score=sum(v[t]['bce'] for t in TASKS)
            if score<best_val:best_val=score;best_state=copy.deepcopy(model.state_dict());best_ep=epoch
            if args.verbose:print(kind,epoch,'val_BCE',round(score,5),flush=True)
        seconds=time.perf_counter()-t0
        model.load_state_dict(best_state)
        val_metrics=evaluate(model,val_x,val_y)
        test_metrics=evaluate(model,*splits['test'])
        lat,latbatch=latency(model,splits['test'][0])
        params=sum(p.numel() for p in model.parameters()); embeds=sum(p.numel() for p in [model.u.weight,model.v.weight])
        row=dict(source=source,kind=kind,seed=args.seed,train_rows=a,val_rows=b-a,test_rows=n-b,
                 best_epoch=best_ep,epochs=args.epochs,parameters=params,embedding_parameters=embeds,
                 macs_per_example=dense_macs(args.dim,kind),train_seconds=seconds,
                 latency_ms_per_batch=lat,latency_batch_size=latbatch,
                 val=val_metrics,test=test_metrics)
        output.append(row)
        print(f'{kind.upper():6} macs={row["macs_per_example"]:6} params={params:7} best_epoch={best_ep:2} train={seconds:.2f}s batch_latency={lat:.3f}ms',flush=True)
        for t in TASKS:
            mm=test_metrics[t];print(f'  {t:9} AUC {mm["auc"]:.4f} PR-AUC {mm["prauc"]:.4f} BCE {mm["bce"]:.4f}',flush=True)
    Path(args.output).write_text(json.dumps({'config':vars(args),'results':output},indent=2))
    print('Saved',args.output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='KuaiRand-Pure CSV (no data flag = synthetic)')
    p.add_argument('--synthetic-regime',choices=['mixed','nonlinear'],default='mixed')
    p.add_argument('--rows',type=int,default=100000)
    p.add_argument('--dim',type=int,default=16)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--decay',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',default='expert_benchmark_results.json')
    p.add_argument('--verbose',action='store_true')
    run(p.parse_args())
