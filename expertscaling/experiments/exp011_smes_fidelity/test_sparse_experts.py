"""Focused checks for Exp011 sparse execution and validation selection."""

import unittest

import torch

from reporting import select_points
from sparse_experts import MultiTaskExperts, configurations, shared_scores, smes_balance


class SparseExecutionTests(unittest.TestCase):
    def test_smes_equations(self):
        logits = torch.tensor([[[100., 0., 0.], [0., 5., 0.], [0., 5., 0.]]])
        self.assertEqual(shared_scores(logits, False).argmax(dim=-1).item(), 0)
        self.assertEqual(shared_scores(logits, True).argmax(dim=-1).item(), 1)
        weights = torch.tensor([[[.75, .25, 0.], [.5, 0., .5]]])
        self.assertAlmostEqual(smes_balance(weights > 0, weights, 2).item(), 1.21875)

    def test_mask_parity_and_actual_dispatch(self):
        torch.manual_seed(42)
        for spec in configurations(5, [2, 3], .02, include_smes=True):
            model = MultiTaskExperts((18, 20), 5, 16, spec).eval()
            for size in (1, 31, 1024):
                with self.subTest(policy=spec.name, size=size), torch.inference_mode():
                    ids = torch.stack((torch.randint(18, (size,)), torch.randint(21, (size,))), dim=1)
                    stats = torch.randn(size, 8)
                    expected = model(ids, stats, masked_reference=True)
                    _, _, mask = model.routing(ids, stats)
                    self.assertTrue(torch.all(mask.sum(dim=-1) == spec.top_k))
                    if spec.shared:
                        self.assertTrue(torch.all(mask.all(dim=1).sum(dim=-1) >= spec.shared))
                    seen = [0] * len(model.experts)

                    def hook(index):
                        def count(module, inputs, output):
                            seen[index] += inputs[0].shape[0]
                        return count

                    hooks = [expert.register_forward_hook(hook(index)) for index, expert in enumerate(model.experts)]
                    try:
                        actual, active = model(ids, stats, diagnostics=True)
                    finally:
                        for handle in hooks:
                            handle.remove()
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)
                    self.assertEqual(seen, active.sum(dim=0).tolist())

    def test_gate_and_experts_get_finite_gradients(self):
        torch.manual_seed(42)
        for spec in configurations(5, [2], .02, include_smes=True):
            model = MultiTaskExperts((18, 20), 5, 16, spec)
            ids = torch.stack((torch.randint(18, (32,)), torch.randint(21, (32,))), dim=1)
            predictions, regularizer = model(ids, torch.randn(32, 8))
            (predictions.square().mean() + regularizer).backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))
            self.assertGreater(model.gate.weight.grad.abs().sum().item(), 0)


class SelectionTests(unittest.TestCase):
    def test_guardrails_and_unmet_budget(self):
        def candidate(name, bce, fraction, guarded):
            return dict(policy=name, family='sparse', macro_bce=bce,
                        batch1024_p50_fraction_of_reference=fraction, like_guardrails_pass=guarded)

        points = {row['policy']: row for row in (
            candidate('unguarded', .30, .8, False), candidate('guarded', .32, .9, True)
        )}
        selected = select_points(points, ['sparse'])['sparse']
        self.assertEqual(selected['0.7'], {'policy': None, 'status': 'unmet'})
        self.assertEqual(selected['1.0'], {'policy': 'guarded', 'status': 'guardrails_pass'})


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
