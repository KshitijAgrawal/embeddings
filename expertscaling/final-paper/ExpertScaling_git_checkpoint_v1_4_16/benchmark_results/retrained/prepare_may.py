"""Build disjoint May-only fitting, validation, and replay cohorts from KuaiSAR v2."""

import argparse
import sys
from pathlib import Path


WINDOWS = {
    'history': ('2023-05-22', '2023-05-24', None),
    'model_train': ('2023-05-24', '2023-05-29', 120_000),
    'model_validation': ('2023-05-29', '2023-05-29 12:00', 20_000),
    'calibration': ('2023-05-29 12:00', '2023-05-30', 20_000),
    'router_train': ('2023-05-30', '2023-05-31', 30_000),
    'router_validation': ('2023-05-31', '2023-05-31 12:00', 30_000),
    'test': ('2023-05-31 12:00', '2023-06-01', 60_000),
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp013', type=Path, required=True)
    parser.add_argument('--recommendations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.exp013.resolve()))
    import prepare_data

    prepare_data.WINDOWS = WINDOWS
    read_chunks = prepare_data.read_chunks
    cutoff = prepare_data.boundary('2023-06-01')

    def may_chunks(path):
        for chunk in read_chunks(path):
            yield chunk.loc[chunk.timestamp.lt(cutoff)]

    prepare_data.read_chunks = may_chunks
    prepare_data.prepare(args.recommendations, args.output)
