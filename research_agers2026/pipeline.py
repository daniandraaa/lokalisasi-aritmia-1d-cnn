"""Run preparation, smoke, repeated historical latency, then full nested evaluation.

The benchmark must finish before model training starts, preventing contention.
"""
import argparse
from pathlib import Path
import traceback

import torch

from src.artifacts import lock, write_json
from .benchmark import run as benchmark
from .run import DEFAULT, directory, prepare, protocol, run_nested, smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=DEFAULT)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    args = parser.parse_args()
    run = directory(args.run_id)
    p = protocol()
    name = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this process')
    device = torch.device(name)
    with lock(run / '.pipeline.lock'):
        def state(stage, **extra):
            write_json(run / 'pipeline_status.json', {'stage': stage, 'device': name, **extra})
            print(f'PIPELINE {stage} device={name}', flush=True)
        try:
            torch.set_num_threads(p['training']['cpu_threads'])
            state('preparation'); prepare(run)
            state('smoke'); smoke(run, device)
            state('historical_repeated_latency'); benchmark()
            torch.set_num_threads(p['training']['cpu_threads'])
            state('nested_training'); run_nested(run, device)
            state('complete')
        except BaseException as error:
            state('failed', error=str(error), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
