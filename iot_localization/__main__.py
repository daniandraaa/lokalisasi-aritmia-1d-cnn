import argparse
import logging
import os
from pathlib import Path

from .engine import InferenceEngine
from .server import make_server


def main():
    parser = argparse.ArgumentParser(description='PVC Origin: HTTP ECG gateway and record-level CNN localization.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--seeds', default='42,43,44,45,46', help='Frozen seeds, comma-separated. Use 42 for a single CNN.')
    parser.add_argument('--revision-run', type=Path, help='Completed full-cohort nested-evaluation run directory.')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'output/iot_localization/sessions')
    args = parser.parse_args()
    token = os.environ.get('PVC_IOT_API_TOKEN')
    if args.host not in ['127.0.0.1', 'localhost', '::1'] and not token:
        parser.error('For network access, set PVC_IOT_API_TOKEN and enter the key in the dashboard or gateway.')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    seeds = tuple(int(seed) for seed in args.seeds.split(','))
    extras = {}
    if args.revision_run:
        from .revision import RevisionInferenceEngine, RevisionDatasetCatalog, RevisionBenchmarkService
        engine = RevisionInferenceEngine(args.revision_run, seeds)
        catalog = RevisionDatasetCatalog(args.revision_run)
        extras = {'catalog': catalog, 'benchmark_service': RevisionBenchmarkService(engine, catalog, args.output / 'benchmarks')}
    else:
        engine = InferenceEngine(seeds)
    server = make_server(engine, host=args.host, port=args.port, output=args.output, token=token, **extras)
    print(f'PVC Origin ready: http://{args.host}:{server.server_port}', flush=True)
    print(f'Model {engine.model_id}; seeds {engine.seeds}; CPU; whole-record preprocessing.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.', flush=True)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
