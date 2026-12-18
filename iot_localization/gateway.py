"""Independent CSV replay client: sends actual ECG samples over the HTTP API."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from .engine import LEADS, SAMPLE_RATE, UNIT
from .server import parse_csv


def request(base, route, body, token=None):
    payload = json.dumps(body, allow_nan=False).encode()
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = f'Bearer {token}'
    req = Request(base.rstrip('/') + route, data=payload, headers=headers)
    # Chunks/finalization are idempotent. Retry the identical request on transport errors.
    for attempt in range(3):
        try:
            with urlopen(req, timeout=90) as response:
                return json.load(response)
        except HTTPError as exc:
            message = exc.read().decode()
            exc.close()
            raise RuntimeError(message) from exc
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(.5 * (attempt + 1))


def replay(raw, base='http://127.0.0.1:8765', *, speed=1., chunk_samples=1000,
           token=None, compare_rf=True, label='HTTP-REPLAY'):
    if not 1 <= chunk_samples <= 8000 or speed < 0 or not np.isfinite(speed):
        raise ValueError('chunk_samples must be 1–8000 and speed must be finite and >= 0 (0 = no delay).')
    began = perf_counter()
    session = request(base, '/api/sessions', {'label': label, 'source': 'http_gateway',
                      'sample_rate': SAMPLE_RATE, 'leads': LEADS, 'signal_unit': UNIT,
                      'expected_samples': len(raw), 'compare_rf': compare_rf}, token)
    sid = session['id']
    timings = []
    try:
        acquisition_start = perf_counter()
        for seq, offset in enumerate(range(0, len(raw), chunk_samples)):
            block = raw[offset:offset + chunk_samples]
            if speed:
                # Pace by cumulative acquired samples, avoiding drift from HTTP overhead.
                target = acquisition_start + (offset + len(block)) / SAMPLE_RATE / speed
                sleep(max(0., target - perf_counter()))
            start = perf_counter()
            request(base, f'/api/sessions/{sid}/chunks', {'sequence': seq, 'offset': offset, 'samples': block.tolist()}, token)
            timings.append((perf_counter() - start) * 1000)
        start = perf_counter()
        session = request(base, f'/api/sessions/{sid}/finish', {}, token)
        finish_rtt = (perf_counter() - start) * 1000
        observations = {'client_end_to_end_ms': (perf_counter() - began) * 1000,
                        'finish_roundtrip_ms': finish_rtt,
                        'chunk_rtt_p50_ms': float(np.percentile(timings, 50)),
                        'chunk_rtt_p95_ms': float(np.percentile(timings, 95))}
        return request(base, f'/api/sessions/{sid}/observations', observations, token)
    except BaseException:
        try:
            request(base, f'/api/sessions/{sid}/cancel', {}, token)
        except Exception:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='Raw 12-lead CSV in native dataset units, 2000 Hz.')
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--speed', type=float, default=1., help='1 = real acquisition pace, 5 = accelerated, 0 = no delay.')
    parser.add_argument('--chunk-samples', type=int, default=1000)
    parser.add_argument('--label', default='HTTP-REPLAY', help='Use a non-identifying recording alias.')
    parser.add_argument('--cnn-only', action='store_true', help='Skip Random Forest inference, not CNN ensemble.')
    parser.add_argument('--result', type=Path, help='Optional JSON summary output (no raw waveform).')
    args = parser.parse_args()
    raw = parse_csv(args.csv.read_bytes())
    session = replay(raw, args.url, speed=args.speed, chunk_samples=args.chunk_samples,
                     token=os.environ.get('PVC_IOT_API_TOKEN'), compare_rf=not args.cnn_only, label=args.label)
    summary = {k: v for k, v in session.items() if k != 'preview'}
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
