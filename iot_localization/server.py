"""Same-origin dashboard and a small, bounded HTTP acquisition API."""
import csv
import hmac
import io
import json
import logging
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np

from .engine import DatasetCatalog, InputError, LEADS, MAX_SAMPLES, SAMPLE_RATE, UNIT, validate_samples
from .sessions import Conflict, SessionStore
from .benchmark import BenchmarkService

STATIC = Path(__file__).parent / 'static'
MAX_BODY = 64 * 1024 * 1024
LOG = logging.getLogger('pvc_iot')


def parse_csv(data):
    try:
        reader = csv.reader(io.StringIO(data.decode('utf-8-sig')))
        header = [value.strip() for value in next(reader)]
        if len(header) != 12 or set(header) != set(LEADS):
            raise InputError('The CSV header must contain exactly 12 leads, without index or time columns.')
        values = []
        for row in reader:
            if not row:
                continue
            if len(row) != 12:
                raise InputError('Each CSV row must contain 12 values.')
            values.append(row)
            if len(values) > MAX_SAMPLES:
                raise InputError('The CSV exceeds the 120-second limit.')
        return validate_samples(values, header, minimum=5000)
    except (UnicodeError, StopIteration, csv.Error) as exc:
        raise InputError('A UTF-8 CSV with lead headers is required.') from exc


def export_csv(store):
    stream = io.StringIO(newline='')
    fields = ['session_id', 'alias', 'source', 'created_at', 'model_id', 'seeds', 'samples',
              'duration_s', 'windows', 'cnn_label', 'cnn_p_lvot', 'cnn_p_rvot',
              'rf_label', 'rf_p_lvot', 'rf_p_rvot', 'agreement',
              'preprocessing_ms', 'cnn_inference_ms', 'rf_features_ms', 'rf_inference_ms',
              'server_processing_ms', 'acquisition_elapsed_ms', 'session_elapsed_server_ms',
              'client_end_to_end_ms', 'finish_roundtrip_ms', 'chunk_rtt_p50_ms', 'chunk_rtt_p95_ms']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    # Durable summaries survive server restarts; source waveforms are never saved.
    records = []
    if store.output.exists():
        for file in sorted(store.output.glob('*.json')):
            try:
                record = json.loads(file.read_text())
                if record.get('result'):
                    records.append(record)
            except (ValueError, OSError):
                LOG.warning('Skipping unreadable session summary: %s', file.name)
    for session in sorted(records, key=lambda s: s['created_at']):
        result = session['result']
        rf = result['random_forest']
        alias = session['label']
        # Prevent spreadsheet formula interpretation in exports.
        if alias.startswith(('=', '+', '-', '@')):
            alias = "'" + alias
        row = {'session_id': session['id'], 'alias': alias, 'source': session['source'],
               'created_at': session['created_at'], 'model_id': result['model_id'],
               'seeds': '|'.join(map(str, result['seeds'])),
               **{k: result[k] for k in ['samples', 'duration_s', 'windows', 'agreement']},
               'cnn_label': result['cnn']['label'],
               'cnn_p_lvot': result['cnn']['probabilities']['LVOT'],
               'cnn_p_rvot': result['cnn']['probabilities']['RVOT'],
               'rf_label': rf['label'] if rf else '',
               'rf_p_lvot': rf['probabilities']['LVOT'] if rf else '',
               'rf_p_rvot': rf['probabilities']['RVOT'] if rf else '',
               **{key + '_ms': value for key, value in result['timing_ms'].items()},
               **(session.get('observations') or {})}
        writer.writerow(row)
    return stream.getvalue().encode('utf-8-sig')


def make_server(engine, *, host='127.0.0.1', port=8765, output=None, token=None,
                catalog=None, benchmark_service=None):
    store = SessionStore(engine, output or Path(__file__).resolve().parents[1] / 'output/iot_localization/sessions')
    catalog = DatasetCatalog() if catalog is None else catalog
    benchmarks = BenchmarkService(engine, catalog, store.output / 'benchmarks') if benchmark_service is None else benchmark_service

    class Handler(BaseHTTPRequestHandler):
        server_version = 'PVCOrigin/1.0'

        def log_message(self, pattern, *args):
            if len(args) > 1 and str(args[1]).startswith('2') and (self.command == 'GET' or self.path.endswith('/chunks')):
                return
            LOG.info(pattern, *args)

        def respond(self, data, status=200, content_type='application/json; charset=utf-8', attachment=None):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            if attachment:
                self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(data)

        def body(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError as exc:
                raise InputError('Invalid Content-Length.') from exc
            if not 0 < length <= MAX_BODY:
                raise InputError('The request body is empty or exceeds the 64 MB limit.')
            self.connection.settimeout(30)
            value = self.rfile.read(length)
            if len(value) != length:
                raise InputError('The request body is incomplete.')
            return value

        def json_body(self):
            try:
                value = json.loads(self.body(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except (ValueError, UnicodeError) as exc:
                raise InputError('Valid JSON without NaN or Infinity is required.') from exc
            if not isinstance(value, dict):
                raise InputError('The JSON body must be an object.')
            return value

        def authorized(self):
            if token and not hmac.compare_digest(self.headers.get('Authorization', '').encode(), f'Bearer {token}'.encode()):
                self.respond({'error': 'A gateway key is required. Enter it in the connection settings.'}, 401)
                return False
            # Same-origin browser writes only; a hardware/CLI gateway has no Origin header.
            if self.command == 'POST' and self.headers.get('Origin'):
                origin = urlsplit(self.headers['Origin'])
                if origin.scheme not in ['http', 'https'] or origin.netloc != self.headers.get('Host'):
                    self.respond({'error': 'The request origin is not allowed.'}, 403)
                    return False
            return True

        def do_GET(self):
            try:
                path = urlsplit(self.path).path
                if path in ['/', '/index.html', '/app.js', '/style.css', '/favicon.svg']:
                    file = STATIC / ('index.html' if path == '/' else path[1:])
                    self.respond(file.read_bytes(), content_type=mimetypes.guess_type(file.name)[0] or 'application/octet-stream')
                    return
                if path == '/api/status':
                    self.respond({'status': 'ready', 'model': engine.metadata,
                                  'token_required': bool(token), 'mode': 'research_prototype',
                                  'hardware_connected': False})
                    return
                if not self.authorized():
                    return
                if path == '/api/recordings':
                    self.respond({'items': catalog.listing(), 'summary': catalog.summary()})
                elif path == '/api/benchmark':
                    self.respond(benchmarks.evaluation())
                elif path == '/api/benchmark/efficiency':
                    self.respond({'result': benchmarks.latest})
                elif path == '/api/benchmark/export.json':
                    self.respond(json.dumps({'evaluation': benchmarks.evaluation(), 'efficiency': benchmarks.latest},
                                            indent=2, allow_nan=False).encode(),
                                 content_type='application/json', attachment='cnn_rf_comparison.json')
                elif re.fullmatch(r'/api/recordings/ECG-\d{3}', path):
                    raw = catalog.load(path.rsplit('/', 1)[1])
                    self.respond({'samples': raw.tolist(), 'leads': LEADS, 'sample_rate': SAMPLE_RATE,
                                  'signal_unit': UNIT, 'source': 'project_ecg_dataset'})
                elif path == '/api/sessions':
                    self.respond({'items': store.listing()})
                elif path == '/api/export.csv':
                    self.respond(export_csv(store), content_type='text/csv; charset=utf-8', attachment='pvc_origin_sessions.csv')
                elif re.fullmatch(r'/api/sessions/[a-f0-9]{32}', path):
                    with store.lock:
                        self.respond(store.public(store.get(path.rsplit('/', 1)[1])))
                else:
                    self.respond({'error': 'Endpoint not found.'}, 404)
            except Exception as exc:
                self.handle_error(exc)

        def do_POST(self):
            try:
                if not self.authorized():
                    return
                path = urlsplit(self.path).path
                if path == '/api/benchmark/efficiency':
                    self.respond(benchmarks.measure(self.json_body()))
                    return
                if path == '/api/sessions':
                    self.respond(store.create(self.json_body()), 201)
                    return
                if path == '/api/upload':
                    raw = parse_csv(self.body())
                    session = store.create({'label': 'CSV-UPLOAD', 'source': 'csv_upload',
                                            'sample_rate': SAMPLE_RATE, 'leads': LEADS,
                                            'signal_unit': UNIT, 'expected_samples': len(raw), 'compare_rf': True})
                    sid = session['id']
                    for seq, offset in enumerate(range(0, len(raw), 8000)):
                        store.append(sid, {'sequence': seq, 'offset': offset, 'samples': raw[offset:offset + 8000]})
                    self.respond(store.finish(sid), 201)
                    return
                match = re.fullmatch(r'/api/sessions/([a-f0-9]{32})/(chunks|finish|cancel|observations)', path)
                if not match:
                    self.respond({'error': 'Endpoint not found.'}, 404)
                    return
                sid, action = match.groups()
                body = self.json_body()
                if action == 'chunks':
                    self.respond(store.append(sid, body))
                elif action == 'finish':
                    self.respond(store.finish(sid))
                elif action == 'cancel':
                    self.respond(store.cancel(sid))
                else:
                    self.respond(store.observe(sid, body))
            except Exception as exc:
                self.handle_error(exc)

        def handle_error(self, exc):
            if isinstance(exc, Conflict):
                self.respond({'error': str(exc)}, 409)
            elif isinstance(exc, InputError):
                self.respond({'error': str(exc)}, 400)
            elif isinstance(exc, KeyError):
                self.respond({'error': 'Session not found.'}, 404)
            elif isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                LOG.info('Client disconnected.')
            else:
                LOG.exception('Request failed')
                self.respond({'error': 'Processing failed. Check the server log.'}, 500)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.store = store
    server.benchmarks = benchmarks
    return server
