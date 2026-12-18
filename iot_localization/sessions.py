"""Ordered HTTP acquisition, record finalization, and measured session exports."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import RLock
from time import monotonic
from uuid import uuid4

import numpy as np

from .engine import InputError, LEADS, MAX_SAMPLES, SAMPLE_RATE, UNIT, validate_metadata, validate_samples

MAX_CHUNK = 8000
MAX_SESSIONS = 12
SESSION_TTL = 1800


class Conflict(InputError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def preview(values):
    """Min/max envelope preserves narrow ECG peaks when drawing downsampled data."""
    values = values[-5000:]
    if not len(values):
        return None
    edges = np.linspace(0, len(values), min(len(values), 200) + 1, dtype=int)
    series = []
    for lead, name in enumerate(LEADS):
        points = []
        for a, b in zip(edges[:-1], edges[1:]):
            block = values[a:b, lead]
            indices = sorted(set([int(np.argmin(block)), int(np.argmax(block))]))
            points.extend([[(a + index) / SAMPLE_RATE, float(block[index])] for index in indices])
        series.append({'lead': name, 'points': points})
    return {'duration_s': len(values) / SAMPLE_RATE, 'series': series}


class SessionStore:
    def __init__(self, engine, output):
        self.engine, self.output = engine, Path(output)
        self.lock = RLock()
        self.sessions = {}

    def create(self, spec):
        validate_metadata(spec.get('sample_rate'), spec.get('leads'), spec.get('signal_unit'))
        if type(spec.get('compare_rf', True)) is not bool:
            raise InputError('compare_rf must be a boolean.')
        label = spec.get('label', 'ECG-RECORD')
        if not isinstance(label, str) or not re.fullmatch(r'[A-Za-z0-9 _.-]{1,48}', label):
            raise InputError('Use a recording alias of 1–48 characters: letters, numbers, spaces, periods, hyphens, or underscores.')
        source = spec.get('source', 'http_gateway')
        if source not in ['browser_replay', 'http_gateway', 'csv_upload']:
            raise InputError('Unknown data source.')
        expected = spec.get('expected_samples')
        if expected is not None and (type(expected) is not int or not 5000 <= expected <= MAX_SAMPLES):
                raise InputError('Recording length must be 5000–240000 data points or null.')
        with self.lock:
            expired = [key for key, s in self.sessions.items() if monotonic() - s['touched'] > SESSION_TTL]
            for key in expired:
                del self.sessions[key]
            if len(self.sessions) >= MAX_SESSIONS:
                finished = [s for s in self.sessions.values() if s['state'] in ['complete', 'cancelled', 'failed']]
                if not finished:
                    raise Conflict('The limit of 12 active sessions has been reached. Complete or cancel an earlier session.')
                del self.sessions[min(finished, key=lambda s: s['touched'])['id']]
            sid = uuid4().hex
            self.sessions[sid] = {
                'id': sid, 'label': label, 'source': source, 'state': 'receiving',
                'created_at': now(), 'touched': monotonic(), 'began': monotonic(),
                'leads': spec['leads'], 'compare_rf': spec.get('compare_rf', True),
                'expected_samples': expected, 'received_samples': 0, 'next_sequence': 0,
                'chunks': [], 'receipts': {}, 'result': None, 'error': None,
                'last_preview': None, 'observations': None,
            }
            return self.public(self.sessions[sid])

    def get(self, sid):
        if sid not in self.sessions:
            raise KeyError('The session was not found or has expired.')
        session = self.sessions[sid]
        session['touched'] = monotonic()
        return session

    def append(self, sid, spec):
        with self.lock:
            s = self.get(sid)
            seq, offset = spec.get('sequence'), spec.get('offset')
            if type(seq) is not int or seq < 0 or type(offset) is not int or offset < 0:
                raise InputError('sequence and offset must be non-negative integers.')
            block = validate_samples(spec.get('samples'), s['leads'], maximum=MAX_CHUNK)
            checksum = sha256(block.tobytes()).hexdigest()
            receipt = (offset, len(block), checksum)
            if seq in s['receipts']:
                if s['receipts'][seq] != receipt:
                    raise Conflict('The duplicate chunk has different contents.')
                return {**self.public(s, False), 'duplicate': True}
            if s['state'] != 'receiving':
                raise Conflict('The session is no longer receiving data.')
            if seq != s['next_sequence'] or offset != s['received_samples']:
                raise Conflict(f"Out-of-order chunk: sequence={s['next_sequence']}, offset={s['received_samples']}.")
            count = s['received_samples'] + len(block)
            if count > MAX_SAMPLES or (s['expected_samples'] is not None and count > s['expected_samples']):
                raise InputError('The number of data points exceeds the recording limit.')
            s['chunks'].append(block)
            s['receipts'][seq] = receipt
            s['received_samples'] = count
            s['next_sequence'] += 1
            # Preview only recent chunks; do not concatenate a whole acquisition per packet.
            recent, total = [], 0
            for chunk in reversed(s['chunks']):
                recent.append(chunk)
                total += len(chunk)
                if total >= 5000:
                    break
            s['last_preview'] = preview(np.concatenate(list(reversed(recent)), axis=0))
            return {**self.public(s, False), 'duplicate': False}

    def finish(self, sid):
        with self.lock:
            s = self.get(sid)
            if s['state'] == 'complete':
                return self.public(s)
            if s['state'] != 'receiving':
                raise Conflict('The session cannot be finalized in its current state.')
            if s['received_samples'] < 5000:
                raise InputError('At least 2.5 seconds (5000 data points) are required before finalization.')
            if s['expected_samples'] is not None and s['received_samples'] != s['expected_samples']:
                raise Conflict('The recording is incomplete; finalization was cancelled.')
            raw = np.concatenate(s['chunks'], axis=0)
            s['state'] = 'processing'
            acquisition_ms = (monotonic() - s['began']) * 1000
        try:
            result = self.engine.predict(raw, compare_rf=s['compare_rf'])
        except Exception:
            with self.lock:
                s['state'] = 'failed'
                s['error'] = 'Inference failed. Check the server log and input compatibility.'
                s['chunks'] = []
            raise
        with self.lock:
            result['timing_ms']['acquisition_elapsed'] = acquisition_ms
            result['timing_ms']['session_elapsed_server'] = (monotonic() - s['began']) * 1000
            s['result'], s['state'], s['completed_at'] = result, 'complete', now()
            s['chunks'] = []  # raw acquisition is never written to disk
            self.save(s)
            return self.public(s)

    def cancel(self, sid):
        with self.lock:
            s = self.get(sid)
            if s['state'] != 'receiving':
                raise Conflict('Only a session that is receiving data can be cancelled.')
            s['state'], s['chunks'] = 'cancelled', []
            return self.public(s)

    def observe(self, sid, observation):
        with self.lock:
            s = self.get(sid)
            if s['state'] != 'complete':
                raise Conflict('Latency observations are only accepted for completed sessions.')
            keys = ['client_end_to_end_ms', 'finish_roundtrip_ms', 'chunk_rtt_p50_ms', 'chunk_rtt_p95_ms']
            if set(observation) != set(keys):
                raise InputError('Observations must include the four documented client timing metrics.')
            values = {}
            for key in keys:
                value = observation[key]
                if value is None and s['source'] == 'csv_upload' and key != 'client_end_to_end_ms':
                    values[key] = None
                    continue
                if type(value) not in [int, float] or not np.isfinite(value) or not 0 <= value <= 3600000:
                    raise InputError('Client timing metrics must be finite, non-negative numbers of no more than one hour.')
                values[key] = value
            s['observations'] = values
            self.save(s)
            return self.public(s)

    def save(self, session):
        self.output.mkdir(parents=True, exist_ok=True)
        record = self.public(session, False)
        record['model_manifest'] = self.engine.metadata
        path = self.output / f"{session['id']}.json"
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(record, indent=2, allow_nan=False))
        temp.replace(path)

    def public(self, s, include_preview=True):
        keys = ['id', 'label', 'source', 'state', 'created_at', 'expected_samples',
                'received_samples', 'next_sequence', 'result', 'error', 'observations']
        value = {key: s[key] for key in keys}
        value['received_duration_s'] = s['received_samples'] / SAMPLE_RATE
        if include_preview:
            value['preview'] = s['last_preview']
        return value

    def listing(self):
        with self.lock:
            return [self.public(s, False) for s in reversed(list(self.sessions.values()))]
