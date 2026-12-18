"""Golden artifact parity and actual HTTP acquisition tests, without retraining."""
import csv
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from iot_localization.engine import (CNN_RUN, RF_RUN, ROOT, InferenceEngine,
                                    InputError, LEADS, SAMPLE_RATE, UNIT, validate_metadata)
from iot_localization.gateway import replay, request
from iot_localization.server import make_server, parse_csv


class ApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = InferenceEngine()
        cls.expected_cnn = [pd.read_csv(CNN_RUN / f'abltest/cnn_only/seed_{seed}/patient_predictions.csv',
                                       dtype={'hospital_id': str}).set_index('hospital_id') for seed in cls.engine.seeds]
        # Select the first recorded ID in each true class, not the best predictions.
        cls.ids = [cls.expected_cnn[0].query('true_label == @label').sort_index().index[0] for label in [0, 1]]
        cls.raw = {hid: pd.read_csv(ROOT / f'PVCVTRawECGData/{hid}.csv', usecols=LEADS)[LEADS].to_numpy(float)
                   for hid in cls.ids}
        cls.directory = tempfile.TemporaryDirectory(prefix='pvc-iot-test-')
        cls.server = make_server(cls.engine, port=0, output=cls.directory.name, token='local-test-token')
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.directory.cleanup()

    def call(self, path, body):
        return request(self.base, path, body, 'local-test-token')

    def get_json(self, path):
        req = Request(self.base + path, headers={'Authorization': 'Bearer local-test-token'})
        with urlopen(req) as response:
            return json.load(response)

    def new_session(self, **overrides):
        return self.call('/api/sessions', {'label': 'TEST-RECORD', 'sample_rate': SAMPLE_RATE,
                         'leads': LEADS, 'signal_unit': UNIT, 'compare_rf': False,
                         'expected_samples': 6000, **overrides})

    def test_raw_recordings_match_saved_cnn_and_rf_predictions(self):
        rf_frames = [pd.read_csv(RF_RUN / f'test/random_forest/seed_{seed}/patient_predictions.csv',
                                dtype={'hospital_id': str}).set_index('hospital_id') for seed in self.engine.seeds]
        for hid in self.ids:
            with self.subTest(class_label=int(self.expected_cnn[0].loc[hid, 'true_label'])):
                actual = self.engine.predict(self.raw[hid])
                cnn_expected = np.mean([f.loc[hid, ['probability_LVOT', 'probability_RVOT']].to_numpy(float)
                                        for f in self.expected_cnn], axis=0)
                rf_expected = np.mean([f.loc[hid, ['probability_LVOT', 'probability_RVOT']].to_numpy(float)
                                       for f in rf_frames], axis=0)
                np.testing.assert_allclose(list(actual['cnn']['probabilities'].values()), cnn_expected, atol=2e-6, rtol=0)
                np.testing.assert_allclose(list(actual['random_forest']['probabilities'].values()), rf_expected, atol=2e-6, rtol=0)
                self.assertGreater(actual['windows'], 0)

    def test_real_http_gateway_and_durable_export(self):
        raw = self.raw[self.ids[0]]
        actual = replay(raw, self.base, speed=0, chunk_samples=3000, token='local-test-token', label='GATEWAY-TEST')
        self.assertEqual(actual['state'], 'complete')
        self.assertEqual(actual['received_samples'], len(raw))
        expected = np.mean([f.loc[self.ids[0], 'probability_RVOT'] for f in self.expected_cnn])
        self.assertAlmostEqual(actual['result']['cnn']['probabilities']['RVOT'], expected, places=5)
        self.assertGreaterEqual(actual['observations']['client_end_to_end_ms'], actual['observations']['finish_roundtrip_ms'])
        again = self.call(f"/api/sessions/{actual['id']}/finish", {})
        self.assertEqual(again['result'], actual['result'])
        saved = json.loads((Path(self.directory.name) / f"{actual['id']}.json").read_text())
        self.assertNotIn('preview', saved)
        self.assertNotIn('chunks', saved)
        self.assertIn('model_manifest', saved)
        self.assertNotIn(self.ids[0], json.dumps(saved))
        req = Request(self.base + '/api/export.csv', headers={'Authorization': 'Bearer local-test-token'})
        with urlopen(req) as response:
            rows = list(csv.DictReader(io.StringIO(response.read().decode('utf-8-sig'))))
        self.assertTrue(any(row['session_id'] == actual['id'] for row in rows))
        self.assertGreater(float(rows[-1]['cnn_inference_ms']), 0)

    def test_duplicate_and_out_of_order_chunks_do_not_corrupt_acquisition(self):
        session = self.new_session()
        path = f"/api/sessions/{session['id']}"
        chunk = self.raw[self.ids[0]][:3000].tolist()
        with self.assertRaisesRegex(RuntimeError, 'Out-of-order chunk'):
            self.call(path + '/chunks', {'sequence': 1, 'offset': 0, 'samples': chunk})
        first = self.call(path + '/chunks', {'sequence': 0, 'offset': 0, 'samples': chunk})
        duplicate = self.call(path + '/chunks', {'sequence': 0, 'offset': 0, 'samples': chunk})
        self.assertFalse(first['duplicate'])
        self.assertTrue(duplicate['duplicate'])
        self.assertEqual(duplicate['received_samples'], 3000)
        modified = np.asarray(chunk); modified[0, 0] += 1
        with self.assertRaisesRegex(RuntimeError, 'different contents'):
            self.call(path + '/chunks', {'sequence': 0, 'offset': 0, 'samples': modified.tolist()})
        with self.assertRaisesRegex(RuntimeError, r'At least 2\.5 seconds'):
            self.call(path + '/finish', {})
        self.call(path + '/cancel', {})
        with self.assertRaisesRegex(RuntimeError, 'no longer receiving'):
            self.call(path + '/chunks', {'sequence': 1, 'offset': 3000, 'samples': chunk})

    def test_incomplete_expected_record_cannot_be_finalized(self):
        session = self.new_session()
        path = f"/api/sessions/{session['id']}"
        self.call(path + '/chunks', {'sequence': 0, 'offset': 0, 'samples': self.raw[self.ids[0]][:5000].tolist()})
        with self.assertRaisesRegex(RuntimeError, 'recording is incomplete'):
            self.call(path + '/finish', {})
        self.call(path + '/cancel', {})

    def test_csv_lead_order_is_restored_and_nonfinite_values_rejected(self):
        raw = self.raw[self.ids[0]][:5000]
        frame = pd.DataFrame(raw, columns=LEADS)[list(reversed(LEADS))]
        np.testing.assert_allclose(parse_csv(frame.to_csv(index=False).encode()), raw, atol=1e-9)
        frame.iloc[0, 0] = np.inf
        with self.assertRaises(InputError):
            parse_csv(frame.to_csv(index=False).encode())
        with self.assertRaises(InputError):
            parse_csv(b'I,II\n1,2\n')

    def test_wrong_sample_rate_and_missing_leads_are_rejected(self):
        for rate, leads, unit in [(1000, LEADS, UNIT), (True, LEADS, UNIT),
                                  (2000, LEADS[:-1], UNIT), (2000, LEADS, 'normalized')]:
            with self.subTest(rate=rate, n_leads=len(leads), unit=unit), self.assertRaises(InputError):
                validate_metadata(rate, leads, unit)

    def test_api_token_and_cross_origin_write_protection(self):
        with self.assertRaises(HTTPError) as raised:
            urlopen(self.base + '/api/sessions')
        self.assertEqual(raised.exception.code, 401)
        raised.exception.close()
        req = Request(self.base + '/api/sessions', data=b'{}', headers={
            'Origin': 'https://different-origin.example', 'Authorization': 'Bearer local-test-token'})
        with self.assertRaises(HTTPError) as raised:
            urlopen(req)
        self.assertEqual(raised.exception.code, 403)
        raised.exception.close()

    def test_static_dashboard_is_served(self):
        with urlopen(self.base) as response:
            self.assertIn(b'PVC Origin', response.read())
            self.assertIn("frame-ancestors 'none'", response.headers['Content-Security-Policy'])

    def test_complete_catalog_preserves_cohorts_and_model_scope(self):
        catalog = self.get_json('/api/recordings')
        self.assertEqual(catalog['summary'], {'total': 334, 'eligible': 289, 'development': 230,
                                             'test': 59, 'summit': 5, 'unknown': 40})
        self.assertEqual(len(catalog['items']), 334)
        self.assertEqual(sum(item['eligible'] for item in catalog['items']), 289)
        self.assertEqual(catalog['items'][230]['cohort'], 'test')
        for item in [record for record in catalog['items'] if not record['eligible']][::10]:
            with self.subTest(cohort=item['cohort']), self.assertRaises(HTTPError) as raised:
                urlopen(Request(self.base + '/api/recordings/' + item['id'], headers={'Authorization': 'Bearer local-test-token'}))
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()

    def test_comparison_matches_frozen_metrics_and_counting_units(self):
        evaluation = self.get_json('/api/benchmark')
        holdout = evaluation['scopes']['holdout']
        cv = evaluation['scopes']['cv']
        self.assertEqual(holdout['patients'], 59)
        self.assertEqual(cv['patients'], 230)
        self.assertAlmostEqual(holdout['models']['cnn']['metrics']['f1']['value'], .8284883720930232, places=7)
        self.assertAlmostEqual(holdout['models']['random_forest']['metrics']['f1']['value'], .7208602150537635, places=7)
        selected = json.loads((CNN_RUN / 'reports/ablation_selection.json').read_text())['choices']['cnn_only']
        # 'cv' is the inner-validation run; the optimistic screening value stays under its own label.
        nested = pd.read_csv(ROOT / 'results/agers_revision/nested_cv_innergan/per_fit.csv').query("model == 'cnn'")
        self.assertAlmostEqual(cv['models']['cnn']['metrics']['f1']['value'], nested.f1.mean(), places=7)
        self.assertAlmostEqual(evaluation['scopes']['cv_screening']['models']['cnn']['metrics']['f1']['value'], selected['cv_f1_mean'], places=7)
        xgb = pd.read_csv(ROOT / 'results/agers_revision/reviewer_20261112/summary.csv').set_index(['model', 'level'])
        self.assertAlmostEqual(cv['models']['xgboost']['metrics']['f1']['value'], xgb.loc[('XGBoost (tuned)', 'per fit (15)'), 'f1'], places=7)
        self.assertAlmostEqual(holdout['models']['xgboost']['metrics']['auc']['value'], xgb.loc[('XGBoost (tuned)', 'hold-out ensemble (59)'), 'auc'], places=7)
        self.assertEqual(set(evaluation['scopes']['cv_augmentation']['models']), {'cnn', 'cnn_nogan', 'cnn_g00', 'random_forest'})
        for name in ['cnn', 'random_forest', 'xgboost']:
            matrix = np.asarray(holdout['models'][name]['confusion_matrix'])
            self.assertEqual(int(matrix.sum()), 59)
            self.assertAlmostEqual(float(np.trace(matrix) / 59), holdout['models'][name]['metrics']['accuracy']['value'])
            self.assertEqual(sum(map(sum, cv['models'][name]['confusion_matrix'])), 230 * 3)
        # 6 distinct CV sources x 15 fits + 3 hold-out models x 5 seeds
        self.assertEqual(len(evaluation['source_artifacts']), 105)

    def test_efficiency_endpoint_measures_real_pipelines_and_saves_evidence(self):
        result = self.call('/api/benchmark/efficiency', {'recording_id': 'ECG-001', 'repeats': 3})
        self.assertEqual(result['repeats'], 3)
        self.assertEqual(result['warmups'], 1)
        self.assertEqual(len(result['raw_timings_ms']), 3)
        self.assertEqual(result['seeds'], list(self.engine.seeds))
        for row in result['raw_timings_ms']:
            self.assertGreater(row['cnn_inference'], 0)
            self.assertAlmostEqual(row['cnn_pipeline'], row['preprocessing'] + row['cnn_inference'])
            self.assertAlmostEqual(row['rf_pipeline'], row['rf_features'] + row['rf_inference'])
        self.assertAlmostEqual(result['rf_over_cnn_pipeline_ratio'],
                               result['timing_ms']['rf_pipeline']['p50_ms'] / result['timing_ms']['cnn_pipeline']['p50_ms'])
        self.assertTrue((Path(self.directory.name) / 'benchmarks' / f"{result['id']}.json").exists())
        exported = self.get_json('/api/benchmark/export.json')
        self.assertEqual(exported['efficiency']['id'], result['id'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
