"""Scientific safeguards: patient separation, scaler isolation, and OOF completeness."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from .run import make_splits, protocol, scores, select, training_scaler, validate_splits


class ProtocolSafetyTests(unittest.TestCase):
    def setUp(self):
        self.p = protocol()
        self.patients = pd.DataFrame({'hospital_id': [f'p{i:03}' for i in range(100)],
                                      'label': [0]*30 + [1]*70})

    def test_each_patient_is_tested_once_and_inner_splits_never_access_test(self):
        splits = make_splits(self.patients, self.p)
        self.assertEqual(splits, make_splits(self.patients, self.p))
        self.assertEqual(len({h for f in splits for h in f['test_ids']}), 100)
        for f in splits:
            for inner in f['inners']:
                self.assertFalse(set(inner['train_ids']) & set(f['test_ids']))
                self.assertFalse(set(inner['validation_ids']) & set(f['test_ids']))

    def test_patient_overlap_and_duplicated_test_coverage_are_rejected(self):
        splits = make_splits(self.patients, self.p)
        leaking = copy.deepcopy(splits)
        leaking[0]['inners'][0]['train_ids'].append(leaking[0]['test_ids'][0])
        with self.assertRaisesRegex(ValueError, 'Inner patient leakage'):
            validate_splits(leaking, self.patients.hospital_id)
        repeated = copy.deepcopy(splits)
        repeated.append(copy.deepcopy(repeated[0]))
        with self.assertRaisesRegex(ValueError, 'exactly one outer test'):
            validate_splits(repeated, self.patients.hospital_id)

    def test_scaler_excludes_extreme_validation_patient_and_checks_resume_identity(self):
        x = np.stack([np.ones((12, 10)), np.ones((12, 10))*3,
                      np.ones((12, 10))*1e9]).astype(np.float32)
        table = pd.DataFrame({'hospital_id': ['fit_a', 'fit_b', 'test'], 'label': [0, 1, 1]})
        with tempfile.TemporaryDirectory() as folder:
            scaler = training_scaler(x, table, ['fit_a', 'fit_b'], Path(folder))
            np.testing.assert_allclose(scaler.mean_, 2)
            np.testing.assert_allclose(scaler.scale_, 1)
            with self.assertRaisesRegex(RuntimeError, 'provenance mismatch'):
                training_scaler(x, table, ['fit_a', 'test'], Path(folder))

    def test_selection_uses_inner_scores_and_resolves_ties_deterministically(self):
        rows = [{'candidate': c, 'macro_f1': value}
                for c, values in [('C2', [.8, .9, .7]), ('C1', [.8, .8, .8])]
                for value in values]
        choice, _ = select(rows)
        self.assertEqual(choice, 'C1')

    def test_source_label_direction_and_strict_threshold_match_deployment(self):
        self.assertEqual(self.p['cohort']['label_map'], {'Left': 0, 'Right': 1})
        result = scores([0, 1], [.5, .5001])
        self.assertEqual(result['macro_f1'], 1.)


if __name__ == '__main__':
    unittest.main()
