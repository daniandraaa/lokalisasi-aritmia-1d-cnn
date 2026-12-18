"""Readiness, artifact integrity, and binary-label eligibility for the revised app."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from src.artifacts import ROOT
from iot_localization.revision import (RevisionBenchmarkService,
                                       RevisionDatasetCatalog, RevisionInferenceEngine)


class RevisionSafetyTests(unittest.TestCase):
    def test_incomplete_training_cannot_be_served_as_a_ready_model(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'not ready'):
                RevisionInferenceEngine(folder)

    def test_incomplete_outer_evaluation_cannot_be_displayed_as_a_score(self):
        with tempfile.TemporaryDirectory() as folder:
            service = RevisionBenchmarkService(SimpleNamespace(run=Path(folder)), None, folder)
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                service.evaluation()

    def test_manifest_tampering_is_rejected_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'deployment').mkdir(); (root / 'reports').mkdir()
            (root / 'deployment/complete.json').write_text(json.dumps({'manifest_sha256': 'wrong'}))
            (root / 'deployment/manifest.json').write_text('{}')
            (root / 'reports/complete.json').write_text('{}')
            with patch('iot_localization.revision.verify'), self.assertRaisesRegex(RuntimeError, 'manifest checksum'):
                RevisionInferenceEngine(root)

    def test_all_binary_labeled_patients_are_eligible_including_missing_fine_labels(self):
        run = ROOT / 'results/agers_revision/20261022_full334_nested_v1'
        if not (run / 'patients.csv').exists():
            self.skipTest('Prepare the full 334-patient cohort before this integration check')
        catalog = RevisionDatasetCatalog(run)
        self.assertEqual(catalog.summary()['total'], 334)
        self.assertEqual(catalog.summary()['eligible'], 334)
        self.assertTrue(all(item['eligible'] for item in catalog.listing()))
        retained = [r for r in catalog.records.values() if r['historical_pool'] in ['summit', 'unknown']]
        self.assertEqual(len(retained), 45)
        self.assertEqual(sum(r['historical_pool']=='summit' for r in retained), 5)
        self.assertTrue(all(r['label'] in [0, 1] for r in retained))


if __name__ == '__main__':
    unittest.main()
