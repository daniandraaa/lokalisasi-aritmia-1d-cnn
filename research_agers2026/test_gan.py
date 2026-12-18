"""Patient leakage, missing-label, class consistency, RNG and QC safeguards."""
import tempfile
import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from src.artifacts import sha256_file, write_json
from research_v4.data import PatientBags
from .gan_data import BinaryGanBags, conditions, scope_plan, validate_scope
from .gan import protocol, require_quality, report


class GANSafeguards(unittest.TestCase):
    def test_protocol_identity_survives_JSON_storage(self):
        self.assertEqual(protocol(), json.loads(json.dumps(protocol())))

    def test_source_binary_overrides_missing_fine_only_for_LVOT(self):
        p = pd.DataFrame({'hospital_id': ['a','b','c','d','e'],
                          'LeftRight': ['Left','Left','Right','Right','Right'],
                          'Sublocation': ['Summit',None,None,'LC','FreeWall']})
        self.assertEqual(conditions(p, protocol()['gan']), {'a':0,'b':0,'c':-1,'d':1,'e':2})
        p.loc[4, 'Sublocation'] = 'unexpected'
        with self.assertRaises(ValueError): conditions(p, protocol()['gan'])

    def test_partition_is_training_only_and_does_not_drop_CNN_patients(self):
        mapping = {str(i): i % 3 for i in range(60)}; mapping['missing'] = -1
        train, blocked = [str(i) for i in range(45)] + ['missing'], [str(i) for i in range(45,60)]
        plan = scope_plan(train, blocked, mapping, 1, 1, protocol()['gan'])
        self.assertEqual(plan['classifier_training_ids'], sorted(train))
        self.assertEqual(plan['ineligible_missing_fine_RVOT_ids'], ['missing'])
        self.assertFalse((set(plan['gan_fit_ids']) | set(plan['gan_reference_ids'])) & set(blocked))
        plan['gan_fit_ids'].append(blocked[0])
        with self.assertRaises(ValueError): validate_scope(plan, mapping)
        with self.assertRaises(ValueError): scope_plan(train, [train[0]], mapping, 1, 1, protocol()['gan'])

    def data(self):
        values = np.stack([np.full((12, 8), i, dtype='float32') for i in range(15)])
        table = pd.DataFrame({'hospital_id': ['a']*7 + ['b']*7 + ['short'], 'label': [0]*7 + [1]*8})
        scaler = SimpleNamespace(mean_=np.zeros(12), scale_=np.ones(12))
        synthetic = np.stack([np.full((12, 8), 100+i, dtype='float32') for i in range(6)])
        labels = np.array([0,0,1,1,2,2])
        return values, table, scaler, synthetic, labels

    def test_real_crops_match_baseline_class_and_short_bags(self):
        X, table, scaler, fake, labels = self.data()
        augmented = BinaryGanBags(X, table, ['a','b','short'], scaler, fake, labels, 4, 42)
        plain = PatientBags(X, table, ['a','b','short'], scaler, 4, 10042)
        for _ in range(4):
            for item in range(3):
                original, y, hid = plain[item]; changed, y2, hid2 = augmented[item]
                self.assertEqual((y,hid), (y2,hid2))
                mask = (original != changed).flatten(1).any(1)
                if hid == 'short':
                    self.assertFalse(mask.any())
                else:
                    self.assertEqual(int(mask.sum()), 1)
                    injected = changed[mask][0,0,0].item()
                    self.assertIn(injected, [100,101] if y == 0 else [102,103,104,105])
        self.assertTrue(torch.equal(plain.generator.get_state(), augmented.generator.get_state()))

    def test_both_dataset_RNGs_replay_exactly(self):
        X, table, scaler, fake, labels = self.data()
        first = BinaryGanBags(X, table, ['a','b'], scaler, fake, labels, 4, 42)
        first[0]
        crop, augmentation = first.generator.get_state(), first.augmentation_generator.get_state()
        expected = first[1][0]
        resumed = BinaryGanBags(X, table, ['a','b'], scaler, fake, labels, 4, 42)
        resumed.generator.set_state(crop); resumed.augmentation_generator.set_state(augmentation)
        self.assertTrue(torch.equal(expected, resumed[1][0]))

    def test_QC_rejects_failure_and_changed_synthetic_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); np.save(folder / 'synthetic.npy', np.zeros((1,12,8)))
            marker = {'passed': False, 'files': {'synthetic.npy': sha256_file(folder / 'synthetic.npy')}}
            write_json(folder / 'quality.json', marker)
            with self.assertRaises(RuntimeError): require_quality(folder)
            marker['passed'] = True; write_json(folder / 'quality.json', marker)
            self.assertTrue(require_quality(folder)['passed'])
            np.save(folder / 'synthetic.npy', np.ones((1,12,8)))
            with self.assertRaises(RuntimeError): require_quality(folder)


if __name__ == '__main__': unittest.main()
