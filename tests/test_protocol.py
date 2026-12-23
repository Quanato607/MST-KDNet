import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from binary import hd95
from protocol import evaluate, MASKS, NAMES
from data import make_loader
from losses import unet_Co_loss_divide


class SyntheticStudent(torch.nn.Module):
    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        return (x,)


class ProtocolTest(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(len(set(MASKS)), 15)
        self.assertTrue(all(any(m) for m in MASKS))
        self.assertEqual(NAMES[13], 't1+t1ce+t2')
        self.assertEqual(NAMES[14], 'flair+t1+t1ce+t2')

    def test_eval(self):
        x = torch.zeros(1, 4, 6, 6, 6)
        x[0, 1, 1, 1, 1] = 1
        x[0, 0, 2, 2, 2] = 1
        x[0, 2, 3, 3, 3] = 1
        model = SyntheticStudent().train()
        scores = evaluate(model, [(x, x)], 'cpu')
        self.assertTrue(model.training)
        self.assertEqual(len(scores), 15)
        np.testing.assert_allclose(scores[NAMES[-1]], [1,1,1,0,0,0])
        np.testing.assert_allclose(scores['t1ce'][:3], [3/5, 3/4, 1])

    def test_hd95(self):
        a = np.zeros((4,4,4))
        b = a.copy()
        b[1,1,1] = 1
        for x, y in ((a,a), (a,b), (b,a)):
            self.assertEqual(hd95(x, y), 0)
        self.assertEqual(hd95(b, np.roll(b, 1, axis=0)), 1)

    def test_background_uses_student(self):
        full = torch.ones(1,4,4,4,4)
        student = full.clone()
        student[:,3] = 0
        cfg = dict(weight_content=0.2, weight_mispath=0.6)
        losses = unet_Co_loss_divide(cfg, full, full, full, student, full, None, None, 0)
        self.assertEqual(losses['bg_miss_dc_loss'], 1)
        self.assertEqual(losses['bg_mse_loss'], 1)

    def test_split_guard(self):
        with tempfile.TemporaryDirectory() as root:
            for split in ('val','test'):
                (Path(root) / split / 'BraTS-1').mkdir(parents=True)
            cfg = dict(dataset='brats', path_to_data=root, modalities=['t2f','t1n','t1c','t2w'])
            with self.assertRaisesRegex(ValueError, 'overlap'):
                make_loader(cfg, 'test')

    def test_readme_averages(self):
        from decimal import Decimal, ROUND_HALF_UP
        rows = 0
        root = Path(__file__).resolve().parents[1]
        for line in (root / "README.md").read_text(encoding="utf8").splitlines():
            parts = [v.strip().strip("*") for v in line.strip("|").split("|")]
            if len(parts) != 19 or not parts[-1][0].isdigit():
                continue
            avg = sum(Decimal(v) for v in parts[2:17]) / 15
            self.assertEqual(avg.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP), Decimal(parts[-1]))
            rows += 1
        self.assertEqual(rows, 84)
