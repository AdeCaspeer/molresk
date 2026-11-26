"""Regression tests for outer-fold isolation in multitask correlation fitting."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tempfile
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_m3_mtl_and_tabular as m3


def molecular_fixture():
    rng = np.random.default_rng(2901)
    n = 48
    phys = rng.normal(size=(n, 5))
    u = phys @ rng.normal(size=(5, 8)) + 0.2 * rng.normal(size=(n, 8))
    fp = np.zeros((n, 4290), dtype=np.float32)
    for offset in (0, 1024, 2048, 4096, 4263):
        fp[:, offset:offset + 8] = rng.poisson(1.5, size=(n, 8))
    y = np.column_stack([phys[:, 0] + 0.4 * phys[:, 1] > 0,
                         phys[:, 0] - 0.2 * phys[:, 1] > 0]).astype(float)
    scaffolds = ["c1ccccc1", "c1ccncc1", "c1cncnc1", "C1CCCCC1",
                 "C1CCCC1", "C1CCC1", "c1ccoc1", "c1ccsc1",
                 "c1cn[nH]c1", "c1ccc2ccccc2c1", "C1COCCN1", "c1nccnc1"]
    d = dict(phys_raw=phys, fp=fp, y=y, observed=np.ones_like(y, dtype=bool),
             smiles=np.asarray(scaffolds * 4), w0=torch.ones(5, dtype=torch.float64) / 5,
             gamma_override=None, large=False, is_reg=False,
             split_train=np.arange(32), split_val=np.arange(32, 40), split_test=np.arange(40, 48))
    return d, u


def inner_predictions(d, u, fit, landmarks=None):
    builder = getattr(m3, "build_cls_oof_predictions", None)
    assert callable(builder), "Multitask correlation needs predictions refitted within each outer fitting set"
    return builder(d, u, fit, torch.device("cpu"), mu=0.5, eta=0.3,
                   r=2, C=10.0, landmarks_idx=landmarks)


class NestedOOFTests(unittest.TestCase):
    def test_outer_labels_and_features_cannot_change_inner_correlation(self):
        for nystrom in (False, True):
            with self.subTest(nystrom=nystrom):
                d, u = molecular_fixture()
                fit = np.arange(28)
                landmarks = fit[::2] if nystrom else None
                before = inner_predictions(d, u, fit, landmarks)
                changed = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in d.items()}
                changed["y"][28:] = 1.0 - changed["y"][28:]
                changed["phys_raw"][28:] *= 1000.0
                changed["fp"][28:] += 40.0
                altered_u = u.copy()
                altered_u[28:] *= -1000.0
                after = inner_predictions(changed, altered_u, fit, landmarks)
                self.assertTrue(np.isfinite(before).all())
                np.testing.assert_allclose(after, before, rtol=0, atol=1e-10)
                np.testing.assert_allclose(m3.build_oof_signed_higham_corr(after),
                                           m3.build_oof_signed_higham_corr(before), rtol=0, atol=1e-10)

    def test_inner_holdout_labels_do_not_change_their_own_predictions(self):
        d, u = molecular_fixture()
        fit = np.arange(32)
        before = inner_predictions(d, u, fit)
        _, hold = m3.build_scaffold_oof_folds(d["smiles"][fit], n_folds=5)[0]
        d["y"][fit[hold]] = 1.0 - d["y"][fit[hold]]
        after = inner_predictions(d, u, fit)
        np.testing.assert_allclose(after[hold], before[hold], rtol=0, atol=1e-10)

    def test_inner_training_labels_still_inform_task_correlation(self):
        d, u = molecular_fixture()
        fit = np.arange(32)
        before = m3.build_oof_signed_higham_corr(inner_predictions(d, u, fit))
        d["y"][fit, 0] = 1.0 - d["y"][fit, 0]
        after = m3.build_oof_signed_higham_corr(inner_predictions(d, u, fit))
        self.assertGreater(np.max(np.abs(after - before)), 0.05)

    def test_benchmark_does_not_read_global_oof_predictions(self):
        """Cached selected configuration suffices; global OOF rows are not inputs."""
        import json
        d, u = molecular_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            np.savez(cache / "moldeberta_mtr_toy.npz", u=u)
            np.savez(cache / "single_task_oof_toy.npz",
                     chosen_json=json.dumps(dict(mu=0.5, eta=0.3, r=2, C=10.0)))
            # Replace external dataset/cache access and the unrelated bootstrap calculation.
            with patch.object(m3, "CACHE_DIR", cache), \
                 patch.object(m3, "load_benchmark_dataset", return_value=d), \
                 patch.object(m3, "paired_bootstrap_cls", return_value={}):
                try:
                    result = m3.run_r008_cls_panel("toy", torch.device("cpu"))
                except KeyError as exc:
                    self.fail(f"Benchmark still depends on global OOF cache: {exc}")
            self.assertTrue(np.isfinite(result["scores"]["CoBGT_FM_S1_Kronecker"]))
            self.assertEqual(result["correlation_protocol"], "nested_scaffold_oof_v2")


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
