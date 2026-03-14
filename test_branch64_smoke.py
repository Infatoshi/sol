import os
import tempfile
import unittest

import numpy as np
import torch

from signed_passive_compile import verify_exactness
from tiny_transformer64_branch import TinyBranchConfig, TinyBranchTransformer
from volumetric_glass64 import GlassDesignConfig, fit_positive_operator


class Branch64SmokeTests(unittest.TestCase):
    def test_signed_passive_compile_is_exact(self):
        rng = np.random.RandomState(0)
        w = rng.randn(16, 16).astype(np.float32)
        stats = verify_exactness(w, trials=16, seed=0)
        self.assertLess(stats["max_abs_err"], 1e-5)
        self.assertLess(stats["mean_rel_err"], 1e-5)

    def test_tiny_branch_model_forward(self):
        model = TinyBranchTransformer(TinyBranchConfig())
        x = torch.randint(0, 256, (2, 32))
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 32, 256))

    def test_volumetric_fit_smoke(self):
        rng = np.random.RandomState(0)
        x = rng.rand(8, 4).astype(np.float32)
        w = rng.rand(4, 4).astype(np.float32)
        y = x @ w.T
        basis_inputs = np.eye(4, dtype=np.float32)
        basis_targets = w.T.astype(np.float32)

        config = GlassDesignConfig(
            delta_n_max=5e-3,
            depth_um=120.0,
            width_margin_um=16.0,
            px_per_um_x=0.5,
            px_per_um_z=0.2,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = fit_positive_operator(
                x[:4],
                y[:4],
                x[4:],
                y[4:],
                basis_inputs,
                basis_targets,
                output_dir=tmpdir,
                config=config,
                steps=2,
                batch_size=4,
                log_every=1,
                snapshot_every=1,
                seed=0,
            )
            self.assertIn("T_phys", result)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "fit_artifact.npz")))


if __name__ == "__main__":
    unittest.main()
