import unittest

import numpy as np

from stacked_static_cartridge_sim import (
    StaticFourierLinear,
    TwoLayerStaticCartridge,
    direct_two_layer_forward,
    make_nonnegative_matrix,
)


class StackedStaticCartridgeTests(unittest.TestCase):
    def test_single_layer_matches_direct_matvec_in_ideal_case(self):
        rng = np.random.RandomState(0)
        x = rng.rand(16).astype(np.float32)
        w = make_nonnegative_matrix(rng, rows=8, cols=16, scale=0.8)

        layer = StaticFourierLinear(w, pad_factor=4, seed=0)
        y_optical, _ = layer.forward(x, capture=False)
        y_direct = w @ x

        np.testing.assert_allclose(y_optical, y_direct, rtol=1e-6, atol=1e-6)

    def test_two_layer_stack_matches_direct_network_in_ideal_case(self):
        rng = np.random.RandomState(1)
        x_batch = rng.rand(32, 16).astype(np.float32)
        w1 = make_nonnegative_matrix(rng, rows=8, cols=16, scale=0.8)
        w2 = make_nonnegative_matrix(rng, rows=4, cols=8, scale=0.8)

        cartridge = TwoLayerStaticCartridge(w1, w2, pad_factor=4, seed=0)
        _, optical_logits = cartridge.predict(x_batch)
        _, direct_logits = direct_two_layer_forward(x_batch, w1, w2)

        np.testing.assert_allclose(optical_logits, direct_logits, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
