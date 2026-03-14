import unittest

import numpy as np

from signed_static_cartridge_sim import (
    SignedStaticFourierLinear,
    SignedTwoLayerStaticCartridge,
    compile_signed_matrix,
    direct_two_layer_forward_signed,
    make_signed_matrix,
)


class SignedStaticCartridgeTests(unittest.TestCase):
    def test_compiled_signed_matrix_matches_direct_matvec(self):
        rng = np.random.RandomState(0)
        w = make_signed_matrix(rng, rows=8, cols=16, scale=0.8)
        x = rng.rand(16).astype(np.float32)

        compiled = compile_signed_matrix(w)
        x_scaled = x * compiled["gains"]
        y_compiled = compiled["P"] @ x_scaled - compiled["N"] @ x_scaled
        y_direct = w @ x

        np.testing.assert_allclose(y_compiled, y_direct, rtol=1e-6, atol=1e-6)

    def test_signed_optical_layer_matches_direct_matvec_in_ideal_case(self):
        rng = np.random.RandomState(1)
        w = make_signed_matrix(rng, rows=8, cols=16, scale=0.8)
        x = rng.rand(16).astype(np.float32)

        layer = SignedStaticFourierLinear(w, pad_factor=4, seed=0)
        y_optical, _ = layer.forward(x, capture=False)
        y_direct = w @ x

        np.testing.assert_allclose(y_optical, y_direct, rtol=1e-5, atol=1e-5)

    def test_signed_two_layer_stack_matches_direct_network_in_ideal_case(self):
        rng = np.random.RandomState(2)
        x_batch = rng.rand(32, 16).astype(np.float32)
        w1 = make_signed_matrix(rng, rows=8, cols=16, scale=0.8)
        w2 = make_signed_matrix(rng, rows=4, cols=8, scale=0.8)

        cartridge = SignedTwoLayerStaticCartridge(w1, w2, pad_factor=4, seed=0)
        _, optical_logits = cartridge.predict(x_batch)
        _, direct_logits = direct_two_layer_forward_signed(x_batch, w1, w2)

        np.testing.assert_allclose(optical_logits, direct_logits, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
