"""Compatibility tests for the optional ptwt scalogram engine.

These run on CPU so they are safe in CI without a GPU.
"""
from __future__ import annotations

import unittest

import numpy as np

from app.ml.scalogram import (
    ScalogramConfig,
    make_scales,
    scalogram,
    scalogram_batch_ptwt,
    scalogram_engine,
)


class PtwtScalogramTests(unittest.TestCase):
    def test_engine_resolves(self) -> None:
        self.assertEqual(scalogram_engine(ScalogramConfig(engine="pywt")), "pywt")
        self.assertIn(scalogram_engine(ScalogramConfig(engine="auto")), {"ptwt", "pywt"})
        self.assertEqual(scalogram_engine(ScalogramConfig(engine="ptwt")), "ptwt")

    def test_batch_shape_and_agreement_with_pywt(self) -> None:
        rng = np.random.default_rng(3)
        windows = rng.normal(size=(2, 512, 2)).astype(np.float32)
        config = ScalogramConfig(engine="ptwt", n_scales=16, t_bins=64, f_hi_hz=6400)
        scales, _ = make_scales(config, 12800)
        batch = scalogram_batch_ptwt(windows, config, 12800, scales, device="cpu", chunk=4)
        self.assertEqual(batch.shape, (2, 2, 16, 64))
        self.assertTrue(np.isfinite(batch).all())
        pywt_image = scalogram(windows[0, :, 0], ScalogramConfig(engine="pywt", n_scales=16, t_bins=64, f_hi_hz=6400), 12800)
        # Different FFT precision is expected; the shape and scale must agree.
        self.assertEqual(batch[0, 0].shape, pywt_image.shape)
        self.assertLess(float(np.mean(np.abs(batch[0, 0] - pywt_image))), 0.15)

    def test_single_window_uses_ptwt_engine(self) -> None:
        config = ScalogramConfig(engine="ptwt", n_scales=8, t_bins=32, f_hi_hz=6400)
        image = scalogram(np.zeros(512, dtype=np.float32), config, 12800)
        self.assertEqual(image.shape, (8, 32))


if __name__ == "__main__":
    unittest.main()
