"""Regression tests for transmit-referenced noise in fading channels."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nearlink_sdr.phy.channel import ChannelConfig, ChannelModel  # noqa: E402


class ChannelNoiseReferenceTests(unittest.TestCase):
    def test_rayleigh_noise_uses_transmit_power_before_fading(self):
        rng = np.random.default_rng(4242)
        tx = (1 - 2 * rng.integers(0, 2, 100_000)).astype(np.complex128)
        tx_power = float(np.mean(np.abs(tx) ** 2))
        snr_db = 10.0
        expected_noise_power = tx_power / (10.0 ** (snr_db / 10.0))
        received_snr_by_seed = {}

        for seed in (42, 2, 84):
            channel = ChannelModel(
                config=ChannelConfig(
                    channel_type="rayleigh",
                    snr_db=snr_db,
                    seed=seed,
                )
            )
            rx = channel.apply_fading(tx)
            taps = channel.last_taps
            self.assertIsNotNone(taps)
            faded = taps[0] * tx
            noise = rx - faded

            noise_power = float(np.mean(np.abs(noise) ** 2))
            fading_power = float(np.mean(np.abs(faded) ** 2))
            received_snr_db = 10.0 * np.log10(fading_power / noise_power)
            expected_received_snr_db = snr_db + 10.0 * np.log10(
                float(np.mean(np.abs(taps[0]) ** 2))
            )

            self.assertTrue(
                np.isclose(noise_power, expected_noise_power, rtol=0.02),
                f"seed={seed}, measured noise power={noise_power}, expected={expected_noise_power}",
            )
            self.assertAlmostEqual(
                received_snr_db,
                expected_received_snr_db,
                delta=0.1,
            )
            self.assertAlmostEqual(channel.noise_variance, expected_noise_power / 2, delta=1e-12)
            received_snr_by_seed[seed] = received_snr_db

        self.assertLess(received_snr_by_seed[2], snr_db - 7.0)
        self.assertLess(received_snr_by_seed[42], snr_db)
        self.assertGreater(received_snr_by_seed[84], snr_db)


    def test_noise_variance_tracks_reference_power_and_samples_per_symbol(self):
        tx = np.full(200_000, 0.5 + 0.25j, dtype=np.complex128)
        tx_power = float(np.mean(np.abs(tx) ** 2))
        snr_db = 6.0
        sps = 3
        expected_noise_variance = tx_power * sps / (2.0 * 10.0 ** (snr_db / 10.0))

        for channel_type in ("awgn", "rayleigh"):
            channel = ChannelModel(
                config=ChannelConfig(
                    channel_type=channel_type,
                    snr_db=snr_db,
                    seed=2,
                )
            )
            rx = channel.apply_fading(tx, sps)
            taps = channel.last_taps
            self.assertIsNotNone(taps)
            faded = taps[0] * tx
            measured_noise_variance = float(np.mean(np.abs(rx - faded) ** 2) / 2.0)

            self.assertTrue(
                np.isclose(measured_noise_variance, expected_noise_variance, rtol=0.02),
                f"{channel_type}: measured={measured_noise_variance}, expected={expected_noise_variance}",
            )
            self.assertAlmostEqual(
                channel.noise_variance,
                expected_noise_variance,
                delta=expected_noise_variance * 1e-12,
            )

if __name__ == "__main__":
    unittest.main()