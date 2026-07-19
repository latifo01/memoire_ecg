import numpy as np
import pytest

from code_ecg import add_noise, calculate_snr_db, segment_heartbeats_rpeaks


@pytest.mark.parametrize("target_snr", [-5.0, 0.0, 5.0, 20.0])
def test_add_noise_reaches_requested_snr(target_snr):
    rng = np.random.default_rng(42)
    clean = rng.normal(size=4000)
    noise = rng.normal(size=4000)
    noisy = add_noise(clean, noise, target_snr)
    assert calculate_snr_db(clean, noisy) == pytest.approx(target_snr, abs=1e-10)


def test_add_noise_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="identical"):
        add_noise(np.ones(5), np.ones(4), 5)


def test_r_peak_segmentation_aligns_and_skips_edges():
    signal = np.arange(20, dtype=float)
    beats = segment_heartbeats_rpeaks(signal, [1, 7, 18], before=2, after=3)
    assert beats.shape == (1, 5)
    np.testing.assert_array_equal(beats[0], np.arange(5, 10))
