import numpy as np
import pytest

import eeg_signal


def _sine(freq_hz, fs, n_samples, amplitude=1.0):
    t = np.arange(n_samples) / fs
    return amplitude * np.sin(2 * np.pi * freq_hz * t)


# -- sampling-rate validation -------------------------------------------------

def test_rejects_too_low_fs():
    sig = _sine(10.0, 256.0, 512)
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower(sig, 8.0, *eeg_signal.ALPHA_BAND)


def test_rejects_too_high_fs():
    sig = _sine(10.0, 256.0, 512)
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower(sig, 5000.0, *eeg_signal.ALPHA_BAND)


def test_rejects_non_finite_fs():
    sig = _sine(10.0, 256.0, 512)
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower(sig, float("nan"), *eeg_signal.ALPHA_BAND)


# -- window-length validation -------------------------------------------------

def test_rejects_too_few_samples():
    sig = _sine(10.0, 256.0, 10)  # below MIN_SAMPLES
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower(sig, 256.0, *eeg_signal.ALPHA_BAND)


def test_rejects_window_shorter_than_min_duration():
    fs = 256.0
    n = int(0.5 * fs)  # 0.5s, below MIN_WINDOW_SEC, but above MIN_SAMPLES
    sig = _sine(10.0, fs, n)
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower(sig, fs, *eeg_signal.ALPHA_BAND)


def test_accepts_window_at_min_duration():
    fs = 256.0
    n = int(eeg_signal.MIN_WINDOW_SEC * fs)
    sig = _sine(10.0, fs, n)
    # Should not raise.
    eeg_signal.bandpower(sig, fs, *eeg_signal.ALPHA_BAND)


# -- invalid-data validation ---------------------------------------------------

def test_drops_some_nan_and_still_computes():
    fs = 256.0
    n = int(2.0 * fs)
    sig = _sine(10.0, fs, n)
    sig[::50] = np.nan  # sprinkle some NaNs, plenty of finite samples remain
    power = eeg_signal.bandpower(sig, fs, *eeg_signal.ALPHA_BAND)
    assert power > 0.0


def test_rejects_all_nan():
    fs = 256.0
    n = int(2.0 * fs)
    sig = np.full(n, np.nan)
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower(sig, fs, *eeg_signal.ALPHA_BAND)


def test_rejects_empty_signal():
    with pytest.raises(eeg_signal.SignalValidationError):
        eeg_signal.bandpower([], 256.0, *eeg_signal.ALPHA_BAND)


# -- correctness of band power / ratio on known synthetic signals -------------

def test_alpha_dominant_signal_has_higher_alpha_than_beta_power():
    fs = 256.0
    n = int(2.0 * fs)  # 512 samples -> 0.5 Hz bins; 10Hz and 20Hz land on exact bins
    sig = _sine(10.0, fs, n, amplitude=5.0)
    powers = eeg_signal.band_powers(sig, fs)
    assert powers["alpha"] > powers["beta"] * 10


def test_beta_dominant_signal_has_higher_beta_than_alpha_power():
    fs = 256.0
    n = int(2.0 * fs)
    sig = _sine(20.0, fs, n, amplitude=5.0)
    powers = eeg_signal.band_powers(sig, fs)
    assert powers["beta"] > powers["alpha"] * 10


def test_beta_alpha_ratio_below_one_for_alpha_dominant_signal():
    fs = 256.0
    n = int(2.0 * fs)
    sig = _sine(10.0, fs, n, amplitude=5.0)
    ratio = eeg_signal.beta_alpha_ratio(sig, fs)
    assert ratio < 1.0


def test_beta_alpha_ratio_above_one_for_beta_dominant_signal():
    fs = 256.0
    n = int(2.0 * fs)
    sig = _sine(20.0, fs, n, amplitude=5.0)
    ratio = eeg_signal.beta_alpha_ratio(sig, fs)
    assert ratio > 1.0


def test_beta_alpha_ratio_does_not_divide_by_zero_on_silent_signal():
    fs = 256.0
    n = int(2.0 * fs)
    sig = np.zeros(n)
    ratio = eeg_signal.beta_alpha_ratio(sig, fs)
    assert np.isfinite(ratio)
