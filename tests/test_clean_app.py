import numpy as np
import pytest

import clean_app
import eeg_signal


def test_simulate_chunk_shape_and_values_finite():
    chunk = clean_app._simulate_chunk(25)
    assert chunk.shape == (25, 4)
    assert np.isfinite(chunk).all()


def test_pull_window_chunk_simulation_branch_when_no_inlet():
    chunk, fs_hz, is_sim = clean_app.pull_window_chunk(None)
    assert is_sim is True
    assert fs_hz == clean_app.SIM_FS
    assert chunk is not None
    assert chunk.shape[1] == 4


class _FakeStreamInfo:
    def __init__(self, srate):
        self._srate = srate

    def nominal_srate(self):
        return self._srate


class _FakeInlet:
    def __init__(self, chunk, srate):
        self._chunk = chunk
        self._srate = srate

    def pull_chunk(self, timeout=0.0):
        return self._chunk, [0.0] * len(self._chunk)

    def info(self):
        return _FakeStreamInfo(self._srate)


def test_pull_window_chunk_real_branch_with_valid_fs():
    fake_samples = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    inlet = _FakeInlet(fake_samples, srate=256.0)
    chunk, fs_hz, is_sim = clean_app.pull_window_chunk(inlet)
    assert is_sim is False
    assert fs_hz == 256.0
    assert chunk.shape == (2, 4)


def test_pull_window_chunk_real_branch_no_new_samples_returns_none_chunk():
    inlet = _FakeInlet([], srate=256.0)
    chunk, fs_hz, is_sim = clean_app.pull_window_chunk(inlet)
    assert chunk is None
    assert is_sim is False
    assert fs_hz == 256.0


class _BadInfoInlet:
    def pull_chunk(self, timeout=0.0):
        return [[1.0, 2.0, 3.0, 4.0]], [0.0]

    def info(self):
        raise RuntimeError("device metadata unavailable")


def test_pull_window_chunk_real_branch_unknown_fs_is_none_not_guessed():
    inlet = _BadInfoInlet()
    chunk, fs_hz, is_sim = clean_app.pull_window_chunk(inlet)
    assert fs_hz is None
    assert is_sim is False
    assert chunk is not None  # samples still returned; only fs is unknown


def test_simulated_window_is_large_enough_for_eeg_signal_after_one_window():
    # SIM_FS * WINDOW_SEC samples must satisfy eeg_signal's own minimums,
    # otherwise the live demo would never be able to show a ratio.
    window_n = int(clean_app.WINDOW_SEC * clean_app.SIM_FS)
    assert window_n >= eeg_signal.MIN_SAMPLES
    assert window_n / clean_app.SIM_FS >= eeg_signal.MIN_WINDOW_SEC


def test_simulated_chunk_feeds_a_computable_ratio():
    # End-to-end: enough simulated samples accumulated should produce a
    # finite ratio via eeg_signal, exercising the same path clean_app uses.
    window_n = int(clean_app.WINDOW_SEC * clean_app.SIM_FS)
    buf = []
    while len(buf) < window_n:
        chunk, fs_hz, is_sim = clean_app.pull_window_chunk(None)
        buf.extend(chunk.mean(axis=1).tolist())
    ratio = eeg_signal.beta_alpha_ratio(buf[-window_n:], clean_app.SIM_FS)
    assert np.isfinite(ratio)
