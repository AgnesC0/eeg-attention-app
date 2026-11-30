"""Minimal, dependency-light EEG band-power utilities.

Implements a plain FFT periodogram band-power estimate and a beta/alpha
ratio, intended as an exploratory "attention proxy" for a live demo —
NOT a validated measure of attention, focus, or cognitive state.

What this module does NOT do:
  - No filtering (no notch/powerline filter, no bandpass/highpass/lowpass).
  - No artifact rejection (no motion, blink, or electrode-contact checks).
  - No Welch's method — this is a single periodogram, not an averaged,
    overlapping-window PSD estimate.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

DELTA_BAND = (1.0, 4.0)
THETA_BAND = (4.0, 8.0)
ALPHA_BAND = (8.0, 13.0)
BETA_BAND = (13.0, 30.0)

# Lower bound chosen so a window has enough samples for ~1 Hz frequency
# resolution (bin width = fs / n_samples), which is adequate to separate
# the bands above (narrowest is delta, ~3 Hz wide).
MIN_WINDOW_SEC = 1.0
MIN_SAMPLES = 32

# Plausible sampling-rate bounds for consumer EEG headbands (e.g. Muse
# streams EEG nominally around 256 Hz). Values outside this range are
# treated as a configuration/metadata error rather than guessed at.
MIN_FS_HZ = 32.0
MAX_FS_HZ = 2048.0


class SignalValidationError(ValueError):
    """Raised when an input window fails basic sanity checks."""


def validate_window(signal, fs: float) -> np.ndarray:
    """Validate a 1-D raw EEG window and return a clean float array.

    Raises SignalValidationError if:
      - fs is not a finite, plausible EEG sampling rate
      - the window is too short (in samples or seconds) for a stable
        band-power estimate
      - the window has no finite samples, or too few remain after
        dropping NaN/Inf values
    """
    if not np.isfinite(fs) or fs < MIN_FS_HZ or fs > MAX_FS_HZ:
        raise SignalValidationError(
            f"Implausible sampling rate: {fs} Hz (expected {MIN_FS_HZ}-{MAX_FS_HZ} Hz)"
        )

    x = np.asarray(signal, dtype=float).ravel()

    if x.size < MIN_SAMPLES:
        raise SignalValidationError(
            f"Window too short: {x.size} samples (minimum {MIN_SAMPLES})"
        )

    duration_sec = x.size / fs
    if duration_sec < MIN_WINDOW_SEC:
        raise SignalValidationError(
            f"Window too short: {duration_sec:.2f}s (minimum {MIN_WINDOW_SEC:.2f}s "
            "for stable band-power estimates)"
        )

    finite = np.isfinite(x)
    if not finite.any():
        raise SignalValidationError("Window contains no finite samples")
    if not finite.all():
        x = x[finite]
        if x.size < MIN_SAMPLES:
            raise SignalValidationError(
                "Too few finite samples remain after removing NaN/Inf values"
            )

    return x


def _fft_psd(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Demean the window and return (freqs, psd) via a plain FFT periodogram."""
    x = x - np.mean(x)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(x)) ** 2) / x.size
    return freqs, psd


def _select_power(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    sel = (freqs >= f_lo) & (freqs <= f_hi)
    return float(np.sum(psd[sel])) if np.any(sel) else 0.0


def bandpower(signal, fs: float, f_lo: float, f_hi: float) -> float:
    """Estimate power in [f_lo, f_hi] Hz from a raw window via FFT periodogram."""
    x = validate_window(signal, fs)
    freqs, psd = _fft_psd(x, fs)
    return _select_power(freqs, psd, f_lo, f_hi)


def band_powers(signal, fs: float) -> Dict[str, float]:
    """Return raw delta/theta/alpha/beta power for a single validated window."""
    x = validate_window(signal, fs)
    freqs, psd = _fft_psd(x, fs)
    return {
        "delta": _select_power(freqs, psd, *DELTA_BAND),
        "theta": _select_power(freqs, psd, *THETA_BAND),
        "alpha": _select_power(freqs, psd, *ALPHA_BAND),
        "beta": _select_power(freqs, psd, *BETA_BAND),
    }


def beta_alpha_ratio(signal, fs: float) -> float:
    """Exploratory attention proxy: beta power / alpha power.

    This is a simple spectral ratio for demonstration purposes only — it
    is NOT a validated measure of attention, focus, or cognitive state,
    and it is not the output of any trained or calibrated model.
    """
    powers = band_powers(signal, fs)
    alpha = max(powers["alpha"], 1e-9)
    return powers["beta"] / alpha
