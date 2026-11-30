# eeg-attention-app

Two Streamlit demos for exploring EEG-based attention/focus tracking with a Muse headband.

- **`clean_app.py`** — Live demo: Connect Muse → Run Calibration → Start Recording, with a real-time "attention proxy" computed from actual signal samples.
- **`eeg_app.py`** — Static CSV analyzer: upload a Muse EEG export and get a per-channel attention score based on beta-wave power.
- **`eeg_signal.py`** — Shared band-power/ratio math used by `clean_app.py` (see "What's implemented" below).

## Requirements

- Python 3.9+ (tested on 3.13)
- pip

## Setup

```bash
git clone https://github.com/AgnesC0/eeg-attention-app.git
cd eeg-attention-app
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the live demo (`clean_app.py`)

```bash
streamlit run clean_app.py
```

Open http://localhost:8501 in your browser. The UI has three steps:

1. **Connect** — click "Connect Muse" to attach to a live Muse LSL stream.
2. **Baseline** — click "Run Calibration" to record a short resting baseline (μ/σ) of raw signal amplitude.
3. **Recording** — click "Start Recording" to see a live signal chart and an "Attention Proxy (β/α ratio)" computed from a rolling ~2-second window of actual samples.

**No Muse headband needed to try it.** If no device is connected (or the optional `pylsl` dependency isn't installed), the app runs in an explicit **Simulation Mode**: a red banner ("🧪 SIMULATION MODE — No Muse device connected...") is always shown, and every chart/metric label is suffixed "(Simulated)". Simulated values are never presented as live EEG. If you connect a real device but it pulls no new samples on a given tick, the app shows nothing for that tick rather than silently substituting synthetic data.

To enable real Muse streaming, install `pylsl` and a compatible LSL streaming layer (e.g. `muselsl`) separately; this is optional and not required for the demo to run. Note: `pylsl` versions change their API across releases (e.g. `resolve_stream` vs. `resolve_streams`), so you may need to match the version this app expects.

## Running the CSV analyzer (`eeg_app.py`)

```bash
streamlit run eeg_app.py
```

Upload a Muse EEG CSV export with `TP9`, `AF7`, `AF8`, `TP10` channel columns to get a per-channel attention score (% beta-wave power) as a bar chart and table.

## What's implemented in `eeg_signal.py` (and what isn't)

**Implemented:**
- Delta/theta/alpha/beta band power via a plain FFT periodogram (demean → `rfft` → squared magnitude, summed over each band's frequency range).
- A beta/alpha power ratio, exposed as an **"exploratory attention proxy"** — a simple spectral ratio for demo purposes, computed from a real rolling window of samples.
- Basic input validation: sampling-rate plausibility (32–2048 Hz), minimum window length (≥1 second and ≥32 samples, for stable frequency resolution), and NaN/Inf handling (non-finite samples are dropped; too few remaining samples raises an error instead of silently returning a misleading number).

**NOT implemented — do not assume otherwise:**
- **No filtering of any kind** — no notch/powerline filter (50/60 Hz), no bandpass/highpass/lowpass filtering.
- **No artifact rejection** — no motion/IMU gating, no blink detection, no electrode-contact/impedance checks.
- **Not Welch's method** — this is a single periodogram per window, not an averaged, overlapping-window PSD estimate.
- **Not a validated measure of attention, focus, or cognitive state**, and not the output of any trained/calibrated AI model. It's a raw spectral ratio shown for demonstration only.

## Notes

- `clean_app.py` keeps all data in-memory for the session only — it does not write any files to disk.
- No EEG recordings, session logs, or personal data are included in this repository.

## Development / tests

```bash
pip install -r requirements-dev.txt
pytest
```
