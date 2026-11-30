# eeg-attention-app

Two Streamlit demos for exploring EEG-based attention/focus tracking with a Muse headband.

- **`clean_app.py`** — Live demo: Connect Muse → Run Calibration → Start Recording, with a real-time focus score and simple learning recommendations.
- **`eeg_app.py`** — Static CSV analyzer: upload a Muse EEG export and get a per-channel attention score based on beta-wave power.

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
2. **Baseline** — click "Run Calibration" to record a short resting baseline (μ/σ).
3. **Recording** — click "Start Recording" to see a live signal chart, a "Focus Score" meter, and focus/fatigue recommendations.

**No Muse headband needed to try it.** If no device is connected (or the optional `pylsl` dependency isn't installed), the app automatically falls back to simulated EEG data and shows a "Using simulated EEG (fake mode)" banner — all three buttons and the live charts still work.

To enable real Muse streaming, install `pylsl` and a compatible LSL streaming layer (e.g. `muselsl`) separately; this is optional and not required for the demo to run. Note: `pylsl` versions change their API across releases (e.g. `resolve_stream` vs. `resolve_streams`), so you may need to match the version this app expects.

## Running the CSV analyzer (`eeg_app.py`)

```bash
streamlit run eeg_app.py
```

Upload a Muse EEG CSV export with `TP9`, `AF7`, `AF8`, `TP10` channel columns to get a per-channel attention score (% beta-wave power) as a bar chart and table.

## Notes

- `clean_app.py` keeps all data in-memory for the session only — it does not write any files to disk.
- No EEG recordings, session logs, or personal data are included in this repository.
