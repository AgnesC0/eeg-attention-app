import time
from collections import deque

import numpy as np
import pandas as pd
import streamlit as st

import eeg_signal

try:
    from pylsl import StreamInlet, resolve_stream
    LSL_AVAILABLE = True
except ImportError:
    LSL_AVAILABLE = False

WINDOW_SEC = 2.0        # rolling window length used for band-power/ratio estimates
MAX_FFT_BUFFER = 4096   # hard cap on buffered raw samples, regardless of fs
SIM_FS = 256.0          # assumed rate for SYNTHETIC demo data only (Muse 2's nominal EEG rate)
TICK_SEC = 0.1          # recording loop refresh interval


def init_session_state():
    if "lsl_inlet" not in st.session_state:
        st.session_state.lsl_inlet = None
    if "connection_status" not in st.session_state:
        st.session_state.connection_status = False
    if "baseline" not in st.session_state:
        st.session_state.baseline = None
    if "is_recording" not in st.session_state:
        st.session_state.is_recording = False
    if "data_buffer" not in st.session_state:
        st.session_state.data_buffer = deque(maxlen=200)
    if "ratio_buffer" not in st.session_state:
        st.session_state.ratio_buffer = deque(maxlen=200)
    if "fft_window" not in st.session_state:
        st.session_state.fft_window = deque(maxlen=MAX_FFT_BUFFER)


def _reset_fft_state():
    st.session_state.fft_window.clear()
    st.session_state.ratio_buffer.clear()


def _simulate_chunk(n_samples: int) -> np.ndarray:
    """Generate n_samples of synthetic 4-channel data at SIM_FS.

    Demo signal only (a mix of ~10Hz/~20Hz sinusoids plus noise around a
    DC offset) — this is NOT real EEG and must never be labeled as such.
    """
    t = np.arange(n_samples) / SIM_FS
    phase = time.time()
    wave = (
        50.0
        + 8.0 * np.sin(2 * np.pi * 10.0 * t + phase)
        + 4.0 * np.sin(2 * np.pi * 20.0 * t + phase * 1.3)
        + np.random.randn(n_samples) * 2.0
    )
    return np.tile(wave[:, None], (1, 4))


def pull_window_chunk(lsl_inlet):
    """Pull the next chunk of samples.

    Returns (chunk, fs_hz, is_simulated):
      chunk: ndarray shape (n_samples, n_channels), or None if nothing new.
      fs_hz: sampling rate reported by the device, or None if unknown/invalid.
      is_simulated: True if chunk is synthetic demo data, not real EEG.
    """
    if lsl_inlet is not None:
        try:
            chunk, _ = lsl_inlet.pull_chunk(timeout=0.0)
        except Exception:
            chunk = None

        fs_hz = None
        try:
            reported = float(lsl_inlet.info().nominal_srate())
            if np.isfinite(reported) and reported > 0:
                fs_hz = reported
        except Exception:
            fs_hz = None

        if chunk:
            return np.asarray(chunk, dtype=float), fs_hz, False
        return None, fs_hz, False

    n_sim = max(1, int(SIM_FS * TICK_SEC))
    return _simulate_chunk(n_sim), SIM_FS, True


def connect_device():
    if not LSL_AVAILABLE:
        st.error("❌ pylsl not installed")
        return False
    with st.spinner("Searching for Muse..."):
        streams = resolve_stream("type", "EEG")
        if streams:
            inlet = StreamInlet(streams[0], max_buflen=360)
            st.session_state.lsl_inlet = inlet
            st.session_state.connection_status = True
            st.toast("✅ Connection successful", icon="🔗")
            return True
        else:
            st.error("❌ Device not found")
            return False


def run_calibration_ui():
    placeholder = st.empty()
    bar = st.progress(0)
    vals = []
    duration = 5
    start_t = time.time()
    while time.time() - start_t < duration:
        chunk, _, _ = pull_window_chunk(st.session_state.lsl_inlet)
        if chunk is not None:
            vals.append(float(np.mean(chunk)))
        elapsed = time.time() - start_t
        prog = min(elapsed / duration, 1.0)
        bar.progress(prog)
        placeholder.info(f"🧘 Calibrating... ({int(elapsed)}s / {duration}s)")
        time.sleep(0.1)
    if vals:
        mu = np.mean(vals)
        sigma = np.std(vals)
        st.session_state.baseline = {"mu": mu, "sigma": sigma, "ts": time.time()}
        placeholder.success(f"✅ Calibration complete (μ={mu:.2f})")
    else:
        st.session_state.baseline = {"mu": 50.0, "sigma": 10.0, "ts": time.time()}
        placeholder.success("✅ Calibration complete (default values)")


def render_mode_banner(is_sim: bool):
    if is_sim:
        st.error(
            "🧪 SIMULATION MODE — No Muse device connected. The signal and "
            "attention-proxy values shown are synthetic demo data, not real EEG."
        )
    else:
        st.success("🔗 Live Muse EEG — values below are computed from real device samples.")


def main():
    st.set_page_config(page_title="CogPass Unlocked", page_icon="🧠", layout="wide")
    init_session_state()

    st.title("🧠 Attention + Memory (EEG)")

    st.divider()
    st.subheader("EEG Mode")

    cols = st.columns([1, 1, 1])
    col1, col2, col3 = cols[0], cols[1], cols[2]

    with col1:
        st.markdown("### 🔌 Connect")
        if st.session_state.connection_status:
            if st.button("Disconnect", key="disconnect_h"):
                st.session_state.lsl_inlet = None
                st.session_state.connection_status = False
                _reset_fft_state()
                st.rerun()
            st.success("Connected")
        else:
            if st.button("Connect Muse", key="connect_h"):
                connect_device()
                _reset_fft_state()
                st.rerun()
            st.error("Not Connected")

    with col2:
        st.markdown("### 🧪 Baseline")
        if st.session_state.baseline is None:
            if st.button("Run Calibration", key="calibrate_h"):
                run_calibration_ui()
                st.rerun()
        else:
            bl = st.session_state.baseline
            st.write(f"μ={bl['mu']:.2f}, σ={bl['sigma']:.2f}")
            if st.button("Recalibrate", key="recalibrate_h"):
                st.session_state.baseline = None
                st.rerun()
        if st.session_state.baseline:
            st.success("Calibrated")
        else:
            st.warning("No Baseline")

    with col3:
        st.markdown("### 🎧 Recording")
        if not st.session_state.is_recording:
            if st.button("Start Recording", key="record_h"):
                st.session_state.is_recording = True
                _reset_fft_state()
                st.rerun()
        else:
            if st.button("Stop", key="stop_h"):
                st.session_state.is_recording = False
                st.rerun()
        if st.session_state.is_recording:
            st.error("Recording")
        else:
            st.info("Ready")

    st.divider()
    render_mode_banner(st.session_state.lsl_inlet is None)

    if st.session_state.is_recording:
        placeholder = st.empty()
        while st.session_state.is_recording:
            chunk, fs_hz, is_sim = pull_window_chunk(st.session_state.lsl_inlet)

            if chunk is not None and chunk.size:
                channel_avg = chunk.mean(axis=1)
                st.session_state.fft_window.extend(channel_avg.tolist())
                st.session_state.data_buffer.append(float(np.mean(channel_avg)))

            ratio = None
            ratio_note = None
            if fs_hz:
                window_n = max(eeg_signal.MIN_SAMPLES, int(WINDOW_SEC * fs_hz))
                buf = st.session_state.fft_window
                if len(buf) >= window_n:
                    recent = list(buf)[-window_n:]
                    try:
                        ratio = eeg_signal.beta_alpha_ratio(recent, fs_hz)
                        st.session_state.ratio_buffer.append(ratio)
                    except eeg_signal.SignalValidationError as exc:
                        ratio_note = str(exc)
                else:
                    ratio_note = f"Collecting window… ({len(buf)}/{window_n} samples)"
            else:
                ratio_note = "Sampling rate unavailable from device — cannot compute band power."

            with placeholder.container():
                render_mode_banner(is_sim)
                g1, g2 = st.columns([3, 1])
                with g1:
                    signal_label = "Signal (Simulated)" if is_sim else "Signal (Muse)"
                    st.line_chart(
                        pd.DataFrame({signal_label: list(st.session_state.data_buffer)}),
                        height=200,
                    )
                    if st.session_state.ratio_buffer:
                        ratio_label = "β/α ratio (Simulated)" if is_sim else "β/α ratio (Muse)"
                        st.line_chart(
                            pd.DataFrame({ratio_label: list(st.session_state.ratio_buffer)}),
                            height=160,
                        )
                with g2:
                    if ratio is not None:
                        st.metric("Attention Proxy (β/α ratio)", f"{ratio:.2f}")
                    elif ratio_note:
                        st.info(ratio_note)
                    st.caption(
                        "Exploratory signal-processing demo: a simple beta/alpha "
                        "power ratio. Not a validated measure of attention, focus, "
                        "or cognitive state, and not an AI prediction."
                    )
            time.sleep(TICK_SEC)


if __name__ == "__main__":
    main()
