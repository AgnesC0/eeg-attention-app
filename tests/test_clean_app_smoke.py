"""Smoke test for clean_app.py's idle (non-recording) state.

Deliberately does NOT click "Start Recording": clean_app.py's recording
loop is a blocking `while` loop by design (matches the original app), so
driving it via AppTest would hang the test runner rather than exercise it.
The recording-loop logic itself is covered directly in test_clean_app.py
and test_eeg_signal.py instead.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "clean_app.py")


def test_app_loads_without_exception():
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception


def test_idle_state_shows_simulation_mode_banner():
    at = AppTest.from_file(APP_PATH)
    at.run()
    error_texts = [e.value for e in at.error]
    assert any("SIMULATION MODE" in text for text in error_texts)
    assert any("not real EEG" in text for text in error_texts)


def test_idle_state_shows_not_connected_and_no_baseline():
    at = AppTest.from_file(APP_PATH)
    at.run()
    error_texts = [e.value for e in at.error]
    warning_texts = [w.value for w in at.warning]
    assert any("Not Connected" in text for text in error_texts)
    assert any("No Baseline" in text for text in warning_texts)
