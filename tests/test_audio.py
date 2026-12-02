
import sys
from pathlib import Path

import numpy as np
import pytest

# Add the Audio Engine directory to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIO_ENGINE_DIR = PROJECT_ROOT / "audio-engine"

sys.path.insert(0, str(AUDIO_ENGINE_DIR))

from app.errors import AudioTooShort, ModelContractError
from app.preprocessing import clean_signal, split_windows
from app.inference import aggregate


# -------------------------
# Audio window splitting
# -------------------------

def test_split_windows_exact_length():
    signal = np.ones(1000, dtype=np.float32)

    windows = split_windows(signal, n_samples=1000)

    assert len(windows) == 1
    assert windows[0].shape == (1000,)


def test_split_windows_pads_last_window():
    signal = np.ones(1500, dtype=np.float32)

    windows = split_windows(signal, n_samples=1000)

    assert len(windows) == 2
    assert windows[1].shape == (1000,)
    assert np.all(windows[1][500:] == 0)


def test_split_windows_ignores_short_final_segment():
    signal = np.ones(1200, dtype=np.float32)

    windows = split_windows(signal, n_samples=1000)

    assert len(windows) == 1


def test_split_windows_respects_max_windows():
    signal = np.ones(10000, dtype=np.float32)

    windows = split_windows(
        signal,
        n_samples=1000,
        max_windows=3,
    )

    assert len(windows) == 3


def test_split_windows_returns_float32():
    signal = np.ones(1000, dtype=np.float64)

    windows = split_windows(signal, n_samples=1000)

    assert windows[0].dtype == np.float32


# -------------------------
# Signal cleaning
# -------------------------

def test_clean_signal_centers_and_normalizes(monkeypatch):
    import app.preprocessing as preprocessing

    # Isolate centering and normalization from the bandpass filter.
    monkeypatch.setattr(
        preprocessing,
        "bandpass",
        lambda y, fs, low, high: y,
    )

    signal = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    result = clean_signal(
        signal,
        {
            "sample_rate": 1000,
            "bandpass_hz": [20, 200],
        },
    )

    assert np.mean(result) == pytest.approx(0.0, abs=1e-6)
    assert np.max(np.abs(result)) == pytest.approx(1.0)


# -------------------------
# Prediction aggregation
# -------------------------

def test_aggregate_pathological():
    probabilities = np.array([
        [0.2, 0.8],
        [0.3, 0.7],
    ])

    result = aggregate(
        probabilities,
        classes=["normal", "pathologique"],
        patho_idx=1,
        threshold=0.5,
    )

    assert result["label"] == "pathologique"
    assert result["confidence"] == pytest.approx(0.75)
    assert result["n_windows"] == 2
    assert result["probabilities"]["pathologique"] == pytest.approx(0.75)


def test_aggregate_normal():
    probabilities = np.array([
        [0.8, 0.2],
        [0.7, 0.3],
    ])

    result = aggregate(
        probabilities,
        classes=["normal", "pathologique"],
        patho_idx=1,
        threshold=0.5,
    )

    assert result["label"] == "normal"
    assert result["confidence"] == pytest.approx(0.75)


def test_aggregate_threshold_boundary():
    probabilities = np.array([
        [0.5, 0.5],
    ])

    result = aggregate(
        probabilities,
        classes=["normal", "pathologique"],
        patho_idx=1,
        threshold=0.5,
    )

    # The implementation uses >= for the pathological threshold.
    assert result["label"] == "pathologique"


def test_aggregate_window_probabilities():
    probabilities = np.array([
        [0.8, 0.2],
        [0.4, 0.6],
    ])

    result = aggregate(
        probabilities,
        classes=["normal", "pathologique"],
        patho_idx=1,
    )

    assert result["window_probabilities"] == [0.2, 0.6]
