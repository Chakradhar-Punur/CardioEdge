"""Save the timing of every heartbeat in X.npy to timing.npy.

Each row holds the time since the previous beat in seconds, that time divided by
the average of the 10 gaps before it, and the time to the next beat divided by
the same average. An early beat therefore has a second value well below 1.
"""
from pathlib import Path

import numpy as np
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET = PROJECT_ROOT / "data" / "mit-bih-arrhythmia-database-1.0.0"

FS = 360
SIGNAL_LENGTH = 650000
PRE_SAMPLES, POST_SAMPLES = 90, 144

# Same labels as preprocessing.py
AAMI_MAP = {
    'N': 'N', 'L': 'N', 'R': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q'
}
# Beats that preprocessing.py skips, but that still count as the previous or next beat
OTHER_BEATS = {'e', 'j', 'n', 'B', 'r', '?'}


def record_timing(record):
    annotation = wfdb.rdann(str(DATASET / record), 'atr')
    beats = [(sample, symbol) for sample, symbol in zip(annotation.sample, annotation.symbol)
             if symbol in AAMI_MAP or symbol in OTHER_BEATS]
    gaps = np.diff([sample for sample, _ in beats]) / FS

    timing, labels = [], []
    for i, (peak, symbol) in enumerate(beats):
        if symbol not in AAMI_MAP or peak < PRE_SAMPLES or peak + POST_SAMPLES > SIGNAL_LENGTH:
            continue

        before = gaps[i - 1] if i > 0 else 0.8
        recent = gaps[max(0, i - 11):i - 1] if i > 1 else []
        average = np.mean(recent) if len(recent) else before
        after = gaps[i] if i < len(gaps) else average

        timing.append((before, before / average, after / average))
        labels.append(AAMI_MAP[symbol])

    return timing, labels


if __name__ == "__main__":
    y = np.load(PROJECT_ROOT / "y.npy")
    patient_ids = np.load(PROJECT_ROOT / "patient_ids.npy")

    all_timing, all_labels, all_ids = [], [], []
    for record in np.unique(patient_ids):
        timing, labels = record_timing(record)
        all_timing.extend(timing)
        all_labels.extend(labels)
        all_ids.extend([record] * len(labels))

    if not (np.array_equal(all_labels, y) and np.array_equal(all_ids, patient_ids)):
        raise SystemExit("The beats do not line up with y.npy. Run preprocessing.py again.")

    np.save(PROJECT_ROOT / "timing.npy", np.array(all_timing, dtype=np.float32))
    print(f"Saved timing for {len(all_timing)} beats")
