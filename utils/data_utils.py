from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Standard inter-patient split for MIT-BIH (de Chazal et al., 2004): train on DS1,
# test on DS2. The four paced records (102, 104, 107, 217) are left out.
# Record 202 is left out of DS2 because it is the same person as 201, in DS1.
# Four DS1 records with S, V and F beats are held back for validation.
DS1_VAL = ["118", "205", "207", "223"]
DS1_TRAIN = ["101", "106", "108", "109", "112", "114", "115", "116", "119",
             "122", "124", "201", "203", "208", "209", "215", "220", "230"]
DS2_TEST = ["100", "103", "105", "111", "113", "117", "121", "123", "200",
            "210", "212", "213", "214", "219", "221", "222", "228", "231",
            "232", "233", "234"]


def load_timing():
    """Load timing.npy, scaled so typical values are about -1 to 1 and extreme gaps are capped."""
    timing = np.load(PROJECT_ROOT / "timing.npy")
    return np.clip((timing - np.array([0.8, 1, 1])) / 0.2, -5, 5)


def load_data(split="patient", timing=False):
    """Load the heartbeats as train/val/test sets.

    "patient" is a random 70/15/15 split of patients. "standard" is the DS1/DS2
    patient split used in ECG research; it drops Q beats, as only 15 remain
    without the paced records. "random" splits individual heartbeats 70/15/15,
    so the same patient appears in every set and scores are inflated.

    With timing=True, X holds the beat timing for the same beats, in the same order.
    """
    if split not in ("patient", "standard", "random"):
        raise ValueError(f"Unknown split: {split}")

    X = load_timing() if timing else np.load(PROJECT_ROOT / "X.npy")
    y = np.load(PROJECT_ROOT / "y.npy")
    patient_ids = np.load(PROJECT_ROOT / "patient_ids.npy")

    le = LabelEncoder()
    y = le.fit_transform(y)

    if split == "random":
        X_train, X_rest, y_train, y_rest = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest
        )

        print("Train samples:", len(X_train))
        print("Val samples:", len(X_val))
        print("Test samples:", len(X_test))

        return X_train, X_val, X_test, y_train, y_val, y_test

    if split == "standard":
        keep = y != list(le.classes_).index("Q")
        X, y, patient_ids = X[keep], y[keep], patient_ids[keep]

        train_patients, val_patients, test_patients = DS1_TRAIN, DS1_VAL, DS2_TEST
    else:
        unique_patients = np.unique(patient_ids)

        np.random.seed(42)
        np.random.shuffle(unique_patients)

        n = len(unique_patients)

        train_patients = unique_patients[:int(0.7 * n)]
        val_patients = unique_patients[int(0.7 * n):int(0.85 * n)]
        test_patients = unique_patients[int(0.85 * n):]

    train_mask = np.isin(patient_ids, train_patients)
    val_mask = np.isin(patient_ids, val_patients)
    test_mask = np.isin(patient_ids, test_patients)

    X_train, y_train = X[train_mask], y[train_mask]

    X_val, y_val = X[val_mask], y[val_mask]

    X_test, y_test = X[test_mask], y[test_mask]

    print("Train patients:", len(train_patients))
    print("Val patients:", len(val_patients))
    print("Test patients:", len(test_patients))
    print("Train samples:", len(X_train))
    print("Val samples:", len(X_val))
    print("Test samples:", len(X_test))

    return X_train, X_val, X_test, y_train, y_val, y_test


def to_tensor(X, y):
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(y, dtype=torch.long)
    return X, y
