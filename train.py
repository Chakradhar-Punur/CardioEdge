import argparse
import json
import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.ecg_cnn import ECGCNN
from utils.data_utils import load_data, to_tensor
from utils.train_utils import evaluate, fit, get_class_weights
from utils.metrics import compute_metrics, compute_class_metrics, get_confusion_matrix, plot_confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUTS = {
    "patient": {
        "model": "Results/ecg_model_patient_split.pth",
        "results": "Results/patient_split_results.json",
        "confusion_matrix": "Results/baseline_confusion_matrix.png",
        "title": "Patient-wise Split Confusion Matrix",
    },
    "standard": {
        "model": "Results/ecg_model_standard_split.pth",
        "results": "Results/standard_split_results.json",
        "confusion_matrix": "Results/standard_split_confusion_matrix.png",
        "title": "Standard Split (DS1/DS2) Confusion Matrix",
    },
    "random": {
        "model": "Results/ecg_model.pth",
        "results": "Results/baseline_results.json",
        "confusion_matrix": "Results/random_split_confusion_matrix.png",
        "title": "Random Split Confusion Matrix",
    },
}

parser = argparse.ArgumentParser(description="Train the baseline ECG CNN")
parser.add_argument("--split", choices=list(OUTPUTS), default="patient",
                    help="patient: random patients, no overlap between sets (default); "
                         "standard: DS1/DS2 patient split used in ECG research; "
                         "random: split individual heartbeats, which inflates scores")
parser.add_argument("--weights", choices=["sqrt", "inverse"], default="sqrt",
                    help="how strongly to favour rare classes (default: sqrt)")
parser.add_argument("--epochs", type=int, default=20, help="maximum epochs (default: 20)")
parser.add_argument("--timing", action="store_true",
                    help="also use the time between beats (run beat_timing.py first); "
                         "results are saved separately with _timing in the name")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
outputs = dict(OUTPUTS[args.split])
if args.timing:
    for key in ("model", "results", "confusion_matrix"):
        name, extension = outputs[key].rsplit(".", 1)
        outputs[key] = f"{name}_timing.{extension}"
    outputs["title"] += " with Beat Timing"
torch.manual_seed(args.seed)

X_train, X_val, X_test, y_train, y_val, y_test = load_data(args.split)

X_train, y_train = to_tensor(X_train, y_train)
X_val, y_val = to_tensor(X_val, y_val)
X_test, y_test = to_tensor(X_test, y_test)

train_inputs, val_inputs, test_inputs = [X_train], [X_val], [X_test]
if args.timing:
    timing_sets = load_data(args.split, timing=True)[:3]
    for inputs, timing in zip((train_inputs, val_inputs, test_inputs), timing_sets):
        inputs.append(torch.tensor(timing, dtype=torch.float32))

print("Train shape:", X_train.shape)
print("Val shape:", X_val.shape)
print("Test shape:", X_test.shape)

class_weights = get_class_weights(y_train.numpy(), args.weights).to(device)

train_dataset = TensorDataset(*train_inputs, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

val_dataset = TensorDataset(*val_inputs, y_val)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

test_dataset = TensorDataset(*test_inputs, y_test)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = ECGCNN(timing=args.timing).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

fit(model, train_loader, val_loader, criterion, optimizer, device, epochs=args.epochs)

torch.save(model.state_dict(), outputs["model"])

all_preds, all_labels = evaluate(model, test_loader, device)

# The standard split has no Q beats, so leave Q out of the macro F1
labels = np.unique(all_labels) if args.split == "standard" else None
acc_score, f1 = compute_metrics(all_labels, all_preds, labels)
class_metrics = compute_class_metrics(all_labels, all_preds)

print(f"Accuracy: {acc_score:.2f}")
print(f"F1 Score: {f1:.2f}")
for name, m in class_metrics.items():
    print(f"{name}: precision {m['precision']:.2f}, recall {m['recall']:.2f}, "
          f"F1 {m['f1 score']:.2f} ({m['beats']} beats)")

results = {
    "accuracy": float(acc_score),
    "f1 score": float(f1),
    "per class": class_metrics
}

with open(outputs["results"], "w") as f:
    json.dump(results, f, indent=4)

cm = get_confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(outputs["title"])
plt.savefig(outputs["confusion_matrix"])
plt.close()

plot_confusion_matrix(cm)
