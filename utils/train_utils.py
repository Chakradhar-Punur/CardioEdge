import copy

import numpy as np
import torch
from sklearn.metrics import f1_score


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for *inputs, yb in loader:
        inputs, yb = [x.to(device) for x in inputs], yb.to(device)

        outputs = model(*inputs)
        loss = criterion(outputs, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss/len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for *inputs, yb in loader:
            inputs, yb = [x.to(device) for x in inputs], yb.to(device)

            outputs = model(*inputs)
            loss = criterion(outputs, yb)

            total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for *inputs, yb in loader:
            inputs, yb = [x.to(device) for x in inputs], yb.to(device)

            outputs = model(*inputs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    return all_preds, all_labels


def get_class_weights(y, mode="sqrt", num_classes=5):
    """Weight rare classes more: "inverse" is 1/count, "sqrt" is the softer 1/sqrt(count)."""
    counts = np.bincount(y, minlength=num_classes).astype(float)
    weights = np.zeros(num_classes)
    present = counts > 0
    weights[present] = 1.0 / (np.sqrt(counts[present]) if mode == "sqrt" else counts[present])
    return torch.tensor(weights / weights.sum(), dtype=torch.float32)


def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs=20, patience=5):
    """Train, then restore the epoch with the best validation macro F1.

    Stops early after `patience` epochs without improvement. The F1 covers only
    classes that occur in the validation set.
    """
    best_f1, best_epoch, best_state = -1.0, 0, None

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)
        preds, labels = evaluate(model, val_loader, device)
        val_f1 = f1_score(labels, preds, labels=np.unique(labels), average="macro", zero_division=0)
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            print(f"Stopping early: no improvement for {patience} epochs")
            break

    model.load_state_dict(best_state)
    print(f"Kept epoch {best_epoch} (Val F1: {best_f1:.4f})")
    return best_epoch, best_f1
