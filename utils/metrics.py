from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns


CLASS_NAMES = ["F", "N", "Q", "S", "V"]


def compute_metrics(y_true, y_pred, labels=None):
    acc_score = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=labels, average='macro')
    return acc_score, f1


def compute_class_metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASS_NAMES)), zero_division=0
    )
    return {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1 score": float(f1[i]),
            "beats": int(support[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
    }


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def plot_confusion_matrix(cm):
    plt.figure(figsize=(7, 5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Values")
    plt.ylabel("Actual Values")
    plt.title("Confusion Matrix")
    plt.show()
