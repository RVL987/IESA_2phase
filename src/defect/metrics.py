"""Metrics and report files, all derived from one set of predictions."""
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def compute_metrics(true: list[str], predicted: list[str], classes: list[str]) -> dict:
    present = [c for c in classes if c in set(true)]
    report = classification_report(true, predicted, labels=classes, output_dict=True, zero_division=0)
    return {
        "samples": len(true),
        "accuracy": float(accuracy_score(true, predicted)),
        # Averaged over classes that have samples.
        "macro_recall": sum(report[c]["recall"] for c in present) / len(present),
        "macro_f1": sum(report[c]["f1-score"] for c in present) / len(present),
        "classes": classes,
        "per_class": {c: report[c] for c in classes},
        "confusion_matrix": confusion_matrix(true, predicted, labels=classes).tolist(),
    }


def format_report(true, predicted, metrics: dict, notes: list[str]) -> str:
    table = classification_report(true, predicted, labels=metrics["classes"], zero_division=0, digits=3)
    lines = [
        f"Samples:      {metrics['samples']}",
        f"Accuracy:     {metrics['accuracy']:.4f}",
        f"Macro recall: {metrics['macro_recall']:.4f} (classes with samples)",
        f"Macro F1:     {metrics['macro_f1']:.4f} (classes with samples)",
        "",
        table,
    ]
    if notes:
        lines += ["Notes:"] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def plot_confusion_matrix(metrics: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    classes = metrics["classes"]
    figure, axes = plt.subplots(figsize=(10, 8))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=axes)
    axes.set_xlabel("Predicted label")
    axes.set_ylabel("True label")
    axes.set_title(f"Confusion matrix (n={metrics['samples']}, accuracy {metrics['accuracy']:.1%})")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
