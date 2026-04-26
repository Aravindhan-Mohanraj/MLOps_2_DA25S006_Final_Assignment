"""
Evaluation utilities — called by both Phase 1 and Phase 2 training scripts.

Returns: accuracy, per-class F1, macro F1, confusion matrix.
All results are MLflow-logged by the caller.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


LABEL_NAMES = ["Good Fit", "Potential Fit", "Not Fit"]


def evaluate_model(model, dataloader, device: str) -> dict:
    """Run inference on a DataLoader and return a metrics dict."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            logits = model(
                resume_input_ids=batch["resume_input_ids"].to(device),
                resume_attention_mask=batch["resume_attention_mask"].to(device),
                jd_input_ids=batch["jd_input_ids"].to(device),
                jd_attention_mask=batch["jd_attention_mask"].to(device),
            )
            preds = logits.argmax(dim=-1).cpu().numpy()
            labels = batch["label"].numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds, target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )

    metrics = {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "f1_good_fit": round(float(per_class_f1[0]), 4),
        "f1_potential_fit": round(float(per_class_f1[1]), 4),
        "f1_not_fit": round(float(per_class_f1[2]), 4),
    }

    return {"metrics": metrics, "confusion_matrix": cm, "classification_report": report}
