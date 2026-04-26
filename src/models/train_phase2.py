"""
Phase 2 Training — Full fine-tuning of the best Phase 1 model.

Reads best_phase1_run.txt to identify which model won Phase 1,
unfreezes the encoder, and fine-tunes end-to-end with early stopping.

On completion, registers the best checkpoint to MLflow Model Registry → Production.

MLflow logs:
  params  : all phase1 params + encoder_lr, patience, fine_tune=True
  metrics : train_loss, val_loss, val_accuracy, val_macro_f1 (per epoch)
  artifacts: confusion_matrix.png, classification_report.json
  model   : registered as 'resume-fit-classifier' at Production stage
"""

import argparse
from pathlib import Path

import mlflow
import mlflow.pytorch
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.models.biencoder import BiEncoderClassifier, ResumeFitDataset, get_tokenizer
from src.models.evaluate import evaluate_model, LABEL_NAMES
from src.utils.mlflow_tracker import (
    log_confusion_matrix,
    log_classification_report,
    log_epoch_metrics,
    register_best_model,
    setup_experiment,
)


def read_best_phase1(models_dir: str = "models") -> dict:
    path = Path(models_dir) / "best_phase1_run.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run Phase 1 first.")
    info = {}
    for line in path.read_text().strip().splitlines():
        k, v = line.split("=", 1)
        info[k.strip()] = v.strip()
    return info


def get_model_cfg(model_id: str, candidates: list) -> dict:
    for c in candidates:
        if c["id"] == model_id:
            return c
    raise ValueError(f"Model '{model_id}' not found in params.yaml candidates")


def train_one_epoch(model, dataloader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        optimizer.zero_grad()
        logits = model(
            resume_input_ids=batch["resume_input_ids"].to(device),
            resume_attention_mask=batch["resume_attention_mask"].to(device),
            jd_input_ids=batch["jd_input_ids"].to(device),
            jd_attention_mask=batch["jd_attention_mask"].to(device),
        )
        loss = criterion(logits, batch["label"].to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def run_phase2(params: dict) -> None:
    device = params["phase2"]["device"] if torch.cuda.is_available() else "cpu"
    print(f"[phase2] Using device: {device}")

    phase1_info = read_best_phase1()
    best_model_id = phase1_info["model_id"]
    model_cfg = get_model_cfg(best_model_id, params["models"]["candidates"])
    hf_name = model_cfg["hf_name"]
    embed_dim = model_cfg["embed_dim"]
    print(f"[phase2] Fine-tuning best Phase 1 model: {best_model_id} ({hf_name})")

    processed_dir = Path(params["data"]["processed_dir"])
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_phase2"]
    setup_experiment(tracking_uri, experiment_name)

    tokenizer = get_tokenizer(hf_name)

    train_ds = ResumeFitDataset(
        train_df, tokenizer,
        max_resume_len=params["data"]["max_resume_length"],
        max_jd_len=params["data"]["max_jd_length"],
    )
    val_ds = ResumeFitDataset(
        val_df, tokenizer,
        max_resume_len=params["data"]["max_resume_length"],
        max_jd_len=params["data"]["max_jd_length"],
    )
    test_ds = ResumeFitDataset(
        test_df, tokenizer,
        max_resume_len=params["data"]["max_resume_length"],
        max_jd_len=params["data"]["max_jd_length"],
    )

    train_loader = DataLoader(
        train_ds, batch_size=params["phase2"]["batch_size"],
        shuffle=True, num_workers=params["phase2"]["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=params["phase2"]["batch_size"],
        shuffle=False, num_workers=params["phase2"]["num_workers"], pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=params["phase2"]["batch_size"],
        shuffle=False, num_workers=params["phase2"]["num_workers"], pin_memory=True,
    )

    model = BiEncoderClassifier(
        hf_model_name=hf_name,
        embed_dim=embed_dim,
        hidden_dim=params["phase2"]["hidden_dim"],
        num_classes=params["models"]["num_classes"],
        dropout=params["phase2"]["dropout"],
        freeze_encoder=False,  # full fine-tuning
    ).to(device)

    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": params["phase2"]["encoder_lr"]},
        {"params": model.classifier.parameters(), "lr": params["phase2"]["head_lr"]},
    ])
    criterion = nn.CrossEntropyLoss()

    patience = params["phase2"]["patience"]
    best_val_f1 = -1.0
    best_state = None
    no_improve = 0

    with mlflow.start_run(run_name=f"phase2_finetune_{best_model_id}") as run:
        mlflow.log_params({
            "model_id": best_model_id,
            "hf_name": hf_name,
            "embed_dim": embed_dim,
            "phase": "2_full_finetune",
            "epochs": params["phase2"]["epochs"],
            "batch_size": params["phase2"]["batch_size"],
            "encoder_lr": params["phase2"]["encoder_lr"],
            "head_lr": params["phase2"]["head_lr"],
            "dropout": params["phase2"]["dropout"],
            "hidden_dim": params["phase2"]["hidden_dim"],
            "patience": patience,
            "max_resume_length": params["data"]["max_resume_length"],
            "max_jd_length": params["data"]["max_jd_length"],
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "device": device,
            "phase1_run_id": phase1_info["run_id"],
            "phase1_val_macro_f1": phase1_info["val_macro_f1"],
        })

        for epoch in range(params["phase2"]["epochs"]):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            eval_result = evaluate_model(model, val_loader, device)
            val_metrics = eval_result["metrics"]

            log_epoch_metrics(
                {
                    "train_loss": round(train_loss, 4),
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics["weighted_f1"],
                    "val_f1_good_fit": val_metrics["f1_good_fit"],
                    "val_f1_potential_fit": val_metrics["f1_potential_fit"],
                    "val_f1_not_fit": val_metrics["f1_not_fit"],
                },
                step=epoch,
            )
            print(
                f"  epoch {epoch+1}/{params['phase2']['epochs']} | "
                f"train_loss={train_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
            )

            # Early stopping
            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"[phase2] Early stopping at epoch {epoch+1}")
                    break

        # Restore best checkpoint
        model.load_state_dict(best_state)
        model.to(device)

        # Final evaluation on test set
        test_result = evaluate_model(model, test_loader, device)
        test_metrics = test_result["metrics"]

        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        print(f"\n[phase2] Test results: {test_metrics}")

        # Log artifacts
        log_confusion_matrix(test_result["confusion_matrix"], LABEL_NAMES)
        log_classification_report(test_result["classification_report"])

        # Log model
        mlflow.pytorch.log_model(model, artifact_path="model")

        run_id = run.info.run_id
        mlflow.log_metric("best_val_macro_f1", best_val_f1)

    # Register to Model Registry → Production
    model_name = params["mlflow"]["model_name"]
    register_best_model(run_id, model_name, stage=params["mlflow"]["registered_stage"])

    # Write final model info
    (Path("models") / "production_model.txt").write_text(
        f"run_id={run_id}\nmodel_id={best_model_id}\n"
        f"best_val_macro_f1={best_val_f1:.4f}\ntest_macro_f1={test_metrics['macro_f1']:.4f}\n"
        f"registry_name={model_name}\nstage=Production\n"
    )
    print(f"[phase2] Done. Model registered as '{model_name}' → Production")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)
    run_phase2(params)


if __name__ == "__main__":
    main()
