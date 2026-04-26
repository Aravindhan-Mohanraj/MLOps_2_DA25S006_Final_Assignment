"""
Phase 1 Training — Frozen encoder, classifier head only.

Trains all 3 candidate models (MiniLM, RoBERTa, DeBERTa) and logs every run
to MLflow. Best model by val_macro_f1 is identified and its run_id written to
models/best_phase1_run.txt for Phase 2.

MLflow logs per run:
  params  : model_id, hf_name, embed_dim, epochs, batch_size, head_lr, dropout
  metrics : train_loss, val_loss, val_accuracy, val_macro_f1, val_weighted_f1,
            val_f1_good_fit, val_f1_potential_fit, val_f1_not_fit  (per epoch)
  artifacts: confusion_matrix.png, classification_report.json
  model   : pytorch model artifact
"""

import argparse
import os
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
    get_best_run,
)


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
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def run_phase1(params: dict) -> None:
    device = params["phase1"]["device"] if torch.cuda.is_available() else "cpu"
    print(f"[phase1] Using device: {device}")

    processed_dir = Path(params["data"]["processed_dir"])
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_phase1"]
    setup_experiment(tracking_uri, experiment_name)

    best_f1 = -1.0
    best_run_id = None

    for model_cfg in params["models"]["candidates"]:
        model_id = model_cfg["id"]
        hf_name = model_cfg["hf_name"]
        embed_dim = model_cfg["embed_dim"]

        print(f"\n[phase1] Training model: {model_id}")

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

        train_loader = DataLoader(
            train_ds,
            batch_size=params["phase1"]["batch_size"],
            shuffle=True,
            num_workers=params["phase1"]["num_workers"],
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=params["phase1"]["batch_size"],
            shuffle=False,
            num_workers=params["phase1"]["num_workers"],
            pin_memory=True,
        )

        model = BiEncoderClassifier(
            hf_model_name=hf_name,
            embed_dim=embed_dim,
            hidden_dim=params["phase1"]["hidden_dim"],
            num_classes=params["models"]["num_classes"],
            dropout=params["phase1"]["dropout"],
            freeze_encoder=True,
        ).to(device)

        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=params["phase1"]["head_lr"],
        )
        criterion = nn.CrossEntropyLoss()

        with mlflow.start_run(run_name=f"phase1_{model_id}") as run:
            # Log all params
            mlflow.log_params({
                "model_id": model_id,
                "hf_name": hf_name,
                "embed_dim": embed_dim,
                "phase": "1_frozen_encoder",
                "epochs": params["phase1"]["epochs"],
                "batch_size": params["phase1"]["batch_size"],
                "head_lr": params["phase1"]["head_lr"],
                "dropout": params["phase1"]["dropout"],
                "hidden_dim": params["phase1"]["hidden_dim"],
                "max_resume_length": params["data"]["max_resume_length"],
                "max_jd_length": params["data"]["max_jd_length"],
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "device": device,
            })

            for epoch in range(params["phase1"]["epochs"]):
                train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
                eval_result = evaluate_model(model, val_loader, device)
                val_metrics = eval_result["metrics"]

                log_epoch_metrics(
                    {
                        "train_loss": round(train_loss, 4),
                        "val_loss": 0.0,  # placeholder — use val macro_f1 for selection
                        f"val_accuracy": val_metrics["accuracy"],
                        f"val_macro_f1": val_metrics["macro_f1"],
                        f"val_weighted_f1": val_metrics["weighted_f1"],
                        f"val_f1_good_fit": val_metrics["f1_good_fit"],
                        f"val_f1_potential_fit": val_metrics["f1_potential_fit"],
                        f"val_f1_not_fit": val_metrics["f1_not_fit"],
                    },
                    step=epoch,
                )
                print(
                    f"  epoch {epoch+1}/{params['phase1']['epochs']} | "
                    f"train_loss={train_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
                )

            # Log final artifacts
            log_confusion_matrix(eval_result["confusion_matrix"], LABEL_NAMES)
            log_classification_report(eval_result["classification_report"])

            # Log model artifact
            mlflow.pytorch.log_model(model, artifact_path="model")

            run_id = run.info.run_id
            final_f1 = val_metrics["macro_f1"]
            print(f"[phase1] {model_id} | final val_macro_f1={final_f1:.4f} | run_id={run_id}")

            if final_f1 > best_f1:
                best_f1 = final_f1
                best_run_id = run_id
                best_model_id = model_id

    # Persist best run_id for Phase 2
    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "best_phase1_run.txt").write_text(
        f"run_id={best_run_id}\nmodel_id={best_model_id}\nval_macro_f1={best_f1:.4f}\n"
    )
    print(f"\n[phase1] Best model: {best_model_id} | val_macro_f1={best_f1:.4f} | run_id={best_run_id}")
    print(f"[phase1] Written to models/best_phase1_run.txt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)
    run_phase1(params)


if __name__ == "__main__":
    main()
