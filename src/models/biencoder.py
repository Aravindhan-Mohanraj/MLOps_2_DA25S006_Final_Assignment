"""
Bi-Encoder + Classifier architecture.

Architecture:
    resume_text  → Encoder → emb_r  (D-dim)
    jd_text      → Encoder → emb_j  (D-dim)

    combined = concat(emb_r, emb_j, |emb_r - emb_j|, emb_r * emb_j)  → 4D-dim

    head = Linear(4D, 256) → ReLU → Dropout → Linear(256, 3) → logits
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class BiEncoderClassifier(nn.Module):
    def __init__(
        self,
        hf_model_name: str,
        embed_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 3,
        dropout: float = 0.3,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(hf_model_name)
        self.embed_dim = embed_dim

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # 4 * embed_dim because we concat [r, j, |r-j|, r*j]
        classifier_input_dim = 4 * embed_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean-pool encoder last hidden states → fixed-size embedding."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pool over non-padding tokens
        mask_expanded = attention_mask.unsqueeze(-1).float()
        summed = (out.last_hidden_state * mask_expanded).sum(dim=1)
        counts = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self,
        resume_input_ids: torch.Tensor,
        resume_attention_mask: torch.Tensor,
        jd_input_ids: torch.Tensor,
        jd_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        emb_r = self.encode(resume_input_ids, resume_attention_mask)
        emb_j = self.encode(jd_input_ids, jd_attention_mask)

        combined = torch.cat(
            [emb_r, emb_j, torch.abs(emb_r - emb_j), emb_r * emb_j],
            dim=-1,
        )
        return self.classifier(combined)

    def unfreeze_encoder(self) -> None:
        """Call before Phase 2 fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True


class ResumeFitDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for (resume, jd, label) triples."""

    def __init__(self, df, tokenizer, max_resume_len: int = 512, max_jd_len: int = 512):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_resume_len = max_resume_len
        self.max_jd_len = max_jd_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        resume_enc = self.tokenizer(
            row["resume_text"],
            max_length=self.max_resume_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        jd_enc = self.tokenizer(
            row["job_description_text"],
            max_length=self.max_jd_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "resume_input_ids": resume_enc["input_ids"].squeeze(0),
            "resume_attention_mask": resume_enc["attention_mask"].squeeze(0),
            "jd_input_ids": jd_enc["input_ids"].squeeze(0),
            "jd_attention_mask": jd_enc["attention_mask"].squeeze(0),
            "label": torch.tensor(row["label_id"], dtype=torch.long),
        }


def get_tokenizer(hf_model_name: str):
    return AutoTokenizer.from_pretrained(hf_model_name)
