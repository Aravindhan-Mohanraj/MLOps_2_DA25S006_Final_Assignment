"""Unit tests — BiEncoder model architecture."""

import torch
import pytest

from src.models.biencoder import BiEncoderClassifier


@pytest.fixture
def tiny_model():
    """Build a minimal BiEncoder using a tiny pretrained model for speed."""
    return BiEncoderClassifier(
        hf_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embed_dim=384,
        hidden_dim=64,
        num_classes=3,
        dropout=0.0,
        freeze_encoder=True,
    )


def test_model_output_shape(tiny_model):
    """Forward pass should return [batch, 3] logits."""
    batch_size = 2
    seq_len = 16
    ids = torch.randint(0, 1000, (batch_size, seq_len))
    mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    logits = tiny_model(
        resume_input_ids=ids,
        resume_attention_mask=mask,
        jd_input_ids=ids,
        jd_attention_mask=mask,
    )
    assert logits.shape == (batch_size, 3)


def test_encoder_frozen_by_default(tiny_model):
    """Encoder parameters should not require grad when freeze_encoder=True."""
    for param in tiny_model.encoder.parameters():
        assert not param.requires_grad


def test_unfreeze_encoder(tiny_model):
    tiny_model.unfreeze_encoder()
    trainable = [p for p in tiny_model.encoder.parameters() if p.requires_grad]
    assert len(trainable) > 0


def test_classifier_requires_grad(tiny_model):
    for param in tiny_model.classifier.parameters():
        assert param.requires_grad
