"""Main Classifier Models for KEMHA.

This module provides the primary classification models:
- KEMHANet: Full KEMHA model with coarse + fine pathways + MoE fusion
- KEMHANetNoCoarse: Ablation version without coarse pathway
- KEMHANetNoFine: Ablation version without fine pathway
- KEMHANetConcat: Ablation version with simple concatenation instead of MoE
- KEMHANetSoftmaxMoE: Full model with softmax MoE (ablation)
"""
import torch
import torch.nn as nn
from ..components import (
    CoarseAlignment, FineAlignment, KEMHAMoE, KEMHAMoESoftmax
)


class KEMHANet(nn.Module):
    """Full KEMHA Network for fake news detection.

    Architecture:
    1. CoarseAlignment: Processes text/image/emotion features
    2. FineAlignment: Processes reasoning text via BERT
    3. KEMHAMoE: Fuses coarse and fine features via mixture of experts
    4. Classifier: Final classification head
    """
    def __init__(self, config):
        """Initialize KEMHANet.

        Args:
            config: Configuration object with model parameters
        """
        super().__init__()
        self.conf = config

        # 1. Coarse module
        self.coarse_aligner = CoarseAlignment(
            clip_embed_dim=self.conf.clip_embed_dim,
            aux_raw_dim=self.conf.emotion_text_dim,
            hidden_dim=self.conf.common_dim
        )

        # 2. Fine module
        self.fine_aligner = FineAlignment(
            bert_path=self.conf.bert_model_path,
            common_dim=self.conf.common_dim
        )

        # 3. MoE fusion
        self.moe = KEMHAMoE(feature_dim=self.conf.common_dim)

        # 4. Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.conf.common_dim, 128),
            nn.ReLU(),
            nn.Dropout(self.conf.dropout),
            nn.Linear(128, self.conf.num_classes)
        )

    def forward(self, batch_data):
        """Forward pass.

        Args:
            batch_data: Dictionary with keys:
                - c_text, c_image, emo_text (coarse)
                - input_ids, attn_mask, token_type_ids (fine)

        Returns:
            tuple: (logits [B, num_classes], gate_weights [B, 2])
        """
        # A. Coarse pathway
        f_coarse = self.coarse_aligner(
            batch_data['c_text'],
            batch_data['c_image'],
            batch_data['emo_text']
        )

        # B. Fine pathway
        f_fine = self.fine_aligner(
            input_ids=batch_data['input_ids'],
            attention_mask=batch_data['attn_mask'],
            token_type_ids=batch_data['token_type_ids']
        )

        # C. MoE fusion
        f_final, gate_weights = self.moe(f_coarse, f_fine)

        # D. Classification
        logits = self.classifier(f_final)

        return logits, gate_weights


class KEMHANetNoCoarse(nn.Module):
    """Ablation: KEMHA without coarse pathway (fine-only)."""

    def __init__(self, config):
        super().__init__()
        self.conf = config

        self.fine_aligner = FineAlignment(
            bert_path=self.conf.bert_model_path,
            common_dim=self.conf.common_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.conf.common_dim, 128),
            nn.ReLU(),
            nn.Dropout(self.conf.dropout),
            nn.Linear(128, self.conf.num_classes)
        )

    def forward(self, batch_data):
        f_fine = self.fine_aligner(
            input_ids=batch_data['input_ids'],
            attention_mask=batch_data['attn_mask'],
            token_type_ids=batch_data['token_type_ids']
        )
        logits = self.classifier(f_fine)
        # No gate weights for ablation
        return logits, None


class KEMHANetNoFine(nn.Module):
    """Ablation: KEMHA without fine pathway (coarse-only)."""

    def __init__(self, config):
        super().__init__()
        self.conf = config

        self.coarse_aligner = CoarseAlignment(
            clip_embed_dim=self.conf.clip_embed_dim,
            aux_raw_dim=self.conf.emotion_text_dim,
            hidden_dim=self.conf.common_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.conf.common_dim, 128),
            nn.ReLU(),
            nn.Dropout(self.conf.dropout),
            nn.Linear(128, self.conf.num_classes)
        )

    def forward(self, batch_data):
        f_coarse = self.coarse_aligner(
            batch_data['c_text'],
            batch_data['c_image'],
            batch_data['emo_text']
        )
        logits = self.classifier(f_coarse)
        return logits, None


class KEMHANetConcat(nn.Module):
    """Ablation: KEMHA with simple concatenation instead of MoE."""

    def __init__(self, config):
        super().__init__()
        self.conf = config

        self.coarse_aligner = CoarseAlignment(
            clip_embed_dim=self.conf.clip_embed_dim,
            aux_raw_dim=self.conf.emotion_text_dim,
            hidden_dim=self.conf.common_dim
        )

        self.fine_aligner = FineAlignment(
            bert_path=self.conf.bert_model_path,
            common_dim=self.conf.common_dim
        )

        # Simple concat fusion
        concat_dim = self.conf.common_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(concat_dim, 128),
            nn.ReLU(),
            nn.Dropout(self.conf.dropout),
            nn.Linear(128, self.conf.num_classes)
        )

    def forward(self, batch_data):
        f_coarse = self.coarse_aligner(
            batch_data['c_text'],
            batch_data['c_image'],
            batch_data['emo_text']
        )

        f_fine = self.fine_aligner(
            input_ids=batch_data['input_ids'],
            attention_mask=batch_data['attn_mask'],
            token_type_ids=batch_data['token_type_ids']
        )

        # Simple concatenation
        f_concat = torch.cat([f_coarse, f_fine], dim=-1)
        logits = self.classifier(f_concat)

        return logits, None


class KEMHANetSoftmaxMoE(nn.Module):
    """Full KEMHA with Softmax MoE (ablation).

    Uses softmax gating instead of standard iMMOE.
    """
    def __init__(self, config):
        super().__init__()
        self.conf = config

        self.coarse_aligner = CoarseAlignment(
            clip_embed_dim=self.conf.clip_embed_dim,
            aux_raw_dim=self.conf.emotion_text_dim,
            hidden_dim=self.conf.common_dim
        )

        self.fine_aligner = FineAlignment(
            bert_path=self.conf.bert_model_path,
            common_dim=self.conf.common_dim
        )

        # Use softmax MoE instead
        self.moe = KEMHAMoESoftmax(feature_dim=self.conf.common_dim)

        self.classifier = nn.Sequential(
            nn.Linear(self.conf.common_dim, 128),
            nn.ReLU(),
            nn.Dropout(self.conf.dropout),
            nn.Linear(128, self.conf.num_classes)
        )

    def forward(self, batch_data):
        f_coarse = self.coarse_aligner(
            batch_data['c_text'],
            batch_data['c_image'],
            batch_data['emo_text']
        )

        f_fine = self.fine_aligner(
            input_ids=batch_data['input_ids'],
            attention_mask=batch_data['attn_mask'],
            token_type_ids=batch_data['token_type_ids']
        )

        f_final, gate_weights = self.moe(f_coarse, f_fine)
        logits = self.classifier(f_final)

        return logits, gate_weights


# Model registry for factory pattern
MODELS = {
    'kemha': KEMHANet,
    'kemha_no_coarse': KEMHANetNoCoarse,
    'kemha_no_fine': KEMHANetNoFine,
    'kemha_concat': KEMHANetConcat,
    'kemha_softmax_moe': KEMHANetSoftmaxMoE,
}


def get_model(model_name: str, config):
    """Factory function to get model by name."""
    if model_name.lower() not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODELS.keys())}")
    return MODELS[model_name.lower()](config)