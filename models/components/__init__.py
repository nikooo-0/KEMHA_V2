"""Core Model Components for KEMHA.

Component modules:
- CoarseAlignment: Processes coarse-grained features (text + image + emotion)
- FineAlignment: Processes fine-grained features (reasoning text via BERT)
- KEMHAMoE: Mixture of Experts for feature fusion
- KEMHAMoESoftmax: Ablation version with softmax gating
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class CoarseAlignment(nn.Module):
    """Coarse-grained alignment module for multi-modal feature fusion.

    Processes:
    - Text CLIP embeddings
    - Image CLIP embeddings
    - Auxiliary emotion features
    """
    def __init__(self,
                 clip_embed_dim: int = 512,
                 aux_raw_dim: int = 54,
                 emo_proj_dim: int = 64,
                 hidden_dim: int = 256,
                 num_heads: int = 4):
        super().__init__()

        # 1. Semantic Stream
        self.cross_attn_text = nn.MultiheadAttention(
            embed_dim=clip_embed_dim, num_heads=num_heads, batch_first=True
        )
        self.cross_attn_img = nn.MultiheadAttention(
            embed_dim=clip_embed_dim, num_heads=num_heads, batch_first=True
        )

        self.semantic_ffn = nn.Sequential(
            nn.Linear(clip_embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 2. Emotion Stream
        self.text_emo_mlp = nn.Sequential(
            nn.Linear(aux_raw_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, emo_proj_dim),
            nn.ReLU()
        )

        self.img_emo_mlp = nn.Sequential(
            nn.Linear(clip_embed_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, emo_proj_dim),
            nn.ReLU()
        )

        # 3. Final Fusion
        total_dim = hidden_dim + (3 * emo_proj_dim)

        self.coarse_fusion_ffn = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def forward(self, c_text, c_image, raw_aux_text):
        """Forward pass."""
        # A. Semantic features (cross-attention)
        c_text_seq = c_text.unsqueeze(1)
        c_img_seq = c_image.unsqueeze(1)

        text_fused, _ = self.cross_attn_text(query=c_text_seq, key=c_img_seq, value=c_img_seq)
        img_fused, _ = self.cross_attn_img(query=c_img_seq, key=c_text_seq, value=c_text_seq)

        semantic_concat = torch.cat([text_fused.squeeze(1), img_fused.squeeze(1)], dim=-1)
        f_semantic = self.semantic_ffn(semantic_concat)

        # B. Emotion features
        t_emo = self.text_emo_mlp(raw_aux_text)
        v_emo = self.img_emo_mlp(c_image)
        g_emo = torch.abs(t_emo - v_emo)

        # C. Fusion
        combined = torch.cat([f_semantic, t_emo, v_emo, g_emo], dim=-1)
        f_coarse = self.coarse_fusion_ffn(combined)

        return f_coarse


class FineAlignment(nn.Module):
    """Fine-grained alignment module using BERT."""
    def __init__(self, bert_path: str, common_dim: int = 256):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_path)
        bert_dim = self.bert.config.hidden_size

        self.attn_linear = nn.Linear(bert_dim, 1)

        self.project = nn.Sequential(
            nn.Linear(bert_dim, common_dim),
            nn.LayerNorm(common_dim),
            nn.ReLU()
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """Forward pass."""
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        sequence_output = outputs.last_hidden_state

        attn_scores = self.attn_linear(sequence_output)
        extended_mask = (1.0 - attention_mask.unsqueeze(-1)) * -10000.0
        attn_scores = attn_scores + extended_mask
        attn_weights = torch.softmax(attn_scores, dim=1)

        context_vector = torch.sum(sequence_output * attn_weights, dim=1)
        f_fine = self.project(context_vector)

        return f_fine


class MOEGate(nn.Module):
    """iMMOE Gate network (without softmax)."""
    def __init__(self, input_dim: int, num_experts: int = 2):
        super().__init__()
        total_input_dim = input_dim * num_experts

        self.gate_mlp = nn.Sequential(
            nn.Linear(total_input_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim, num_experts)
        )

    def forward(self, inputs_concat):
        """Forward pass returning raw gate weights."""
        weights = self.gate_mlp(inputs_concat)
        return weights


class MOEGateSoftmax(nn.Module):
    """MOE Gate with softmax (ablation version)."""
    def __init__(self, input_dim: int, num_experts: int = 2):
        super().__init__()
        total_input_dim = input_dim * num_experts

        self.gate_mlp = nn.Sequential(
            nn.Linear(total_input_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(input_dim, num_experts)
        )

    def forward(self, inputs_concat):
        """Forward pass with softmax."""
        logits = self.gate_mlp(inputs_concat)
        weights = torch.softmax(logits, dim=-1)
        return weights


class KEMHAMoE(nn.Module):
    """Mixture of Experts (standard)."""
    def __init__(self, feature_dim: int = 256, dropout: float = 0.1):
        super().__init__()

        self.expert_coarse = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.expert_fine = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.gate = MOEGate(feature_dim, num_experts=2)

    def forward(self, f_coarse, f_fine):
        """Forward pass with MoE fusion."""
        e_c = self.expert_coarse(f_coarse)
        e_f = self.expert_fine(f_fine)

        experts_stack = torch.stack([e_c, e_f], dim=1)

        inputs_concat = torch.cat([f_coarse, f_fine], dim=1)
        weights = self.gate(inputs_concat)

        f_final = torch.sum(weights.unsqueeze(-1) * experts_stack, dim=1)

        return f_final, weights


class KEMHAMoESoftmax(nn.Module):
    """Mixture of Experts with softmax (ablation version)."""
    def __init__(self, feature_dim: int = 256, dropout: float = 0.1):
        super().__init__()

        self.expert_coarse = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.expert_fine = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.gate = MOEGateSoftmax(feature_dim, num_experts=2)

    def forward(self, f_coarse, f_fine):
        """Forward pass with MoE + softmax fusion."""
        e_c = self.expert_coarse(f_coarse)
        e_f = self.expert_fine(f_fine)

        experts_stack = torch.stack([e_c, e_f], dim=1)

        inputs_concat = torch.cat([f_coarse, f_fine], dim=1)
        weights = self.gate(inputs_concat)

        f_final = torch.sum(weights.unsqueeze(-1) * experts_stack, dim=1)

        return f_final, weights


# Export all components
__all__ = [
    'CoarseAlignment',
    'FineAlignment',
    'MOEGate',
    'MOEGateSoftmax',
    'KEMHAMoE',
    'KEMHAMoESoftmax',
]