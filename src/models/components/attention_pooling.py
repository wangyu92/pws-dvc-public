"""Attention-based Pooling for PWS-DVC.

Reference: Paper Equations 7-8
    a_i = exp(w * h_i) / sum_j(exp(w * h_j))  (Eq. 7)
    H_pooled = sum_i(a_i * h_i)               (Eq. 8)

This module is used in the caption localization module to achieve
temporal dimension matching between video and caption context memories.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class AttentionPooling(nn.Module):
    """Attention-based feature pooling.

    Computes attention weights over a sequence and returns the weighted sum.
    Used for temporal dimension matching in caption localization.

    Args:
        d_model: Input dimension.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Learnable attention weights (w in Eq. 7)
        self.attention_weights = nn.Linear(d_model, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool sequence using attention.

        Implements Equations 7-8:
            a_i = softmax(w * h_i)
            H_pooled = sum_i(a_i * h_i)

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional padding mask of shape (batch_size, seq_len)
                  where True indicates positions to mask (ignore)

        Returns:
            Tuple of:
            - Pooled tensor of shape (batch_size, d_model)
            - Attention weights of shape (batch_size, seq_len)
        """
        # Compute attention scores (Eq. 7)
        attn_scores = self.attention_weights(x).squeeze(-1)  # (batch, seq_len)

        # Apply mask if provided (mask padded positions)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))

        # Softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)  # (batch, seq_len)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum (Eq. 8)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, d_model)

        return pooled, attn_weights


class AttentionBasedFeatureFusing(nn.Module):
    """Attention-based feature fusing for video and caption memories.

    This module aligns and fuses video context memory and caption context
    memory to determine the temporal region corresponding to the caption.

    Used in the caption localization module (Section III.B).

    Args:
        d_model: Model dimension.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Attention pooling for video and caption memories
        self.video_pooling = AttentionPooling(d_model, dropout)
        self.caption_pooling = AttentionPooling(d_model, dropout)

        # Cross-attention to fuse video and caption
        self.cross_attention = nn.MultiheadAttention(
            d_model, num_heads=8, dropout=dropout, batch_first=True
        )

        # Final projection
        self.fuse_projection = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        video_memory: torch.Tensor,
        caption_memory: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
        caption_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse video and caption context memories.

        Args:
            video_memory: Video context memory of shape
                         (batch_size, video_len, d_model)
            caption_memory: Caption context memory of shape
                           (batch_size, caption_len, d_model)
            video_mask: Video padding mask of shape (batch_size, video_len)
            caption_mask: Caption padding mask of shape (batch_size, caption_len)

        Returns:
            Tuple of:
            - Fused features of shape (batch_size, d_model)
            - Video attention weights of shape (batch_size, video_len)
        """
        # Pool video and caption memories (Eq. 7-8)
        video_pooled, video_attn = self.video_pooling(video_memory, video_mask)
        caption_pooled, _ = self.caption_pooling(caption_memory, caption_mask)

        # Cross-attention: query with caption, attend to video
        # This identifies which parts of video correspond to the caption
        caption_query = caption_pooled.unsqueeze(1)  # (batch, 1, d_model)

        attended_video, _ = self.cross_attention(
            caption_query,  # Query
            video_memory,   # Key
            video_memory,   # Value
            key_padding_mask=video_mask
        )
        attended_video = attended_video.squeeze(1)  # (batch, d_model)

        # Fuse video and caption representations
        fused = torch.cat([attended_video, caption_pooled], dim=-1)
        fused = self.fuse_projection(fused)
        fused = self.layer_norm(fused)

        return fused, video_attn


class TemporalAttention(nn.Module):
    """Temporal attention for computing importance scores over video frames.

    Computes frame-level importance scores given a query (e.g., caption).

    Args:
        d_model: Model dimension.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Query projection
        self.query_proj = nn.Linear(d_model, d_model)
        # Key projection
        self.key_proj = nn.Linear(d_model, d_model)

        self.scale = d_model ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        video: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute temporal attention scores.

        Args:
            query: Query tensor of shape (batch_size, d_model)
            video: Video features of shape (batch_size, video_len, d_model)
            video_mask: Video padding mask of shape (batch_size, video_len)

        Returns:
            Attention scores of shape (batch_size, video_len)
        """
        # Project query and keys
        q = self.query_proj(query).unsqueeze(1)  # (batch, 1, d_model)
        k = self.key_proj(video)  # (batch, video_len, d_model)

        # Compute attention scores
        scores = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale
        # (batch, video_len)

        # Apply mask
        if video_mask is not None:
            scores = scores.masked_fill(video_mask, float('-inf'))

        # Softmax
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        return attn
