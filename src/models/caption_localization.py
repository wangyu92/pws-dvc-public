"""Caption Localization Module for PWS-DVC.

Reference: Paper Section III.B

The caption localization module takes a video and a caption as input and
aims to localize which temporal region the caption corresponds to in the video.

Key components:
1. Video Encoder: Transformer encoder for video features
2. Caption Encoder: Transformer encoder for caption tokens
3. Attention-based Feature Fusing: Align video and caption
4. Anchor Classification (FC_cls): Select best anchor
5. Delta Regression (FC_reg): Refine anchor position
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .components.positional_encoding import InputProjection, TokenEmbedding
from .components.transformer_encoder import TransformerEncoder
from .components.attention_pooling import AttentionBasedFeatureFusing


class CaptionLocalizationModule(nn.Module):
    """Caption Localization Module.

    Takes video features and caption tokens as input, outputs event predictions
    (temporal region) and anchor confidence scores.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        num_encoder_layers: Number of transformer encoder layers.
        dim_feedforward: Feed-forward network dimension.
        dropout: Dropout probability.
        vocab_size: Vocabulary size for caption embedding.
        feature_dim: Input video feature dimension (C3D = 4096).
        max_video_len: Maximum video sequence length.
        max_caption_len: Maximum caption length.
        num_anchors: Number of predefined anchors.
        anchor_widths: List of anchor widths (normalized 0-1).
        anchor_centers: List of anchor centers (normalized 0-1).
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        vocab_size: int = 10000,
        feature_dim: int = 4096,
        max_video_len: int = 500,
        max_caption_len: int = 50,
        num_anchors: int = 15,
        anchor_widths: Optional[List[float]] = None,
        anchor_centers: Optional[List[float]] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_anchors = num_anchors

        # Default anchors if not provided
        if anchor_widths is None:
            anchor_widths = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        if anchor_centers is None:
            anchor_centers = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        # Generate all anchor combinations
        self.anchors = self._generate_anchors(anchor_widths, anchor_centers)

        # Video input projection (Eq. 1)
        self.video_projection = InputProjection(
            input_dim=feature_dim,
            d_model=d_model,
            max_len=max_video_len,
            dropout=dropout,
        )

        # Caption embedding
        self.caption_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_caption_len,
            dropout=dropout,
        )

        # Video encoder (transformer)
        self.video_encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # Caption encoder (transformer)
        self.caption_encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # Attention-based feature fusing
        self.feature_fusing = AttentionBasedFeatureFusing(
            d_model=d_model,
            dropout=dropout,
        )

        # Anchor classification head (FC_cls in paper, Eq. 9)
        self.anchor_classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, len(self.anchors)),
        )

        # Delta regression head (FC_reg in paper, Eq. 11)
        # Outputs: delta_center, delta_width
        self.delta_regressor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),  # (delta_center, delta_width)
        )

    def _generate_anchors(
        self,
        widths: List[float],
        centers: List[float],
    ) -> torch.Tensor:
        """Generate anchor combinations from widths and centers.

        Args:
            widths: List of anchor widths.
            centers: List of anchor centers.

        Returns:
            Tensor of anchors with shape (num_anchors, 2) where each row is
            (center, width).
        """
        anchors = []
        for w in widths:
            for c in centers:
                # Ensure anchor is within valid range [0, 1]
                start = c - w / 2
                end = c + w / 2
                if start >= 0 and end <= 1:
                    anchors.append([c, w])

        # If no valid anchors, create some defaults
        if len(anchors) == 0:
            anchors = [[0.5, 0.5], [0.5, 1.0]]

        anchors = torch.tensor(anchors, dtype=torch.float)
        return anchors

    @property
    def num_anchors_actual(self) -> int:
        """Actual number of valid anchors."""
        return len(self.anchors)

    def forward(
        self,
        video_features: torch.Tensor,
        caption_tokens: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
        caption_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass of caption localization module.

        Args:
            video_features: Video features of shape (batch, video_len, feature_dim)
            caption_tokens: Caption token indices of shape (batch, caption_len)
            video_mask: Video padding mask of shape (batch, video_len)
                       where True indicates padding positions
            caption_mask: Caption padding mask of shape (batch, caption_len)
                         where True indicates padding positions

        Returns:
            Dictionary containing:
            - 'event': Predicted events of shape (batch, 2) with (center, width)
            - 'anchor_logits': Anchor classification logits of shape
                              (batch, num_anchors)
            - 'delta': Predicted deltas of shape (batch, 2) with
                      (delta_center, delta_width)
            - 'best_anchor_idx': Index of best anchor per sample
            - 'video_attn': Video attention weights
        """
        batch_size = video_features.size(0)
        device = video_features.device

        # Move anchors to device
        anchors = self.anchors.to(device)

        # Project and encode video features
        video_embedded = self.video_projection(video_features)
        video_context = self.video_encoder(
            video_embedded,
            src_key_padding_mask=video_mask
        )

        # Embed and encode caption
        caption_embedded = self.caption_embedding(caption_tokens)
        caption_context = self.caption_encoder(
            caption_embedded,
            src_key_padding_mask=caption_mask
        )

        # Fuse video and caption features
        fused_features, video_attn = self.feature_fusing(
            video_context,
            caption_context,
            video_mask=video_mask,
            caption_mask=caption_mask,
        )

        # Anchor classification (Eq. 9)
        anchor_logits = self.anchor_classifier(fused_features)

        # Get best anchor index
        best_anchor_idx = anchor_logits.argmax(dim=-1)  # (batch,)

        # Delta regression (Eq. 11)
        delta = self.delta_regressor(fused_features)  # (batch, 2)

        # Compute final event prediction
        # e^(best) = (w_{i(best)} + delta_w, m_{i(best)} + delta_m)
        best_anchors = anchors[best_anchor_idx]  # (batch, 2)
        event = best_anchors + delta  # (batch, 2): (center, width)

        # Clamp to valid range
        event = torch.clamp(event, 0.0, 1.0)

        return {
            'event': event,
            'anchor_logits': anchor_logits,
            'delta': delta,
            'best_anchor_idx': best_anchor_idx,
            'video_attn': video_attn,
            'fused_features': fused_features,
        }

    def get_anchor(self, idx: int) -> Tuple[float, float]:
        """Get anchor by index.

        Args:
            idx: Anchor index.

        Returns:
            Tuple of (center, width).
        """
        anchor = self.anchors[idx]
        return anchor[0].item(), anchor[1].item()

    def get_all_anchors(self) -> torch.Tensor:
        """Get all anchors.

        Returns:
            Tensor of shape (num_anchors, 2) with (center, width) pairs.
        """
        return self.anchors.clone()


class CaptionLocalizationLoss(nn.Module):
    """Loss function for caption localization.

    Reference: Paper Equation 16
        L_l = [(m' - m'')^2 + (w' - w'')^2] + [-sum_i(y_i * log(p_i))]

    The first term is L2 loss for regression, the second is cross-entropy
    for anchor classification.

    Args:
        regression_weight: Weight for regression loss.
        classification_weight: Weight for classification loss.
    """

    def __init__(
        self,
        regression_weight: float = 1.0,
        classification_weight: float = 1.0,
    ):
        super().__init__()
        self.regression_weight = regression_weight
        self.classification_weight = classification_weight
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        pred_event: torch.Tensor,
        target_event: torch.Tensor,
        anchor_logits: torch.Tensor,
        target_anchor_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute localization loss.

        Args:
            pred_event: Predicted events of shape (batch, 2)
            target_event: Target events of shape (batch, 2)
            anchor_logits: Anchor classification logits of shape (batch, num_anchors)
            target_anchor_idx: Target anchor indices of shape (batch,)

        Returns:
            Dictionary containing:
            - 'loss': Total loss
            - 'regression_loss': L2 regression loss
            - 'classification_loss': Cross-entropy classification loss
        """
        # Regression loss (L2)
        regression_loss = self.mse_loss(pred_event, target_event)

        # Classification loss
        classification_loss = self.ce_loss(anchor_logits, target_anchor_idx)

        # Total loss
        total_loss = (
            self.regression_weight * regression_loss +
            self.classification_weight * classification_loss
        )

        return {
            'loss': total_loss,
            'regression_loss': regression_loss,
            'classification_loss': classification_loss,
        }
