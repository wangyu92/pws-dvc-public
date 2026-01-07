"""Loss functions for PWS-DVC training.

Reference: Paper Section III.D (Training Process)
    - Equation 15: Captioning loss (cross-entropy)
    - Equation 16: Localization loss (L2 + cross-entropy)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class CaptioningLoss(nn.Module):
    """Captioning loss for event captioning module.

    Reference: Paper Equation 15
        L_c = -sum_t(c_t * log(c_hat_t | c_0 : c_{t-1}))

    Standard cross-entropy loss for next-token prediction.

    Args:
        ignore_index: Index to ignore (padding token).
        label_smoothing: Label smoothing factor.
    """

    def __init__(
        self,
        ignore_index: int = 0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute captioning loss.

        Args:
            logits: Predicted logits (batch, seq_len, vocab_size)
            targets: Target token IDs (batch, seq_len)

        Returns:
            Dictionary with 'loss' and 'perplexity'.
        """
        batch_size, seq_len, vocab_size = logits.shape

        # Shift for next-token prediction
        # Predict next token: logits[:, :-1] predicts targets[:, 1:]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = targets[:, 1:].contiguous()

        # Flatten
        shift_logits = shift_logits.view(-1, vocab_size)
        shift_targets = shift_targets.view(-1)

        # Compute loss
        loss = self.ce_loss(shift_logits, shift_targets)

        # Perplexity
        with torch.no_grad():
            perplexity = torch.exp(loss)

        return {
            'loss': loss,
            'perplexity': perplexity,
        }


class LocalizationLoss(nn.Module):
    """Localization loss for caption localization module.

    Reference: Paper Equation 16
        L_l = [(m' - m'')^2 + (w' - w'')^2] + [-sum_i(y_i * log(p_i))]

    Combines:
    - L2 regression loss for event center and width
    - Cross-entropy loss for anchor classification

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
            pred_event: Predicted events (batch, 2) with (center, width)
            target_event: Target events (batch, 2)
            anchor_logits: Anchor classification logits (batch, num_anchors)
            target_anchor_idx: Target anchor indices (batch,)

        Returns:
            Dictionary with losses.
        """
        # Regression loss (L2 for center and width)
        reg_loss = self.mse_loss(pred_event, target_event)

        # Classification loss
        cls_loss = self.ce_loss(anchor_logits, target_anchor_idx)

        # Total loss
        total_loss = (
            self.regression_weight * reg_loss +
            self.classification_weight * cls_loss
        )

        return {
            'loss': total_loss,
            'regression_loss': reg_loss,
            'classification_loss': cls_loss,
        }


class PWSDVCLoss(nn.Module):
    """Combined loss for PWS-DVC training.

    Combines captioning and localization losses for fine-tuning.

    Args:
        caption_weight: Weight for captioning loss.
        localization_weight: Weight for localization loss.
        ignore_index: Padding token index for captioning.
        label_smoothing: Label smoothing for captioning.
    """

    def __init__(
        self,
        caption_weight: float = 1.0,
        localization_weight: float = 1.0,
        ignore_index: int = 0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.caption_weight = caption_weight
        self.localization_weight = localization_weight

        self.captioning_loss = CaptioningLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        self.localization_loss = LocalizationLoss()

    def forward(
        self,
        caption_logits: torch.Tensor,
        caption_targets: torch.Tensor,
        pred_event: torch.Tensor,
        target_event: torch.Tensor,
        anchor_logits: torch.Tensor,
        target_anchor_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined loss.

        Args:
            caption_logits: Caption prediction logits
            caption_targets: Target caption tokens
            pred_event: Predicted events
            target_event: Target events
            anchor_logits: Anchor classification logits
            target_anchor_idx: Target anchor indices

        Returns:
            Dictionary with all losses.
        """
        # Captioning loss
        cap_losses = self.captioning_loss(caption_logits, caption_targets)

        # Localization loss
        loc_losses = self.localization_loss(
            pred_event, target_event, anchor_logits, target_anchor_idx
        )

        # Combined loss
        total_loss = (
            self.caption_weight * cap_losses['loss'] +
            self.localization_weight * loc_losses['loss']
        )

        return {
            'loss': total_loss,
            'caption_loss': cap_losses['loss'],
            'perplexity': cap_losses['perplexity'],
            'localization_loss': loc_losses['loss'],
            'regression_loss': loc_losses['regression_loss'],
            'classification_loss': loc_losses['classification_loss'],
        }


def compute_meteor_score(
    prediction: str,
    reference: str,
) -> float:
    """Compute METEOR score for anchor selection.

    Reference: Paper Equation 10
        i^(best) = argmax_i {MeteorScore(o_i)}

    Args:
        prediction: Predicted caption.
        reference: Reference caption.

    Returns:
        METEOR score.
    """
    try:
        from nltk.translate.meteor_score import meteor_score
        from nltk import word_tokenize

        # Tokenize
        pred_tokens = word_tokenize(prediction.lower())
        ref_tokens = word_tokenize(reference.lower())

        # Compute METEOR
        score = meteor_score([ref_tokens], pred_tokens)
        return score

    except ImportError:
        # Fallback: simple word overlap
        pred_words = set(prediction.lower().split())
        ref_words = set(reference.lower().split())

        if len(ref_words) == 0:
            return 0.0

        overlap = len(pred_words & ref_words)
        precision = overlap / len(pred_words) if pred_words else 0
        recall = overlap / len(ref_words) if ref_words else 0

        if precision + recall == 0:
            return 0.0

        f1 = 2 * precision * recall / (precision + recall)
        return f1


def find_best_anchor(
    model,
    video_features: torch.Tensor,
    anchors: torch.Tensor,
    reference_caption: str,
    tokenizer,
    video_mask: Optional[torch.Tensor] = None,
) -> int:
    """Find best anchor using METEOR score.

    Reference: Paper Algorithm 1, lines 12-14
        {C_j} = {G(V, E_j)}
        {score_j} = {METEOR(C, C_j)}
        best = argmax_j {score_j}

    Args:
        model: PWS-DVC model.
        video_features: Video features (1, video_len, feature_dim)
        anchors: Anchor specifications (num_anchors, 2)
        reference_caption: Ground truth caption.
        tokenizer: Tokenizer for decoding.
        video_mask: Video padding mask.

    Returns:
        Index of best anchor.
    """
    model.eval()
    device = video_features.device
    num_anchors = len(anchors)

    best_score = -1.0
    best_idx = 0

    with torch.no_grad():
        for i in range(num_anchors):
            anchor = anchors[i:i+1].to(device)  # (1, 2)

            # Generate caption for this anchor
            generated, _ = model.event_captioning.generate(
                video_features,
                anchor,
                video_mask=video_mask,
            )

            # Decode
            pred_caption = tokenizer.decode(generated[0])

            # Compute METEOR score
            score = compute_meteor_score(pred_caption, reference_caption)

            if score > best_score:
                best_score = score
                best_idx = i

    return best_idx
