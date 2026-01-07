"""Full PWS-DVC Model.

Reference: Paper Section III (Method) and Algorithm 1

PWS-DVC consists of two modules:
1. Caption Localization Module (Section III.B)
2. Event Captioning Module (Section III.C)

The training process involves:
1. Pretraining: Train event captioning module on video-clip datasets (MSR-VTT)
2. Fine-tuning: Alternating training of both modules on dense video captioning
   datasets (ActivityNet Captions)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from .caption_localization import CaptionLocalizationModule
from .event_captioning import EventCaptioningModule


class PWSDVC(nn.Module):
    """PWS-DVC: Pretraining Weakly Supervised Dense Video Captioning.

    Full model combining caption localization and event captioning modules.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        num_encoder_layers: Number of transformer encoder layers.
        num_decoder_layers: Number of transformer decoder layers.
        dim_feedforward: Feed-forward network dimension.
        dropout: Dropout probability.
        vocab_size: Vocabulary size.
        feature_dim: Input video feature dimension (C3D = 4096).
        max_video_len: Maximum video sequence length.
        max_caption_len: Maximum caption length.
        num_anchors: Number of predefined anchors.
        anchor_widths: List of anchor widths.
        anchor_centers: List of anchor centers.
        pad_token_id: Padding token ID.
        bos_token_id: Beginning of sentence token ID.
        eos_token_id: End of sentence token ID.
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 8,
        num_decoder_layers: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        vocab_size: int = 10000,
        feature_dim: int = 4096,
        max_video_len: int = 500,
        max_caption_len: int = 50,
        num_anchors: int = 15,
        anchor_widths: Optional[List[float]] = None,
        anchor_centers: Optional[List[float]] = None,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_caption_len = max_caption_len

        # Caption Localization Module (Section III.B)
        self.caption_localization = CaptionLocalizationModule(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            vocab_size=vocab_size,
            feature_dim=feature_dim,
            max_video_len=max_video_len,
            max_caption_len=max_caption_len,
            num_anchors=num_anchors,
            anchor_widths=anchor_widths,
            anchor_centers=anchor_centers,
        )

        # Event Captioning Module (Section III.C)
        self.event_captioning = EventCaptioningModule(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            vocab_size=vocab_size,
            feature_dim=feature_dim,
            max_video_len=max_video_len,
            max_caption_len=max_caption_len,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )

    def forward_caption_localization(
        self,
        video_features: torch.Tensor,
        caption_tokens: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
        caption_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for caption localization only.

        Used during fine-tuning to train the caption localization module.

        Args:
            video_features: Video features (batch, video_len, feature_dim)
            caption_tokens: Caption token indices (batch, caption_len)
            video_mask: Video padding mask
            caption_mask: Caption padding mask

        Returns:
            Caption localization outputs.
        """
        return self.caption_localization(
            video_features,
            caption_tokens,
            video_mask=video_mask,
            caption_mask=caption_mask,
        )

    def forward_event_captioning(
        self,
        video_features: torch.Tensor,
        events: torch.Tensor,
        caption_tokens: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for event captioning only.

        Used during pretraining and fine-tuning to train the event
        captioning module.

        Args:
            video_features: Video features (batch, video_len, feature_dim)
            events: Event specifications (batch, 2) with (center, width)
            caption_tokens: Caption token indices (batch, caption_len)
            video_mask: Video padding mask

        Returns:
            Event captioning outputs.
        """
        return self.event_captioning(
            video_features,
            events,
            caption_tokens=caption_tokens,
            video_mask=video_mask,
        )

    def forward(
        self,
        video_features: torch.Tensor,
        caption_tokens: torch.Tensor,
        events: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        caption_mask: Optional[torch.Tensor] = None,
        mode: str = 'full',
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            video_features: Video features (batch, video_len, feature_dim)
            caption_tokens: Caption token indices (batch, caption_len)
            events: Event specifications (batch, 2). If None and mode='full',
                   will be predicted by caption localization.
            video_mask: Video padding mask
            caption_mask: Caption padding mask
            mode: 'full' for both modules, 'localization' for CL only,
                  'captioning' for EC only.

        Returns:
            Dictionary containing outputs from relevant modules.
        """
        outputs = {}

        if mode == 'localization':
            return self.forward_caption_localization(
                video_features, caption_tokens, video_mask, caption_mask
            )

        if mode == 'captioning':
            assert events is not None, "Events required for captioning mode"
            return self.forward_event_captioning(
                video_features, events, caption_tokens, video_mask
            )

        # Full mode: localize then caption
        # Step 1: Caption Localization
        cl_outputs = self.forward_caption_localization(
            video_features, caption_tokens, video_mask, caption_mask
        )
        outputs['localization'] = cl_outputs

        # Use predicted events if not provided
        if events is None:
            events = cl_outputs['event']

        # Step 2: Event Captioning
        ec_outputs = self.forward_event_captioning(
            video_features, events, caption_tokens, video_mask
        )
        outputs['captioning'] = ec_outputs

        return outputs

    @torch.no_grad()
    def generate_captions(
        self,
        video_features: torch.Tensor,
        events: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
        max_len: Optional[int] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate captions for given events.

        Args:
            video_features: Video features (batch, video_len, feature_dim)
            events: Event specifications (batch, 2) with (center, width)
            video_mask: Video padding mask
            max_len: Maximum generation length
            **kwargs: Additional arguments for generation

        Returns:
            Generated token indices and log probabilities.
        """
        return self.event_captioning.generate(
            video_features,
            events,
            video_mask=video_mask,
            max_len=max_len,
            **kwargs,
        )

    @torch.no_grad()
    def inference(
        self,
        video_features: torch.Tensor,
        num_anchors: int = 15,
        tiou_threshold: float = 0.5,
        max_events: int = 10,
        video_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> List[Dict]:
        """Full inference pipeline for dense video captioning.

        Reference: Paper Section III.E (Inference)

        1. Sample random event anchors
        2. Refine events using caption localization
        3. Filter events by temporal IoU
        4. Generate captions for filtered events

        Args:
            video_features: Video features (batch, video_len, feature_dim)
            num_anchors: Number of random anchors to sample (Nr in paper)
            tiou_threshold: Temporal IoU threshold for filtering
            max_events: Maximum number of events to return
            video_mask: Video padding mask
            **kwargs: Additional arguments for generation

        Returns:
            List of dictionaries per batch, each containing:
            - 'events': List of (center, width) tuples
            - 'captions': List of generated token sequences
        """
        batch_size = video_features.size(0)
        device = video_features.device

        results = []

        for b in range(batch_size):
            video_feat = video_features[b:b+1]  # (1, video_len, feature_dim)
            v_mask = video_mask[b:b+1] if video_mask is not None else None

            # Sample random anchors
            random_centers = torch.rand(num_anchors, 1, device=device)
            random_widths = torch.rand(num_anchors, 1, device=device) * 0.9 + 0.1
            random_anchors = torch.cat([random_centers, random_widths], dim=1)

            refined_events = []
            confidences = []

            # Refine each anchor
            for i in range(num_anchors):
                anchor = random_anchors[i:i+1]  # (1, 2)

                # Generate initial caption for this anchor
                caption_tokens, _ = self.event_captioning.generate(
                    video_feat.expand(1, -1, -1),
                    anchor,
                    video_mask=v_mask,
                    max_len=self.max_caption_len,
                )

                # Localize caption
                cl_outputs = self.caption_localization(
                    video_feat.expand(1, -1, -1),
                    caption_tokens,
                    video_mask=v_mask,
                )

                refined_event = cl_outputs['event'][0]  # (2,)
                confidence = cl_outputs['anchor_logits'].softmax(dim=-1).max().item()

                refined_events.append(refined_event.cpu())
                confidences.append(confidence)

            # Convert to tensors
            refined_events = torch.stack(refined_events)  # (num_anchors, 2)
            confidences = torch.tensor(confidences)

            # Filter by temporal IoU (non-maximum suppression)
            keep_indices = self._nms_events(refined_events, confidences, tiou_threshold)
            keep_indices = keep_indices[:max_events]

            # Generate final captions for kept events
            final_events = []
            final_captions = []

            for idx in keep_indices:
                event = refined_events[idx:idx+1].to(device)  # (1, 2)

                caption, _ = self.event_captioning.generate(
                    video_feat,
                    event,
                    video_mask=v_mask,
                    **kwargs,
                )

                final_events.append((event[0, 0].item(), event[0, 1].item()))
                final_captions.append(caption[0].cpu())

            results.append({
                'events': final_events,
                'captions': final_captions,
            })

        return results

    def _nms_events(
        self,
        events: torch.Tensor,
        scores: torch.Tensor,
        tiou_threshold: float,
    ) -> List[int]:
        """Non-maximum suppression for events.

        Args:
            events: Events of shape (N, 2) with (center, width)
            scores: Confidence scores of shape (N,)
            tiou_threshold: Temporal IoU threshold

        Returns:
            List of indices to keep.
        """
        if len(events) == 0:
            return []

        # Sort by score
        sorted_indices = torch.argsort(scores, descending=True)

        keep = []
        remaining = sorted_indices.tolist()

        while remaining:
            idx = remaining.pop(0)
            keep.append(idx)

            if not remaining:
                break

            # Compute tIoU with remaining events
            event_i = events[idx]
            events_j = events[remaining]

            # Convert to start/end format
            start_i = event_i[0] - event_i[1] / 2
            end_i = event_i[0] + event_i[1] / 2

            starts_j = events_j[:, 0] - events_j[:, 1] / 2
            ends_j = events_j[:, 0] + events_j[:, 1] / 2

            # Compute intersection
            inter_start = torch.maximum(start_i, starts_j)
            inter_end = torch.minimum(end_i, ends_j)
            intersection = torch.clamp(inter_end - inter_start, min=0)

            # Compute union
            union = (end_i - start_i) + (ends_j - starts_j) - intersection

            # Temporal IoU
            tiou = intersection / (union + 1e-8)

            # Remove events with high overlap
            remaining = [remaining[i] for i in range(len(remaining))
                        if tiou[i] < tiou_threshold]

        return keep

    def load_pretrained_event_captioning(
        self,
        checkpoint_path: str,
        strict: bool = False,
    ):
        """Load pretrained event captioning module.

        Args:
            checkpoint_path: Path to checkpoint file.
            strict: Whether to strictly enforce that the keys match.
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'event_captioning' in checkpoint:
            state_dict = checkpoint['event_captioning']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        self.event_captioning.load_state_dict(state_dict, strict=strict)

    def freeze_event_captioning(self):
        """Freeze event captioning module parameters."""
        for param in self.event_captioning.parameters():
            param.requires_grad = False

    def unfreeze_event_captioning(self):
        """Unfreeze event captioning module parameters."""
        for param in self.event_captioning.parameters():
            param.requires_grad = True

    def get_event_captioning_params(self):
        """Get event captioning module parameters."""
        return self.event_captioning.parameters()

    def get_caption_localization_params(self):
        """Get caption localization module parameters."""
        return self.caption_localization.parameters()


def create_pws_dvc_from_config(config: Dict) -> PWSDVC:
    """Create PWS-DVC model from configuration dictionary.

    Args:
        config: Configuration dictionary with model parameters.

    Returns:
        Initialized PWSDVC model.
    """
    model_config = config.get('model', {})

    return PWSDVC(
        d_model=model_config.get('d_model', 512),
        nhead=model_config.get('nhead', 8),
        num_encoder_layers=model_config.get('num_encoder_layers', 8),
        num_decoder_layers=model_config.get('num_decoder_layers', 8),
        dim_feedforward=model_config.get('dim_feedforward', 2048),
        dropout=model_config.get('dropout', 0.1),
        vocab_size=model_config.get('vocab_size', 10000),
        feature_dim=config.get('video', {}).get('feature_dim', 4096),
        max_video_len=model_config.get('max_video_len', 500),
        max_caption_len=model_config.get('max_caption_len', 50),
        num_anchors=model_config.get('num_anchors', 15),
        anchor_widths=model_config.get('anchor_widths'),
        anchor_centers=model_config.get('anchor_centers'),
    )
