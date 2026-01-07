"""Event Captioning Module for PWS-DVC.

Reference: Paper Section III.C

The event captioning module aims to generate a sentence describing the event
given a video and its event (temporal region).

Key components:
1. Event Masking: Apply temporal mask to video features
2. Visual Encoder: Encode masked video (Eq. 12)
3. Cross-Attention Decoder: Generate caption with video context (Eq. 13-14)
4. Caption Generator: Token-by-token generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .components.positional_encoding import InputProjection, TokenEmbedding
from .components.transformer_encoder import (
    TransformerEncoder,
    TransformerDecoder,
    generate_square_subsequent_mask,
)


class EventCaptioningModule(nn.Module):
    """Event Captioning Module.

    Takes video features and event specifications as input, generates
    captions describing the event.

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
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_caption_len = max_caption_len
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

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
            padding_idx=pad_token_id,
        )

        # Visual encoder (Eq. 12)
        self.visual_encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # Caption decoder with cross-attention (Eq. 13-14)
        self.caption_decoder = TransformerDecoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # Output projection to vocabulary
        self.output_projection = nn.Linear(d_model, vocab_size)

    def apply_event_mask(
        self,
        video_features: torch.Tensor,
        events: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply event mask to video features.

        Masks out video features outside the event temporal region.

        Args:
            video_features: Video features of shape (batch, video_len, feature_dim)
            events: Event specifications of shape (batch, 2) with (center, width)

        Returns:
            Tuple of:
            - Masked video features (batch, video_len, feature_dim)
            - Event mask (batch, video_len) where True indicates masked positions
        """
        batch_size, video_len, _ = video_features.shape
        device = video_features.device

        # Create normalized time positions [0, 1]
        time_pos = torch.linspace(0, 1, video_len, device=device)
        time_pos = time_pos.unsqueeze(0).expand(batch_size, -1)  # (batch, video_len)

        # Get event boundaries
        centers = events[:, 0:1]  # (batch, 1)
        widths = events[:, 1:2]   # (batch, 1)
        starts = centers - widths / 2
        ends = centers + widths / 2

        # Create mask: True for positions OUTSIDE the event (to be masked)
        mask = (time_pos < starts) | (time_pos > ends)  # (batch, video_len)

        # Apply soft mask by scaling features
        # Positions outside event get reduced
        scale = (~mask).float().unsqueeze(-1)  # (batch, video_len, 1)
        masked_features = video_features * scale

        return masked_features, mask

    def forward(
        self,
        video_features: torch.Tensor,
        events: torch.Tensor,
        caption_tokens: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass of event captioning module.

        Args:
            video_features: Video features of shape (batch, video_len, feature_dim)
            events: Event specifications of shape (batch, 2) with (center, width)
            caption_tokens: Caption token indices of shape (batch, caption_len)
                           for teacher forcing. If None, uses autoregressive mode.
            video_mask: Additional video padding mask of shape (batch, video_len)

        Returns:
            Dictionary containing:
            - 'logits': Token logits of shape (batch, caption_len, vocab_size)
            - 'video_context': Encoded video context
        """
        # Apply event mask to video features
        masked_video, event_mask = self.apply_event_mask(video_features, events)

        # Combine with padding mask if provided
        if video_mask is not None:
            combined_mask = video_mask | event_mask
        else:
            combined_mask = event_mask

        # Project and encode video features (Eq. 12)
        video_embedded = self.video_projection(masked_video)
        video_context = self.visual_encoder(
            video_embedded,
            src_key_padding_mask=combined_mask
        )

        # Embed caption tokens
        caption_embedded = self.caption_embedding(caption_tokens)

        # Create causal mask for decoder
        tgt_len = caption_tokens.size(1)
        tgt_mask = generate_square_subsequent_mask(tgt_len, device=caption_tokens.device)

        # Create caption padding mask
        caption_padding_mask = (caption_tokens == self.pad_token_id)

        # Decode with cross-attention (Eq. 13-14)
        decoder_output = self.caption_decoder(
            tgt=caption_embedded,
            memory=video_context,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=combined_mask,
            tgt_key_padding_mask=caption_padding_mask,
        )

        # Project to vocabulary
        logits = self.output_projection(decoder_output)

        return {
            'logits': logits,
            'video_context': video_context,
        }

    @torch.no_grad()
    def generate(
        self,
        video_features: torch.Tensor,
        events: torch.Tensor,
        video_mask: Optional[torch.Tensor] = None,
        max_len: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate captions autoregressively.

        Args:
            video_features: Video features of shape (batch, video_len, feature_dim)
            events: Event specifications of shape (batch, 2) with (center, width)
            video_mask: Video padding mask of shape (batch, video_len)
            max_len: Maximum generation length.
            temperature: Sampling temperature.
            top_k: Top-k sampling parameter.
            top_p: Nucleus sampling parameter.

        Returns:
            Tuple of:
            - Generated tokens of shape (batch, gen_len)
            - Generation log probabilities
        """
        if max_len is None:
            max_len = self.max_caption_len

        batch_size = video_features.size(0)
        device = video_features.device

        # Apply event mask and encode video
        masked_video, event_mask = self.apply_event_mask(video_features, events)
        if video_mask is not None:
            combined_mask = video_mask | event_mask
        else:
            combined_mask = event_mask

        video_embedded = self.video_projection(masked_video)
        video_context = self.visual_encoder(
            video_embedded,
            src_key_padding_mask=combined_mask
        )

        # Initialize with BOS token
        generated = torch.full(
            (batch_size, 1),
            self.bos_token_id,
            dtype=torch.long,
            device=device
        )
        log_probs = []

        # Track which sequences have finished
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            # Embed current generated sequence
            caption_embedded = self.caption_embedding(generated)

            # Create causal mask
            tgt_len = generated.size(1)
            tgt_mask = generate_square_subsequent_mask(tgt_len, device=device)

            # Decode
            decoder_output = self.caption_decoder(
                tgt=caption_embedded,
                memory=video_context,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=combined_mask,
            )

            # Get logits for last position
            logits = self.output_projection(decoder_output[:, -1, :])  # (batch, vocab)

            # Apply temperature
            logits = logits / temperature

            # Apply top-k filtering
            if top_k is not None and top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float('-inf')

            # Apply top-p (nucleus) filtering
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')

            # Sample or argmax
            probs = F.softmax(logits, dim=-1)
            if temperature > 0 and (top_k is not None or top_p is not None):
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            # Store log probability
            log_prob = F.log_softmax(logits, dim=-1)
            selected_log_prob = log_prob.gather(1, next_token)
            log_probs.append(selected_log_prob)

            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)

            # Check for EOS
            finished = finished | (next_token.squeeze(-1) == self.eos_token_id)
            if finished.all():
                break

        log_probs = torch.cat(log_probs, dim=1)

        return generated, log_probs


class EventCaptioningLoss(nn.Module):
    """Loss function for event captioning.

    Reference: Paper Equation 15
        L_c = -sum_t(c_t * log(c_hat_t | c_0 : c_{t-1}))

    Standard cross-entropy loss for language modeling.

    Args:
        ignore_index: Index to ignore in loss computation (usually pad token).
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
            logits: Token logits of shape (batch, seq_len, vocab_size)
            targets: Target token indices of shape (batch, seq_len)

        Returns:
            Dictionary containing:
            - 'loss': Cross-entropy loss
            - 'perplexity': Perplexity
        """
        # Flatten for loss computation
        batch_size, seq_len, vocab_size = logits.shape

        # Shift targets for next-token prediction
        # Input: <bos> w1 w2 ... wn
        # Target: w1 w2 ... wn <eos>
        logits_flat = logits[:, :-1, :].contiguous().view(-1, vocab_size)
        targets_flat = targets[:, 1:].contiguous().view(-1)

        loss = self.ce_loss(logits_flat, targets_flat)
        perplexity = torch.exp(loss)

        return {
            'loss': loss,
            'perplexity': perplexity,
        }
