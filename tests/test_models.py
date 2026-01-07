"""Tests for PWS-DVC model components.

Reference: Paper Section III (Method)
"""
import pytest
import torch


class TestPositionalEncoding:
    """Tests for Positional Encoding (Eq. 1)."""

    @pytest.fixture
    def positional_encoding(self):
        """Create PositionalEncoding instance."""
        from src.models.components.positional_encoding import PositionalEncoding
        return PositionalEncoding(d_model=512, max_len=5000, dropout=0.1)

    def test_output_shape(self, positional_encoding, device):
        """Test that output shape matches input shape."""
        x = torch.randn(2, 100, 512, device=device)
        positional_encoding = positional_encoding.to(device)

        output = positional_encoding(x)

        assert output.shape == x.shape

    def test_adds_positional_info(self, positional_encoding, device):
        """Test that positional encoding is added to input."""
        x = torch.zeros(2, 100, 512, device=device)
        positional_encoding = positional_encoding.to(device)

        output = positional_encoding(x)

        # Output should not be all zeros
        assert not torch.allclose(output, torch.zeros_like(output))

    def test_different_positions_different_encoding(self, positional_encoding, device):
        """Test that different positions have different encodings."""
        positional_encoding = positional_encoding.to(device)

        # Access the positional encoding buffer
        pe = positional_encoding.pe[0]  # (max_len, d_model)

        # Different positions should have different encodings
        assert not torch.allclose(pe[0], pe[1])
        assert not torch.allclose(pe[0], pe[50])


class TestTransformerEncoder:
    """Tests for Transformer Encoder (Eq. 2-6)."""

    @pytest.fixture
    def transformer_encoder(self, model_config):
        """Create TransformerEncoder instance."""
        from src.models.components.transformer_encoder import TransformerEncoder
        return TransformerEncoder(
            d_model=model_config["d_model"],
            nhead=model_config["nhead"],
            num_layers=model_config["num_encoder_layers"],
            dim_feedforward=model_config["dim_feedforward"],
            dropout=model_config["dropout"],
        )

    def test_output_shape(self, transformer_encoder, device):
        """Test that output shape matches input shape."""
        x = torch.randn(2, 100, 512, device=device)
        transformer_encoder = transformer_encoder.to(device)

        output = transformer_encoder(x)

        assert output.shape == x.shape

    def test_with_padding_mask(self, transformer_encoder, device):
        """Test encoder with padding mask."""
        x = torch.randn(2, 100, 512, device=device)
        mask = torch.zeros(2, 100, dtype=torch.bool, device=device)
        mask[0, 80:] = True  # Pad last 20 positions of first sample
        mask[1, 90:] = True  # Pad last 10 positions of second sample
        transformer_encoder = transformer_encoder.to(device)

        output = transformer_encoder(x, src_key_padding_mask=mask)

        assert output.shape == x.shape

    def test_gradient_flow(self, transformer_encoder, device):
        """Test that gradients flow through encoder."""
        x = torch.randn(2, 100, 512, device=device, requires_grad=True)
        transformer_encoder = transformer_encoder.to(device)

        output = transformer_encoder(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestAttentionPooling:
    """Tests for Attention Pooling (Eq. 7-8)."""

    @pytest.fixture
    def attention_pooling(self, model_config):
        """Create AttentionPooling instance."""
        from src.models.components.attention_pooling import AttentionPooling
        return AttentionPooling(d_model=model_config["d_model"])

    def test_output_shape(self, attention_pooling, device):
        """Test that sequence is pooled to single vector."""
        x = torch.randn(2, 100, 512, device=device)
        attention_pooling = attention_pooling.to(device)

        output, attn_weights = attention_pooling(x)

        assert output.shape == (2, 512)
        assert attn_weights.shape == (2, 100)

    def test_with_mask(self, attention_pooling, device):
        """Test pooling with padding mask."""
        x = torch.randn(2, 100, 512, device=device)
        mask = torch.zeros(2, 100, dtype=torch.bool, device=device)
        mask[0, 80:] = True
        attention_pooling = attention_pooling.to(device)

        output, attn_weights = attention_pooling(x, mask=mask)

        assert output.shape == (2, 512)
        assert not torch.isnan(output).any()


class TestCaptionLocalization:
    """Tests for Caption Localization Module (Section III.B)."""

    @pytest.fixture
    def caption_localization(self, model_config):
        """Create CaptionLocalizationModule instance."""
        from src.models.caption_localization import CaptionLocalizationModule
        return CaptionLocalizationModule(
            d_model=model_config["d_model"],
            nhead=model_config["nhead"],
            num_encoder_layers=model_config["num_encoder_layers"],
            dim_feedforward=model_config["dim_feedforward"],
            dropout=model_config["dropout"],
            vocab_size=model_config["vocab_size"],
            feature_dim=model_config["feature_dim"],
            max_video_len=model_config["max_video_len"],
            max_caption_len=model_config["max_caption_len"],
            num_anchors=model_config["num_anchors"],
        )

    def test_forward_shape(self, caption_localization, sample_video_features, sample_captions, device):
        """Test output shapes of localization module."""
        caption_localization = caption_localization.to(device)
        video = sample_video_features.to(device)
        captions = sample_captions.to(device)

        outputs = caption_localization(video, captions)

        # event: (batch, 2) for (center, width)
        assert outputs['event'].shape == (2, 2)
        # anchor_logits: (batch, num_anchors)
        assert outputs['anchor_logits'].shape[0] == 2

    def test_event_in_valid_range(self, caption_localization, sample_video_features, sample_captions, device):
        """Test that predicted events are in valid range [0, 1]."""
        caption_localization = caption_localization.to(device)
        video = sample_video_features.to(device)
        captions = sample_captions.to(device)

        outputs = caption_localization(video, captions)
        pred_events = outputs['event']

        # Events should be in [0, 1]
        assert (pred_events >= 0).all() and (pred_events <= 1).all()

    def test_gradient_flow(self, caption_localization, sample_video_features, sample_captions, device):
        """Test that gradients flow through localization module."""
        caption_localization = caption_localization.to(device)
        video = sample_video_features.to(device).requires_grad_(True)
        captions = sample_captions.to(device)

        outputs = caption_localization(video, captions)
        loss = outputs['event'].sum() + outputs['anchor_logits'].sum()
        loss.backward()

        assert video.grad is not None


class TestEventCaptioning:
    """Tests for Event Captioning Module (Section III.C)."""

    @pytest.fixture
    def event_captioning(self, model_config):
        """Create EventCaptioningModule instance."""
        from src.models.event_captioning import EventCaptioningModule
        return EventCaptioningModule(
            d_model=model_config["d_model"],
            nhead=model_config["nhead"],
            num_encoder_layers=model_config["num_encoder_layers"],
            num_decoder_layers=model_config["num_decoder_layers"],
            dim_feedforward=model_config["dim_feedforward"],
            dropout=model_config["dropout"],
            vocab_size=model_config["vocab_size"],
            feature_dim=model_config["feature_dim"],
            max_video_len=model_config["max_video_len"],
            max_caption_len=model_config["max_caption_len"],
        )

    def test_forward_shape(self, event_captioning, sample_video_features, sample_events, sample_captions, device):
        """Test output shape of captioning module."""
        event_captioning = event_captioning.to(device)
        video = sample_video_features.to(device)
        events = sample_events.to(device)
        captions = sample_captions.to(device)

        outputs = event_captioning(video, events, caption_tokens=captions)

        # logits: (batch, seq_len, vocab_size)
        batch_size = sample_video_features.shape[0]
        seq_len = captions.shape[1]
        vocab_size = 10000
        assert outputs['logits'].shape == (batch_size, seq_len, vocab_size)

    def test_gradient_flow(self, event_captioning, sample_video_features, sample_events, sample_captions, device):
        """Test that gradients flow through captioning module."""
        event_captioning = event_captioning.to(device)
        video = sample_video_features.to(device).requires_grad_(True)
        events = sample_events.to(device)
        captions = sample_captions.to(device)

        outputs = event_captioning(video, events, caption_tokens=captions)
        loss = outputs['logits'].sum()
        loss.backward()

        assert video.grad is not None


class TestPWSDVC:
    """Tests for full PWS-DVC model."""

    @pytest.fixture
    def pws_dvc(self, model_config):
        """Create PWSDVC instance."""
        from src.models.pws_dvc import PWSDVC
        return PWSDVC(
            d_model=model_config["d_model"],
            nhead=model_config["nhead"],
            num_encoder_layers=model_config["num_encoder_layers"],
            num_decoder_layers=model_config["num_decoder_layers"],
            dim_feedforward=model_config["dim_feedforward"],
            dropout=model_config["dropout"],
            vocab_size=model_config["vocab_size"],
            feature_dim=model_config["feature_dim"],
            max_video_len=model_config["max_video_len"],
            max_caption_len=model_config["max_caption_len"],
            num_anchors=model_config["num_anchors"],
        )

    def test_forward_localization(self, pws_dvc, sample_video_features, sample_captions, device):
        """Test localization forward pass."""
        pws_dvc = pws_dvc.to(device)
        video = sample_video_features.to(device)
        captions = sample_captions.to(device)

        outputs = pws_dvc(video, captions, mode='localization')

        assert 'event' in outputs
        assert 'anchor_logits' in outputs

    def test_forward_captioning(self, pws_dvc, sample_video_features, sample_events, sample_captions, device):
        """Test captioning forward pass."""
        pws_dvc = pws_dvc.to(device)
        video = sample_video_features.to(device)
        events = sample_events.to(device)
        captions = sample_captions.to(device)

        outputs = pws_dvc(video, captions, events=events, mode='captioning')

        assert 'logits' in outputs

    def test_forward_full(self, pws_dvc, sample_video_features, sample_captions, device):
        """Test full model forward pass."""
        pws_dvc = pws_dvc.to(device)
        video = sample_video_features.to(device)
        captions = sample_captions.to(device)

        outputs = pws_dvc(video, captions, mode='full')

        assert 'localization' in outputs
        assert 'captioning' in outputs
