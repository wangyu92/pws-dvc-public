"""Transformer Encoder for PWS-DVC.

Reference: Paper Equations 2-6
    H_self^l = Psi(H^l + MA(H^l, H^l, H^l))  (Eq. 2)
    H^{l+1} = Psi(FFN(H_self^l) + H_self^l)  (Eq. 3)
    FFN(x) = max(0, xW1 + b1)W2 + b2         (Eq. 4)
    MA(Q,K,V) = Cat({ATT_i(Q,K,V)}_{i=1}^h)W_O  (Eq. 5)
    ATT(Q,K,V) = softmax((QW_Q)(KW_K)^T / sqrt(d_m))(VW_V)  (Eq. 6)

where Psi(.) represents layer normalization.
"""

import torch
import torch.nn as nn
from typing import Optional


class TransformerEncoderLayer(nn.Module):
    """Single Transformer Encoder Layer.

    Implements self-attention followed by feed-forward network with
    residual connections and layer normalization.

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        dim_feedforward: Feed-forward network dimension.
        dropout: Dropout probability.
        activation: Activation function ('relu' or 'gelu').
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = 'relu',
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead

        # Multi-head Self-Attention (Eq. 5, 6)
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Feed-Forward Network (Eq. 4)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # Layer Normalization (Psi in equations)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Activation
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through encoder layer.

        Implements Equations 2-3:
            H_self^l = Psi(H^l + MA(H^l, H^l, H^l))
            H^{l+1} = Psi(FFN(H_self^l) + H_self^l)

        Args:
            src: Source tensor of shape (batch_size, seq_len, d_model)
            src_mask: Attention mask of shape (seq_len, seq_len)
            src_key_padding_mask: Padding mask of shape (batch_size, seq_len)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        # Self-attention with residual connection (Eq. 2)
        src2, _ = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # Feed-forward with residual connection (Eq. 3, 4)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src


class TransformerEncoder(nn.Module):
    """Stack of Transformer Encoder Layers.

    Args:
        num_layers: Number of encoder layers.
        d_model: Model dimension.
        nhead: Number of attention heads.
        dim_feedforward: Feed-forward network dimension.
        dropout: Dropout probability.
        activation: Activation function.
    """

    def __init__(
        self,
        num_layers: int = 8,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = 'relu',
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
            )
            for _ in range(num_layers)
        ])
        self.num_layers = num_layers

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through all encoder layers.

        Args:
            src: Source tensor of shape (batch_size, seq_len, d_model)
            src_mask: Attention mask of shape (seq_len, seq_len)
            src_key_padding_mask: Padding mask of shape (batch_size, seq_len)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        output = src
        for layer in self.layers:
            output = layer(output, src_mask, src_key_padding_mask)
        return output


class TransformerDecoderLayer(nn.Module):
    """Single Transformer Decoder Layer.

    Implements masked self-attention, cross-attention, and feed-forward
    with residual connections and layer normalization.

    Reference: Paper Equations 13-14
        H_cross^l = Psi(H_v + MA(H_self^l, H_v, H_v))  (Eq. 13)
        H_cross^{l+1} = Psi(H_cross^l + FFN(H_cross^l))  (Eq. 14)

    Args:
        d_model: Model dimension.
        nhead: Number of attention heads.
        dim_feedforward: Feed-forward network dimension.
        dropout: Dropout probability.
        activation: Activation function.
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = 'relu',
    ):
        super().__init__()

        # Masked Self-Attention
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Cross-Attention with encoder output
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Feed-Forward Network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        # Activation
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through decoder layer.

        Args:
            tgt: Target tensor of shape (batch_size, tgt_len, d_model)
            memory: Encoder output of shape (batch_size, src_len, d_model)
            tgt_mask: Target attention mask
            memory_mask: Memory attention mask
            tgt_key_padding_mask: Target padding mask
            memory_key_padding_mask: Memory padding mask

        Returns:
            Output tensor of shape (batch_size, tgt_len, d_model)
        """
        # Masked self-attention
        tgt2, _ = self.self_attn(
            tgt, tgt, tgt,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask
        )
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Cross-attention with encoder output (Eq. 13)
        tgt2, _ = self.cross_attn(
            tgt, memory, memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # Feed-forward (Eq. 14)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class TransformerDecoder(nn.Module):
    """Stack of Transformer Decoder Layers.

    Args:
        num_layers: Number of decoder layers.
        d_model: Model dimension.
        nhead: Number of attention heads.
        dim_feedforward: Feed-forward network dimension.
        dropout: Dropout probability.
        activation: Activation function.
    """

    def __init__(
        self,
        num_layers: int = 8,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = 'relu',
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
            )
            for _ in range(num_layers)
        ])
        self.num_layers = num_layers

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through all decoder layers.

        Args:
            tgt: Target tensor of shape (batch_size, tgt_len, d_model)
            memory: Encoder output of shape (batch_size, src_len, d_model)
            tgt_mask: Target attention mask
            memory_mask: Memory attention mask
            tgt_key_padding_mask: Target padding mask
            memory_key_padding_mask: Memory padding mask

        Returns:
            Output tensor of shape (batch_size, tgt_len, d_model)
        """
        output = tgt
        for layer in self.layers:
            output = layer(
                output, memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return output


def generate_square_subsequent_mask(sz: int, device: torch.device = None) -> torch.Tensor:
    """Generate a square mask for the sequence.

    The masked positions are filled with float('-inf').
    Unmasked positions are filled with 0.0.

    This is used for causal (autoregressive) attention in the decoder.

    Args:
        sz: Size of the square mask.
        device: Device to create the mask on.

    Returns:
        Mask tensor of shape (sz, sz)
    """
    mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask
