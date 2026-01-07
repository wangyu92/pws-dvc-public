"""Positional Encoding for PWS-DVC.

Reference: Paper Equation 1
    H_v^0 = PE(Linear(F))

The positional encoding adds positional information to the input embeddings.
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding.

    Adds sinusoidal positional encoding to input embeddings as described
    in "Attention Is All You Need" (Vaswani et al., 2017).

    Args:
        d_model: The model dimension (embedding size).
        max_len: Maximum sequence length.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 512,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)

        # Register as buffer (not a parameter, but should be saved)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor with positional encoding added, same shape as input.
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class InputProjection(nn.Module):
    """Project input features to model dimension with positional encoding.

    This implements Equation 1 from the paper:
        H_v^0 = PE(Linear(F))

    Args:
        input_dim: Input feature dimension (e.g., 4096 for C3D features).
        d_model: Model dimension to project to.
        max_len: Maximum sequence length.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        input_dim: int = 4096,
        d_model: int = 512,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.linear = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input and add positional encoding.

        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)

        Returns:
            Projected tensor with positional encoding of shape
            (batch_size, seq_len, d_model)
        """
        x = self.linear(x)
        x = self.layer_norm(x)
        x = self.positional_encoding(x)
        return x


class TokenEmbedding(nn.Module):
    """Token embedding with positional encoding for captions.

    Args:
        vocab_size: Size of vocabulary.
        d_model: Model dimension.
        max_len: Maximum sequence length.
        dropout: Dropout probability.
        padding_idx: Index of padding token.
    """

    def __init__(
        self,
        vocab_size: int = 10000,
        d_model: int = 512,
        max_len: int = 100,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=padding_idx
        )
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.d_model = d_model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embed tokens and add positional encoding.

        Args:
            tokens: Token indices of shape (batch_size, seq_len)

        Returns:
            Embedded tokens with positional encoding of shape
            (batch_size, seq_len, d_model)
        """
        # Scale embeddings by sqrt(d_model) as in original transformer
        x = self.embedding(tokens) * math.sqrt(self.d_model)
        x = self.positional_encoding(x)
        return x
