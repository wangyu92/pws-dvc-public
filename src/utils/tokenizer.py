"""Tokenizer utilities for PWS-DVC.

Simple vocabulary-based tokenizer for caption processing.
"""

import json
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple, Union

import torch


class SimpleTokenizer:
    """Simple vocabulary-based tokenizer.

    Args:
        vocab_size: Maximum vocabulary size.
        min_freq: Minimum frequency for a word to be included.
        pad_token: Padding token.
        unk_token: Unknown token.
        bos_token: Beginning of sentence token.
        eos_token: End of sentence token.
    """

    def __init__(
        self,
        vocab_size: int = 10000,
        min_freq: int = 1,
        pad_token: str = '<pad>',
        unk_token: str = '<unk>',
        bos_token: str = '<bos>',
        eos_token: str = '<eos>',
    ):
        self.vocab_size = vocab_size
        self.min_freq = min_freq

        self.pad_token = pad_token
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token

        # Special tokens
        self.special_tokens = [pad_token, unk_token, bos_token, eos_token]

        # Initialize empty vocabulary
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self._init_special_tokens()

    def _init_special_tokens(self):
        """Initialize special tokens in vocabulary."""
        for i, token in enumerate(self.special_tokens):
            self.word2idx[token] = i
            self.idx2word[i] = token

    @property
    def pad_token_id(self) -> int:
        return self.word2idx[self.pad_token]

    @property
    def unk_token_id(self) -> int:
        return self.word2idx[self.unk_token]

    @property
    def bos_token_id(self) -> int:
        return self.word2idx[self.bos_token]

    @property
    def eos_token_id(self) -> int:
        return self.word2idx[self.eos_token]

    def __len__(self) -> int:
        return len(self.word2idx)

    def build_vocab(self, sentences: List[str]):
        """Build vocabulary from sentences.

        Args:
            sentences: List of sentences.
        """
        # Count word frequencies
        word_freq = Counter()
        for sentence in sentences:
            tokens = self._tokenize(sentence)
            word_freq.update(tokens)

        # Sort by frequency
        sorted_words = sorted(
            word_freq.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # Add words to vocabulary
        for word, freq in sorted_words:
            if freq < self.min_freq:
                break
            if len(self.word2idx) >= self.vocab_size:
                break
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words.

        Args:
            text: Input text.

        Returns:
            List of tokens.
        """
        # Convert to lowercase
        text = text.lower()

        # Remove special characters except basic punctuation
        text = re.sub(r'[^a-z0-9\s\.\,\!\?\'\-]', '', text)

        # Split on whitespace
        tokens = text.split()

        return tokens

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = True,
    ) -> List[int]:
        """Encode text to token IDs.

        Args:
            text: Input text.
            add_special_tokens: Whether to add BOS/EOS tokens.
            max_length: Maximum sequence length.
            padding: Whether to pad to max_length.
            truncation: Whether to truncate to max_length.

        Returns:
            List of token IDs.
        """
        tokens = self._tokenize(text)

        # Convert to IDs
        ids = [self.word2idx.get(t, self.unk_token_id) for t in tokens]

        # Add special tokens
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]

        # Truncation
        if truncation and max_length is not None:
            ids = ids[:max_length]

        # Padding
        if padding and max_length is not None:
            pad_len = max_length - len(ids)
            if pad_len > 0:
                ids = ids + [self.pad_token_id] * pad_len

        return ids

    def decode(
        self,
        ids: Union[List[int], torch.Tensor],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs to text.

        Args:
            ids: List or tensor of token IDs.
            skip_special_tokens: Whether to skip special tokens.

        Returns:
            Decoded text.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        tokens = []
        for idx in ids:
            word = self.idx2word.get(idx, self.unk_token)
            if skip_special_tokens and word in self.special_tokens:
                continue
            if word == self.eos_token:
                break
            tokens.append(word)

        return ' '.join(tokens)

    def batch_encode(
        self,
        texts: List[str],
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: bool = True,
    ) -> Union[List[List[int]], torch.Tensor]:
        """Batch encode texts.

        Args:
            texts: List of texts.
            add_special_tokens: Whether to add BOS/EOS tokens.
            max_length: Maximum sequence length.
            padding: Whether to pad.
            truncation: Whether to truncate.
            return_tensors: Whether to return PyTorch tensors.

        Returns:
            Batch of token IDs.
        """
        # Encode all texts
        encoded = [
            self.encode(
                text,
                add_special_tokens=add_special_tokens,
                max_length=max_length,
                padding=False,
                truncation=truncation,
            )
            for text in texts
        ]

        # Pad to max length in batch
        if padding:
            if max_length is None:
                max_length = max(len(ids) for ids in encoded)
            encoded = [
                ids + [self.pad_token_id] * (max_length - len(ids))
                for ids in encoded
            ]

        if return_tensors:
            return torch.tensor(encoded, dtype=torch.long)
        return encoded

    def batch_decode(
        self,
        batch_ids: Union[List[List[int]], torch.Tensor],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Batch decode token IDs.

        Args:
            batch_ids: Batch of token IDs.
            skip_special_tokens: Whether to skip special tokens.

        Returns:
            List of decoded texts.
        """
        if isinstance(batch_ids, torch.Tensor):
            batch_ids = batch_ids.tolist()

        return [
            self.decode(ids, skip_special_tokens=skip_special_tokens)
            for ids in batch_ids
        ]

    def save(self, path: str):
        """Save tokenizer to file.

        Args:
            path: Path to save file.
        """
        data = {
            'vocab_size': self.vocab_size,
            'min_freq': self.min_freq,
            'special_tokens': self.special_tokens,
            'word2idx': self.word2idx,
        }

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'SimpleTokenizer':
        """Load tokenizer from file.

        Args:
            path: Path to saved file.

        Returns:
            Loaded tokenizer.
        """
        with open(path, 'r') as f:
            data = json.load(f)

        tokenizer = cls(
            vocab_size=data['vocab_size'],
            min_freq=data['min_freq'],
            pad_token=data['special_tokens'][0],
            unk_token=data['special_tokens'][1],
            bos_token=data['special_tokens'][2],
            eos_token=data['special_tokens'][3],
        )

        tokenizer.word2idx = data['word2idx']
        tokenizer.idx2word = {int(v): k for k, v in data['word2idx'].items()}

        return tokenizer


def create_tokenizer_from_captions(
    captions: List[str],
    vocab_size: int = 10000,
    min_freq: int = 2,
    save_path: Optional[str] = None,
) -> SimpleTokenizer:
    """Create and build tokenizer from captions.

    Args:
        captions: List of caption texts.
        vocab_size: Maximum vocabulary size.
        min_freq: Minimum word frequency.
        save_path: Optional path to save tokenizer.

    Returns:
        Built tokenizer.
    """
    tokenizer = SimpleTokenizer(
        vocab_size=vocab_size,
        min_freq=min_freq,
    )

    tokenizer.build_vocab(captions)

    if save_path:
        tokenizer.save(save_path)

    return tokenizer
