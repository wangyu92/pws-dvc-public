"""Video feature utilities for PWS-DVC.

Handles loading and processing of C3D video features.
Reference: Paper uses C3D fc6 features (4096-dim).
"""

import os
from typing import Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import torch


class VideoFeatureLoader:
    """Loader for pre-extracted video features.

    Supports loading features from:
    - NumPy files (.npy)
    - HDF5 files (.h5, .hdf5)
    - Directory of NumPy files

    Args:
        features_path: Path to features file or directory.
        feature_dim: Expected feature dimension.
        max_len: Maximum sequence length (for padding/truncation).
    """

    def __init__(
        self,
        features_path: str,
        feature_dim: int = 4096,
        max_len: int = 500,
    ):
        self.features_path = features_path
        self.feature_dim = feature_dim
        self.max_len = max_len

        # Determine loading mode
        self.is_h5 = features_path.endswith(('.h5', '.hdf5'))
        self.is_npy = features_path.endswith('.npy')
        self.is_dir = os.path.isdir(features_path)

        # Cache for loaded features
        self._cache: Dict[str, np.ndarray] = {}
        self._h5_file = None

        # Load index if H5 file
        if self.is_h5:
            self._h5_file = h5py.File(features_path, 'r')

    def __del__(self):
        """Clean up H5 file handle."""
        if self._h5_file is not None:
            self._h5_file.close()

    def load(
        self,
        video_id: str,
        start: Optional[float] = None,
        end: Optional[float] = None,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, int]:
        """Load features for a video.

        Args:
            video_id: Video identifier.
            start: Start position (normalized 0-1) for temporal crop.
            end: End position (normalized 0-1) for temporal crop.
            normalize: Whether to L2-normalize features.

        Returns:
            Tuple of:
            - Features array of shape (seq_len, feature_dim)
            - Original sequence length before padding
        """
        # Load raw features
        if video_id in self._cache:
            features = self._cache[video_id].copy()
        else:
            features = self._load_raw(video_id)
            self._cache[video_id] = features.copy()

        # Temporal crop
        if start is not None and end is not None:
            seq_len = len(features)
            start_idx = int(start * seq_len)
            end_idx = int(end * seq_len)
            end_idx = max(end_idx, start_idx + 1)  # Ensure at least 1 frame
            features = features[start_idx:end_idx]

        # Normalize
        if normalize:
            features = self._normalize(features)

        # Store original length
        orig_len = len(features)

        # Truncate or pad
        if len(features) > self.max_len:
            features = features[:self.max_len]
        elif len(features) < self.max_len:
            pad_len = self.max_len - len(features)
            padding = np.zeros((pad_len, self.feature_dim), dtype=features.dtype)
            features = np.concatenate([features, padding], axis=0)

        return features, min(orig_len, self.max_len)

    def _load_raw(self, video_id: str) -> np.ndarray:
        """Load raw features from storage.

        Args:
            video_id: Video identifier.

        Returns:
            Features array.
        """
        if self.is_h5:
            return np.array(self._h5_file[video_id])
        elif self.is_dir:
            path = os.path.join(self.features_path, f'{video_id}.npy')
            return np.load(path)
        elif self.is_npy:
            # Single NPY file with dictionary
            data = np.load(self.features_path, allow_pickle=True).item()
            return data[video_id]
        else:
            raise ValueError(f"Unknown features format: {self.features_path}")

    def _normalize(self, features: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        """L2-normalize features.

        Args:
            features: Features to normalize.
            eps: Small value for numerical stability.

        Returns:
            Normalized features.
        """
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        return features / (norm + eps)

    def get_video_ids(self) -> List[str]:
        """Get list of available video IDs.

        Returns:
            List of video IDs.
        """
        if self.is_h5:
            return list(self._h5_file.keys())
        elif self.is_dir:
            files = os.listdir(self.features_path)
            return [f.replace('.npy', '') for f in files if f.endswith('.npy')]
        else:
            return []


def load_c3d_features(
    video_path: str,
    feature_dim: int = 4096,
) -> np.ndarray:
    """Load C3D features for a video.

    This is a placeholder for actual C3D feature extraction.
    In practice, features are pre-extracted and stored.

    Args:
        video_path: Path to video file.
        feature_dim: Feature dimension.

    Returns:
        Features array.
    """
    raise NotImplementedError(
        "C3D feature extraction requires pre-trained C3D model. "
        "Use pre-extracted features instead."
    )


def create_padding_mask(
    lengths: Union[List[int], torch.Tensor],
    max_len: int,
) -> torch.Tensor:
    """Create padding mask from sequence lengths.

    Args:
        lengths: List or tensor of sequence lengths.
        max_len: Maximum sequence length.

    Returns:
        Boolean mask of shape (batch, max_len) where True indicates padding.
    """
    if isinstance(lengths, list):
        lengths = torch.tensor(lengths)

    batch_size = len(lengths)
    mask = torch.arange(max_len).expand(batch_size, -1) >= lengths.unsqueeze(1)
    return mask


def collate_video_features(
    batch: List[Tuple[np.ndarray, int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate video features for batching.

    Args:
        batch: List of (features, length) tuples.

    Returns:
        Tuple of:
        - Batched features tensor
        - Padding mask tensor
    """
    features_list, lengths = zip(*batch)

    # Stack features
    features = torch.tensor(np.stack(features_list), dtype=torch.float32)

    # Create padding mask
    max_len = features.size(1)
    mask = create_padding_mask(list(lengths), max_len)

    return features, mask
