"""Temporal augmentation for PWS-DVC.

Reference: Paper Section IV.A.1
    "We employ temporal augmentation techniques to increase the
    number of samples from 200K to 1M."

Augmentation includes:
- Random temporal crops
- Temporal scaling
- Random event shifting
"""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np


class TemporalAugmentation:
    """Temporal augmentation for video-caption pairs.

    Applies random temporal augmentations to video features and
    adjusts events accordingly.

    Args:
        crop_ratio_range: Range of crop ratios (min, max).
        scale_ratio_range: Range of temporal scaling (min, max).
        shift_ratio_range: Range of center shifting (min, max).
        augmentation_factor: Number of augmented samples per original.
    """

    def __init__(
        self,
        crop_ratio_range: Tuple[float, float] = (0.5, 1.0),
        scale_ratio_range: Tuple[float, float] = (0.8, 1.2),
        shift_ratio_range: Tuple[float, float] = (-0.1, 0.1),
        augmentation_factor: int = 5,
    ):
        self.crop_ratio_range = crop_ratio_range
        self.scale_ratio_range = scale_ratio_range
        self.shift_ratio_range = shift_ratio_range
        self.augmentation_factor = augmentation_factor

    def augment(
        self,
        features: np.ndarray,
        event: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
        """Apply random temporal augmentation.

        Args:
            features: Video features of shape (seq_len, feature_dim).
            event: Optional event specification (center, width) in [0, 1].

        Returns:
            Tuple of:
            - Augmented features
            - Adjusted event (if provided)
        """
        seq_len = len(features)

        # Random temporal crop
        crop_ratio = random.uniform(*self.crop_ratio_range)
        crop_len = int(seq_len * crop_ratio)
        crop_len = max(1, crop_len)

        max_start = seq_len - crop_len
        if max_start > 0:
            start_idx = random.randint(0, max_start)
        else:
            start_idx = 0

        end_idx = start_idx + crop_len
        cropped_features = features[start_idx:end_idx]

        # Adjust event if provided
        if event is not None:
            center, width = event

            # Convert to absolute positions
            abs_start = center - width / 2
            abs_end = center + width / 2

            # Adjust for crop
            crop_start_norm = start_idx / seq_len
            crop_end_norm = end_idx / seq_len
            crop_width = crop_end_norm - crop_start_norm

            # Remap to cropped range
            new_start = (abs_start - crop_start_norm) / crop_width
            new_end = (abs_end - crop_start_norm) / crop_width

            # Clamp to valid range
            new_start = max(0, min(1, new_start))
            new_end = max(0, min(1, new_end))

            # Convert back to center/width
            new_center = (new_start + new_end) / 2
            new_width = new_end - new_start

            event = (new_center, new_width)

        return cropped_features, event

    def augment_batch(
        self,
        features: np.ndarray,
        event: Optional[Tuple[float, float]] = None,
        num_augmentations: Optional[int] = None,
    ) -> List[Tuple[np.ndarray, Optional[Tuple[float, float]]]]:
        """Generate multiple augmented versions.

        Args:
            features: Video features.
            event: Optional event specification.
            num_augmentations: Number of augmented samples to generate.

        Returns:
            List of (augmented_features, adjusted_event) tuples.
        """
        if num_augmentations is None:
            num_augmentations = self.augmentation_factor

        results = []
        for _ in range(num_augmentations):
            aug_features, aug_event = self.augment(features, event)
            results.append((aug_features, aug_event))

        return results


class RandomTemporalCrop:
    """Random temporal crop augmentation.

    Args:
        min_ratio: Minimum crop ratio.
        max_ratio: Maximum crop ratio.
    """

    def __init__(
        self,
        min_ratio: float = 0.5,
        max_ratio: float = 1.0,
    ):
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def __call__(
        self,
        features: np.ndarray,
        event: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[float, float]], Tuple[float, float]]:
        """Apply random temporal crop.

        Args:
            features: Video features of shape (seq_len, feature_dim).
            event: Optional event specification (center, width).

        Returns:
            Tuple of:
            - Cropped features
            - Adjusted event
            - Crop boundaries (start_ratio, end_ratio)
        """
        seq_len = len(features)

        # Random crop ratio
        crop_ratio = random.uniform(self.min_ratio, self.max_ratio)
        crop_len = int(seq_len * crop_ratio)
        crop_len = max(1, crop_len)

        # Random start position
        max_start = seq_len - crop_len
        start_idx = random.randint(0, max(0, max_start))
        end_idx = start_idx + crop_len

        # Crop features
        cropped = features[start_idx:end_idx]

        # Boundaries in normalized coordinates
        start_ratio = start_idx / seq_len
        end_ratio = end_idx / seq_len

        # Adjust event
        if event is not None:
            center, width = event
            event_start = center - width / 2
            event_end = center + width / 2

            # Remap to cropped range
            crop_width = end_ratio - start_ratio
            new_start = (event_start - start_ratio) / crop_width
            new_end = (event_end - start_ratio) / crop_width

            new_start = max(0, min(1, new_start))
            new_end = max(0, min(1, new_end))

            event = ((new_start + new_end) / 2, new_end - new_start)

        return cropped, event, (start_ratio, end_ratio)


class TemporalScale:
    """Temporal scaling augmentation (speed change).

    Args:
        min_scale: Minimum scale factor.
        max_scale: Maximum scale factor.
    """

    def __init__(
        self,
        min_scale: float = 0.8,
        max_scale: float = 1.2,
    ):
        self.min_scale = min_scale
        self.max_scale = max_scale

    def __call__(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """Apply temporal scaling.

        Args:
            features: Video features of shape (seq_len, feature_dim).

        Returns:
            Scaled features.
        """
        seq_len, feature_dim = features.shape

        # Random scale
        scale = random.uniform(self.min_scale, self.max_scale)
        new_len = int(seq_len * scale)
        new_len = max(1, new_len)

        # Resample using linear interpolation
        old_indices = np.linspace(0, seq_len - 1, new_len)
        old_indices_floor = np.floor(old_indices).astype(int)
        old_indices_ceil = np.ceil(old_indices).astype(int)
        old_indices_ceil = np.minimum(old_indices_ceil, seq_len - 1)

        # Linear interpolation weights
        weights = old_indices - old_indices_floor
        weights = weights[:, np.newaxis]

        # Interpolate
        scaled = (
            features[old_indices_floor] * (1 - weights) +
            features[old_indices_ceil] * weights
        )

        return scaled.astype(features.dtype)


def create_full_video_event() -> Tuple[float, float]:
    """Create event that covers the entire video.

    Reference: Paper Algorithm 1, line 3
        E^(0.5,1) covers the entire video.

    Returns:
        Event (center, width) = (0.5, 1.0)
    """
    return (0.5, 1.0)


def expand_dataset_with_augmentation(
    samples: List[Dict],
    augmentor: TemporalAugmentation,
    augmentation_factor: int = 5,
) -> List[Dict]:
    """Expand dataset with augmented samples.

    Args:
        samples: List of sample dictionaries with 'features' and 'caption'.
        augmentor: TemporalAugmentation instance.
        augmentation_factor: Number of augmented samples per original.

    Returns:
        Expanded list of samples.
    """
    expanded = []

    for sample in samples:
        # Add original
        expanded.append(sample)

        # Add augmented versions
        features = sample.get('features')
        if features is not None:
            for _ in range(augmentation_factor - 1):
                aug_features, _ = augmentor.augment(features)
                aug_sample = sample.copy()
                aug_sample['features'] = aug_features
                aug_sample['augmented'] = True
                expanded.append(aug_sample)

    return expanded
