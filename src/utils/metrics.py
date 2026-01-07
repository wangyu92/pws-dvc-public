"""Evaluation metrics for PWS-DVC.

Reference: Paper Section IV.A.2 (Evaluation Metrics)
    - METEOR, CIDEr, BLEU, ROUGE for captioning
    - SODA for multi-sentence captioning
    - Temporal IoU (tIoU) for localization
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np


def compute_temporal_iou(
    pred: Tuple[float, float],
    gt: Tuple[float, float],
) -> float:
    """Compute temporal Intersection over Union.

    Args:
        pred: Predicted event (start, end) or (center, width)
        gt: Ground truth event (start, end) or (center, width)

    Returns:
        Temporal IoU score.
    """
    # Convert to start/end if center/width format
    if len(pred) == 2:
        if abs(pred[0] - pred[1]) < 1.0:  # Likely center/width format
            pred_start = pred[0] - pred[1] / 2
            pred_end = pred[0] + pred[1] / 2
        else:
            pred_start, pred_end = pred
    else:
        pred_start, pred_end = pred[0], pred[1]

    if len(gt) == 2:
        if abs(gt[0] - gt[1]) < 1.0:  # Likely center/width format
            gt_start = gt[0] - gt[1] / 2
            gt_end = gt[0] + gt[1] / 2
        else:
            gt_start, gt_end = gt
    else:
        gt_start, gt_end = gt[0], gt[1]

    # Compute intersection
    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)
    intersection = max(0, inter_end - inter_start)

    # Compute union
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def compute_recall_at_iou(
    predictions: List[Tuple[float, float]],
    ground_truths: List[Tuple[float, float]],
    iou_threshold: float = 0.5,
) -> float:
    """Compute recall at given IoU threshold.

    Args:
        predictions: List of predicted events.
        ground_truths: List of ground truth events.
        iou_threshold: IoU threshold for matching.

    Returns:
        Recall score.
    """
    if len(ground_truths) == 0:
        return 1.0 if len(predictions) == 0 else 0.0

    matched = set()

    for pred in predictions:
        for i, gt in enumerate(ground_truths):
            if i in matched:
                continue
            iou = compute_temporal_iou(pred, gt)
            if iou >= iou_threshold:
                matched.add(i)
                break

    return len(matched) / len(ground_truths)


def compute_precision_at_iou(
    predictions: List[Tuple[float, float]],
    ground_truths: List[Tuple[float, float]],
    iou_threshold: float = 0.5,
) -> float:
    """Compute precision at given IoU threshold.

    Args:
        predictions: List of predicted events.
        ground_truths: List of ground truth events.
        iou_threshold: IoU threshold for matching.

    Returns:
        Precision score.
    """
    if len(predictions) == 0:
        return 1.0 if len(ground_truths) == 0 else 0.0

    matched = 0

    for pred in predictions:
        for gt in ground_truths:
            iou = compute_temporal_iou(pred, gt)
            if iou >= iou_threshold:
                matched += 1
                break

    return matched / len(predictions)


class CaptionEvaluator:
    """Evaluator for dense video captioning metrics.

    Uses pycocoevalcap for standard metrics (METEOR, CIDEr, BLEU, ROUGE).

    Args:
        tokenize: Whether to tokenize captions.
    """

    def __init__(self, tokenize: bool = True):
        self.tokenize = tokenize
        self._meteor = None
        self._cider = None
        self._bleu = None
        self._rouge = None

    def _init_scorers(self):
        """Initialize scoring functions."""
        try:
            from pycocoevalcap.meteor.meteor import Meteor
            from pycocoevalcap.cider.cider import Cider
            from pycocoevalcap.bleu.bleu import Bleu
            from pycocoevalcap.rouge.rouge import Rouge

            self._meteor = Meteor()
            self._cider = Cider()
            self._bleu = Bleu(4)
            self._rouge = Rouge()
        except ImportError:
            pass

    def compute_meteor(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> float:
        """Compute METEOR score.

        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.

        Returns:
            METEOR score.
        """
        if self._meteor is None:
            self._init_scorers()

        if self._meteor is None:
            # Fallback implementation
            return self._compute_meteor_fallback(predictions, references)

        # Format for pycocoevalcap
        gts = {i: refs for i, refs in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}

        score, _ = self._meteor.compute_score(gts, res)
        return score

    def _compute_meteor_fallback(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> float:
        """Fallback METEOR computation using NLTK."""
        try:
            from nltk.translate.meteor_score import meteor_score
            from nltk import word_tokenize

            scores = []
            for pred, refs in zip(predictions, references):
                pred_tokens = word_tokenize(pred.lower())
                ref_tokens = [word_tokenize(r.lower()) for r in refs]
                score = meteor_score(ref_tokens, pred_tokens)
                scores.append(score)

            return np.mean(scores) if scores else 0.0

        except ImportError:
            return 0.0

    def compute_cider(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> float:
        """Compute CIDEr score.

        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.

        Returns:
            CIDEr score.
        """
        if self._cider is None:
            self._init_scorers()

        if self._cider is None:
            return 0.0

        gts = {i: refs for i, refs in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}

        score, _ = self._cider.compute_score(gts, res)
        return score

    def compute_bleu(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> Dict[str, float]:
        """Compute BLEU scores.

        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.

        Returns:
            Dictionary with BLEU@1, BLEU@2, BLEU@3, BLEU@4 scores.
        """
        if self._bleu is None:
            self._init_scorers()

        if self._bleu is None:
            return {'BLEU@1': 0.0, 'BLEU@2': 0.0, 'BLEU@3': 0.0, 'BLEU@4': 0.0}

        gts = {i: refs for i, refs in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}

        scores, _ = self._bleu.compute_score(gts, res)

        return {
            'BLEU@1': scores[0],
            'BLEU@2': scores[1],
            'BLEU@3': scores[2],
            'BLEU@4': scores[3],
        }

    def compute_rouge(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> float:
        """Compute ROUGE-L score.

        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.

        Returns:
            ROUGE-L score.
        """
        if self._rouge is None:
            self._init_scorers()

        if self._rouge is None:
            return 0.0

        gts = {i: refs for i, refs in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}

        score, _ = self._rouge.compute_score(gts, res)
        return score

    def compute_all(
        self,
        predictions: List[str],
        references: List[List[str]],
    ) -> Dict[str, float]:
        """Compute all metrics.

        Args:
            predictions: List of predicted captions.
            references: List of reference caption lists.

        Returns:
            Dictionary with all scores.
        """
        results = {}

        results['METEOR'] = self.compute_meteor(predictions, references)
        results['CIDEr'] = self.compute_cider(predictions, references)
        results['ROUGE'] = self.compute_rouge(predictions, references)

        bleu_scores = self.compute_bleu(predictions, references)
        results.update(bleu_scores)

        return results


class DenseVideoCaptioningEvaluator:
    """Evaluator for dense video captioning.

    Combines localization and captioning metrics.

    Args:
        iou_thresholds: List of IoU thresholds for evaluation.
    """

    def __init__(
        self,
        iou_thresholds: List[float] = [0.3, 0.5, 0.7, 0.9],
    ):
        self.iou_thresholds = iou_thresholds
        self.caption_evaluator = CaptionEvaluator()

    def evaluate(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
    ) -> Dict[str, float]:
        """Evaluate dense video captioning results.

        Args:
            predictions: List of prediction dictionaries with 'events' and 'captions'.
            ground_truths: List of ground truth dictionaries.

        Returns:
            Dictionary with evaluation metrics.
        """
        results = {}

        # Localization metrics
        for threshold in self.iou_thresholds:
            recalls = []
            precisions = []

            for pred, gt in zip(predictions, ground_truths):
                pred_events = pred.get('events', [])
                gt_events = gt.get('events', [])

                recall = compute_recall_at_iou(pred_events, gt_events, threshold)
                precision = compute_precision_at_iou(pred_events, gt_events, threshold)

                recalls.append(recall)
                precisions.append(precision)

            results[f'Recall@{threshold}'] = np.mean(recalls)
            results[f'Precision@{threshold}'] = np.mean(precisions)

        # Captioning metrics (matched pairs only)
        all_pred_captions = []
        all_ref_captions = []

        for pred, gt in zip(predictions, ground_truths):
            pred_events = pred.get('events', [])
            pred_captions = pred.get('captions', [])
            gt_events = gt.get('events', [])
            gt_captions = gt.get('captions', [])

            # Match predictions to ground truths
            for i, (p_event, p_cap) in enumerate(zip(pred_events, pred_captions)):
                best_iou = 0.0
                best_gt_idx = -1

                for j, g_event in enumerate(gt_events):
                    iou = compute_temporal_iou(p_event, g_event)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

                if best_gt_idx >= 0 and best_iou >= 0.5:
                    if isinstance(p_cap, list):
                        p_cap = ' '.join(map(str, p_cap))
                    all_pred_captions.append(str(p_cap))
                    all_ref_captions.append([gt_captions[best_gt_idx]])

        # Compute caption metrics
        if all_pred_captions:
            caption_metrics = self.caption_evaluator.compute_all(
                all_pred_captions,
                all_ref_captions,
            )
            results.update(caption_metrics)
        else:
            results['METEOR'] = 0.0
            results['CIDEr'] = 0.0
            results['ROUGE'] = 0.0
            results['BLEU@4'] = 0.0

        return results


def compute_soda(
    predictions: List[str],
    references: List[List[str]],
) -> float:
    """Compute SODA score for multi-sentence captioning.

    Reference: Paper uses SODA metric from
        "SODA: Story oriented dense video captioning evaluation framework"

    This is a simplified implementation.

    Args:
        predictions: List of predicted captions.
        references: List of reference caption lists.

    Returns:
        SODA score.
    """
    # SODA penalizes redundancy in predictions
    # Simplified: compute METEOR and penalize repeated n-grams

    try:
        from nltk.translate.meteor_score import meteor_score
        from nltk import word_tokenize
        from collections import Counter

        scores = []
        for pred, refs in zip(predictions, references):
            pred_tokens = word_tokenize(pred.lower())
            ref_tokens = [word_tokenize(r.lower()) for r in refs]

            # Base METEOR score
            base_score = meteor_score(ref_tokens, pred_tokens)

            # Redundancy penalty (repeated bigrams)
            if len(pred_tokens) >= 2:
                bigrams = [
                    (pred_tokens[i], pred_tokens[i+1])
                    for i in range(len(pred_tokens) - 1)
                ]
                bigram_counts = Counter(bigrams)
                num_unique = len(bigram_counts)
                num_total = len(bigrams)
                redundancy = 1.0 - (num_unique / num_total) if num_total > 0 else 0.0
                penalty = 0.5 * redundancy
            else:
                penalty = 0.0

            score = base_score * (1.0 - penalty)
            scores.append(score)

        return np.mean(scores) if scores else 0.0

    except ImportError:
        return 0.0
