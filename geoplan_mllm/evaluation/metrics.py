"""NLG and clinical-plan metrics with explicit optional dependencies."""

from __future__ import annotations

from typing import Any

import torch

from ..plan_schema import CHEXPERT_LABELS, STATE_POSITIVE, plan_states_from_labels


# Published PromptMRG-family tables apply the punctuation transform only to the
# generated report.  That asymmetric protocol is required for an apples-to-
# apples comparison with the external numbers.  The symmetric variant remains
# available as an internal robustness audit; the protocol id is always emitted
# so selectors cannot mix the two.
NLG_PROTOCOL_PROMPTMRG_PUBLISHED = (
    "pycocoevalcap_promptmrg_prediction_only_period_hyphen_v1"
)
NLG_PROTOCOL_SYMMETRIC = "pycocoevalcap_symmetric_period_hyphen_v2"
NLG_PROTOCOLS = (
    NLG_PROTOCOL_PROMPTMRG_PUBLISHED,
    NLG_PROTOCOL_SYMMETRIC,
)
# Backward-compatible default for callers that did not explicitly select a
# paper-comparison protocol.
NLG_PROTOCOL = NLG_PROTOCOL_SYMMETRIC


def normalize_nlg_text(text: str) -> str:
    """Apply the registered token-boundary transform symmetrically.

    The trailing space makes a final full stop match the same ``. `` rule used
    for sentence-internal punctuation.  Scorers split on whitespace, so the
    retained trailing space has no metric effect.
    """

    compact = " ".join(str(text).split())
    return (compact + " ").replace(". ", " . ").replace(" - ", "-")


def normalize_promptmrg_prediction(text: str) -> str:
    """Reproduce PromptMRG's published prediction-only transform exactly."""

    return (str(text) + " ").replace(". ", " . ").replace(" - ", "-")


def _macro_f1(predictions: torch.Tensor, targets: torch.Tensor, classes: int) -> float:
    scores = []
    for state in range(classes):
        predicted = predictions == state
        target = targets == state
        tp = (predicted & target).sum().float()
        fp = (predicted & ~target).sum().float()
        fn = (~predicted & target).sum().float()
        scores.append(float(2 * tp / (2 * tp + fp + fn).clamp_min(1)))
    return sum(scores) / len(scores)


def _binary_summary(
    predictions: torch.Tensor, targets: torch.Tensor, state: int
) -> dict[str, float]:
    predicted = predictions == state
    target = targets == state
    tp = (predicted & target).sum().float()
    fp = (predicted & ~target).sum().float()
    fn = (~predicted & target).sum().float()
    precision = tp / (tp + fp).clamp_min(1)
    recall = tp / (tp + fn).clamp_min(1)
    micro_f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)

    class_tp = (predicted & target).sum(dim=0).float()
    class_fp = (predicted & ~target).sum(dim=0).float()
    class_fn = (~predicted & target).sum(dim=0).float()
    class_f1 = 2 * class_tp / (2 * class_tp + class_fp + class_fn).clamp_min(1)
    return {
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(micro_f1),
        "macro_f1": float(class_f1.mean()),
    }


def _binary_auroc(scores: torch.Tensor, targets: torch.Tensor) -> tuple[float, bool]:
    """Compute tie-aware binary AUROC without an optional sklearn dependency."""

    scores = scores.detach().float().reshape(-1)
    targets = targets.detach().bool().reshape(-1)
    positive = scores[targets]
    negative = scores[~targets]
    if positive.numel() == 0 or negative.numel() == 0:
        return 0.0, False
    comparisons = positive.unsqueeze(1) - negative.unsqueeze(0)
    auc = (comparisons.gt(0).float() + 0.5 * comparisons.eq(0).float()).mean()
    return float(auc), True


def _condition_positive_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    probabilities: torch.Tensor | None,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for index, condition in enumerate(CHEXPERT_LABELS):
        slug = condition.lower()
        predicted = predictions[:, index] == STATE_POSITIVE
        target = targets[:, index] == STATE_POSITIVE
        tp = (predicted & target).sum().float()
        fp = (predicted & ~target).sum().float()
        fn = (~predicted & target).sum().float()
        precision = tp / (tp + fp).clamp_min(1)
        recall = tp / (tp + fn).clamp_min(1)
        f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
        prefix = f"plan_condition_{slug}_positive"
        metrics.update(
            {
                f"{prefix}_precision": float(precision),
                f"{prefix}_recall": float(recall),
                f"{prefix}_f1": float(f1),
                f"{prefix}_support": float(target.sum()),
                f"{prefix}_predicted": float(predicted.sum()),
            }
        )
        if probabilities is not None:
            auc, defined = _binary_auroc(
                probabilities[:, index, STATE_POSITIVE], target
            )
            metrics[f"{prefix}_auroc"] = auc
            metrics[f"{prefix}_auroc_defined"] = float(defined)
    return metrics


def compute_plan_metrics(
    global_predictions: torch.Tensor,
    group_predictions: torch.Tensor,
    observation_predictions: torch.Tensor,
    labels: torch.Tensor,
    observation_probabilities: torch.Tensor | None = None,
) -> dict[str, float]:
    global_targets, group_targets, observation_targets = plan_states_from_labels(labels)
    flat_groups = group_predictions.reshape(-1)
    flat_group_targets = group_targets.reshape(-1)
    flat_observations = observation_predictions.reshape(-1)
    flat_observation_targets = observation_targets.reshape(-1)
    derived_global, derived_groups, _ = plan_states_from_labels(observation_predictions)
    metrics = {
        "plan_global_accuracy": float((global_predictions == global_targets).float().mean()),
        "plan_global_macro_f1": _macro_f1(global_predictions, global_targets, 3),
        "plan_group_macro_f1": _macro_f1(flat_groups, flat_group_targets, 3),
        "plan_observation_macro_f1": _macro_f1(
            flat_observations, flat_observation_targets, 4
        ),
        "plan_hierarchy_consistency": float(
            (
                (global_predictions == derived_global)
                & (group_predictions == derived_groups).all(dim=1)
            )
            .float()
            .mean()
        ),
        "plan_predicted_uncertain_rate": float((flat_observations == 3).float().mean()),
        "plan_target_uncertain_rate": float((flat_observation_targets == 3).float().mean()),
    }
    positive = _binary_summary(observation_predictions, observation_targets, state=1)
    uncertain = _binary_summary(observation_predictions, observation_targets, state=3)
    abnormal_positive = _binary_summary(
        observation_predictions[:, :13], observation_targets[:, :13], state=1
    )
    metrics.update({f"plan_positive_{key}": value for key, value in positive.items()})
    metrics.update({f"plan_uncertain_{key}": value for key, value in uncertain.items()})
    metrics.update(
        {
            f"plan_abnormal_positive_{key}": value
            for key, value in abnormal_positive.items()
        }
    )
    if observation_probabilities is not None:
        if observation_probabilities.shape != (
            observation_predictions.size(0),
            observation_predictions.size(1),
            4,
        ):
            raise ValueError(
                "Observation probabilities must have shape [batch,14,4]"
            )
    metrics.update(
        _condition_positive_metrics(
            observation_predictions,
            observation_targets,
            observation_probabilities,
        )
    )
    return metrics


def compute_nlg_metrics(
    references: list[str],
    predictions: list[str],
    protocol: str = NLG_PROTOCOL,
) -> dict[str, float | str]:
    if len(references) != len(predictions):
        raise ValueError("Reference and prediction counts differ")
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
    except ImportError as exc:
        raise ImportError(
            "Install requirements-eval.txt before computing BLEU/METEOR/ROUGE-L"
        ) from exc

    if protocol not in NLG_PROTOCOLS:
        raise ValueError(
            f"Unsupported NLG protocol {protocol!r}; expected one of {NLG_PROTOCOLS}"
        )
    if protocol == NLG_PROTOCOL_PROMPTMRG_PUBLISHED:
        ground_truth = {
            index: [str(text)] for index, text in enumerate(references)
        }
        results = {
            index: [normalize_promptmrg_prediction(text)]
            for index, text in enumerate(predictions)
        }
    else:
        ground_truth = {
            index: [normalize_nlg_text(text)]
            for index, text in enumerate(references)
        }
        results = {
            index: [normalize_nlg_text(text)]
            for index, text in enumerate(predictions)
        }
    metrics: dict[str, float | str] = {"nlg_protocol": protocol}
    scorers: list[tuple[Any, str | list[str]]] = [
        (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
    ]
    for scorer, names in scorers:
        try:
            score, _ = scorer.compute_score(ground_truth, results, verbose=0)
        except TypeError:
            score, _ = scorer.compute_score(ground_truth, results)
        if isinstance(names, list):
            metrics.update({name: float(value) for name, value in zip(names, score)})
        else:
            metrics[names] = float(score)
    return metrics
