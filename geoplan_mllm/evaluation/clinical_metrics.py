"""Dependency-light aggregation for CheXbert state predictions."""

from __future__ import annotations

import numpy as np


CHEXBERT_CONDITIONS = (
    "enlarged_cardiomediastinum",
    "cardiomegaly",
    "lung_opacity",
    "lung_lesion",
    "edema",
    "consolidation",
    "pneumonia",
    "atelectasis",
    "pneumothorax",
    "pleural_effusion",
    "pleural_other",
    "fracture",
    "support_devices",
    "no_finding",
)
CHEXBERT_TOP5_INDICES = (7, 1, 5, 4, 9)


def _safe_ratio(
    numerator: np.ndarray | float,
    denominator: np.ndarray | float,
) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )


def _binary_metrics(targets: np.ndarray, outputs: np.ndarray) -> dict[str, float]:
    if targets.shape != outputs.shape or targets.ndim != 2:
        raise ValueError("CheXbert targets and outputs must be equal two-dimensional arrays")
    tp = (outputs & targets).astype(float)
    fp = (outputs & ~targets).astype(float)
    fn = (~outputs & targets).astype(float)

    def aggregate(axis: int | None) -> tuple[np.ndarray, ...]:
        return tp.sum(axis=axis), fp.sum(axis=axis), fn.sum(axis=axis)

    micro_tp, micro_fp, micro_fn = aggregate(axis=None)
    micro_precision = _safe_ratio(micro_tp, micro_tp + micro_fp)
    micro_recall = _safe_ratio(micro_tp, micro_tp + micro_fn)
    micro_f1 = _safe_ratio(2 * micro_tp, 2 * micro_tp + micro_fp + micro_fn)

    class_tp, class_fp, class_fn = aggregate(axis=0)
    class_precision = _safe_ratio(class_tp, class_tp + class_fp)
    class_recall = _safe_ratio(class_tp, class_tp + class_fn)
    class_f1 = _safe_ratio(2 * class_tp, 2 * class_tp + class_fp + class_fn)

    example_tp, example_fp, example_fn = aggregate(axis=1)
    example_precision = _safe_ratio(example_tp, example_tp + example_fp)
    example_recall = _safe_ratio(example_tp, example_tp + example_fn)
    example_f1 = _safe_ratio(
        2 * example_tp, 2 * example_tp + example_fp + example_fn
    )
    return {
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_precision": float(class_precision.mean()),
        "macro_recall": float(class_recall.mean()),
        "macro_f1": float(class_f1.mean()),
        "example_precision": float(example_precision.mean()),
        "example_recall": float(example_recall.mean()),
        "example_f1": float(example_f1.mean()),
    }


def compute_chexbert_metrics_from_states(
    reference_states: np.ndarray,
    prediction_states: np.ndarray,
) -> dict[str, float]:
    """Aggregate one CheXbert labeling pass under the main published protocols."""
    reference_states = np.asarray(reference_states)
    prediction_states = np.asarray(prediction_states)
    if reference_states.ndim != 2:
        raise ValueError("CheXbert reference states must be a two-dimensional array")
    expected_shape = (reference_states.shape[0], len(CHEXBERT_CONDITIONS))
    if reference_states.shape != expected_shape:
        raise ValueError(
            f"Expected CheXbert reference states with shape {expected_shape}, "
            f"got {reference_states.shape}"
        )
    if prediction_states.shape != reference_states.shape:
        raise ValueError("CheXbert reference and prediction state shapes differ")

    # Clinical efficacy treats only explicit positive labels as present.
    positive_targets = reference_states == 1
    positive_outputs = prediction_states == 1
    all14 = _binary_metrics(positive_targets, positive_outputs)
    top5 = _binary_metrics(
        positive_targets[:, CHEXBERT_TOP5_INDICES],
        positive_outputs[:, CHEXBERT_TOP5_INDICES],
    )

    metrics: dict[str, float] = {
        "chexbert_num_examples": float(reference_states.shape[0]),
        "ce_num_examples": float(reference_states.shape[0]),
    }
    metrics.update({f"chexbert_14_{key}": value for key, value in all14.items()})
    metrics.update({f"chexbert_5_{key}": value for key, value in top5.items()})

    # Report-level reliability metrics used in the paper.  These are computed
    # only from generated/reference CheXbert states and are deliberately kept
    # separate from planner-side No Finding conflicts.
    reference_abnormal = positive_targets[:, :13]
    generated_abnormal = positive_outputs[:, :13]
    reference_positive_count = float(reference_abnormal.sum())
    generated_positive_count = float(generated_abnormal.sum())
    supported_generated_count = float((reference_abnormal & generated_abnormal).sum())
    omitted_count = float((reference_abnormal & ~generated_abnormal).sum())
    reference_abnormal_entries = reference_abnormal.any(axis=1)
    # Table 3 restricts finding precision to reference-abnormal entries.
    # Preserve the all-entry generated count above for existing diagnostics.
    precision_generated_count = float(
        generated_abnormal[reference_abnormal_entries].sum()
    )
    generated_no_finding = positive_outputs[:, 13]
    report_nf_conflict_count = float(
        (reference_abnormal_entries & generated_no_finding).sum()
    )
    report_nf_denominator = float(reference_abnormal_entries.sum())
    metrics.update(
        {
            "report_reference_positive_count": reference_positive_count,
            "report_generated_positive_count": generated_positive_count,
            "report_supported_generated_count": supported_generated_count,
            "report_omitted_count": omitted_count,
            "report_omission": float(
                _safe_ratio(omitted_count, reference_positive_count)
            ),
            "report_finding_precision": float(
                _safe_ratio(supported_generated_count, precision_generated_count)
            ),
            "report_reference_abnormal_entries": report_nf_denominator,
            "report_nf_conflict_count": report_nf_conflict_count,
            "report_nf_c": float(
                _safe_ratio(report_nf_conflict_count, report_nf_denominator)
            ),
        }
    )
    for index, condition in enumerate(CHEXBERT_CONDITIONS):
        target = positive_targets[:, index]
        output = positive_outputs[:, index]
        tp = float((target & output).sum())
        fp = float((~target & output).sum())
        fn = float((target & ~output).sum())
        metrics[f"chexbert_condition_{condition}_support"] = float(target.sum())
        metrics[f"chexbert_condition_{condition}_predicted"] = float(output.sum())
        metrics[f"chexbert_condition_{condition}_precision"] = float(
            _safe_ratio(tp, tp + fp)
        )
        metrics[f"chexbert_condition_{condition}_recall"] = float(
            _safe_ratio(tp, tp + fn)
        )
        metrics[f"chexbert_condition_{condition}_f1"] = float(
            _safe_ratio(2 * tp, 2 * tp + fp + fn)
        )

    # Backward-compatible published-protocol fields use example averaging.
    metrics.update(
        {
            "ce_precision": all14["example_precision"],
            "ce_recall": all14["example_recall"],
            "ce_f1": all14["example_f1"],
            "ce_example_precision": all14["example_precision"],
            "ce_example_recall": all14["example_recall"],
            "ce_example_f1": all14["example_f1"],
            "chexbert_14_example_precision": all14["example_precision"],
            "chexbert_14_example_recall": all14["example_recall"],
            "chexbert_14_example_f1": all14["example_f1"],
            "ce_micro_precision": all14["micro_precision"],
            "ce_micro_recall": all14["micro_recall"],
            "ce_micro_f1": all14["micro_f1"],
            "ce_macro_precision": all14["macro_precision"],
            "ce_macro_recall": all14["macro_recall"],
            "ce_macro_f1": all14["macro_f1"],
        }
    )
    return metrics
