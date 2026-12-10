"""Optional F1-RadGraph evaluation using the official Stanford-AIMI package."""

from __future__ import annotations

from collections.abc import Sequence


def compute_radgraph_metrics(
    references: list[str],
    predictions: list[str],
    model_type: str = "radgraph-xl",
) -> dict[str, float]:
    if len(references) != len(predictions):
        raise ValueError("Reference and prediction counts differ")
    if not references:
        raise ValueError("F1-RadGraph requires at least one report")
    try:
        from radgraph import F1RadGraph
    except ImportError as exc:
        raise ImportError(
            "F1-RadGraph is optional and must be installed in the separate "
            "geoplan-clinical environment; see docs/CLINICAL_EVALUATION.md"
        ) from exc

    scorer = F1RadGraph(reward_level="all", model_type=model_type)
    mean_reward, _, _, _ = scorer(hyps=predictions, refs=references)
    if not isinstance(mean_reward, Sequence) or len(mean_reward) != 3:
        raise RuntimeError(
            "Unexpected F1RadGraph output; expected (RG_E, RG_ER, RG_bar_ER)"
        )
    rg_e, rg_er, rg_bar_er = (float(value) for value in mean_reward)
    return {
        "radgraph_entity_f1": rg_e,
        "radgraph_entity_relation_f1": rg_er,
        "radgraph_complete_f1": rg_bar_er,
        # RG_ER is the registered RadGraph evaluation variant.
        "radgraph_f1": rg_er,
    }
