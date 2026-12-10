"""Report and clinical-plan evaluation utilities."""

__all__ = [
    "NLG_PROTOCOL",
    "compute_nlg_metrics",
    "compute_plan_metrics",
    "normalize_nlg_text",
]


def __getattr__(name):
    if name in __all__:
        from .metrics import (
            NLG_PROTOCOL,
            compute_nlg_metrics,
            compute_plan_metrics,
            normalize_nlg_text,
        )

        return {
            "compute_nlg_metrics": compute_nlg_metrics,
            "compute_plan_metrics": compute_plan_metrics,
            "normalize_nlg_text": normalize_nlg_text,
            "NLG_PROTOCOL": NLG_PROTOCOL,
        }[name]
    raise AttributeError(name)
