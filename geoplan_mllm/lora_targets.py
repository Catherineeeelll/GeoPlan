"""Torch-free LoRA target contract helpers."""

from __future__ import annotations


LORA_TARGET_PRESETS = {
    "qv": ("q_proj", "v_proj"),
    "qkvo": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "qkvo_mlp": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
}


def resolve_lora_targets(
    targets: str | tuple[str, ...] | list[str],
) -> tuple[str, ...]:
    """Resolve a compact execution-adapter preset or explicit module names."""

    if isinstance(targets, str):
        key = targets.strip().lower()
        if key in LORA_TARGET_PRESETS:
            return LORA_TARGET_PRESETS[key]
        if "," in targets:
            resolved = tuple(part.strip() for part in targets.split(",") if part.strip())
            if resolved:
                return resolved
        raise ValueError(
            f"Unsupported EXECUTION_LORA_TARGETS='{targets}'. "
            f"Choose one of {tuple(LORA_TARGET_PRESETS)} or comma-separated module names."
        )
    resolved = tuple(str(target).strip() for target in targets if str(target).strip())
    if not resolved:
        raise ValueError("LoRA target list cannot be empty")
    return resolved

