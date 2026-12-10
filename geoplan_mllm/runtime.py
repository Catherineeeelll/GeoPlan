"""Runtime construction for the independent grounded lineage."""

from __future__ import annotations

import random
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler, Subset

from .backends import GroundedGeoPlanLlavaRad, LlavaRadBackend
from .collator import LlavaRadCollator, LlavaRadGenerationCollator
from .data import ExistingGeoPlanDataset
from .integrity import verify_official_llava_rad


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)


def capture_rng_state() -> dict[str, Any]:
    """Capture every main-process RNG needed for an exact stage resume."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = required.difference(state)
    if missing:
        raise ValueError(f"Resume RNG state is incomplete: {sorted(missing)}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_states = list(state["torch_cuda"])
    if torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError(
                "Resume CUDA RNG device count differs from the checkpoint"
            )
        torch.cuda.set_rng_state_all(cuda_states)


class DeterministicEpochSampler(Sampler[int]):
    """Natural shuffled sampling whose cursor is derived from samples_seen.

    Unlike RandomSampler, resuming does not replay the beginning of the current
    epoch.  The epoch permutation is a pure function of (seed, epoch), so worker
    prefetch cannot silently advance the persisted cursor.
    """

    schema = "geoplan_deterministic_epoch_sampler_v1"

    def __init__(self, data_source, *, seed: int) -> None:
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 0
        self.offset = 0

    def set_samples_seen(self, samples_seen: int) -> None:
        size = len(self.data_source)
        if size < 1:
            raise ValueError("Training dataset is empty")
        if samples_seen < 0:
            raise ValueError("samples_seen must be non-negative")
        self.epoch, self.offset = divmod(int(samples_seen), size)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        permutation = torch.randperm(
            len(self.data_source), generator=generator
        ).tolist()
        return iter(permutation[self.offset :])

    def __len__(self) -> int:
        return len(self.data_source) - self.offset


def build_model(
    config: dict[str, Any],
    *,
    load_4bit: bool = False,
    device: str = "cuda",
) -> GroundedGeoPlanLlavaRad:
    model_config = config["model"]
    audit = verify_official_llava_rad(model_config["source_root"])
    if not audit["untouched"]:
        raise RuntimeError(
            f"Official LLaVA-Rad source mismatch: {audit['failures']}"
        )
    backend = LlavaRadBackend(
        source_root=model_config["source_root"],
        model_path=model_config["backend_path"],
        model_base_path=model_config["backend_base_path"],
        biomedbert_path=model_config.get("biomedbert_path"),
        device=device,
        load_4bit=load_4bit,
    )
    return GroundedGeoPlanLlavaRad(
        backend,
        evidence_dimension=int(model_config.get("evidence_dimension", 512)),
        plan_dimension=int(model_config.get("plan_dimension", 128)),
        anatomy_attention_heads=int(
            model_config.get("anatomy_attention_heads", 8)
        ),
        anatomy_attention_dropout=float(
            model_config.get("anatomy_attention_dropout", 0.0)
        ),
        curvature=float(model_config.get("curvature", 1.0)),
        radial_margin=float(model_config.get("radial_margin", 0.2)),
        parent_margin=float(model_config.get("parent_margin", 0.2)),
        language_lora_rank=int(model_config.get("language_lora_rank", 8)),
        language_lora_alpha=float(model_config.get("language_lora_alpha", 16.0)),
        language_lora_dropout=float(
            model_config.get("language_lora_dropout", 0.05)
        ),
        language_lora_targets=model_config.get(
            "language_lora_targets", ("q_proj", "v_proj")
        ),
        executor_rank=int(model_config.get("executor_rank", 4)),
        executor_alpha=float(model_config.get("executor_alpha", 8.0)),
        executor_dropout=float(model_config.get("executor_dropout", 0.0)),
        executor_last_n_layers=int(
            model_config.get("executor_last_n_layers", 8)
        ),
        executor_targets=model_config.get(
            "executor_targets", ("q_proj", "v_proj")
        ),
        executor_max_composed_norm=float(
            model_config.get("executor_max_composed_norm", 1.0)
        ),
        language_gradient_checkpointing=bool(
            config.get("training", {}).get("gradient_checkpointing", True)
        ),
        planner_loss_weights=config.get("planner_loss", {}),
    )


def build_dataset(
    config: dict[str, Any],
    model: GroundedGeoPlanLlavaRad,
    split: str,
) -> ExistingGeoPlanDataset:
    data = config["data"]
    return ExistingGeoPlanDataset(
        annotation_path=data.get("annotations", data["annotation"]),
        image_root=data["image_root"],
        split=split,
        image_processor=model.backend.image_processor,
        max_report_words=int(data.get("max_report_tokens", 100)),
        report_normalization=data.get(
            "report_normalization", "promptmrg_mimic_clean_report_v1"
        ),
        label_mapping=data.get("label_mapping", "promptmrg_first14_explicit_v1"),
    )


def _collator(
    config: dict[str, Any],
    model: GroundedGeoPlanLlavaRad,
    *,
    generation: bool,
):
    data = config["data"]
    cls = LlavaRadGenerationCollator if generation else LlavaRadCollator
    return cls(
        source_root=config["model"]["source_root"],
        tokenizer=model.backend.tokenizer,
        instruction=data["instruction"],
        max_length=int(data.get("max_input_tokens", 512)),
        include_clinical_context=False,
    )


def build_loader(
    config: dict[str, Any],
    model: GroundedGeoPlanLlavaRad,
    split: str,
    *,
    batch_size: int,
    shuffle: bool,
    generation: bool = False,
    indices: list[int] | None = None,
    allow_test: bool = False,
) -> DataLoader:
    if split.lower() == "test" and not allow_test:
        raise ValueError("Test split is locked and unavailable to development")
    if config.get("training", {}).get("sampling", "natural") != "natural":
        raise ValueError("Stage A/B/C requires the natural sample distribution")
    dataset = build_dataset(config, model, split)
    if indices is not None:
        if len(indices) != len(set(indices)):
            raise ValueError("Evaluation indices contain duplicates")
        if any(index < 0 or index >= len(dataset) for index in indices):
            raise ValueError("Evaluation index lies outside the configured split")
        dataset = Subset(dataset, indices)
    sampler = None
    if shuffle:
        sampler = DeterministicEpochSampler(
            dataset,
            seed=int(config["experiment"]["seed"]),
        )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        sampler=sampler,
        num_workers=int(config["training"].get("num_workers", 4)),
        pin_memory=True,
        collate_fn=_collator(config, model, generation=generation),
    )


def locked_evaluation_indices(config: dict[str, Any], split: str) -> list[int]:
    protocol = config.get("protocol", {})
    if not bool(protocol.get("locked", False)):
        raise ValueError("Formal evaluation requires protocol.locked=true")
    split = str(split).lower()
    if split not in {"val", "test"}:
        raise ValueError("Locked evaluation indices are available only for val/test")
    manifest_value = protocol.get("manifests", {}).get(split)
    if not manifest_value:
        raise ValueError(f"Locked {split} manifest is not registered")
    manifest = Path(str(manifest_value))
    if not manifest.is_absolute():
        manifest = Path(config["project_root"]) / manifest
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if str(payload.get("split", "")).lower() != split:
        raise ValueError(f"Locked manifest split does not match {split}")
    if payload.get("sample_unit") != protocol.get("sample_unit"):
        raise ValueError("Locked manifest sample_unit differs from protocol")
    indices = payload.get("indices")
    if not isinstance(indices, list) or not indices:
        raise ValueError(f"Locked {split} manifest has no indices")
    normalized = [int(index) for index in indices]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"Locked {split} manifest contains duplicate indices")
    expected = protocol.get("expected_usable_samples", {}).get(split)
    if expected is not None and len(normalized) != int(expected):
        raise ValueError(
            f"Locked {split} manifest contains {len(normalized)} indices; "
            f"expected {int(expected)}"
        )
    return normalized


def locked_validation_indices(config: dict[str, Any]) -> list[int]:
    return locked_evaluation_indices(config, "val")


def move_batch(batch: dict[str, Any], device: str = "cuda") -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def trainable_parameter_summary(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def ensure_output_dir(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
