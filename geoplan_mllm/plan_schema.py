"""Canonical global, clinical-group, and observation plan schema."""

from __future__ import annotations

import torch


STATE_BLANK = 0
STATE_POSITIVE = 1
STATE_NEGATIVE = 2
STATE_UNCERTAIN = 3

GLOBAL_NORMAL = 0
GLOBAL_ABNORMAL = 1
GLOBAL_UNCERTAIN = 2

GROUP_INACTIVE = 0
GROUP_ACTIVE = 1
GROUP_UNCERTAIN = 2

CHEXPERT_LABELS = (
    "ENLARGED_CARDIOMEDIASTINUM",
    "CARDIOMEGALY",
    "LUNG_OPACITY",
    "LUNG_LESION",
    "EDEMA",
    "CONSOLIDATION",
    "PNEUMONIA",
    "ATELECTASIS",
    "PNEUMOTHORAX",
    "PLEURAL_EFFUSION",
    "PLEURAL_OTHER",
    "FRACTURE",
    "SUPPORT_DEVICES",
    "NO_FINDING",
)
NO_FINDING_INDEX = CHEXPERT_LABELS.index("NO_FINDING")

CLINICAL_GROUPS = {
    "CARDIOMEDIASTINAL": (0, 1),
    "PULMONARY": (2, 3, 4, 5, 6, 7),
    "PLEURAL": (8, 9, 10),
    "MUSCULOSKELETAL": (11,),
    "DEVICES": (12,),
}
GROUP_NAMES = tuple(CLINICAL_GROUPS)
CONCEPT_OBSERVATIONS = tuple(range(13))
# Planner No Finding compatibility concerns pathology, while devices remain
# executable observations with their existing global/group targets.
PATHOLOGY_INDICES = tuple(
    index for index in CONCEPT_OBSERVATIONS
    if CHEXPERT_LABELS[index] != "SUPPORT_DEVICES"
)
PATHOLOGY_GROUP_INDICES = tuple(
    index for index, name in enumerate(GROUP_NAMES) if name != "DEVICES"
)


def observation_tensor(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim == 1:
        labels = labels.unsqueeze(0)
    if labels.ndim != 2:
        raise ValueError(f"Expected [B, N] labels, got {tuple(labels.shape)}")
    if labels.size(1) != len(CHEXPERT_LABELS):
        raise ValueError(
            f"Expected exactly {len(CHEXPERT_LABELS)} canonical labels, "
            f"got {labels.size(1)}. Apply an explicit dataset label mapping first."
        )
    labels = labels.long()
    if bool(((labels < STATE_BLANK) | (labels > STATE_UNCERTAIN)).any()):
        raise ValueError("Canonical labels must use only states 0, 1, 2, 3")
    return labels


def global_targets_from_labels(labels: torch.Tensor) -> torch.Tensor:
    labels = observation_tensor(labels)
    # Every positive reportable observation, including Support Devices, makes
    # the examination globally non-normal. No Finding is the only excluded
    # label and has its own explicit state.
    clinical = labels[:, :NO_FINDING_INDEX]
    positive = (clinical == STATE_POSITIVE).any(dim=1)
    uncertain = (clinical == STATE_UNCERTAIN).any(dim=1)
    targets = labels.new_full((labels.size(0),), GLOBAL_NORMAL)
    targets[positive] = GLOBAL_ABNORMAL
    targets[~positive & uncertain] = GLOBAL_UNCERTAIN
    return targets


def group_targets_from_labels(labels: torch.Tensor) -> torch.Tensor:
    labels = observation_tensor(labels)
    targets = []
    for indices in CLINICAL_GROUPS.values():
        children = labels[:, indices]
        positive = (children == STATE_POSITIVE).any(dim=1)
        uncertain = (children == STATE_UNCERTAIN).any(dim=1)
        state = labels.new_full((labels.size(0),), GROUP_INACTIVE)
        state[positive] = GROUP_ACTIVE
        state[~positive & uncertain] = GROUP_UNCERTAIN
        targets.append(state)
    return torch.stack(targets, dim=1)


def plan_states_from_labels(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observations = observation_tensor(labels)
    return (
        global_targets_from_labels(observations),
        group_targets_from_labels(observations),
        observations,
    )


def observation_parent_indices(device: torch.device | None = None) -> torch.Tensor:
    parents = [-1] * len(CONCEPT_OBSERVATIONS)
    for group_index, children in enumerate(CLINICAL_GROUPS.values()):
        for child in children:
            parents[child] = group_index
    result = torch.tensor(parents, dtype=torch.long, device=device)
    if bool((result < 0).any()):
        raise ValueError("Every non-normal observation needs exactly one parent")
    return result


def validate_schema() -> None:
    assigned = [index for values in CLINICAL_GROUPS.values() for index in values]
    if sorted(assigned) != list(CONCEPT_OBSERVATIONS):
        raise ValueError("Clinical groups must partition observations 0 through 12")
    if 8 not in CLINICAL_GROUPS["PLEURAL"]:
        raise ValueError("Pneumothorax must belong to the pleural group")
    if 13 in assigned:
        raise ValueError("No Finding must not be a concept-tree child")


validate_schema()
