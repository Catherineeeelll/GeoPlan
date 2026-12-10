"""Numerically stable Lorentz operations executed in float32 islands."""

from __future__ import annotations

import torch


def _curvature(value: float | torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=ref.device, dtype=ref.dtype).clamp_min(1e-6)
    return torch.tensor(float(value), device=ref.device, dtype=ref.dtype).clamp_min(1e-6)


def minkowski_inner(x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    product = -x[..., :1] * y[..., :1]
    product = product + (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)
    return product if keepdim else product.squeeze(-1)


def expmap0(
    tangent: torch.Tensor,
    curvature: float | torch.Tensor = 1.0,
    max_norm: float = 8.0,
) -> torch.Tensor:
    tangent = tangent.float()
    c = _curvature(curvature, tangent)
    sqrt_c = torch.sqrt(c)
    norm = torch.norm(tangent, dim=-1, keepdim=True).clamp_min(1e-8)
    tangent = tangent * torch.clamp(max_norm / norm, max=1.0)
    norm = torch.norm(tangent, dim=-1, keepdim=True).clamp_min(1e-8)
    scaled = sqrt_c * norm
    time = torch.cosh(scaled) / sqrt_c
    space = torch.sinh(scaled) * tangent / (sqrt_c * norm)
    return torch.cat([time, space], dim=-1)


def logmap0(point: torch.Tensor, curvature: float | torch.Tensor = 1.0) -> torch.Tensor:
    with torch.autocast(device_type=point.device.type, enabled=False):
        point = point.float()
        c = _curvature(curvature, point)
        space = point[..., 1:]
        norm = torch.norm(space, dim=-1, keepdim=True).clamp_min(1e-8)
        scaled = torch.sqrt(c) * norm
        # On the hyperboloid, asinh(sqrt(c) * ||space||) equals acosh(sqrt(c) * time).
        # This ratio tends to one at the origin without rounding time to one.
        return space * (torch.asinh(scaled) / scaled)


def project(point: torch.Tensor, curvature: float | torch.Tensor = 1.0) -> torch.Tensor:
    point = point.float()
    c = _curvature(curvature, point)
    space = point[..., 1:]
    time = torch.sqrt((1.0 / c) + (space * space).sum(dim=-1, keepdim=True))
    return torch.cat([time, space], dim=-1)


def pairwise_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    curvature: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    # A float32 input alone does not stop autocast from lowering matmul precision.
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, y = x.float(), y.float()
        c = _curvature(curvature, x)
        inner = -x[..., :1] @ y[..., :1].transpose(-1, -2)
        inner = inner + x[..., 1:] @ y[..., 1:].transpose(-1, -2)
        return torch.acosh((-c * inner).clamp_min(1.0 + 1e-6)) / torch.sqrt(c)


def radius(point: torch.Tensor, curvature: float | torch.Tensor = 1.0) -> torch.Tensor:
    with torch.autocast(device_type=point.device.type, enabled=False):
        point = point.float()
        c = _curvature(curvature, point)
        norm = torch.norm(point[..., 1:], dim=-1)
        return torch.asinh(torch.sqrt(c) * norm) / torch.sqrt(c)


def normalized_centroid(
    points: torch.Tensor,
    weights: torch.Tensor,
    curvature: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    points, weights = points.float(), weights.float()
    if points.shape[:-1] != weights.shape:
        raise ValueError(f"Centroid shape mismatch: {points.shape} and {weights.shape}")
    c = _curvature(curvature, points)
    weights = weights.clamp_min(0)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    mean = (points * weights.unsqueeze(-1)).sum(dim=-2)
    norm = (-minkowski_inner(mean, mean, keepdim=True)).clamp_min(1e-8)
    return project(mean / torch.sqrt(c * norm), c)


def manifold_error(point: torch.Tensor, curvature: float | torch.Tensor = 1.0) -> torch.Tensor:
    point = point.float()
    c = _curvature(curvature, point)
    return (minkowski_inner(point, point) + 1.0 / c).abs()

