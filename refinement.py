"""Crack-aware refinement of a predicted two-component displacement field."""

from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stable_cod_band_detector import detect_stable_cod_crack_np

DENOISE_ITERS = 450
DENOISE_BATCH_SIZE = 2 ** 16
DENOISE_LR = 2e-2
DENOISE_DATA_WEIGHT = 1.0
DENOISE_SMOOTH_WEIGHT = 0.5
DENOISE_NOISE_WEIGHT = 1.5
DENOISE_NEIGHBOR_RADIUS_PX = 1
DENOISE_FRACTURE_JUMP_THRESHOLD_PX = 0.18
DENOISE_MULTI_SCALE_RADII_PX = (1, 2, 4, 8)
DENOISE_STRUCTURE_RADIUS_PX = 5
DENOISE_DIRECTION_COHERENCE_MIN = 0.60
DENOISE_FRACTURE_CONFIDENCE_POWER = 0.80
DENOISE_FRACTURE_NOISE_SUPPRESSION_POWER = 2.0
DENOISE_CHARBONNIER_EPS = 1e-3
DENOISE_STRUCTURED_NOISE_SUPPRESSION_POWER = 2.0


def fit_rigid_body_motion(
    u_field: np.ndarray,
    v_field: np.ndarray,
    valid_mask: np.ndarray,
) -> dict:
    """
    Fit in-plane translation plus small rigid rotation:
        u_rb = tx - theta * (y - y0)
        v_rb = ty + theta * (x - x0)
    """
    finite_mask = valid_mask & np.isfinite(u_field) & np.isfinite(v_field)
    if np.count_nonzero(finite_mask) < 3:
        raise ValueError("Not enough valid points to fit rigid-body motion.")

    yy, xx = np.nonzero(finite_mask)
    u = u_field[finite_mask].astype(np.float64)
    v = v_field[finite_mask].astype(np.float64)
    x = xx.astype(np.float64)
    y = yy.astype(np.float64)

    x0 = float(np.mean(x))
    y0 = float(np.mean(y))
    xc = x - x0
    yc = y - y0

    tx = float(np.mean(u))
    ty = float(np.mean(v))
    denom = float(np.sum(xc * xc + yc * yc))
    theta = 0.0
    if denom > 1e-12:
        theta = float(np.sum(xc * (v - ty) - yc * (u - tx)) / denom)

    return {
        "mode": "translation_rotation",
        "tx": tx,
        "ty": ty,
        "theta_rad": theta,
        "theta_deg": float(theta * 180.0 / np.pi),
        "x0": x0,
        "y0": y0,
        "fit_points": int(np.count_nonzero(finite_mask)),
    }


def rigid_body_field(shape: Tuple[int, int], params: dict) -> Tuple[np.ndarray, np.ndarray]:
    H, W = shape
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    tx = float(params.get("tx", 0.0))
    ty = float(params.get("ty", 0.0))
    theta = float(params.get("theta_rad", 0.0))
    x0 = float(params.get("x0", 0.0))
    y0 = float(params.get("y0", 0.0))
    u_rb = tx - theta * (yy - y0)
    v_rb = ty + theta * (xx - x0)
    return u_rb, v_rb


def tensor_from_uv_fields(
    u_field: np.ndarray,
    v_field: np.ndarray,
    reference_tensor: torch.Tensor,
) -> torch.Tensor:
    uv_numpy = np.stack([u_field.reshape(-1), v_field.reshape(-1)], axis=1)
    uv_numpy = np.nan_to_num(uv_numpy, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(uv_numpy).to(
        device=reference_tensor.device,
        dtype=torch.float32,
    )


def denoise_charbonnier(x, eps):
    return torch.sqrt(x * x + eps * eps) - eps


def shifted_flat_indices(center_indices, shifts, W, H):
    x = center_indices % W
    y = torch.div(center_indices, W, rounding_mode="floor")
    nx = x[:, None] + shifts[None, :, 0]
    ny = y[:, None] + shifts[None, :, 1]
    in_image = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
    nx = nx.clamp(0, W - 1)
    ny = ny.clamp(0, H - 1)
    return (ny * W + nx).long(), in_image


def denoise_jump_score(delta, adaptive_jump_threshold):
    threshold = torch.as_tensor(
        adaptive_jump_threshold,
        device=delta.device,
        dtype=delta.dtype,
    )
    width = torch.clamp(threshold * 0.30, min=1e-6)
    return torch.sigmoid((delta - threshold) / width)


def estimate_adaptive_jump_threshold(uv_raw_snapshot, valid_indices, shifts, valid_mask_flat, W, H):
    with torch.no_grad():
        neighbor_indices, in_image = shifted_flat_indices(valid_indices, shifts, W, H)
        uv_center_raw = uv_raw_snapshot[valid_indices].detach()
        uv_neighbor_raw = uv_raw_snapshot[neighbor_indices].detach()
        raw_neighbor_delta = torch.linalg.vector_norm(
            uv_neighbor_raw - uv_center_raw[:, None, :],
            dim=2,
        )
        neighbor_valid = valid_mask_flat[neighbor_indices] & in_image
        delta = raw_neighbor_delta[neighbor_valid].float()
        delta = delta[torch.isfinite(delta)]
        if delta.numel() == 0:
            return torch.tensor(
                DENOISE_FRACTURE_JUMP_THRESHOLD_PX,
                device=uv_raw_snapshot.device,
                dtype=uv_raw_snapshot.dtype,
            )
        median = torch.quantile(delta, 0.50)
        mad = torch.quantile(torch.abs(delta - median), 0.50)
        robust_sigma = 1.4826 * mad
        percentile_gate = torch.quantile(delta, 0.85)
        threshold = torch.maximum(median + 2.5 * robust_sigma, percentile_gate)
        threshold = torch.clamp(threshold, min=float(DENOISE_FRACTURE_JUMP_THRESHOLD_PX))
        return threshold.to(device=uv_raw_snapshot.device, dtype=uv_raw_snapshot.dtype)


def compute_fracture_noise_confidence(
    uv_raw_snapshot,
    reg_indices,
    shifts,
    valid_mask_flat,
    W,
    H,
    adaptive_jump_threshold,
):
    neighbor_indices, in_image = shifted_flat_indices(reg_indices, shifts, W, H)
    uv_center_raw = uv_raw_snapshot[reg_indices].detach()
    uv_neighbor_raw = uv_raw_snapshot[neighbor_indices].detach()
    raw_neighbor_jump = uv_neighbor_raw - uv_center_raw[:, None, :]
    raw_neighbor_delta = torch.linalg.vector_norm(raw_neighbor_jump, dim=2)
    neighbor_valid_float = (valid_mask_flat[neighbor_indices] & in_image).to(
        dtype=uv_raw_snapshot.dtype
    )

    primary_jump = denoise_jump_score(raw_neighbor_delta, adaptive_jump_threshold) * neighbor_valid_float
    direction_shifts = shifts.sign()
    scale_terms = []
    for scale_radius in DENOISE_MULTI_SCALE_RADII_PX:
        scaled_shifts = direction_shifts * int(scale_radius)
        scale_indices, scale_in_image = shifted_flat_indices(reg_indices, scaled_shifts, W, H)
        scale_delta = torch.linalg.vector_norm(
            uv_raw_snapshot[scale_indices].detach() - uv_center_raw[:, None, :],
            dim=2,
        )
        scale_valid = (valid_mask_flat[scale_indices] & scale_in_image).to(
            dtype=uv_raw_snapshot.dtype
        )
        scale_terms.append(denoise_jump_score(scale_delta, adaptive_jump_threshold) * scale_valid)
    multi_scale_jump = torch.stack(scale_terms, dim=0).max(dim=0).values

    continuity_terms = []
    coherence_terms = []
    tangent_radius = int(DENOISE_STRUCTURE_RADIUS_PX)
    for direction_index in range(shifts.shape[0]):
        direction = shifts[direction_index: direction_index + 1]
        if int(direction[0, 0].item()) != 0:
            tangent = torch.tensor(
                [[0, tangent_radius], [0, -tangent_radius]],
                device=shifts.device,
                dtype=torch.long,
            )
        else:
            tangent = torch.tensor(
                [[tangent_radius, 0], [-tangent_radius, 0]],
                device=shifts.device,
                dtype=torch.long,
            )

        tangent_center_indices, tangent_center_in_image = shifted_flat_indices(
            reg_indices,
            tangent,
            W,
            H,
        )
        tangent_scores = []
        tangent_jumps = []
        for scale_radius in DENOISE_MULTI_SCALE_RADII_PX:
            scaled_direction = direction * int(scale_radius)
            tangent_neighbor_indices, tangent_neighbor_in_image = shifted_flat_indices(
                tangent_center_indices.reshape(-1),
                scaled_direction,
                W,
                H,
            )
            tangent_neighbor_indices = tangent_neighbor_indices.view(reg_indices.shape[0], tangent.shape[0])
            tangent_neighbor_in_image = tangent_neighbor_in_image.view(reg_indices.shape[0], tangent.shape[0])
            tangent_jump_at_scale = (
                uv_raw_snapshot[tangent_neighbor_indices].detach()
                - uv_raw_snapshot[tangent_center_indices].detach()
            )
            tangent_delta = torch.linalg.vector_norm(tangent_jump_at_scale, dim=2)
            tangent_valid = (
                valid_mask_flat[tangent_center_indices]
                & valid_mask_flat[tangent_neighbor_indices]
                & tangent_center_in_image
                & tangent_neighbor_in_image
            ).to(dtype=uv_raw_snapshot.dtype)
            tangent_scores.append(
                denoise_jump_score(tangent_delta, adaptive_jump_threshold) * tangent_valid
            )
            tangent_jumps.append(tangent_jump_at_scale)

        tangent_score_stack = torch.stack(tangent_scores, dim=0)
        best_scale_indices = tangent_score_stack.mean(dim=2).argmax(dim=0)
        tangent_score = tangent_score_stack.max(dim=0).values
        tangent_jump = torch.stack(tangent_jumps, dim=0)[
            best_scale_indices,
            torch.arange(reg_indices.shape[0], device=reg_indices.device),
        ]

        primary_direction_jump = raw_neighbor_jump[:, direction_index, :].detach()
        primary_norm = torch.linalg.vector_norm(
            primary_direction_jump,
            dim=1,
            keepdim=True,
        ).clamp(min=1e-6)
        tangent_norm = torch.linalg.vector_norm(tangent_jump, dim=2).clamp(min=1e-6)
        direction_coherence_raw = (
            (tangent_jump * primary_direction_jump[:, None, :]).sum(dim=2)
            / (primary_norm * tangent_norm)
        ).clamp(min=0.0, max=1.0)
        support_sum = tangent_score.sum(dim=1).clamp(min=1e-6)
        direction_coherence = (direction_coherence_raw * tangent_score).sum(dim=1) / support_sum
        continuity_support = tangent_score.mean(dim=1)
        continuity_terms.append(continuity_support)
        coherence_terms.append(direction_coherence)

    continuity_support = torch.stack(continuity_terms, dim=1)
    direction_coherence = torch.stack(coherence_terms, dim=1)
    coherence_gate = torch.sigmoid(
        (direction_coherence - DENOISE_DIRECTION_COHERENCE_MIN) / 0.08
    )
    line_support = torch.sqrt((multi_scale_jump * continuity_support).clamp(min=0.0))
    soft_coherence = 0.35 + 0.65 * coherence_gate
    fracture_confidence = (
        multi_scale_jump
        * line_support
        * soft_coherence
        * neighbor_valid_float
    ).clamp(0.0, 1.0)
    fracture_confidence = fracture_confidence.pow(DENOISE_FRACTURE_CONFIDENCE_POWER)
    jump_confidence = torch.maximum(primary_jump, multi_scale_jump)
    structured_support = (line_support * soft_coherence).amax(dim=1, keepdim=True)
    isolated_gate = (1.0 - structured_support).clamp(0.0, 1.0).pow(
        DENOISE_STRUCTURED_NOISE_SUPPRESSION_POWER
    )
    noise_gate = (1.0 - fracture_confidence).pow(DENOISE_FRACTURE_NOISE_SUPPRESSION_POWER)
    noise_confidence = (jump_confidence * isolated_gate * noise_gate).clamp(0.0, 1.0)
    return neighbor_indices, neighbor_valid_float, noise_confidence


def refine(raw, mask, valid_indices, valid_mask_flat, sequence=False):
    """Refine residual motion, then restore rigid translation and rotation."""
    H, W = mask.shape
    device = raw.device
    field = raw.detach().cpu().numpy().reshape(H, W, 2)
    u, v = field[..., 0], field[..., 1]
    motion = fit_rigid_body_motion(u, v, mask)
    gu, gv = rigid_body_field(mask.shape, motion)
    uv_raw_snapshot = tensor_from_uv_fields(u - gu, v - gv, raw)
    radius = int(DENOISE_NEIGHBOR_RADIUS_PX)
    shifts = torch.tensor(
        [[radius, 0], [-radius, 0], [0, radius], [0, -radius]],
        device=device,
        dtype=torch.long,
    )
    adaptive_jump_threshold = estimate_adaptive_jump_threshold(
        uv_raw_snapshot,
        valid_indices,
        shifts,
        valid_mask_flat,
        W,
        H,
    )

    residual = uv_raw_snapshot.view(H, W, 2).cpu().numpy()
    settings = dict(
        min_cod_magnitude_px=1.0, weak_score_threshold=0.10,
        band_local_peak_fraction=0.10,
    )
    if sequence:
        settings.update(
            min_segment_aspect_ratio=8.0,
            confirmation_cod_magnitude_px=2.0, band_max_half_width_px=20,
            band_baseline_multiplier=1.5, angle_tolerance_deg=15.0,
        )
    detection = detect_stable_cod_crack_np(
        residual[..., 0], residual[..., 1], mask, **settings
    )
    band = torch.from_numpy(detection.band).to(device, torch.float32).flatten()
    uv_denoised = nn.Parameter(uv_raw_snapshot.clone().float())
    optimizer = torch.optim.Adam([uv_denoised], lr=DENOISE_LR)
    valid_count = int(valid_indices.numel())
    batch_size = min(max(int(DENOISE_BATCH_SIZE), 1024), valid_count)
    for step in range(1, DENOISE_ITERS + 1):
        optimizer.zero_grad(set_to_none=True)
        if valid_count > batch_size:
            rand_idx = torch.randint(0, valid_count, (batch_size,), device=device)
            reg_indices = valid_indices[rand_idx]
        else:
            reg_indices = valid_indices

        with torch.no_grad():
            neighbor_indices, neighbor_valid_float, noise_confidence = (
                compute_fracture_noise_confidence(
                    uv_raw_snapshot,
                    reg_indices,
                    shifts,
                    valid_mask_flat,
                    W,
                    H,
                    adaptive_jump_threshold,
                )
            )
            global_pair_confidence = torch.maximum(
                band[reg_indices][:, None],
                band[neighbor_indices],
            )
            fracture_confidence = global_pair_confidence.clamp(0.0, 1.0)
            global_noise_gate = (1.0 - global_pair_confidence).pow(
                DENOISE_FRACTURE_NOISE_SUPPRESSION_POWER
            )
            noise_confidence = (noise_confidence * global_noise_gate).clamp(0.0, 1.0)

        uv_center = uv_denoised[reg_indices]
        uv_neighbor = uv_denoised[neighbor_indices]
        uv_center_raw = uv_raw_snapshot[reg_indices]

        loss_data = DENOISE_DATA_WEIGHT * F.smooth_l1_loss(
            uv_center,
            uv_center_raw,
            beta=0.03,
        )
        same_side_weight = 1.0 - fracture_confidence
        same_side_weight = same_side_weight * neighbor_valid_float
        smooth_delta = torch.linalg.vector_norm(
            uv_neighbor - uv_center[:, None, :],
            dim=2,
        ) / max(float(radius), 1.0)
        smooth_penalty = denoise_charbonnier(smooth_delta, DENOISE_CHARBONNIER_EPS)
        smooth_denom = same_side_weight.sum().clamp(min=1.0)
        loss_smooth = DENOISE_SMOOTH_WEIGHT * (same_side_weight * smooth_penalty).sum() / smooth_denom

        noise_weight = noise_confidence
        noise_weight = noise_weight * neighbor_valid_float
        noise_denom = noise_weight.sum().clamp(min=1.0)
        loss_noise = DENOISE_NOISE_WEIGHT * (noise_weight * smooth_penalty).sum() / noise_denom
        loss = loss_data + loss_smooth + loss_noise

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite refinement loss at step {step}")
        loss.backward()
        optimizer.step()

    refined = uv_denoised.detach().cpu().numpy().reshape(H, W, 2)
    return (refined[..., 0] + gu).astype(np.float32), (refined[..., 1] + gv).astype(np.float32)
