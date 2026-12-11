"""Deterministic Fitzpatrick I-VI portrait and non-living target benchmark generator.

Produces reproducible synthetic portraits spanning all 6 Fitzpatrick skin phototypes
(5 portraits per type = 30 portraits) alongside silhouette-matched non-living
semantic targets (30 targets) for Phase 1 Aegis-Triad v5.1 Mathematical Sanity Gates.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray

from cloak.compositor import facial_stiffness_map

# Calibrated Fitzpatrick I-VI base sRGB skin reflectance triples
FITZPATRICK_PALETTES: dict[int, tuple[float, float, float]] = {
    1: (0.94, 0.84, 0.77),  # Type I: Very fair / ivory
    2: (0.88, 0.74, 0.64),  # Type II: Fair / peach
    3: (0.79, 0.63, 0.50),  # Type III: Medium / warm beige
    4: (0.67, 0.49, 0.36),  # Type IV: Olive / moderate brown
    5: (0.51, 0.35, 0.24),  # Type V: Dark brown
    6: (0.35, 0.23, 0.16),  # Type VI: Deeply pigmented dark brown
}

NONLIVING_CATEGORIES: tuple[str, ...] = (
    "marble_bust",
    "ceramic_vase",
    "stained_glass",
    "carved_oak",
    "brushed_bronze",
    "woven_tapestry",
)


@dataclass(frozen=True)
class SyntheticPortrait:
    """A deterministic synthetic portrait calibrated to a Fitzpatrick phototype."""

    index: int
    fitzpatrick_type: int  # 1..6
    variation: int  # 0..4
    srgb: NDArray[np.float64]  # (H, W, 3) in [0, 1]
    signed_distance: NDArray[np.float64]  # (H, W) in pixels (> 0 inside ROI)
    w_stiff: NDArray[np.float64]  # (H, W) in (0, 1]
    center_yx: tuple[float, float]
    radii_yx: tuple[float, float]


@dataclass(frozen=True)
class SyntheticTarget:
    """A deterministic silhouette-matched non-living semantic target T_sem."""

    index: int
    category: str
    variation: int
    srgb: NDArray[np.float64]  # (H, W, 3) in [0, 1]


def generate_fitzpatrick_portrait(
    fitzpatrick_type: int,
    variation: int = 0,
    *,
    size: int = 512,
    index: int = 0,
) -> SyntheticPortrait:
    """Generate a single deterministic synthetic portrait for Fitzpatrick I-VI."""
    if fitzpatrick_type not in FITZPATRICK_PALETTES:
        raise ValueError(f"fitzpatrick_type must be in 1..6, got {fitzpatrick_type}")
    if size < 64:
        raise ValueError(f"size must be >= 64, got {size}")

    rng = np.random.default_rng(1000 * fitzpatrick_type + 37 * variation + 17)
    h = w = size
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )

    # Slight natural pose/geometry variation per subject while guaranteeing >= 48px interior plateau & outer margin
    cy = h * (0.49 + rng.uniform(-0.025, 0.025))
    cx = w * (0.50 + rng.uniform(-0.025, 0.025))
    ry = h * (0.37 + rng.uniform(-0.02, 0.02))
    rx = w * (0.31 + rng.uniform(-0.02, 0.02))

    ny = (yy - cy) / ry
    nx = (xx - cx) / rx
    norm_r = np.hypot(ny, nx)
    mean_r = math.sqrt(ry * rx)
    sd = (1.0 - norm_r) * mean_r

    # Smooth studio background with subtle vignette
    bg_base = np.array(
        [rng.uniform(0.28, 0.52), rng.uniform(0.30, 0.54), rng.uniform(0.34, 0.58)],
        dtype=np.float64,
    )
    bg_grad = 0.90 + 0.10 * np.cos(math.pi * (xx / w - 0.5)) * np.cos(math.pi * (yy / h - 0.5))
    img = bg_base[None, None, :] * bg_grad[:, :, None]

    # Calibrated skin base + subtle undertone variation + directional 3D Lambertian shading
    base_skin = np.array(FITZPATRICK_PALETTES[fitzpatrick_type], dtype=np.float64)
    undertone = rng.uniform(-0.025, 0.025, size=3)
    skin_rgb = np.clip(base_skin + undertone, 0.12, 0.96)

    light_x = rng.uniform(-0.45, 0.45)
    light_y = rng.uniform(-0.35, -0.05)
    nz = np.sqrt(np.maximum(0.05, 1.0 - 0.75 * np.minimum(1.0, norm_r * norm_r)))
    lambert = np.clip(0.68 + 0.32 * (nz + 0.35 * (nx * light_x + ny * light_y)), 0.55, 1.08)

    # Subtle realistic skin frequency texture (pores / gentle micro-shading)
    tex = 1.0 + 0.015 * np.sin(2.0 * math.pi * 11.0 * xx / w + rng.uniform(0, 6.28)) * np.cos(
        2.0 * math.pi * 13.0 * yy / h + rng.uniform(0, 6.28)
    )
    face_color = np.clip(skin_rgb[None, None, :] * (lambert * tex)[:, :, None], 0.0, 1.0)

    # Soft head silhouette blend
    face_alpha = np.clip((1.02 - norm_r) * 28.0, 0.0, 1.0)
    img = img * (1.0 - face_alpha[:, :, None]) + face_color * face_alpha[:, :, None]

    # Facial features: eyebrows, eyes (sclera + iris), nose bridge highlight, lips, hair cap
    # Hair cap (top crown)
    hair_mask = np.clip(((1.04 - norm_r) * 20.0), 0.0, 1.0) * np.clip((-ny - 0.42) * 8.0, 0.0, 1.0)
    hair_color = np.clip(skin_rgb * 0.28 + np.array([0.04, 0.03, 0.02]), 0.04, 0.35)
    img = img * (1.0 - hair_mask[:, :, None]) + hair_color[None, None, :] * hair_mask[:, :, None]

    # Eyebrows
    brow_l = np.exp(-((ny + 0.28) ** 2 / 0.0025 + (nx + 0.30) ** 2 / 0.022))
    brow_r = np.exp(-((ny + 0.28) ** 2 / 0.0025 + (nx - 0.30) ** 2 / 0.022))
    brows = np.clip(brow_l + brow_r, 0.0, 1.0) * 0.65
    img = img * (1.0 - brows[:, :, None]) + hair_color[None, None, :] * brows[:, :, None]

    # Eyes (sclera + iris)
    eye_l = np.exp(-((ny + 0.14) ** 2 / 0.004 + (nx + 0.30) ** 2 / 0.015))
    eye_r = np.exp(-((ny + 0.14) ** 2 / 0.004 + (nx - 0.30) ** 2 / 0.015))
    sclera = np.clip(eye_l + eye_r, 0.0, 1.0) * 0.85
    sclera_col = np.array([0.86, 0.85, 0.84], dtype=np.float64)
    img = img * (1.0 - sclera[:, :, None]) + sclera_col[None, None, :] * sclera[:, :, None]

    iris_l = np.exp(-((ny + 0.14) ** 2 / 0.0022 + (nx + 0.30) ** 2 / 0.0032))
    iris_r = np.exp(-((ny + 0.14) ** 2 / 0.0022 + (nx - 0.30) ** 2 / 0.0032))
    iris = np.clip(iris_l + iris_r, 0.0, 1.0) * 0.90
    iris_col = np.array([0.16, 0.13, 0.10], dtype=np.float64)
    img = img * (1.0 - iris[:, :, None]) + iris_col[None, None, :] * iris[:, :, None]

    # Nose bridge highlight
    nose_hi = np.exp(-((ny - 0.04) ** 2 / 0.035 + nx**2 / 0.006)) * 0.10
    img = np.clip(img + nose_hi[:, :, None], 0.0, 1.0)

    # Lips
    lips = np.exp(-((ny - 0.34) ** 2 / 0.0055 + nx**2 / 0.038)) * 0.65
    lip_col = np.clip(skin_rgb * np.array([0.92, 0.62, 0.60]), 0.10, 0.85)
    img = img * (1.0 - lips[:, :, None]) + lip_col[None, None, :] * lips[:, :, None]

    img = np.clip(img, 0.0, 1.0)
    w_stiff = facial_stiffness_map(h, w, center_yx=(cy, cx), radii_yx=(ry, rx))
    return SyntheticPortrait(
        index=index,
        fitzpatrick_type=fitzpatrick_type,
        variation=variation,
        srgb=img,
        signed_distance=sd,
        w_stiff=w_stiff,
        center_yx=(cy, cx),
        radii_yx=(ry, rx),
    )


def generate_fitzpatrick_portraits(
    n_per_type: int = 5,
    *,
    size: int = 512,
) -> list[SyntheticPortrait]:
    """Generate 6 * n_per_type deterministic portraits spanning Fitzpatrick I-VI (default 30)."""
    if n_per_type < 1:
        raise ValueError(f"n_per_type must be >= 1, got {n_per_type}")
    portraits: list[SyntheticPortrait] = []
    idx = 0
    for ftype in range(1, 7):
        for var in range(n_per_type):
            portraits.append(generate_fitzpatrick_portrait(ftype, var, size=size, index=idx))
            idx += 1
    return portraits


def generate_nonliving_targets(
    n_targets: int = 30,
    *,
    size: int = 512,
) -> list[SyntheticTarget]:
    """Generate n_targets deterministic silhouette-matched non-living targets T_sem."""
    if n_targets < 1:
        raise ValueError(f"n_targets must be >= 1, got {n_targets}")
    if size < 64:
        raise ValueError(f"size must be >= 64, got {size}")

    h = w = size
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float64),
        np.linspace(-1.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )

    targets: list[SyntheticTarget] = []
    for idx in range(n_targets):
        cat = NONLIVING_CATEGORIES[idx % len(NONLIVING_CATEGORIES)]
        var = idx // len(NONLIVING_CATEGORIES)
        rng = np.random.default_rng(7000 + 53 * idx)

        # Silhouette-matched non-living object mask (oval/vase/geometric bust)
        ry = 0.74 + rng.uniform(-0.05, 0.05)
        rx = 0.62 + rng.uniform(-0.05, 0.05)
        # Subtle vase/sculpture waist modulation
        waist = 1.0 + 0.12 * np.sin(3.0 * yy + rng.uniform(0.0, 6.28))
        r_obj = np.hypot(yy / ry, xx / (rx * waist))
        obj_mask = np.clip((1.0 - r_obj) * 20.0, 0.0, 1.0)

        angle = rng.uniform(0.0, math.pi)
        u = xx * math.cos(angle) + yy * math.sin(angle)
        v = -xx * math.sin(angle) + yy * math.cos(angle)

        if cat == "marble_bust":
            vein = 0.5 + 0.5 * np.sin(10.0 * u + 2.5 * np.sin(6.0 * v))
            fg = np.stack([0.82 - 0.22 * vein, 0.83 - 0.20 * vein, 0.85 - 0.16 * vein], axis=-1)
            bg = np.array([0.22, 0.25, 0.30])
        elif cat == "ceramic_vase":
            glaze = 0.5 + 0.5 * np.cos(8.0 * yy + 3.0 * xx)
            fg = np.stack([0.16 + 0.24 * glaze, 0.45 + 0.28 * glaze, 0.68 + 0.22 * glaze], axis=-1)
            bg = np.array([0.38, 0.36, 0.33])
        elif cat == "stained_glass":
            tile_x = np.sin(9.0 * u)
            tile_y = np.cos(9.0 * v)
            fg = np.stack(
                [0.50 + 0.40 * tile_x, 0.45 + 0.38 * tile_y, 0.52 - 0.36 * (tile_x * tile_y)],
                axis=-1,
            )
            bg = np.array([0.15, 0.18, 0.22])
        elif cat == "carved_oak":
            rings = 0.5 + 0.5 * np.sin(18.0 * np.hypot(u * 0.7, v * 1.4) + 1.5 * np.sin(5.0 * u))
            fg = np.stack([0.42 + 0.26 * rings, 0.28 + 0.20 * rings, 0.14 + 0.12 * rings], axis=-1)
            bg = np.array([0.30, 0.34, 0.32])
        elif cat == "brushed_bronze":
            sheen = 0.5 + 0.5 * np.cos(14.0 * u + 2.0 * v)
            fg = np.stack([0.55 + 0.25 * sheen, 0.44 + 0.22 * sheen, 0.22 + 0.14 * sheen], axis=-1)
            bg = np.array([0.20, 0.22, 0.26])
        else:  # woven_tapestry
            weave = np.sin(16.0 * u) * np.sin(16.0 * v)
            fg = np.stack(
                [0.35 + 0.35 * (0.5 + 0.5 * weave), 0.55 - 0.25 * weave, 0.48 + 0.30 * np.cos(8.0 * u)],
                axis=-1,
            )
            bg = np.array([0.28, 0.26, 0.32])

        img = bg[None, None, :] * (1.0 - obj_mask[:, :, None]) + fg * obj_mask[:, :, None]
        img = np.clip(img, 0.0, 1.0)
        targets.append(SyntheticTarget(index=idx, category=cat, variation=var, srgb=img))
    return targets
