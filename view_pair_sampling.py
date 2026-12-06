"""Area-aware randomized fallback when a training object has no wide pair.

This changes frame selection within an object, never object/source sampling.
Evaluation and shape-cache construction keep their historical deterministic pair.
"""
import random

import numpy as np


SMALL_ANGLE_POLICY = dict(
    version="visible_area_angle_bins_v1",
    relative_visible_area=.25,
    complementary_angle_deg=5.,
    close_pair_probability=.25,
    within_bin_angle_fraction=.75,
)


def small_angle_pair_distribution(areas, directions):
    """Return local frame pairs and their exact training probabilities.

Use views with >=25% of the object's peak visible area. If only one qualifies,
keep the two largest nonempty views: this is a selection preference, not an
object exclusion. Prefer >=5 degree pairs with 75% probability when both angle
bins exist. Inside either bin, prefer pairs reaching >=75% of its best angle,
then weight by the geometric mean of the two visible areas.
"""
    areas = np.asarray(areas, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    if areas.ndim != 1 or directions.shape != (len(areas), 3):
        raise ValueError("Expected one area and 3D camera direction per view")
    if not np.isfinite(areas).all() or np.any(areas < 0):
        raise ValueError("Invalid visible areas")
    nonempty = np.flatnonzero(areas > 0)
    if len(nonempty) < 2:
        raise ValueError("At least two visible frames are required for a pair")
    peak = float(areas[nonempty].max())
    eligible = nonempty[areas[nonempty] >= peak * SMALL_ANGLE_POLICY["relative_visible_area"]]
    if len(eligible) < 2:
        eligible = nonempty[np.argsort(-areas[nonempty], kind="stable")[:2]]
    vectors = directions[eligible]
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or np.any(norms < 1e-8):
        raise ValueError("Invalid camera direction")
    vectors = vectors / norms[:, None]
    first, second = np.triu_indices(len(eligible), 1)
    angles = np.rad2deg(np.arccos(np.clip(
        np.einsum("ij,ij->i", vectors[first], vectors[second]), -1, 1)))
    pairs = np.stack([eligible[first], eligible[second]], axis=1)
    medium = angles + 1e-7 >= SMALL_ANGLE_POLICY["complementary_angle_deg"]
    weights = np.sqrt((areas[pairs[:, 0]] / peak) * (areas[pairs[:, 1]] / peak))
    probability = np.zeros(len(pairs), dtype=np.float64)
    for mask, mass in (
        (medium, 1 - SMALL_ANGLE_POLICY["close_pair_probability"]),
        (~medium, SMALL_ANGLE_POLICY["close_pair_probability"]),
    ):
        if not mask.any():
            continue
        # With only one available bin, retain the object in that bin.
        if not (~mask).any():
            mass = 1.
        cutoff = angles[mask].max() * SMALL_ANGLE_POLICY["within_bin_angle_fraction"]
        selected = mask & (angles + 1e-7 >= cutoff)
        probability[selected] = mass * weights[selected] / weights[selected].sum()
    active = probability > 0
    return pairs[active], probability[active]


def sample_small_angle_pair(areas, directions):
    """Use the DataLoader worker's seeded Python RNG; larger view is reference."""
    pairs, probability = small_angle_pair_distribution(areas, directions)
    i, j = pairs[random.choices(range(len(pairs)), weights=probability, k=1)[0]]
    return [int(i), int(j)] if areas[i] >= areas[j] else [int(j), int(i)]
