"""Weighted feature-based Data Association without cheating via simulator IDs.

Matches newly perceived objects (from Camera Recognition model/color/size + estimated
world position) against stored SemanticMap records using weighted similarity and
ambiguity-margin rejection to guard against lookalike objects (e.g. Shelf_A vs Shelf_B).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import config
from semantic_map import SemanticMap, SemanticObject


@dataclass
class PerceivedObject:
    object_type: str
    color_rgb: List[float]
    size: List[float]              # [width, height_or_depth]
    estimated_pos: Tuple[float, float]
    distance_from_robot: float = 0.0


@dataclass
class AssociationResult:
    matched_id: Optional[str]
    score: float
    second_best_score: float
    ambiguous: bool
    reason: str


class DataAssociator:
    """Computes weighted similarity scores and enforces confidence + ambiguity thresholds."""

    def __init__(self) -> None:
        self.total_attempts: int = 0
        self.successful_matches: int = 0
        self.ambiguous_rejections: int = 0
        self.low_score_rejections: int = 0

    def compute_similarity(
        self,
        obs: PerceivedObject,
        candidate: SemanticObject,
        relocation_mode: bool = False,
    ) -> float:
        """Compute weighted similarity in [0, 1] using type, color, size, position, history."""
        if obs.object_type != candidate.object_type:
            return 0.0

        # 1. Color similarity (RGB Euclidean distance normalized by sqrt(3))
        c_dist = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(obs.color_rgb, candidate.color_rgb))
        )
        color_sim = math.exp(-5.0 * c_dist)

        # 2. Size similarity (compare sorted/max dimensions since viewing angle varies 2D projection)
        obs_max = max(obs.size[0], obs.size[1], 0.1)
        cand_max = max(candidate.size[0], candidate.size[1], 0.1)
        size_diff = abs(obs_max - cand_max) / max(obs_max, cand_max)
        size_sim = max(0.0, 1.0 - 1.5 * size_diff)

        # 3. Spatial proximity similarity
        pos_dist = math.hypot(
            obs.estimated_pos[0] - candidate.position[0],
            obs.estimated_pos[1] - candidate.position[1],
        )
        if relocation_mode:
            # In relocation search, object may have moved across rooms (up to ~10 m)
            pos_sim = math.exp(-(pos_dist ** 2) / (2.0 * (8.0 ** 2)))
            weights = {"type": 0.30, "color": 0.42, "size": 0.18, "pos": 0.05, "hist": 0.05}
        else:
            # Normal mapping/association strongly weights spatial consistency
            # (crucial for distinguishing lookalike Shelf_A in Depo A vs Shelf_B in Depo B!)
            sigma = 1.15
            pos_sim = math.exp(-(pos_dist ** 2) / (2.0 * (sigma ** 2)))
            weights = {"type": 0.20, "color": 0.25, "size": 0.12, "pos": 0.38, "hist": 0.05}

        # 4. Prior confidence / history factor
        hist_sim = min(1.0, 0.5 + 0.5 * candidate.confidence)

        score = (
            weights["type"] * 1.0
            + weights["color"] * color_sim
            + weights["size"] * size_sim
            + weights["pos"] * pos_sim
            + weights["hist"] * hist_sim
        )
        return float(max(0.0, min(1.0, score)))

    def associate(
        self,
        obs: PerceivedObject,
        semantic_map: SemanticMap,
        relocation_target_id: Optional[str] = None,
        exclude_ids: Optional[List[str]] = None,
    ) -> AssociationResult:
        """Associate a perceived object against existing SemanticMap entries.

        If `relocation_target_id` is provided, tests whether `obs` is a credible match
        for that missing target while ensuring it does NOT already belong to a different
        confirmed object at `obs.estimated_pos` (lookalike protection!).
        """
        self.total_attempts += 1
        excluded = set(exclude_ids or [])

        # Lookalike protection during relocation search:
        # First check if `obs` clearly matches a DIFFERENT existing active object at this spot!
        if relocation_target_id is not None:
            for oid, obj in semantic_map.objects.items():
                if oid == relocation_target_id or oid in excluded:
                    continue
                if obj.object_type == obs.object_type and obj.status in ("active", "relocated"):
                    d = math.hypot(
                        obs.estimated_pos[0] - obj.position[0],
                        obs.estimated_pos[1] - obj.position[1],
                    )
                    if d < 1.25:
                        # This physical object is already accounted for by another record (e.g. Shelf_B)!
                        self.ambiguous_rejections += 1
                        return AssociationResult(
                            matched_id=None,
                            score=0.0,
                            second_best_score=0.0,
                            ambiguous=True,
                            reason=f"Rejected lookalike: location already belongs to {obj.alias}",
                        )

            target_obj = semantic_map.objects.get(relocation_target_id)
            if target_obj is None:
                self.low_score_rejections += 1
                return AssociationResult(None, 0.0, 0.0, False, "Relocation target not in map")

            score = self.compute_similarity(obs, target_obj, relocation_mode=True)
            # Check if another non-excluded object of same type is visually almost identical
            second_best = 0.0
            for oid, obj in semantic_map.objects.items():
                if oid == relocation_target_id or oid in excluded:
                    continue
                if obj.object_type == obs.object_type and obj.status in ("missing", "unverified"):
                    s2 = self.compute_similarity(obs, obj, relocation_mode=True)
                    second_best = max(second_best, s2)

            if score < config.RELOCATION_ASSOC_THRESHOLD:
                self.low_score_rejections += 1
                return AssociationResult(
                    None, score, second_best, False, "Relocation similarity below threshold"
                )
            if second_best > 0.0 and (score - second_best) < config.AMBIGUITY_MARGIN:
                self.ambiguous_rejections += 1
                return AssociationResult(
                    None,
                    score,
                    second_best,
                    True,
                    "Ambiguous relocation match between lookalike objects",
                )

            self.successful_matches += 1
            return AssociationResult(
                relocation_target_id, score, second_best, False, "Relocation confirmed"
            )

        # Standard incremental mapping association
        scored: List[Tuple[float, str]] = []
        for oid, obj in semantic_map.objects.items():
            if oid in excluded:
                continue
            s = self.compute_similarity(obs, obj, relocation_mode=False)
            if s > 0.0:
                scored.append((s, oid))

        if not scored:
            self.low_score_rejections += 1
            return AssociationResult(None, 0.0, 0.0, False, "No same-type candidates")

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_id = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0

        # Guard against spatial mismatch when two lookalikes exist far apart
        best_obj = semantic_map.objects[best_id]
        dist_to_best = math.hypot(
            obs.estimated_pos[0] - best_obj.position[0],
            obs.estimated_pos[1] - best_obj.position[1],
        )
        if dist_to_best > 2.2:
            self.low_score_rejections += 1
            return AssociationResult(
                None, best_score, second_score, False, "Candidate too far for direct association"
            )

        if best_score < config.ASSOCIATION_THRESHOLD:
            self.low_score_rejections += 1
            return AssociationResult(
                None, best_score, second_score, False, "Best score below association threshold"
            )

        if second_score >= config.ASSOCIATION_THRESHOLD and (best_score - second_score) < config.AMBIGUITY_MARGIN:
            self.ambiguous_rejections += 1
            return AssociationResult(
                None, best_score, second_score, True, "Ambiguous match between lookalike candidates"
            )

        self.successful_matches += 1
        return AssociationResult(best_id, best_score, second_score, False, "Matched")

    def summary(self) -> Dict[str, int]:
        return {
            "total_attempts": self.total_attempts,
            "successful_matches": self.successful_matches,
            "ambiguous_rejections": self.ambiguous_rejections,
            "low_score_rejections": self.low_score_rejections,
        }
