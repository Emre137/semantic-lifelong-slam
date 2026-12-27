"""High-level Mission & Task Management with Relocation vs Inaccessibility Reasoning.

Implements the five required task outcome statuses:
  - SUCCESS
  - PATH_BLOCKED
  - TARGET_RELOCATED
  - TARGET_NOT_FOUND
  - TARGET_UNVERIFIED

And coordinates:
  - Exploration (Session 1 / Full Remapping)
  - Semantic Navigation
  - Dynamic Replanning on newly detected obstacles/doors
  - Verification of old target positions (observing empty vs occluded)
  - Controlled alternative-zone search for relocated/missing objects
  - Active Localization recovery when pose confidence drops
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import config
from change_detection import ChangeDetector
from config import RunMode, TaskStatus
from data_association import DataAssociator, PerceivedObject
from localization import Localizer
from mapping import OccupancyMap
from navigation import AStarPlanner
from semantic_map import SemanticMap, SemanticObject


@dataclass
class TaskOutcome:
    task_id: str
    task_type: str
    target_alias: Optional[str]
    status: TaskStatus
    detail: str
    duration_s: float = 0.0
    distance_m: float = 0.0
    replans: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "target_alias": self.target_alias,
            "status": self.status.value,
            "detail": self.detail,
            "duration_s": round(self.duration_s, 2),
            "distance_m": round(self.distance_m, 2),
            "replans": self.replans,
        }


class TargetResolutionDecider:
    """Pure decision logic separating PATH_BLOCKED, TARGET_RELOCATED, TARGET_NOT_FOUND, TARGET_UNVERIFIED.

    Isolated as a clean class so both the Webots controller and standalone unit tests
    exercise the exact same reasoning rules.
    """

    @staticmethod
    def decide_when_unreachable(
        old_pos_observed_empty: bool,
    ) -> Tuple[TaskStatus, str]:
        """When A* cannot reach the target's location:
        Never mark as missing/relocated if the area was NOT directly observed empty!
        """
        if not old_pos_observed_empty:
            return (
                TaskStatus.PATH_BLOCKED,
                "Target area is inaccessible and unobserved; target NOT marked missing.",
            )
        return (
            TaskStatus.TARGET_UNVERIFIED,
            "Path blocked after partial observation; target status remains unverified.",
        )

    @staticmethod
    def decide_after_search(
        found_relocated: bool,
        unreached_zones: List[str],
        searched_zones: List[str],
    ) -> Tuple[TaskStatus, str]:
        """Finalize mission outcome after verifying old spot empty and searching candidate zones."""
        if found_relocated:
            return (
                TaskStatus.TARGET_RELOCATED,
                "Target relocated and confirmed with high-confidence semantic association.",
            )
        if len(unreached_zones) > 0:
            return (
                TaskStatus.TARGET_UNVERIFIED,
                f"Target absent at old position; unreached zones ({', '.join(unreached_zones)}) prevent certainty.",
            )
        return (
            TaskStatus.TARGET_NOT_FOUND,
            f"Target absent at old position and not found across all reachable zones ({', '.join(searched_zones)}).",
        )


class TaskExecutor:
    """Executes high-level mission tasks inside a Webots simulation loop via callbacks."""

    def __init__(
        self,
        mode: RunMode,
        semantic_enabled: bool,
        occ_map: OccupancyMap,
        semantic_map: SemanticMap,
        localizer: Localizer,
        associator: DataAssociator,
        change_detector: ChangeDetector,
        planner: AStarPlanner,
        building_cfg: Dict[str, Any],
        log_fn: Callable[[str], None],
    ) -> None:
        self.mode = mode
        self.semantic_enabled = semantic_enabled
        self.occ_map = occ_map
        self.semantic_map = semantic_map
        self.localizer = localizer
        self.associator = associator
        self.change_detector = change_detector
        self.planner = planner
        self.building_cfg = building_cfg
        self.log = log_fn
        self.current_plan: List[Tuple[float, float]] = []

    def classify_zone(self, pos: Tuple[float, float]) -> str:
        x, y = pos
        for name, zinfo in self.building_cfg.get("zones", {}).items():
            x0, x1, y0, y1 = zinfo["bounds"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return "unknown"

    def resolve_target_object(
        self,
        task: Dict[str, Any],
        geometric_memory: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Tuple[Optional[SemanticObject], Optional[Tuple[float, float]]]:
        """Look up target from SemanticMap (or geometric cache when semantic_enabled=False)."""
        alias = task.get("target_alias")
        obj_type = task.get("object_type")
        color_rgb = task.get("color_rgb")

        if self.semantic_enabled:
            obj = self.semantic_map.find_by_query(
                target_alias=alias, object_type=obj_type, color_rgb=color_rgb
            )
            if obj is not None:
                return obj, (obj.position[0], obj.position[1])
            return None, None

        # Ablation mode (semantic_enabled=False): use raw geometric coordinate cache only
        if geometric_memory and alias and alias in geometric_memory:
            return None, geometric_memory[alias]
        obj = self.semantic_map.find_by_query(target_alias=alias)
        if obj is not None:
            return None, (obj.position[0], obj.position[1])
        return None, None
