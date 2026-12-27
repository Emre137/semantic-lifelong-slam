"""Change Detection & Map Maintenance module.

Detects environmental changes between the loaded lifelong map and live sensor scans:
- New temporary obstacles / blocked corridors
- Cleared obstacles / reopened corridors
- Closed & opened doors
- Target missing at old location (strictly requires direct line-of-sight verification!)
- Confirmed target relocation
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import config
from mapping import OccupancyMap


DOOR_LOCATIONS: Dict[str, Tuple[float, float]] = {
    "Door_A": (-4.65, 1.50),
    "Door_Svc": (0.0, 1.50),
    "Door_B": (4.65, 1.50),
}


@dataclass
class ChangeEvent:
    session: int
    sim_time: float
    event_type: str  # NEW_OBSTACLE, OBSTACLE_CLEARED, DOOR_CLOSED, DOOR_OPENED, TARGET_MISSING, TARGET_RELOCATED
    position: Tuple[float, float]
    detail: str

    def to_dict(self) -> Dict:
        return {
            "session": self.session,
            "sim_time": round(self.sim_time, 2),
            "event_type": self.event_type,
            "position": [round(self.position[0], 3), round(self.position[1], 3)],
            "detail": self.detail,
        }


class ChangeDetector:
    """Tracks detected environmental changes and verifies empty vs occluded regions."""

    def __init__(self, session_id: int = 1) -> None:
        self.session_id = session_id
        self.events: List[ChangeEvent] = []
        self._reported_cells: Dict[str, List[Tuple[float, float]]] = {
            "NEW_OBSTACLE": [],
            "OBSTACLE_CLEARED": [],
            "DOOR_CLOSED": [],
            "DOOR_OPENED": [],
        }

        # Pending cell buffers accumulate newly_occupied / newly_cleared cells across consecutive scans
        # so that genuine multi-cell obstacles (barriers, closed doors, cleared spaces) cluster cleanly
        # even when individual cells cross their confirmation threshold on different timesteps!
        self._pending_occ: List[Tuple[float, float]] = []
        self._pending_clr: List[Tuple[float, float]] = []

    def reset_for_session(self, session_id: int) -> None:
        self.session_id = session_id
        self.events.clear()
        self._pending_occ.clear()
        self._pending_clr.clear()
        for k in self._reported_cells:
            self._reported_cells[k].clear()

    def _is_already_reported(self, event_type: str, pos: Tuple[float, float], radius: float = 0.85) -> bool:
        for px, py in self._reported_cells.get(event_type, []):
            if math.hypot(pos[0] - px, pos[1] - py) < radius:
                return True
        return False

    def record_event(
        self,
        event_type: str,
        pos: Tuple[float, float],
        detail: str,
        sim_time: float,
    ) -> ChangeEvent:
        ev = ChangeEvent(
            session=self.session_id,
            sim_time=sim_time,
            event_type=event_type,
            position=(float(pos[0]), float(pos[1])),
            detail=detail,
        )
        self.events.append(ev)
        if event_type in self._reported_cells:
            self._reported_cells[event_type].append((float(pos[0]), float(pos[1])))
        return ev

    @staticmethod
    def _cluster_points(
        points: List[Tuple[float, float]],
        radius: float = 0.65,
        min_points: int = 3,
    ) -> List[Tuple[float, float]]:
        """Group spatially coherent changed cells into cluster centroids (avoids averaging opposite walls)."""
        visited = [False] * len(points)
        centroids: List[Tuple[float, float]] = []
        for i, p in enumerate(points):
            if visited[i]:
                continue
            cluster = [p]
            visited[i] = True
            for j in range(i + 1, len(points)):
                if not visited[j] and math.hypot(points[j][0] - p[0], points[j][1] - p[1]) <= radius:
                    visited[j] = True
                    cluster.append(points[j])
            if len(cluster) >= min_points:
                cx = sum(q[0] for q in cluster) / len(cluster)
                cy = sum(q[1] for q in cluster) / len(cluster)
                centroids.append((cx, cy))
        return centroids

    def process_scan_changes(
        self,
        occ_map: OccupancyMap,
        scan_delta: Dict[str, List[Tuple[int, int]]],
        sim_time: float,
    ) -> List[ChangeEvent]:
        """Convert spatially coherent occupancy transitions into high-level change events.

        Strictly ignores `newly_explored` cells (unknown -> free/occupied) and only clusters
        genuine confirmed transitions (`prior_state == 0 -> occupied` or `prior_state == 2 -> free`).
        """
        new_events: List[ChangeEvent] = []
        if self.session_id <= 1 or not occ_map.has_prior_map:
            return new_events

        # 1. Accumulate newly occupied cells & detect compact clusters -> Door closed or New obstacle
        for gx, gy in scan_delta.get("newly_occupied", []):
            self._pending_occ.append(occ_map.grid_to_world(gx, gy))

        if len(self._pending_occ) >= 6:
            for cx, cy in self._cluster_points(self._pending_occ, radius=0.75, min_points=6):
                door_name = self._match_door((cx, cy), radius=0.65)
                if door_name is not None:
                    if not self._is_already_reported("DOOR_CLOSED", DOOR_LOCATIONS[door_name], radius=0.9):
                        new_events.append(
                            self.record_event(
                                "DOOR_CLOSED",
                                DOOR_LOCATIONS[door_name],
                                f"{door_name} detected closed.",
                                sim_time,
                            )
                        )
                else:
                    if not self._is_already_reported("NEW_OBSTACLE", (cx, cy), radius=1.10):
                        new_events.append(
                            self.record_event(
                                "NEW_OBSTACLE",
                                (cx, cy),
                                f"New obstacle detected near ({cx:.2f}, {cy:.2f}).",
                                sim_time,
                            )
                        )
            # Prune cells near already-reported events to keep buffer bounded
            self._pending_occ = [
                p for p in self._pending_occ[-120:]
                if not self._is_already_reported("NEW_OBSTACLE", p, radius=0.85)
                and not self._is_already_reported("DOOR_CLOSED", p, radius=0.85)
            ]

        # 2. Accumulate newly cleared cells & detect compact clusters -> Door opened or Obstacle removed
        for gx, gy in scan_delta.get("newly_cleared", []):
            self._pending_clr.append(occ_map.grid_to_world(gx, gy))

        if len(self._pending_clr) >= 6:
            for cx, cy in self._cluster_points(self._pending_clr, radius=0.80, min_points=6):
                door_name = self._match_door((cx, cy), radius=0.70)
                if door_name is not None:
                    if not self._is_already_reported("DOOR_OPENED", DOOR_LOCATIONS[door_name], radius=0.9):
                        new_events.append(
                            self.record_event(
                                "DOOR_OPENED",
                                DOOR_LOCATIONS[door_name],
                                f"{door_name} detected open again.",
                                sim_time,
                            )
                        )
                else:
                    if not self._is_already_reported("OBSTACLE_CLEARED", (cx, cy), radius=1.10):
                        new_events.append(
                            self.record_event(
                                "OBSTACLE_CLEARED",
                                (cx, cy),
                                f"Previous obstacle cleared near ({cx:.2f}, {cy:.2f}).",
                                sim_time,
                            )
                        )
            self._pending_clr = [
                p for p in self._pending_clr[-120:]
                if not self._is_already_reported("OBSTACLE_CLEARED", p, radius=0.85)
                and not self._is_already_reported("DOOR_OPENED", p, radius=0.85)
            ]

        return new_events

    def _match_door(self, pos: Tuple[float, float], radius: float = 0.85) -> Optional[str]:
        for name, dpos in DOOR_LOCATIONS.items():
            if math.hypot(pos[0] - dpos[0], pos[1] - dpos[1]) <= radius:
                return name
        return None

    def verify_target_absent(
        self,
        occ_map: OccupancyMap,
        robot_pose: Tuple[float, float, float],
        expected_pos: Tuple[float, float],
        target_seen_by_camera: bool,
    ) -> Tuple[bool, str]:
        """Distinguish 'target occluded / out of view' from 'old spot verified empty'.

        Returns (confirmed_absent, reason).
        """
        if target_seen_by_camera:
            return False, "Target currently visible by camera."

        rx, ry, rtheta = robot_pose
        ex, ey = expected_pos
        dist = math.hypot(ex - rx, ey - ry)
        if dist > config.VERIFY_MAX_DIST:
            return False, f"Too far ({dist:.2f}m) to verify old target location."

        # Check camera orientation toward old spot
        bearing = math.atan2(ey - ry, ex - rx)
        ang_err = abs(config.normalize_angle(bearing - rtheta))
        if ang_err > (0.45 * config.CAMERA_FOV):
            return False, "Old target location outside central camera field of view."

        # Check direct LiDAR line-of-sight observation of the footprint
        is_empty, obs_frac, free_frac = occ_map.is_region_observed_empty(ex, ey, radius=0.35)
        if not is_empty:
            return (
                False,
                f"Old location not verified empty (observed={obs_frac:.2f}, free={free_frac:.2f}).",
            )

        return True, f"Old target position directly observed empty (free={free_frac:.2f})."
