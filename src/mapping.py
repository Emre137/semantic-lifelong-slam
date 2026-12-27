"""Three-layer occupancy mapping (Static + Dynamic Occupancy Grid) with persistence.

Static Map Layer:
  Stores permanent building structure (walls, partitions, central island, pillars).
  Requires repeated consistent observations to lock and resists single contradictory
  scans. Updates are gated by localization confidence.

Dynamic Occupancy Layer:
  Stores movable/transient obstacles (shelves, closed doors, temporary barriers).
  Responds rapidly to new LiDAR hits and free-space raycasting, and applies temporal
  confidence decay across sessions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

import config


def prob_from_log_odds(log_odds: np.ndarray) -> np.ndarray:
    """Convert log-odds array to occupancy probabilities in (0, 1)."""
    clipped = np.clip(log_odds, -10.0, 10.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Return grid cells along the integer line from (x0, y0) to (x1, y1)."""
    cells: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return cells


class OccupancyMap:
    """Two occupancy layers (Static + Dynamic) with per-session visibility tracking."""

    def __init__(
        self,
        x_min: float = config.MAP_X_MIN,
        x_max: float = config.MAP_X_MAX,
        y_min: float = config.MAP_Y_MIN,
        y_max: float = config.MAP_Y_MAX,
        resolution: float = config.MAP_RESOLUTION,
    ) -> None:
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.resolution = float(resolution)

        self.width = int(round((self.x_max - self.x_min) / self.resolution))
        self.height = int(round((self.y_max - self.y_min) / self.resolution))

        # Static layer (permanent structure)
        self.static_log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.static_hits = np.zeros((self.height, self.width), dtype=np.int32)
        self.static_misses = np.zeros((self.height, self.width), dtype=np.int32)
        self.static_locked = np.zeros((self.height, self.width), dtype=bool)
        self.static_contradictions = np.zeros((self.height, self.width), dtype=np.int32)

        # Dynamic layer (movable shelves, doors, temporary barriers)
        self.dynamic_log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.dynamic_confidence = np.zeros((self.height, self.width), dtype=np.float32)
        self.dynamic_last_session = np.zeros((self.height, self.width), dtype=np.int32)

        # Per-session observation tracking (distinguishes "unobserved" from "observed free")
        self.session_free_obs = np.zeros((self.height, self.width), dtype=np.int32)
        self.session_occ_obs = np.zeros((self.height, self.width), dtype=np.int32)
        self.ever_observed = np.zeros((self.height, self.width), dtype=bool)

        # Frozen snapshot of the previous session's map for true Change Detection vs New Exploration
        # Values: -1=unknown, 0=confirmed_free, 1=confirmed_static_occ, 2=confirmed_dynamic_occ
        self.prior_state = np.full((self.height, self.width), -1, dtype=np.int8)
        self._prior_occ_dilated = np.zeros((self.height, self.width), dtype=bool)
        self._prior_static_dilated = np.zeros((self.height, self.width), dtype=bool)

        # Per-session robot-derived diff masks (strictly sensor-based, for 2D visualization & metrics)
        self.session_newly_explored = np.zeros((self.height, self.width), dtype=bool)
        self.session_newly_occupied = np.zeros((self.height, self.width), dtype=bool)
        self.session_newly_cleared = np.zeros((self.height, self.width), dtype=bool)

        self.current_session = 1
        self.has_prior_map = False

    # ------------------------------------------------------------------
    # Coordinate conversions
    # ------------------------------------------------------------------
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world (x, y) meters to (gx, gy) grid indices."""
        gx = int(math.floor((x - self.x_min) / self.resolution))
        gy = int(math.floor((y - self.y_min) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert (gx, gy) grid indices to world cell center (x, y)."""
        x = self.x_min + (gx + 0.5) * self.resolution
        y = self.y_min + (gy + 0.5) * self.resolution
        return x, y

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and 0 <= gy < self.height

    # ------------------------------------------------------------------
    # Session lifecycle & temporal maintenance
    # ------------------------------------------------------------------
    def snapshot_prior_state(self) -> None:
        """Freeze the pre-session map state BEFORE dynamic decay to cleanly distinguish
        newly explored cells (-1 -> 0/1/2) from true environmental changes (0 -> 2 or 2 -> 0).
        """
        prior = np.full((self.height, self.width), -1, dtype=np.int8)
        static_p = self.get_static_probability()
        dyn_p = self.get_dynamic_probability()

        # Confirmed free: observed in a previous session with clear free-space evidence
        # (Note: untouched dynamic_log_odds=0.0 has dyn_p=0.50, which means no dynamic obstacle!)
        confirmed_free = (
            self.ever_observed
            & (static_p < 0.48)
            & (dyn_p < 0.55)
            & (~self.static_locked)
        )
        prior[confirmed_free] = 0

        # Confirmed dynamic occupied (shelves, closed doors, barriers from previous session)
        confirmed_dyn = dyn_p >= config.OCCUPIED_THRESH
        prior[confirmed_dyn] = 2

        # Confirmed static occupied (walls, partitions, island, pillars)
        confirmed_static = (static_p >= config.OCCUPIED_THRESH) | self.static_locked
        prior[confirmed_static] = 1

        self.prior_state = prior
        # 3-cell (30 cm) boundary halo absorbs real localization/discretization jitter (~10-25 cm)
        # around already-existing walls and objects without hiding true obstacles (>65 cm from walls).
        prior_occ = (prior == 1) | (prior == 2)
        self._prior_occ_dilated = binary_dilation(prior_occ, iterations=3)
        self._prior_static_dilated = binary_dilation(prior == 1, iterations=3)

    def begin_session(self, session_id: int, decay_dynamic: bool = True) -> None:
        """Reset per-session observation counters, freeze prior_state, and decay stale dynamic cells.

        Static structure is strictly preserved with zero decay. Dynamic occupancy (doors,
        temporary barriers, moved shelves) decays between sessions so the robot re-verifies
        whether old blockages are still present or have cleared, while `prior_state` retains
        what was occupied in the previous session so re-observing unchanged objects does NOT
        trigger false NEW_OBSTACLE alerts, and clearing old obstacles DOES trigger OBSTACLE_CLEARED.
        """
        self.current_session = int(session_id)
        self.session_free_obs.fill(0)
        self.session_occ_obs.fill(0)
        self.session_newly_explored.fill(False)
        self.session_newly_occupied.fill(False)
        self.session_newly_cleared.fill(False)

        if self.has_prior_map and session_id > 1:
            self.snapshot_prior_state()
        else:
            self.prior_state.fill(-1)
            self._prior_occ_dilated.fill(False)
            self._prior_static_dilated.fill(False)

        if decay_dynamic and session_id > 1:
            self.dynamic_confidence *= 0.72
            # Decay positive dynamic occupancy toward uncertain (~0.45 prob) so reopened doors
            # can be approached & verified, while still re-confirming within 1-2 hits if blocked.
            pos_mask = self.dynamic_log_odds > 0.0
            self.dynamic_log_odds[pos_mask] = np.minimum(
                0.25, self.dynamic_log_odds[pos_mask] * 0.25
            )

    def mark_semantic_dynamic_footprint(
        self,
        cx: float,
        cy: float,
        radius: float = 0.55,
        clear_static: bool = True,
    ) -> None:
        """Inform the static layer that a region contains a known movable semantic object.

        Movable objects (shelves, doors, temporary obstacles, crates) belong in the
        Dynamic Occupancy layer rather than being locked into the Static layer.
        """
        gx_c, gy_c = self.world_to_grid(cx, cy)
        r_cells = max(1, int(math.ceil(radius / self.resolution)))
        for gy in range(max(0, gy_c - r_cells), min(self.height, gy_c + r_cells + 1)):
            for gx in range(max(0, gx_c - r_cells), min(self.width, gx_c + r_cells + 1)):
                wx, wy = self.grid_to_world(gx, gy)
                if math.hypot(wx - cx, wy - cy) <= radius:
                    if clear_static:
                        # Demote accidental static marking of a movable object to dynamic
                        if self.static_log_odds[gy, gx] > 0.0:
                            self.dynamic_log_odds[gy, gx] = max(
                                self.dynamic_log_odds[gy, gx],
                                min(self.static_log_odds[gy, gx], config.DYNAMIC_LOG_ODDS_MAX),
                            )
                            self.dynamic_confidence[gy, gx] = max(
                                self.dynamic_confidence[gy, gx], 0.75
                            )
                            self.dynamic_last_session[gy, gx] = self.current_session
                        self.static_log_odds[gy, gx] = min(self.static_log_odds[gy, gx], -0.5)
                        self.static_locked[gy, gx] = False

    def clear_dynamic_region(self, cx: float, cy: float, radius: float = 0.45) -> None:
        """Clear dynamic occupancy around a confirmed-empty region (e.g. moved shelf)."""
        gx_c, gy_c = self.world_to_grid(cx, cy)
        r_cells = max(1, int(math.ceil(radius / self.resolution)))
        for gy in range(max(0, gy_c - r_cells), min(self.height, gy_c + r_cells + 1)):
            for gx in range(max(0, gx_c - r_cells), min(self.width, gx_c + r_cells + 1)):
                wx, wy = self.grid_to_world(gx, gy)
                if math.hypot(wx - cx, wy - cy) <= radius:
                    self.dynamic_log_odds[gy, gx] = -2.0
                    self.dynamic_confidence[gy, gx] = 0.9
                    self.dynamic_last_session[gy, gx] = self.current_session

    # ------------------------------------------------------------------
    # LiDAR scan integration (with static/dynamic separation)
    # ------------------------------------------------------------------
    def update_from_scan(
        self,
        robot_pose: Tuple[float, float, float],
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range: float = 6.0,
        min_range: float = 0.16,
        loc_confidence: float = 1.0,
        allow_static_update: bool = True,
        allow_dynamic_update: bool = True,
        dynamic_mask_centers: Optional[List[Tuple[float, float, float]]] = None,
    ) -> Dict[str, List[Tuple[int, int]]]:
        """Integrate a 2D LiDAR scan into Static and Dynamic map layers.

        Returns newly occupied and newly cleared dynamic grid cells for Change Detection.
        """
        rx, ry, rtheta = robot_pose
        sx, sy = self.world_to_grid(rx, ry)
        if not self.in_bounds(sx, sy):
            return {"newly_occupied": [], "newly_cleared": []}

        # Robot's own immediate center cell is physically free of walls/obstacles
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if self.in_bounds(sx + dx, sy + dy):
                    self.ever_observed[sy + dy, sx + dx] = True
                    if allow_dynamic_update:
                        self.dynamic_log_odds[sy + dy, sx + dx] = min(
                            self.dynamic_log_odds[sy + dy, sx + dx], -1.0
                        )

        can_update_static = (
            allow_static_update and loc_confidence >= config.MIN_LOC_CONF_FOR_STATIC_UPDATE
        )
        can_detect_change = (
            self.has_prior_map
            and self.current_session > 1
            and loc_confidence >= 0.65
        )
        dynamic_centers = dynamic_mask_centers or []

        newly_occupied: List[Tuple[int, int]] = []
        newly_cleared: List[Tuple[int, int]] = []
        newly_explored: List[Tuple[int, int]] = []

        # Subsample every 2nd ray if high resolution for speed while keeping full coverage
        step = 1 if len(ranges) <= 180 else 2
        for idx in range(0, len(ranges), step):
            r = float(ranges[idx])
            if not math.isfinite(r) or r < min_range:
                continue
            hit = r < (max_range - 0.15)
            eff_r = r if hit else (max_range - 0.15)

            world_angle = rtheta + float(angles[idx])
            ex = rx + eff_r * math.cos(world_angle)
            ey = ry + eff_r * math.sin(world_angle)
            gx_end, gy_end = self.world_to_grid(ex, ey)

            # Clip endpoint into map bounds
            gx_end = max(0, min(self.width - 1, gx_end))
            gy_end = max(0, min(self.height - 1, gy_end))

            ray_cells = bresenham_line(sx, sy, gx_end, gy_end)
            free_cells = ray_cells[:-1] if hit else ray_cells

            # 1. Free-space ray update
            for gx, gy in free_cells:
                if not self.in_bounds(gx, gy):
                    continue
                was_unobserved = not self.ever_observed[gy, gx]
                self.ever_observed[gy, gx] = True
                self.session_free_obs[gy, gx] += 1
                if was_unobserved or (self.has_prior_map and self.prior_state[gy, gx] == -1):
                    if not self.session_newly_explored[gy, gx]:
                        self.session_newly_explored[gy, gx] = True
                        newly_explored.append((gx, gy))

                # Dynamic layer clears rapidly when rays pass cleanly through it
                if allow_dynamic_update:
                    self.dynamic_log_odds[gy, gx] = max(
                        config.DYNAMIC_LOG_ODDS_MIN,
                        self.dynamic_log_odds[gy, gx] + config.LOG_ODDS_MISS * 1.15,
                    )
                    self.dynamic_confidence[gy, gx] = min(
                        1.0, self.dynamic_confidence[gy, gx] + 0.08
                    )
                    self.dynamic_last_session[gy, gx] = self.current_session

                    # True OBSTACLE_CLEARED: cell was CONFIRMED dynamic-occupied in previous session,
                    # away from static wall-edge fringes, and now repeatedly observed FREE!
                    if (
                        can_detect_change
                        and self.prior_state[gy, gx] == 2
                        and not self._prior_static_dilated[gy, gx]
                        and not self.session_newly_cleared[gy, gx]
                        and self.session_free_obs[gy, gx] >= 5
                        and self.session_occ_obs[gy, gx] == 0
                        and self.dynamic_log_odds[gy, gx] <= -0.8
                    ):
                        self.session_newly_cleared[gy, gx] = True
                        newly_cleared.append((gx, gy))

                # Static layer protects confirmed walls from single contradictory rays!
                if can_update_static:
                    if self.static_locked[gy, gx]:
                        self.static_contradictions[gy, gx] += 1
                        # Only erode a locked static cell after overwhelming repeated contradiction
                        if self.static_contradictions[gy, gx] > 40:
                            self.static_log_odds[gy, gx] = max(
                                config.STATIC_LOG_ODDS_MIN,
                                self.static_log_odds[gy, gx] + config.LOG_ODDS_MISS * 0.25,
                            )
                            if self.static_log_odds[gy, gx] < 0.0:
                                self.static_locked[gy, gx] = False
                    else:
                        self.static_misses[gy, gx] += 1
                        self.static_log_odds[gy, gx] = max(
                            config.STATIC_LOG_ODDS_MIN,
                            self.static_log_odds[gy, gx] + config.LOG_ODDS_MISS * 0.65,
                        )

            # 2. Endpoint hit update
            if hit and self.in_bounds(gx_end, gy_end):
                was_unobserved = not self.ever_observed[gy_end, gx_end]
                self.ever_observed[gy_end, gx_end] = True
                self.session_occ_obs[gy_end, gx_end] += 1

                # Distinguish NEW EXPLORATION (prior_state == -1) from TRUE CHANGE (prior_state == 0)!
                is_newly_explored_cell = was_unobserved or (
                    self.has_prior_map and self.prior_state[gy_end, gx_end] == -1
                )
                if is_newly_explored_cell and not self.session_newly_explored[gy_end, gx_end]:
                    self.session_newly_explored[gy_end, gx_end] = True
                    newly_explored.append((gx_end, gy_end))

                # Determine whether hit lies inside a known movable semantic object zone
                in_dynamic_obj = False
                for dcx, dcy, drad in dynamic_centers:
                    if math.hypot(ex - dcx, ey - dcy) <= drad:
                        in_dynamic_obj = True
                        break

                # Determine whether hit lies near an existing static wall (prevents 1-2 cell
                # pose-jitter wall fringes from polluting the Dynamic Occupancy layer!)
                near_static_wall = False
                if not in_dynamic_obj:
                    y0 = max(0, gy_end - 2)
                    y1 = min(self.height, gy_end + 3)
                    x0 = max(0, gx_end - 2)
                    x1 = min(self.width, gx_end + 3)
                    if np.any(self.static_locked[y0:y1, x0:x1]) or np.any(
                        self.static_log_odds[y0:y1, x0:x1] >= 1.2
                    ):
                        near_static_wall = True

                is_known_static_free = (
                    self.static_log_odds[gy_end, gx_end] < -0.6
                    and self.static_misses[gy_end, gx_end] >= 5
                )
                has_prior_map = self.has_prior_map and self.current_session > 1

                if (self.static_locked[gy_end, gx_end] or (near_static_wall and has_prior_map)) and not in_dynamic_obj:
                    # Confirmed static wall or immediate wall boundary -> reinforce static only, NOT dynamic!
                    if can_update_static and self.static_locked[gy_end, gx_end]:
                        self.static_contradictions[gy_end, gx_end] = 0
                        self.static_hits[gy_end, gx_end] += 1
                        self.static_log_odds[gy_end, gx_end] = min(
                            config.STATIC_LOG_ODDS_MAX,
                            self.static_log_odds[gy_end, gx_end] + config.LOG_ODDS_HIT * 0.5,
                        )
                elif is_newly_explored_cell and has_prior_map and not in_dynamic_obj:
                    # Previously UNKNOWN area discovered for the first time in a later session ->
                    # update Static map candidate, NEVER flag as a dynamic NEW_OBSTACLE change!
                    if can_update_static:
                        self.static_hits[gy_end, gx_end] += 1
                        self.static_log_odds[gy_end, gx_end] = min(
                            config.STATIC_LOG_ODDS_MAX,
                            self.static_log_odds[gy_end, gx_end] + config.LOG_ODDS_HIT,
                        )
                        prob = 1.0 / (1.0 + math.exp(-float(self.static_log_odds[gy_end, gx_end])))
                        if (
                            self.static_hits[gy_end, gx_end] >= config.STATIC_CONFIRM_OBS
                            and prob >= config.STATIC_LOCK_PROB
                        ):
                            self.static_locked[gy_end, gx_end] = True
                            self.static_contradictions[gy_end, gx_end] = 0
                elif in_dynamic_obj or is_known_static_free or has_prior_map:
                    # Dynamic layer update (re-confirming existing dynamic objects OR registering new ones)
                    if allow_dynamic_update:
                        self.dynamic_log_odds[gy_end, gx_end] = min(
                            config.DYNAMIC_LOG_ODDS_MAX,
                            self.dynamic_log_odds[gy_end, gx_end] + config.LOG_ODDS_HIT * 1.25,
                        )
                        self.dynamic_confidence[gy_end, gx_end] = min(
                            1.0, self.dynamic_confidence[gy_end, gx_end] + 0.15
                        )
                        self.dynamic_last_session[gy_end, gx_end] = self.current_session

                        # True NEW_OBSTACLE: ONLY if cell was CONFIRMED FREE in previous session
                        # (prior_state == 0), NOT near any prior static/dynamic obstacle (no jitter!),
                        # and consistently hit >= 5 times in current session!
                        if (
                            can_detect_change
                            and self.prior_state[gy_end, gx_end] == 0
                            and not self._prior_occ_dilated[gy_end, gx_end]
                            and not self.session_newly_occupied[gy_end, gx_end]
                            and self.session_occ_obs[gy_end, gx_end] >= 5
                            and self.dynamic_log_odds[gy_end, gx_end] >= 1.8
                        ):
                            self.session_newly_occupied[gy_end, gx_end] = True
                            newly_occupied.append((gx_end, gy_end))
                else:
                    # Initial mapping of unlabelled walls -> Static layer candidate
                    if can_update_static:
                        self.static_hits[gy_end, gx_end] += 1
                        self.static_log_odds[gy_end, gx_end] = min(
                            config.STATIC_LOG_ODDS_MAX,
                            self.static_log_odds[gy_end, gx_end] + config.LOG_ODDS_HIT,
                        )
                        prob = 1.0 / (1.0 + math.exp(-float(self.static_log_odds[gy_end, gx_end])))
                        if (
                            self.static_hits[gy_end, gx_end] >= config.STATIC_CONFIRM_OBS
                            and prob >= config.STATIC_LOCK_PROB
                        ):
                            self.static_locked[gy_end, gx_end] = True
                            self.static_contradictions[gy_end, gx_end] = 0

        return {
            "newly_occupied": newly_occupied,
            "newly_cleared": newly_cleared,
            "newly_explored": newly_explored,
        }

    # ------------------------------------------------------------------
    # Queries for planning, localization, and change detection
    # ------------------------------------------------------------------
    def get_static_probability(self) -> np.ndarray:
        return prob_from_log_odds(self.static_log_odds)

    def get_dynamic_probability(self) -> np.ndarray:
        return prob_from_log_odds(self.dynamic_log_odds)

    def get_combined_grid(self, include_dynamic: bool = True) -> np.ndarray:
        """Return tri-state occupancy grid: -1=unknown, 0=free, 1=occupied."""
        grid = np.full((self.height, self.width), -1, dtype=np.int8)
        static_p = self.get_static_probability()
        dyn_p = self.get_dynamic_probability()

        known_free = self.ever_observed & (static_p < config.OCCUPIED_THRESH)
        grid[known_free] = 0

        static_occ = (static_p >= config.OCCUPIED_THRESH) | self.static_locked
        grid[static_occ] = 1

        if include_dynamic:
            dyn_occ = dyn_p >= config.OCCUPIED_THRESH
            grid[dyn_occ] = 1

        return grid

    def get_inflated_obstacles(
        self,
        inflation_radius: float = config.INFLATION_RADIUS,
        include_dynamic: bool = True,
        treat_unknown_as_free: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (inflated_binary_obstacles, clearance_distance_cells) for safe A*."""
        combined = self.get_combined_grid(include_dynamic=include_dynamic)
        if treat_unknown_as_free:
            occ = combined == 1
        else:
            occ = combined != 0

        radius_cells = max(1, int(math.ceil(inflation_radius / self.resolution)))
        yy, xx = np.ogrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
        disk = (xx * xx + yy * yy) <= (radius_cells * radius_cells)
        inflated = binary_dilation(occ, structure=disk)
        clearance = distance_transform_edt(~occ).astype(np.float32)
        return inflated, clearance

    def is_region_observed_empty(
        self,
        cx: float,
        cy: float,
        radius: float = 0.35,
        min_free_ratio: float = config.VERIFY_FREE_RATIO,
    ) -> Tuple[bool, float, float]:
        """Check whether a region was genuinely observed empty in the current session.

        Returns (is_empty, observed_fraction, free_fraction).
        Crucially returns False if the region was never observed (e.g. behind a closed door)!
        """
        gx_c, gy_c = self.world_to_grid(cx, cy)
        r_cells = max(1, int(math.ceil(radius / self.resolution)))
        total = 0
        observed = 0
        observed_free = 0

        for gy in range(max(0, gy_c - r_cells), min(self.height, gy_c + r_cells + 1)):
            for gx in range(max(0, gx_c - r_cells), min(self.width, gx_c + r_cells + 1)):
                wx, wy = self.grid_to_world(gx, gy)
                if math.hypot(wx - cx, wy - cy) > radius:
                    continue
                total += 1
                f_obs = int(self.session_free_obs[gy, gx])
                o_obs = int(self.session_occ_obs[gy, gx])
                if f_obs + o_obs > 0:
                    observed += 1
                    if f_obs >= 2 and f_obs > o_obs * 2 and self.dynamic_log_odds[gy, gx] < 0.2:
                        observed_free += 1

        if total == 0:
            return False, 0.0, 0.0
        obs_frac = observed / total
        free_frac = observed_free / total
        return (obs_frac >= min_free_ratio and free_frac >= min_free_ratio), obs_frac, free_frac

    def coverage_ratio(self) -> float:
        """Fraction of building cells observed at least once."""
        return float(np.mean(self.ever_observed))

    # ------------------------------------------------------------------
    # Persistence (NPZ + JSON metadata)
    # ------------------------------------------------------------------
    def save(self, path_prefix: str | Path) -> Path:
        prefix = Path(path_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = prefix.with_suffix(".npz")
        np.savez_compressed(
            npz_path,
            static_log_odds=self.static_log_odds,
            static_hits=self.static_hits,
            static_misses=self.static_misses,
            static_locked=self.static_locked,
            static_contradictions=self.static_contradictions,
            dynamic_log_odds=self.dynamic_log_odds,
            dynamic_confidence=self.dynamic_confidence,
            dynamic_last_session=self.dynamic_last_session,
            ever_observed=self.ever_observed,
            prior_state=self.prior_state,
            session_newly_explored=self.session_newly_explored,
            session_newly_occupied=self.session_newly_occupied,
            session_newly_cleared=self.session_newly_cleared,
            meta=np.array(
                [self.x_min, self.x_max, self.y_min, self.y_max, self.resolution, self.current_session],
                dtype=np.float64,
            ),
        )
        return npz_path

    @classmethod
    def load(cls, path_prefix: str | Path) -> "OccupancyMap":
        prefix = Path(path_prefix)
        npz_path = prefix if prefix.suffix == ".npz" else prefix.with_suffix(".npz")
        data = np.load(npz_path)
        meta = data["meta"]
        obj = cls(
            x_min=float(meta[0]),
            x_max=float(meta[1]),
            y_min=float(meta[2]),
            y_max=float(meta[3]),
            resolution=float(meta[4]),
        )
        obj.current_session = int(meta[5])
        obj.static_log_odds = data["static_log_odds"].astype(np.float32)
        obj.static_hits = data["static_hits"].astype(np.int32)
        obj.static_misses = data["static_misses"].astype(np.int32)
        obj.static_locked = data["static_locked"].astype(bool)
        obj.static_contradictions = data["static_contradictions"].astype(np.int32)
        obj.dynamic_log_odds = data["dynamic_log_odds"].astype(np.float32)
        obj.dynamic_confidence = data["dynamic_confidence"].astype(np.float32)
        obj.dynamic_last_session = data["dynamic_last_session"].astype(np.int32)
        obj.ever_observed = data["ever_observed"].astype(bool)
        if "prior_state" in data:
            obj.prior_state = data["prior_state"].astype(np.int8)
        if "session_newly_explored" in data:
            obj.session_newly_explored = data["session_newly_explored"].astype(bool)
        if "session_newly_occupied" in data:
            obj.session_newly_occupied = data["session_newly_occupied"].astype(bool)
        if "session_newly_cleared" in data:
            obj.session_newly_cleared = data["session_newly_cleared"].astype(bool)
        obj.has_prior_map = True
        return obj
