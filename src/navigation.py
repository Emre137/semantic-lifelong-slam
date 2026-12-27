"""A* global path planning, path validation, and differential-drive motion control."""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from mapping import OccupancyMap, bresenham_line


class AStarPlanner:
    """8-connected A* planner on the inflated occupancy grid with clearance preference."""

    NEIGHBORS = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ]

    def __init__(self, inflation_radius: float = config.INFLATION_RADIUS) -> None:
        self.inflation_radius = float(inflation_radius)

    def _find_nearest_free(
        self,
        cell: Tuple[int, int],
        inflated: np.ndarray,
        max_radius: int = 8,
    ) -> Optional[Tuple[int, int]]:
        h, w = inflated.shape
        cx, cy = cell
        if 0 <= cx < w and 0 <= cy < h and not inflated[cy, cx]:
            return (cx, cy)
        best = None
        best_d2 = float("inf")
        for r in range(1, max_radius + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and not inflated[ny, nx]:
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nx, ny)
            if best is not None:
                return best
        return None

    def find_approach_point(
        self,
        occ_map: OccupancyMap,
        target_world: Tuple[float, float],
        robot_world: Tuple[float, float],
        include_dynamic: bool = True,
        min_standoff: float = 0.72,
        max_standoff: float = 1.45,
    ) -> Optional[Tuple[float, float]]:
        """Find a safe navigable vantage point near a target object (which itself is occupied)."""
        inflated, clearance = occ_map.get_inflated_obstacles(
            inflation_radius=self.inflation_radius,
            include_dynamic=include_dynamic,
            treat_unknown_as_free=True,
        )
        tx, ty = target_world
        rx, ry = robot_world
        best_pt: Optional[Tuple[float, float]] = None
        best_cost = float("inf")

        # Sample candidate rings around target
        for dist in (0.85, 1.05, 1.25, 1.45, 0.72):
            if dist < min_standoff or dist > max_standoff:
                continue
            for deg in range(0, 360, 20):
                ang = math.radians(deg)
                px = tx + dist * math.cos(ang)
                py = ty + dist * math.sin(ang)
                gx, gy = occ_map.world_to_grid(px, py)
                if not occ_map.in_bounds(gx, gy) or inflated[gy, gx]:
                    continue
                # Ensure line of sight from vantage point to target isn't blocked by a wall
                tgx, tgy = occ_map.world_to_grid(tx, ty)
                ray = bresenham_line(gx, gy, tgx, tgy)
                static_p = occ_map.get_static_probability()
                wall_hit = False
                for r_gx, r_gy in ray[:-3]:
                    if occ_map.in_bounds(r_gx, r_gy) and (
                        static_p[r_gy, r_gx] >= 0.72 or occ_map.static_locked[r_gy, r_gx]
                    ):
                        wall_hit = True
                        break
                if wall_hit:
                    continue
                # Prefer good clearance, comfortable standoff ~0.95m, and proximity to robot
                cost = (
                    abs(dist - 0.95) * 2.0
                    + 0.15 * math.hypot(px - rx, py - ry)
                    - 0.25 * min(float(clearance[gy, gx]), 8.0)
                )
                if cost < best_cost:
                    best_cost = cost
                    best_pt = (px, py)

        return best_pt

    def plan(
        self,
        occ_map: OccupancyMap,
        start_world: Tuple[float, float],
        goal_world: Tuple[float, float],
        include_dynamic: bool = True,
        allow_goal_snap: bool = True,
    ) -> Optional[List[Tuple[float, float]]]:
        """Compute a smooth collision-free waypoint path using A* on the inflated grid."""
        inflated, clearance = occ_map.get_inflated_obstacles(
            inflation_radius=self.inflation_radius,
            include_dynamic=include_dynamic,
            treat_unknown_as_free=True,
        )

        start_cell = occ_map.world_to_grid(*start_world)
        goal_cell = occ_map.world_to_grid(*goal_world)

        if not occ_map.in_bounds(*start_cell) or not occ_map.in_bounds(*goal_cell):
            return None

        # Snap start slightly if robot clipped an inflation border
        s_free = self._find_nearest_free(start_cell, inflated, max_radius=5)
        if s_free is None:
            return None

        if inflated[goal_cell[1], goal_cell[0]]:
            if not allow_goal_snap:
                return None
            g_free = self._find_nearest_free(goal_cell, inflated, max_radius=12)
            if g_free is None:
                return None
        else:
            g_free = goal_cell

        # Guard: ensure snapped goal is still in the same room/side of any wall/door
        if math.hypot(
            (g_free[0] - goal_cell[0]) * occ_map.resolution,
            (g_free[1] - goal_cell[1]) * occ_map.resolution,
        ) > 1.35:
            return None

        h, w = inflated.shape
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (0.0, 0.0, s_free))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {s_free: 0.0}
        closed = set()

        while open_heap:
            _, cur_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == g_free:
                raw_cells = self._reconstruct(came_from, current)
                pruned = self._prune_line_of_sight(raw_cells, inflated)
                waypoints = [occ_map.grid_to_world(gx, gy) for gx, gy in pruned]
                if not waypoints:
                    waypoints = [occ_map.grid_to_world(*g_free)]
                return waypoints
            closed.add(current)

            cx, cy = current
            for dx, dy, step_cost in self.NEIGHBORS:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if inflated[ny, nx]:
                    continue
                # Prevent corner-cutting through diagonal obstacle pinch points
                if dx != 0 and dy != 0 and (inflated[cy, nx] or inflated[ny, cx]):
                    continue

                # Clearance penalty keeps robot centered in corridors & wide of pillar corners
                clr = float(clearance[ny, nx])
                clr_pen = 1.15 / max(clr, 0.7) if clr < 8.5 else 0.0
                tentative_g = cur_g + step_cost + clr_pen

                nxt = (nx, ny)
                if tentative_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = current
                    heur = math.hypot(g_free[0] - nx, g_free[1] - ny)
                    heapq.heappush(open_heap, (tentative_g + heur * 1.001, tentative_g, nxt))

        return None

    def _reconstruct(
        self,
        came_from: Dict[Tuple[int, int], Tuple[int, int]],
        current: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def _prune_line_of_sight(
        self,
        cells: List[Tuple[int, int]],
        inflated: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """Simplify grid path by skipping collinear / line-of-sight intermediate cells."""
        if len(cells) <= 2:
            return cells
        pruned = [cells[0]]
        anchor_idx = 0
        while anchor_idx < len(cells) - 1:
            farthest = anchor_idx + 1
            # Keep pruned segments <= 1.0m so paths pass cleanly through doorway centers without corner-cutting
            for cand_idx in range(min(len(cells) - 1, anchor_idx + 10), anchor_idx + 1, -1):
                if self._segment_clear(cells[anchor_idx], cells[cand_idx], inflated):
                    farthest = cand_idx
                    break
            pruned.append(cells[farthest])
            anchor_idx = farthest
        return pruned

    def _segment_clear(
        self,
        c0: Tuple[int, int],
        c1: Tuple[int, int],
        inflated: np.ndarray,
    ) -> bool:
        for gx, gy in bresenham_line(c0[0], c0[1], c1[0], c1[1]):
            if inflated[gy, gx]:
                return False
        return True

    def is_path_blocked(
        self,
        occ_map: OccupancyMap,
        robot_pos: Tuple[float, float],
        remaining_waypoints: List[Tuple[float, float]],
        include_dynamic: bool = True,
    ) -> bool:
        """Check whether any remaining segment of the current route is now genuinely blocked."""
        if not remaining_waypoints:
            return False
        inflated, _ = occ_map.get_inflated_obstacles(
            inflation_radius=config.ROBOT_RADIUS + 0.02,
            include_dynamic=include_dynamic,
            treat_unknown_as_free=True,
        )
        pts = [robot_pos] + list(remaining_waypoints)
        for i in range(len(pts) - 1):
            c0 = occ_map.world_to_grid(*pts[i])
            c1 = occ_map.world_to_grid(*pts[i + 1])
            ray = bresenham_line(c0[0], c0[1], c1[0], c1[1])
            # Skip immediate 5 cells (~0.5m) around robot to avoid doorway-edge jitter;
            # live LiDAR reactive avoidance already guards < 0.36m ahead.
            start_k = 5 if i == 0 else 0
            for gx, gy in ray[start_k:]:
                if occ_map.in_bounds(gx, gy) and inflated[gy, gx]:
                    return True
        return False


class MotionController:
    """Differential-drive waypoint follower with reactive LiDAR collision avoidance."""

    def __init__(self) -> None:
        self.waypoint_tol = 0.22
        self.heading_tol = 0.14

    def compute_wheel_speeds(
        self,
        pose: Tuple[float, float, float],
        target: Tuple[float, float],
        lidar_ranges: Optional[np.ndarray] = None,
        lidar_angles: Optional[np.ndarray] = None,
        allow_reactive_avoid: bool = True,
    ) -> Tuple[float, float, bool, bool]:
        """Compute (left_rad_s, right_rad_s, reached, front_blocked)."""
        rx, ry, rtheta = pose
        tx, ty = target
        dist = math.hypot(tx - rx, ty - ry)
        if dist <= self.waypoint_tol:
            return 0.0, 0.0, True, False

        desired_theta = math.atan2(ty - ry, tx - rx)
        ang_err = config.normalize_angle(desired_theta - rtheta)

        front_blocked = False
        min_front = 10.0
        left_clear = 10.0
        right_clear = 10.0

        if lidar_ranges is not None and lidar_angles is not None:
            valid = np.isfinite(lidar_ranges) & (lidar_ranges >= 0.14)
            front_mask = valid & (np.abs(lidar_angles) <= math.radians(32))
            if np.any(front_mask):
                min_front = float(np.min(lidar_ranges[front_mask]))
            left_mask = valid & (lidar_angles > math.radians(20)) & (lidar_angles < math.radians(75))
            right_mask = valid & (lidar_angles < -math.radians(20)) & (lidar_angles > -math.radians(75))
            if np.any(left_mask):
                left_clear = float(np.min(lidar_ranges[left_mask]))
            if np.any(right_mask):
                right_clear = float(np.min(lidar_ranges[right_mask]))

            if min_front < 0.29:
                front_blocked = True

        # Pure turn when misaligned
        if abs(ang_err) > 0.48:
            v = 0.0
            omega = max(-config.MAX_ANGULAR_SPEED, min(config.MAX_ANGULAR_SPEED, 2.4 * ang_err))
        elif front_blocked and allow_reactive_avoid:
            # Emergency collision avoidance: gently back away from edge/obstacle before turning
            v = -0.10 if min_front < 0.27 else -0.04
            turn_dir = 1.0 if left_clear >= right_clear else -1.0
            omega = 1.3 * turn_dir
        else:
            # Smooth proportional forward + heading control
            speed_scale = max(0.25, math.cos(ang_err))
            dist_scale = min(1.0, dist / 0.55)
            v = config.CRUISE_LINEAR_SPEED * speed_scale * dist_scale
            if min_front < 0.55:
                v *= 0.55
            omega = max(-config.MAX_ANGULAR_SPEED, min(config.MAX_ANGULAR_SPEED, 2.2 * ang_err))

        return self._unicycle_to_wheels(v, omega) + (False, front_blocked)

    def compute_turn_to_angle(
        self,
        current_theta: float,
        desired_theta: float,
        tol: float = 0.14,
    ) -> Tuple[float, float, bool]:
        """Rotate smoothly in place toward desired_theta."""
        err = config.normalize_angle(desired_theta - current_theta)
        if abs(err) <= tol:
            return 0.0, 0.0, True
        omega = max(-1.8, min(1.8, 2.5 * err))
        if abs(omega) < 0.45:
            omega = math.copysign(0.45, omega)
        vl, vr = self._unicycle_to_wheels(0.0, omega)
        return vl, vr, False

    def _unicycle_to_wheels(self, v: float, omega: float) -> Tuple[float, float]:
        v_left = v - 0.5 * omega * config.WHEEL_SEPARATION
        v_right = v + 0.5 * omega * config.WHEEL_SEPARATION
        w_left = max(-config.MAX_WHEEL_SPEED, min(config.MAX_WHEEL_SPEED, v_left / config.WHEEL_RADIUS))
        w_right = max(-config.MAX_WHEEL_SPEED, min(config.MAX_WHEEL_SPEED, v_right / config.WHEEL_RADIUS))
        return w_left, w_right
