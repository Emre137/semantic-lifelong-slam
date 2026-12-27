"""Wheel Odometry + IMU/Gyro + Correlative LiDAR Scan Matching + Active Localization.

Simplified academic SLAM localization prototype:
- Predicts pose using differential-drive wheel encoders fused with IMU yaw.
- Corrects drift via correlative 2D LiDAR scan-to-static-map matching.
- Uses permanent structural landmarks when visible to anchor position and reduce uncertainty.
- Tracks localization uncertainty/confidence and signals Active Localization when
  confidence drops below threshold.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from mapping import OccupancyMap


class Localizer:
    """Dead-reckoning + scan-matching + landmark-assisted localizer."""

    def __init__(
        self,
        initial_pose: Tuple[float, float, float] = (-5.6, 0.45, 0.0),
        known_landmarks: Optional[List[Dict]] = None,
    ) -> None:
        self.x = float(initial_pose[0])
        self.y = float(initial_pose[1])
        self.theta = config.normalize_angle(float(initial_pose[2]))

        self.prev_left_enc: Optional[float] = None
        self.prev_right_enc: Optional[float] = None
        self.prev_imu_yaw: Optional[float] = None

        self.total_distance: float = 0.0
        self.uncertainty: float = 0.05  # Low initial uncertainty at known dock
        self.confidence: float = math.exp(-self.uncertainty)

        self.known_landmarks: List[Dict] = list(known_landmarks or [])
        self.scan_match_count: int = 0
        self.landmark_correction_count: int = 0
        self.active_localization_triggers: int = 0
        self._step_counter: int = 0

    def reset_pose(self, pose: Tuple[float, float, float]) -> None:
        """Reset to known start dock pose at the start of a new session."""
        self.x = float(pose[0])
        self.y = float(pose[1])
        self.theta = config.normalize_angle(float(pose[2]))
        self.prev_left_enc = None
        self.prev_right_enc = None
        self.prev_imu_yaw = None
        self.total_distance = 0.0
        self.uncertainty = 0.05
        self.confidence = math.exp(-self.uncertainty)
        self._step_counter = 0

    @property
    def pose(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.theta)

    def predict_odometry(
        self,
        left_enc: float,
        right_enc: float,
        imu_yaw: Optional[float] = None,
        gyro_z: Optional[float] = None,
        dt: float = 0.032,
    ) -> Tuple[float, float, float]:
        """Update estimated pose from differential-drive wheel encoders + IMU/gyro."""
        if self.prev_left_enc is None or self.prev_right_enc is None:
            self.prev_left_enc = left_enc
            self.prev_right_enc = right_enc
            self.prev_imu_yaw = imu_yaw
            return self.pose

        d_left = (left_enc - self.prev_left_enc) * config.WHEEL_RADIUS
        d_right = (right_enc - self.prev_right_enc) * config.WHEEL_RADIUS
        self.prev_left_enc = left_enc
        self.prev_right_enc = right_enc

        d_center = 0.5 * (d_left + d_right)
        d_theta_odom = (d_right - d_left) / config.WHEEL_SEPARATION

        # Fuse wheel-odometry rotation with IMU/Gyro to reduce slip-induced heading error
        if imu_yaw is not None and self.prev_imu_yaw is not None:
            d_theta_imu = config.normalize_angle(imu_yaw - self.prev_imu_yaw)
            d_theta = 0.10 * d_theta_odom + 0.90 * d_theta_imu
            self.prev_imu_yaw = imu_yaw
        elif gyro_z is not None:
            d_theta = 0.35 * d_theta_odom + 0.65 * (gyro_z * dt)
        else:
            d_theta = d_theta_odom

        mid_theta = self.theta + 0.5 * d_theta
        self.x += d_center * math.cos(mid_theta)
        self.y += d_center * math.sin(mid_theta)
        self.theta = config.normalize_angle(self.theta + d_theta)

        step_dist = abs(d_center)
        self.total_distance += step_dist

        # Uncertainty grows with motion (dead-reckoning drift accumulation)
        self.uncertainty += (
            step_dist * config.ODOM_DRIFT_PER_METER
            + abs(d_theta) * config.ODOM_DRIFT_PER_RAD
        )
        self.uncertainty = min(2.5, self.uncertainty)
        self.confidence = math.exp(-self.uncertainty)
        self._step_counter += 1
        return self.pose

    def correct_with_scan_matching(
        self,
        occ_map: OccupancyMap,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range: float = 6.0,
        search_xy: float = 0.16,
        search_theta: float = 0.08,
        force: bool = False,
    ) -> bool:
        """Correlative 2D scan-to-static-map matching for drift correction.

        Evaluates candidate poses around the odometry prediction strictly against
        confirmed Static Map structure so dynamic obstacles do not corrupt pose.
        """
        if not force and (self._step_counter % config.SCAN_MATCH_EVERY_N_STEPS != 0):
            return False

        # Need enough static wall cells to match reliably
        static_p = occ_map.get_static_probability()
        static_walls = (static_p >= 0.68) | occ_map.static_locked
        if int(np.sum(static_walls)) < 40:
            return False

        # Extract valid finite hit rays (subsampled for fast real-time matching)
        valid = np.isfinite(ranges) & (ranges >= 0.20) & (ranges < max_range - 0.20)
        idx = np.where(valid)[0][::3]
        if len(idx) < 12:
            return False
        r_sub = ranges[idx]
        a_sub = angles[idx]

        # Precompute slight dilation of static wall score field for smooth matching
        score_field = static_walls.astype(np.float32)
        # Add neighbor halo (1 cell) with 0.45 weight for smooth gradient
        halo = np.zeros_like(score_field)
        halo[1:, :] = np.maximum(halo[1:, :], score_field[:-1, :])
        halo[:-1, :] = np.maximum(halo[:-1, :], score_field[1:, :])
        halo[:, 1:] = np.maximum(halo[:, 1:], score_field[:, :-1])
        halo[:, :-1] = np.maximum(halo[:, :-1], score_field[:, 1:])
        score_field = np.maximum(score_field, 0.45 * halo)

        # Widen search window slightly when uncertainty is elevated
        scale = 1.5 if self.uncertainty > 0.35 else 1.0
        dxs = np.linspace(-search_xy * scale, search_xy * scale, 5)
        dys = np.linspace(-search_xy * scale, search_xy * scale, 5)
        dths = np.linspace(-search_theta * scale, search_theta * scale, 5)

        best_score = -1.0
        best_pose = (self.x, self.y, self.theta)
        base_score = -1.0

        inv_res = 1.0 / occ_map.resolution
        w = occ_map.width
        h = occ_map.height
        x_min = occ_map.x_min
        y_min = occ_map.y_min

        for dth in dths:
            th = self.theta + float(dth)
            cos_a = np.cos(th + a_sub)
            sin_a = np.sin(th + a_sub)
            px_rel = r_sub * cos_a
            py_rel = r_sub * sin_a

            for dx in dxs:
                cx = self.x + float(dx)
                gx = np.floor((cx + px_rel - x_min) * inv_res).astype(np.int32)
                for dy in dys:
                    cy = self.y + float(dy)
                    gy = np.floor((cy + py_rel - y_min) * inv_res).astype(np.int32)
                    in_b = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
                    if not np.any(in_b):
                        continue
                    raw_score = float(np.mean(score_field[gy[in_b], gx[in_b]]))
                    # Small motion prior favors predictions close to odometry
                    prior_pen = 0.08 * (dx * dx + dy * dy) + 0.05 * (dth * dth)
                    total_score = raw_score - prior_pen
                    if abs(dx) < 1e-6 and abs(dy) < 1e-6 and abs(dth) < 1e-6:
                        base_score = total_score
                    if total_score > best_score:
                        best_score = total_score
                        best_pose = (cx, cy, config.normalize_angle(th))

        # Apply smooth damped correction if static scan match is solid
        if best_score >= 0.30:
            alpha = 0.55 if best_score >= base_score + 0.015 else 0.25
            self.x = (1.0 - alpha) * self.x + alpha * best_pose[0]
            self.y = (1.0 - alpha) * self.y + alpha * best_pose[1]
            d_th = config.normalize_angle(best_pose[2] - self.theta)
            self.theta = config.normalize_angle(self.theta + alpha * d_th)

            # Reduce uncertainty proportionally to scan match quality
            reduction = 0.28 * min(1.0, best_score / 0.55)
            self.uncertainty = max(0.06, self.uncertainty * (1.0 - reduction))
            self.confidence = math.exp(-self.uncertainty)
            self.scan_match_count += 1
            return True

        return False

    def correct_with_landmark(
        self,
        observed_world_pos: Tuple[float, float],
        max_assoc_dist: float = 0.85,
    ) -> Optional[str]:
        """Use a perceived permanent landmark to anchor pose and reduce uncertainty."""
        if not self.known_landmarks:
            return None

        ox, oy = observed_world_pos
        best_lm = None
        best_dist = float("inf")
        for lm in self.known_landmarks:
            lx, ly = lm["position"]
            d = math.hypot(ox - lx, oy - ly)
            if d < best_dist:
                best_dist = d
                best_lm = lm

        if best_lm is None or best_dist > max_assoc_dist:
            return None

        # Shift estimated pose smoothly toward landmark consistency
        lx, ly = best_lm["position"]
        err_x = lx - ox
        err_y = ly - oy
        gain = 0.15
        self.x += gain * err_x
        self.y += gain * err_y
        self.uncertainty = max(0.05, self.uncertainty * 0.55)
        self.confidence = math.exp(-self.uncertainty)
        self.landmark_correction_count += 1
        return str(best_lm["id"])

    def needs_active_localization(self) -> bool:
        """True when localization confidence drops below safe mapping/navigation threshold."""
        return self.confidence < config.ACTIVE_LOC_TRIGGER_CONF

    def nearest_landmark_position(self) -> Optional[Tuple[float, float]]:
        """Return nearest known permanent landmark for Active Localization recovery."""
        if not self.known_landmarks:
            return None
        best_pos = None
        best_d = float("inf")
        for lm in self.known_landmarks:
            lx, ly = lm["position"]
            d = math.hypot(lx - self.x, ly - self.y)
            if d < best_d:
                best_d = d
                best_pos = (float(lx), float(ly))
        return best_pos

    def can_update_static_map(self) -> bool:
        """Gate permanent static map updates when localization confidence is low."""
        return self.confidence >= config.MIN_LOC_CONF_FOR_STATIC_UPDATE
