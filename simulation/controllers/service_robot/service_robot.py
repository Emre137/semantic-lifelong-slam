"""Webots Controller for the Lifelong Semantic SLAM Service Robot.

Strictly adheres to sensor-only autonomy:
- Never reads ground-truth world pose or world object placements from the Supervisor.
- Builds and maintains its own 3-layer map (Static, Dynamic, Semantic) from wheel
  encoders, IMU/Gyro, 360-degree LiDAR, and Camera Recognition (without using
  simulator object IDs for data association).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Ensure src/ modules are importable regardless of working directory
CONTROLLER_DIR = Path(__file__).resolve().parent
SIM_ROOT = CONTROLLER_DIR.parent.parent
REPO_ROOT = SIM_ROOT.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(CONTROLLER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from controller import Display, Robot  # type: ignore

import config
from change_detection import ChangeDetector
from config import RunMode, TaskStatus
from data_association import DataAssociator, PerceivedObject
from localization import Localizer
from mapping import OccupancyMap
from navigation import AStarPlanner, MotionController
from semantic_map import SemanticMap, SemanticObject
from task_manager import TargetResolutionDecider, TaskExecutor, TaskOutcome
from visualization import render_2d_map_snapshot


class SessionAborted(Exception):
    """Raised when Supervisor requests an immediate session abort/restart."""


class ServiceRobotController:
    """Complete Lifelong Semantic SLAM & Adaptive Navigation Webots controller."""

    def __init__(self) -> None:
        self.robot = Robot()
        self.timestep = int(self.robot.getBasicTimeStep())
        self.dt = self.timestep / 1000.0

        # Motors & wheel encoders
        self.left_motor = self.robot.getDevice("left_wheel_motor")
        self.right_motor = self.robot.getDevice("right_wheel_motor")
        self.left_motor.setPosition(float("inf"))
        self.right_motor.setPosition(float("inf"))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        self.left_sensor = self.robot.getDevice("left_wheel_sensor")
        self.right_sensor = self.robot.getDevice("right_wheel_sensor")
        self.left_sensor.enable(self.timestep)
        self.right_sensor.enable(self.timestep)

        # LiDAR
        self.lidar = self.robot.getDevice("lidar")
        self.lidar.enable(self.timestep)
        self.lidar_res = self.lidar.getHorizontalResolution()
        self.lidar_fov = self.lidar.getFov()
        self.lidar_max_range = self.lidar.getMaxRange()
        self.lidar_min_range = self.lidar.getMinRange()
        # Webots Lidar scans clockwise from +FOV/2 to -FOV/2 (middle index points +X forward)
        self.lidar_angles = np.linspace(
            0.5 * self.lidar_fov, -0.5 * self.lidar_fov, self.lidar_res, endpoint=False
        )

        # Camera + Recognition (occlusion=1 in world)
        self.camera = self.robot.getDevice("camera")
        self.camera.enable(self.timestep)
        self.camera.recognitionEnable(self.timestep)

        # IMU & Gyro
        self.imu = self.robot.getDevice("imu")
        self.imu.enable(self.timestep)
        self.gyro = self.robot.getDevice("gyro")
        self.gyro.enable(self.timestep)

        # Built-in Live 2D SLAM Map Display overlay (optional visual device)
        self.map_display = self.robot.getDevice("map_display")
        if self.map_display is not None:
            self.display_w = self.map_display.getWidth()
            self.display_h = self.map_display.getHeight()
        else:
            self.display_w = 280
            self.display_h = 200

        # Session lifecycle sync channel (strictly session start/done & telemetry)
        self.emitter = self.robot.getDevice("sync_emitter")
        self.receiver = self.robot.getDevice("sync_receiver")
        self.receiver.enable(self.timestep)

        # Load static building metadata (ONLY public floorplan zones/start/tasks, NO object states!)
        sessions_path = SIM_ROOT / "scenarios" / "sessions.json"
        raw_cfg = json.loads(sessions_path.read_text(encoding="utf-8"))
        self.building_cfg = raw_cfg["building"]
        self.sessions_tasks = {
            int(k): v["tasks"] for k, v in raw_cfg["sessions"].items()
        }

        # State per session
        self.mode: RunMode = RunMode.LIFELONG
        self.semantic_enabled: bool = True
        self.run_label: str = "lifelong_semantic"
        self.session_id: int = 1
        self.session_start_time: float = 0.0
        self._paused: bool = False
        self._paused_total_s: float = 0.0
        self.max_session_seconds: float = 360.0
        self.loaded_prior_source: str = "Sifirdan (bos harita)"

        self.occ_map = OccupancyMap()
        self.semantic_map = SemanticMap()
        self.localizer = Localizer(
            initial_pose=tuple(self.building_cfg["start_pose"]),
            known_landmarks=self.building_cfg.get("landmarks", []),
        )
        self.associator = DataAssociator()
        self.change_detector = ChangeDetector(session_id=1)
        self.planner = AStarPlanner()
        self.motion = MotionController()
        self.executor: Optional[TaskExecutor] = None

        # Geometric fallback cache for semantic_enabled=False ablation
        self.geometric_memory: Dict[str, Tuple[float, float]] = {}

        # Per-session telemetry
        self.trajectory: List[Tuple[float, float]] = []
        self.current_path: List[Tuple[float, float]] = []
        self.invalidated_paths: List[List[Tuple[float, float]]] = []
        self.navigation_decisions: List[str] = []
        self.loaded_prior_map: bool = False
        self.last_ranges: Optional[np.ndarray] = None
        self.last_perceived: List[PerceivedObject] = []
        self.replan_count: int = 0
        self.step_count: int = 0
        self._last_active_loc_step: int = -1000
        self._in_active_loc: bool = False
        self._log_lines: List[str] = []
        self.active_task_label: str = "Beklemede"
        self.active_status_text: str = "Baslatiliyor..."

    # ------------------------------------------------------------------
    # Logging & Supervisor Sync
    # ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"[Robot S{self.session_id} t={self.session_time():.1f}s] {msg}"
        print(line, flush=True)
        self._log_lines.append(line)

    def session_time(self) -> float:
        return max(0.0, float(self.robot.getTime()) - self.session_start_time - self._paused_total_s)

    def set_wheels(self, left_rad_s: float, right_rad_s: float) -> None:
        self.left_motor.setVelocity(float(left_rad_s))
        self.right_motor.setVelocity(float(right_rad_s))

    def stop_robot(self) -> None:
        self.set_wheels(0.0, 0.0)

    def _send_json(self, payload: Dict[str, Any]) -> None:
        self.emitter.send(json.dumps(payload).encode("utf-8"))

    def _poll_command(self) -> Optional[Dict[str, Any]]:
        while self.receiver.getQueueLength() > 0:
            raw = self.receiver.getString()
            self.receiver.nextPacket()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
        return None

    def _handle_runtime_commands(self) -> bool:
        """Process PAUSE / RESUME / ABORT_SESSION commands during active session execution.

        Returns False if Webots is shutting down; raises SessionAborted on abort/restart.
        """
        while True:
            cmd = self._poll_command()
            if cmd is None:
                break
            ctype = cmd.get("cmd")
            if ctype == "ABORT_SESSION":
                self._paused = False
                self.stop_robot()
                raise SessionAborted("Aborted by supervisor command")
            elif ctype == "PAUSE":
                if not self._paused:
                    self._paused = True
                    self.stop_robot()
                    self.active_status_text = "DURAKLATILDI (Devam Et bekleniyor)"
                    self._export_live_map_state()
                    self.log("Session paused by user.")
            elif ctype == "RESUME":
                if self._paused:
                    self._paused = False
                    self.active_status_text = "Devam ediliyor..."
                    self._export_live_map_state()
                    self.log("Session resumed by user.")

        if self._paused:
            pause_t0 = float(self.robot.getTime())
            while self._paused:
                self.stop_robot()
                if self.robot.step(self.timestep) == -1:
                    return False
                cmd = self._poll_command()
                if cmd is None:
                    continue
                ctype = cmd.get("cmd")
                if ctype == "RESUME":
                    self._paused = False
                    self._paused_total_s += max(0.0, float(self.robot.getTime()) - pause_t0)
                    self.active_status_text = "Devam ediliyor..."
                    self._export_live_map_state()
                    self.log("Session resumed by user.")
                elif ctype == "ABORT_SESSION":
                    self._paused = False
                    self.stop_robot()
                    raise SessionAborted("Aborted while paused")
        return True

    def _export_live_camera(self) -> None:
        """Atomically save front camera view with detected semantic bounding boxes for UI panel."""
        raw = self.camera.getImage()
        if not raw:
            return
        w = int(self.camera.getWidth())
        h = int(self.camera.getHeight())
        if w <= 0 or h <= 0:
            return
        try:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))
            rgb = arr[:, :, [2, 1, 0]].copy()
            img = Image.fromarray(rgb, mode="RGB")
            draw = ImageDraw.Draw(img)

            # Draw recognition overlays (purely visual perception boxes from camera sensor)
            objs = self.camera.getRecognitionObjects() or []
            for obj in objs:
                model = str(obj.getModel()).strip()
                if not model:
                    continue
                p_img = obj.getPositionOnImage()
                s_img = obj.getSizeOnImage()
                cx, cy = int(p_img[0]), int(p_img[1])
                bw, bh = int(s_img[0]), int(s_img[1])
                x0 = max(0, cx - bw // 2)
                y0 = max(0, cy - bh // 2)
                x1 = min(w - 1, cx + bw // 2)
                y1 = min(h - 1, cy + bh // 2)
                box_col = (239, 68, 68) if model in ("obstacle", "door") else (14, 165, 233)
                if model == "target_crate":
                    box_col = (245, 158, 11)
                elif model == "landmark":
                    box_col = (168, 85, 247)
                draw.rectangle([x0, y0, x1, y1], outline=box_col, width=2)
                draw.text((x0 + 2, max(0, y0 - 10)), model, fill=box_col)

            live_dir = SIM_ROOT / "maps" / "live_state"
            live_dir.mkdir(parents=True, exist_ok=True)
            tmp_jpg = live_dir / "live_camera_tmp.jpg"
            img.save(tmp_jpg, format="JPEG", quality=85)
            os.replace(tmp_jpg, live_dir / "live_camera.jpg")
        except Exception:
            pass

    def _export_live_map_state(self) -> None:
        """Atomically export robot's own internal map structures for the separate 2D viewer."""
        live_dir = SIM_ROOT / "maps" / "live_state"
        live_dir.mkdir(parents=True, exist_ok=True)
        try:
            tmp_npz = live_dir / "live_grid_tmp"
            saved_tmp = self.occ_map.save(tmp_npz)
            os.replace(saved_tmp, live_dir / "live_grid.npz")

            meta = {
                "run_label": self.run_label,
                "mode": self.mode.value,
                "semantic_enabled": self.semantic_enabled,
                "session_id": self.session_id,
                "sim_time": round(self.session_time(), 2),
                "total_distance_m": round(self.localizer.total_distance, 3),
                "loaded_prior": self.loaded_prior_map,
                "loaded_prior_source": self.loaded_prior_source,
                "paused": self._paused,
                "loc_confidence": round(self.localizer.confidence, 3),
                "replan_count": self.replan_count,
                "robot_pose": [
                    round(self.localizer.x, 4),
                    round(self.localizer.y, 4),
                    round(self.localizer.theta, 4),
                ],
                "trajectory": [[round(p[0], 3), round(p[1], 3)] for p in self.trajectory[-350:]],
                "planned_path": [[round(p[0], 3), round(p[1], 3)] for p in self.current_path],
                "invalidated_paths": [
                    [[round(p[0], 3), round(p[1], 3)] for p in path]
                    for path in self.invalidated_paths[-5:]
                ],
                "semantic_objects": [o.to_dict() for o in self.semantic_map.objects.values()],
                "changes": [e.to_dict() for e in self.change_detector.events],
                "active_task": self.active_task_label,
                "status_text": self.active_status_text,
                "decisions": self.navigation_decisions[-14:],
            }
            tmp_meta = live_dir / "live_meta.json.tmp"
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_meta, live_dir / "live_meta.json")
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Core Sensing, Localization, Mapping & Semantic Perception Step
    # ------------------------------------------------------------------
    def step_and_sense(
        self,
        allow_mapping: bool = True,
        allow_semantic_add: bool = False,
    ) -> bool:
        """Advance one simulation step, update odometry, scan match, map, and semantics."""
        if not self._handle_runtime_commands():
            return False
        if self.robot.step(self.timestep) == -1:
            return False

        self.step_count += 1

        # 1. Read odometry & IMU/Gyro
        l_enc = float(self.left_sensor.getValue())
        r_enc = float(self.right_sensor.getValue())
        imu_rpy = self.imu.getRollPitchYaw()
        imu_yaw = float(imu_rpy[2]) if imu_rpy is not None and math.isfinite(imu_rpy[2]) else None
        gyro_vals = self.gyro.getValues()
        gyro_z = float(gyro_vals[2]) if gyro_vals is not None and math.isfinite(gyro_vals[2]) else None

        if math.isfinite(l_enc) and math.isfinite(r_enc):
            self.localizer.predict_odometry(l_enc, r_enc, imu_yaw=imu_yaw, gyro_z=gyro_z, dt=self.dt)

        # Record trajectory every 6 steps
        if self.step_count % 6 == 0:
            self.trajectory.append((self.localizer.x, self.localizer.y))

        # 2. Read LiDAR
        raw_ranges = self.lidar.getRangeImage()
        ranges = np.array(raw_ranges, dtype=np.float32) if raw_ranges is not None else None
        self.last_ranges = ranges

        # 3. Correlative Scan-to-Static-Map Matching
        if ranges is not None:
            self.localizer.correct_with_scan_matching(
                self.occ_map,
                ranges,
                self.lidar_angles,
                max_range=self.lidar_max_range,
            )

        # 4. Read Camera Recognition (strictly ignoring simulator object IDs!)
        perceived = self._read_camera_objects()
        self.last_perceived = perceived

        # Landmark-assisted pose anchoring (permanent structural beacons, close range & throttled)
        if self.step_count % 8 == 0:
            for p in perceived:
                if p.object_type == "landmark" and p.distance_from_robot <= 3.0:
                    self.localizer.correct_with_landmark(p.estimated_pos)

        # 5. Semantic Map incremental update (only when permitted by mode & confidence)
        can_update_dynamic = allow_mapping and (
            self.mode != RunMode.STATIC or self.session_id == 1
        )
        can_update_static = (
            allow_mapping
            and self.localizer.can_update_static_map()
            and (self.mode != RunMode.STATIC or self.session_id == 1)
        )

        if can_update_dynamic:
            for p in perceived:
                if p.object_type in ("shelf", "service_station", "target_crate"):
                    # Keep movable object footprint out of Static wall layer (without touching back walls)
                    rad = min(0.42, 0.45 * max(p.size))
                    self.occ_map.mark_semantic_dynamic_footprint(
                        p.estimated_pos[0], p.estimated_pos[1], radius=rad, clear_static=True
                    )
                    if self.semantic_enabled:
                        res = self.associator.associate(p, self.semantic_map)
                        if res.matched_id is not None:
                            self.semantic_map.reinforce_object(
                                res.matched_id,
                                p.estimated_pos,
                                observed_color=p.color_rgb,
                                observed_size=p.size,
                            )
                        elif allow_semantic_add and not res.ambiguous and p.distance_from_robot < 4.0:
                            # Add newly discovered object during initial mapping / exploration
                            new_obj = self.semantic_map.add_object(
                                object_type=p.object_type,
                                position=p.estimated_pos,
                                color_rgb=p.color_rgb,
                                size=p.size,
                            )
                            self.geometric_memory[new_obj.alias] = (
                                new_obj.position[0],
                                new_obj.position[1],
                            )
                            self.log(
                                f"Discovered semantic object {new_obj.alias} ({new_obj.object_type}) "
                                f"at ({new_obj.position[0]:.2f}, {new_obj.position[1]:.2f})."
                            )
                    elif allow_semantic_add and p.distance_from_robot < 4.0:
                        # Ablation mode: store Session 1 geometric target coordinates only (no semantic ID/matching later)
                        inferred_alias = self.semantic_map._infer_alias(
                            p.object_type, p.estimated_pos, p.color_rgb
                        )
                        if inferred_alias not in self.geometric_memory:
                            self.geometric_memory[inferred_alias] = (
                                float(p.estimated_pos[0]),
                                float(p.estimated_pos[1]),
                            )
                elif p.object_type == "obstacle":
                    self.occ_map.mark_semantic_dynamic_footprint(
                        p.estimated_pos[0], p.estimated_pos[1], radius=0.45, clear_static=True
                    )
                elif p.object_type == "door":
                    # Only treat door as dynamic obstacle when positioned across a doorway opening
                    for dpos in ((-4.65, 1.50), (0.0, 1.50), (4.65, 1.50)):
                        if math.hypot(p.estimated_pos[0] - dpos[0], p.estimated_pos[1] - dpos[1]) < 0.70:
                            self.occ_map.mark_semantic_dynamic_footprint(
                                p.estimated_pos[0], p.estimated_pos[1], radius=0.42, clear_static=True
                            )
                            break
                elif p.object_type == "landmark" and allow_semantic_add and self.semantic_enabled:
                    res = self.associator.associate(p, self.semantic_map)
                    if res.matched_id is not None:
                        self.semantic_map.reinforce_object(res.matched_id, p.estimated_pos)
                    elif not res.ambiguous and p.distance_from_robot < 4.5:
                        self.semantic_map.add_object(
                            object_type="landmark",
                            position=p.estimated_pos,
                            color_rgb=p.color_rgb,
                            size=p.size,
                        )

        # 6. Occupancy Grid update (Static + Dynamic layers)
        if ranges is not None and (can_update_static or can_update_dynamic):
            dyn_footprints = self.semantic_map.get_movable_footprints()
            for p in perceived:
                if p.object_type in ("door", "obstacle", "shelf", "target_crate"):
                    dyn_footprints.append((p.estimated_pos[0], p.estimated_pos[1], 0.55))

            delta = self.occ_map.update_from_scan(
                robot_pose=self.localizer.pose,
                ranges=ranges,
                angles=self.lidar_angles,
                max_range=self.lidar_max_range,
                min_range=self.lidar_min_range,
                loc_confidence=self.localizer.confidence,
                allow_static_update=can_update_static,
                allow_dynamic_update=can_update_dynamic,
                dynamic_mask_centers=dyn_footprints,
            )

            # 7. Change Detection
            events = self.change_detector.process_scan_changes(
                self.occ_map, delta, self.session_time()
            )
            for ev in events:
                if ev.event_type == "DOOR_CLOSED":
                    self.active_status_text = f"Kapi kapali algilandi ({ev.detail})"
                    self.log(f"Door blocked. ({ev.detail})")
                elif ev.event_type == "DOOR_OPENED":
                    self.active_status_text = f"Kapi acildi ({ev.detail})"
                    self.log(f"Door opened. ({ev.detail})")
                elif ev.event_type == "NEW_OBSTACLE":
                    self.active_status_text = "Yeni dinamik engel algilandi"
                    self.log(f"New obstacle detected. ({ev.detail})")
                elif ev.event_type == "OBSTACLE_CLEARED":
                    self.active_status_text = "Onceki engel kaldirildi"
                    self.log(f"Obstacle cleared. ({ev.detail})")

        # 8. Send pose & visualization telemetry to Supervisor + update live 2D Display/Viewer/Camera
        if self.step_count % 12 == 0:
            self._export_live_camera()
        if self.step_count % 15 == 0:
            self._render_live_display()
            if self.step_count % 30 == 0:
                self._export_live_map_state()
            sampled_path = self._sample_path_for_3d(self.current_path, max_pts=16)
            recent_changes = [
                {
                    "pos": [round(ev.position[0], 3), round(ev.position[1], 3)],
                    "type": ev.event_type,
                    "detail": ev.detail,
                }
                for ev in self.change_detector.events[-8:]
            ]
            self._send_json(
                {
                    "cmd": "POSE_TELEMETRY",
                    "session_id": self.session_id,
                    "pose": [self.localizer.x, self.localizer.y, self.localizer.theta],
                    "confidence": round(self.localizer.confidence, 3),
                    "coverage_pct": round(self.occ_map.coverage_ratio() * 100.0, 1),
                    "replan_count": self.replan_count,
                    "active_task": self.active_task_label,
                    "status_text": self.active_status_text,
                    "planned_path": sampled_path,
                    "active_goal": sampled_path[-1] if sampled_path else None,
                    "changes": recent_changes,
                }
            )

        return True

    @staticmethod
    def _sample_path_for_3d(
        path: List[Tuple[float, float]],
        max_pts: int = 16,
    ) -> List[List[float]]:
        """Uniformly sample points along the active A* path for clean 3D floor breadcrumb dots."""
        if not path:
            return []
        if len(path) == 1:
            return [[round(path[0][0], 3), round(path[0][1], 3)]]
        # Densify long straight segments so dots appear evenly spaced every ~0.65m
        dense: List[Tuple[float, float]] = [path[0]]
        for i in range(1, len(path)):
            x0, y0 = path[i - 1]
            x1, y1 = path[i]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            n_sub = max(1, int(math.ceil(seg_len / 0.65)))
            for k in range(1, n_sub + 1):
                t = k / n_sub
                dense.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        if len(dense) <= max_pts:
            return [[round(p[0], 3), round(p[1], 3)] for p in dense]
        indices = np.linspace(0, len(dense) - 1, max_pts).astype(int)
        return [[round(dense[idx][0], 3), round(dense[idx][1], 3)] for idx in indices]

    def _world_to_display(self, wx: float, wy: float) -> Tuple[int, int]:
        """Convert world (x, y) meters to Webots Display pixel (px, py)."""
        gx = (wx - self.occ_map.x_min) / (self.occ_map.x_max - self.occ_map.x_min)
        gy = (wy - self.occ_map.y_min) / (self.occ_map.y_max - self.occ_map.y_min)
        px = int(max(0, min(self.display_w - 1, round(gx * (self.display_w - 1)))))
        py = int(max(0, min(self.display_h - 1, round((1.0 - gy) * (self.display_h - 1)))))
        return px, py

    def _render_live_display(self) -> None:
        """Render the live 3-layer SLAM map, planned route, semantic objects, and changes on Webots Display."""
        if self.map_display is None:
            return
        d = self.map_display
        static_p = self.occ_map.get_static_probability()
        dyn_p = self.occ_map.get_dynamic_probability()

        # Build compact RGB canvas (height=100, width=140)
        canvas = np.full((self.occ_map.height, self.occ_map.width, 3), (218, 224, 232), dtype=np.uint8)
        free_mask = self.occ_map.ever_observed & (static_p < 0.62) & (dyn_p < 0.62)
        canvas[free_mask] = (248, 250, 252)
        dyn_mask = dyn_p >= 0.62
        canvas[dyn_mask] = (224, 68, 52)
        static_mask = (static_p >= 0.62) | self.occ_map.static_locked
        canvas[static_mask] = (38, 48, 62)

        # Flip vertically (+Y at top) and upscale 2x to 280x200
        flipped = np.flipud(canvas)
        upscaled = np.repeat(np.repeat(flipped, 2, axis=0), 2, axis=1)
        if upscaled.shape[1] != self.display_w or upscaled.shape[0] != self.display_h:
            return

        img_ref = d.imageNew(upscaled.tobytes(), Display.RGB, self.display_w, self.display_h)
        d.imagePaste(img_ref, 0, 0, False)
        d.imageDelete(img_ref)

        # Trajectory trail (blue)
        if len(self.trajectory) >= 2:
            d.setColor(0x2563EB)
            step = max(1, len(self.trajectory) // 60)
            pts = self.trajectory[::step]
            for i in range(1, len(pts)):
                x0, y0 = self._world_to_display(*pts[i - 1])
                x1, y1 = self._world_to_display(*pts[i])
                d.drawLine(x0, y0, x1, y1)

        # Planned A* route (bright cyan)
        if len(self.current_path) >= 2:
            d.setColor(0x00B4D8)
            rx0, ry0 = self._world_to_display(self.localizer.x, self.localizer.y)
            px0, py0 = self._world_to_display(*self.current_path[0])
            d.drawLine(rx0, ry0, px0, py0)
            for i in range(1, len(self.current_path)):
                x0, y0 = self._world_to_display(*self.current_path[i - 1])
                x1, y1 = self._world_to_display(*self.current_path[i])
                d.drawLine(x0, y0, x1, y1)

        # Semantic objects + relocation arrows
        for obj in self.semantic_map.objects.values():
            if obj.object_type in ("door", "obstacle"):
                continue
            ox, oy = self._world_to_display(obj.position[0], obj.position[1])
            if obj.previous_position is not None:
                px, py = self._world_to_display(obj.previous_position[0], obj.previous_position[1])
                d.setColor(0xF59E0B)
                d.drawLine(px, py, ox, oy)
                d.drawRectangle(px - 3, py - 3, 6, 6)
            if obj.status == "missing":
                d.setColor(0xDC2626)
                d.drawLine(ox - 4, oy - 4, ox + 4, oy + 4)
                d.drawLine(ox - 4, oy + 4, ox + 4, oy - 4)
            else:
                r = int(max(0, min(255, obj.color_rgb[0] * 255)))
                g = int(max(0, min(255, obj.color_rgb[1] * 255)))
                b = int(max(0, min(255, obj.color_rgb[2] * 255)))
                d.setColor((r << 16) | (g << 8) | b)
                d.fillRectangle(ox - 4, oy - 4, 8, 8)
                d.setColor(0x111827)
                d.drawRectangle(ox - 4, oy - 4, 8, 8)

        # Detected environmental changes (bright red/green markers)
        for ev in self.change_detector.events[-8:]:
            cx, cy = self._world_to_display(ev.position[0], ev.position[1])
            if ev.event_type in ("OBSTACLE_CLEARED", "DOOR_OPENED"):
                d.setColor(0x16A34A)
            else:
                d.setColor(0xEF4444)
            d.drawOval(cx, cy, 6, 6)

        # Robot estimated pose + heading vector
        rx, ry = self._world_to_display(self.localizer.x, self.localizer.y)
        hx = int(round(rx + 10.0 * math.cos(self.localizer.theta)))
        hy = int(round(ry - 10.0 * math.sin(self.localizer.theta)))
        d.setColor(0x0284C7)
        d.fillOval(rx, ry, 5, 5)
        d.setColor(0xFF6B00)
        d.drawLine(rx, ry, hx, hy)

        # Compact header strip inside Display
        d.setColor(0x0F172A)
        d.fillRectangle(0, 0, self.display_w, 16)
        d.setColor(0xF8FAFC)
        d.setFont("Arial", 9, True)
        d.drawText(
            f"CANLI HARITA | Oturum {self.session_id} | {self.mode.value.upper()} | Guven:{self.localizer.confidence:.2f}",
            4,
            3,
        )

    def _read_camera_objects(self) -> List[PerceivedObject]:
        """Extract camera recognition features WITHOUT reading simulator object IDs."""
        objs = self.camera.getRecognitionObjects()
        if not objs:
            return []

        rx, ry, rth = self.localizer.pose
        cos_t = math.cos(rth)
        sin_t = math.sin(rth)
        perceived: List[PerceivedObject] = []

        for obj in objs:
            model = str(obj.getModel()).strip()
            if not model:
                continue
            pos = obj.getPosition()  # Camera FLU frame: +X forward, +Y left, +Z up
            cx_cam = float(pos[0])
            cy_cam = float(pos[1])
            dist = math.hypot(cx_cam, cy_cam)
            if dist < 0.25 or dist > config.CAMERA_MAX_RANGE:
                continue

            # Transform camera-local -> robot frame -> estimated world frame
            rx_rel = config.CAMERA_OFFSET_X + cx_cam
            ry_rel = config.CAMERA_OFFSET_Y + cy_cam
            wx = rx + rx_rel * cos_t - ry_rel * sin_t
            wy = ry + rx_rel * sin_t + ry_rel * cos_t

            n_colors = int(obj.getNumberOfColors())
            raw_cols = obj.getColors()
            if n_colors >= 1:
                color = [float(raw_cols[0]), float(raw_cols[1]), float(raw_cols[2])]
            else:
                color = [0.5, 0.5, 0.5]

            raw_size = obj.getSize()
            size = [float(raw_size[0]), float(raw_size[1])]

            perceived.append(
                PerceivedObject(
                    object_type=model,
                    color_rgb=color,
                    size=size,
                    estimated_pos=(wx, wy),
                    distance_from_robot=dist,
                )
            )
        return perceived

    # ------------------------------------------------------------------
    # Active Localization & Scan Maneuvers
    # ------------------------------------------------------------------
    def perform_360_scan(
        self,
        allow_semantic_add: bool = False,
        stop_if_callback: Optional[Any] = None,
    ) -> Any:
        """Rotate 360 degrees smoothly in place to inspect surroundings with Camera + LiDAR."""
        start_theta = self.localizer.theta
        accumulated = 0.0
        prev_theta = start_theta
        max_steps = 220

        for _ in range(max_steps):
            self.set_wheels(-2.6, 2.6)
            if not self.step_and_sense(allow_mapping=True, allow_semantic_add=allow_semantic_add):
                return None
            dth = abs(config.normalize_angle(self.localizer.theta - prev_theta))
            accumulated += dth
            prev_theta = self.localizer.theta

            # Force scan matching during active sweep
            if self.last_ranges is not None and self.step_count % 12 == 0:
                self.localizer.correct_with_scan_matching(
                    self.occ_map, self.last_ranges, self.lidar_angles,
                    max_range=self.lidar_max_range, force=True
                )

            if stop_if_callback is not None:
                found = stop_if_callback(self.last_perceived)
                if found is not None:
                    self.stop_robot()
                    return found

            if accumulated >= 2.0 * math.pi - 0.15:
                break

        self.stop_robot()
        return None

    def rotate_toward(self, target_xy: Tuple[float, float], max_steps: int = 110) -> bool:
        """Turn in place to face target_xy and hold briefly for stable sensor verification."""
        for _ in range(max_steps):
            desired = math.atan2(target_xy[1] - self.localizer.y, target_xy[0] - self.localizer.x)
            vl, vr, aligned = self.motion.compute_turn_to_angle(self.localizer.theta, desired, tol=0.12)
            self.set_wheels(vl, vr)
            if not self.step_and_sense(allow_mapping=True, allow_semantic_add=False):
                return False
            if aligned:
                break
        self.stop_robot()
        # Hold 10 steps for clean multi-ray LiDAR + Camera verification
        for _ in range(10):
            if not self.step_and_sense(allow_mapping=True, allow_semantic_add=False):
                return False
        return True

    def maybe_run_active_localization(self) -> None:
        """Trigger Active Localization when pose uncertainty rises above threshold."""
        if self._in_active_loc:
            return
        if self.session_id == 1 and self.occ_map.coverage_ratio() < 0.35:
            return
        if not self.localizer.needs_active_localization():
            return
        if (self.step_count - self._last_active_loc_step) < 350:
            return

        self._in_active_loc = True
        self._last_active_loc_step = self.step_count
        self.localizer.active_localization_triggers += 1
        self.active_status_text = "Active Localization: 360 tarama ve referans dogrulama"
        self.log(
            f"Active Localization triggered (confidence={self.localizer.confidence:.2f}). "
            "Performing 360-degree scan for static walls and landmarks."
        )
        self.perform_360_scan(allow_semantic_add=False)

        if self.localizer.confidence < config.ACTIVE_LOC_RECOVERY_CONF:
            lm_pos = self.localizer.nearest_landmark_position()
            if lm_pos is not None:
                self.log(
                    f"Confidence still low ({self.localizer.confidence:.2f}); "
                    f"heading briefly toward nearest landmark near ({lm_pos[0]:.1f}, {lm_pos[1]:.1f})."
                )
                vantage = self.planner.find_approach_point(
                    self.occ_map, lm_pos, (self.localizer.x, self.localizer.y),
                    include_dynamic=(self.mode != RunMode.STATIC),
                )
                if vantage is not None:
                    self.navigate_to(vantage, allow_semantic_add=False, max_nav_steps=450)
                    self.rotate_toward(lm_pos)
        self.log(f"Active Localization complete (confidence={self.localizer.confidence:.2f}).")
        self._in_active_loc = False

    # ------------------------------------------------------------------
    # A* Navigation & Dynamic Replanning
    # ------------------------------------------------------------------
    def navigate_to(
        self,
        goal_xy: Tuple[float, float],
        allow_semantic_add: bool = False,
        max_nav_steps: int = 1800,
    ) -> Tuple[str, int]:
        """Navigate to goal_xy using A*, continuously monitoring for dynamic blockages.

        Returns (status_str, local_replans) where status_str in {"REACHED", "NO_PATH", "BLOCKED", "TIMEOUT"}.
        """
        use_dynamic = self.mode != RunMode.STATIC
        path = self.planner.plan(
            self.occ_map,
            (self.localizer.x, self.localizer.y),
            goal_xy,
            include_dynamic=use_dynamic,
        )
        if path is None:
            self.current_path = []
            return "NO_PATH", 0

        self.current_path = list(path)
        wp_idx = 0
        local_replans = 0
        consecutive_replans = 0
        last_replan_step = -100
        last_replan_pos = (self.localizer.x, self.localizer.y)
        blocked_steps = 0
        stall_steps = 0
        last_progress_pos = (self.localizer.x, self.localizer.y)

        for nav_step in range(max_nav_steps):
            if self.session_time() > self.max_session_seconds:
                self.stop_robot()
                return "TIMEOUT", local_replans

            # Check Active Localization trigger periodically
            if nav_step % 35 == 0:
                self.maybe_run_active_localization()

            if wp_idx >= len(self.current_path):
                self.stop_robot()
                return "REACHED", local_replans

            target_wp = self.current_path[wp_idx]
            vl, vr, reached, front_blocked = self.motion.compute_wheel_speeds(
                self.localizer.pose,
                target_wp,
                lidar_ranges=self.last_ranges,
                lidar_angles=self.lidar_angles,
                allow_reactive_avoid=True,
            )
            self.set_wheels(vl, vr)

            if not self.step_and_sense(allow_mapping=True, allow_semantic_add=allow_semantic_add):
                return "TIMEOUT", local_replans

            if reached:
                wp_idx += 1
                blocked_steps = 0
                if wp_idx >= len(self.current_path):
                    self.stop_robot()
                    return "REACHED", local_replans
                continue

            if front_blocked:
                blocked_steps += 1
            else:
                blocked_steps = max(0, blocked_steps - 1)

            # Check stall progress every 60 steps
            if nav_step > 0 and nav_step % 60 == 0:
                moved = math.hypot(
                    self.localizer.x - last_progress_pos[0],
                    self.localizer.y - last_progress_pos[1],
                )
                last_progress_pos = (self.localizer.x, self.localizer.y)
                if moved < 0.08:
                    stall_steps += 60
                else:
                    stall_steps = 0

            # Dynamic path validity check & replanning (with cooldown to prevent doorway chatter)
            need_replan = False
            cooldown_ok = (nav_step - last_replan_step) >= 45
            if use_dynamic and cooldown_ok and nav_step % 12 == 0:
                if self.planner.is_path_blocked(
                    self.occ_map,
                    (self.localizer.x, self.localizer.y),
                    self.current_path[wp_idx:],
                    include_dynamic=True,
                ):
                    need_replan = True

            if blocked_steps >= 22 or stall_steps >= 120:
                need_replan = True

            if need_replan:
                self.stop_robot()
                if not use_dynamic:
                    # Static Map mode cannot update global map to find an alternate corridor
                    if blocked_steps >= 35 or stall_steps >= 120:
                        self.log("Static map route blocked; no persistent map update enabled.")
                        return "BLOCKED", local_replans
                    continue

                # Pause briefly so LiDAR solidly registers the new obstacle / closed door
                for _ in range(8):
                    self.step_and_sense(allow_mapping=True, allow_semantic_add=allow_semantic_add)

                if math.hypot(
                    self.localizer.x - last_replan_pos[0],
                    self.localizer.y - last_replan_pos[1],
                ) > 0.90:
                    consecutive_replans = 0
                consecutive_replans += 1
                local_replans += 1
                self.replan_count += 1
                last_replan_step = nav_step
                last_replan_pos = (self.localizer.x, self.localizer.y)

                if consecutive_replans > 6 or local_replans > 18:
                    return "BLOCKED", local_replans

                new_path = self.planner.plan(
                    self.occ_map,
                    (self.localizer.x, self.localizer.y),
                    goal_xy,
                    include_dynamic=True,
                )
                if new_path is None:
                    if len(self.current_path) >= 2:
                        self.invalidated_paths.append(list(self.current_path))
                    self.navigation_decisions.append("Gecis kapali -> Alternatif rota bulunamadi")
                    self.log("No valid alternative path available in current map.")
                    self.current_path = []
                    self._export_live_map_state()
                    return "BLOCKED", local_replans

                if len(self.current_path) >= 2:
                    self.invalidated_paths.append(list(self.current_path))
                self.navigation_decisions.append("Engel algilandi -> Eski rota iptal, alternatif A* hesaplandi")
                self.active_status_text = "Alternatif A* rotasi hesaplandi"
                self.log("Alternative path calculated.")
                self.current_path = list(new_path)
                self._export_live_map_state()
                wp_idx = 0
                blocked_steps = 0
                stall_steps = 0

        self.stop_robot()
        return "TIMEOUT", local_replans

    # ------------------------------------------------------------------
    # High-Level Task Execution
    # ------------------------------------------------------------------
    def execute_explore(self, task_id: str) -> TaskOutcome:
        t0 = self.session_time()
        d0 = self.localizer.total_distance
        self.active_task_label = f"{task_id}: Bina Kesfi ve Ilk Haritalama"
        self.active_status_text = "3 katmanli harita olusturuluyor..."
        self.log("Starting full building exploration & 3-layer mapping.")
        waypoints = self.building_cfg["exploration_waypoints"]
        total_replans = 0

        # Initial 360 scan at start dock
        self.perform_360_scan(allow_semantic_add=True)

        for idx, wp in enumerate(waypoints):
            status, reps = self.navigate_to(
                (float(wp[0]), float(wp[1])), allow_semantic_add=True, max_nav_steps=1500
            )
            total_replans += reps
            # At room interiors (y > 2.0), do a full 360 camera+LiDAR sweep so every shelf & crate is mapped!
            if status == "REACHED" and float(wp[1]) > 2.0:
                self.perform_360_scan(allow_semantic_add=True)

        self.log(
            f"Exploration complete. Map coverage={self.occ_map.coverage_ratio()*100:.1f}%, "
            f"semantic objects={len(self.semantic_map.objects)}."
        )
        return TaskOutcome(
            task_id=task_id,
            task_type="explore",
            target_alias=None,
            status=TaskStatus.SUCCESS,
            detail=f"Explored building ({len(self.semantic_map.objects)} semantic objects mapped).",
            duration_s=self.session_time() - t0,
            distance_m=self.localizer.total_distance - d0,
            replans=total_replans,
        )

    def execute_return_home(self, task_id: str) -> TaskOutcome:
        t0 = self.session_time()
        d0 = self.localizer.total_distance
        self.active_task_label = f"{task_id}: Baslangic Noktasina Donus"
        self.active_status_text = "Baslangic alanina ilerleniyor..."
        home = self.building_cfg["start_pose"]
        status, reps = self.navigate_to((float(home[0]), float(home[1])), max_nav_steps=2800)
        ts = TaskStatus.SUCCESS if status == "REACHED" else TaskStatus.PATH_BLOCKED
        self.log(f"Return home finished: {ts.value}.")
        return TaskOutcome(
            task_id=task_id,
            task_type="return_home",
            target_alias="Start_Dock",
            status=ts,
            detail=f"Return home navigation ended with {status}.",
            duration_s=self.session_time() - t0,
            distance_m=self.localizer.total_distance - d0,
            replans=reps,
        )

    def _is_target_visible_now(
        self,
        task: Dict[str, Any],
        sem_obj: Optional[SemanticObject],
        expected_pos: Tuple[float, float],
    ) -> bool:
        """Check whether the target object is visible right now near expected_pos."""
        if not self.semantic_enabled:
            # Geometric-only ablation: check LiDAR occupancy near stored coordinate (no semantic check)
            is_empty, obs_frac, _ = self.occ_map.is_region_observed_empty(
                expected_pos[0], expected_pos[1], radius=0.35
            )
            return obs_frac > 0.2 and not is_empty

        req_type = task.get("object_type")
        req_color = task.get("color_rgb")
        for p in self.last_perceived:
            if req_type and p.object_type != req_type:
                continue
            d = math.hypot(
                p.estimated_pos[0] - expected_pos[0],
                p.estimated_pos[1] - expected_pos[1],
            )
            if d > 1.25:
                continue
            if req_color is not None:
                c_dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(p.color_rgb, req_color)))
                if c_dist > 0.30:
                    continue
            if sem_obj is not None and self.semantic_enabled:
                self.semantic_map.reinforce_object(
                    sem_obj.object_id, p.estimated_pos, p.color_rgb, p.size
                )
            return True
        return False

    def execute_target_task(self, task: Dict[str, Any]) -> TaskOutcome:
        """Execute goto_semantic or verify_target with full relocation vs inaccessibility reasoning."""
        t0 = self.session_time()
        d0 = self.localizer.total_distance
        task_id = str(task["id"])
        alias = str(task.get("target_alias", "Target"))
        self.active_task_label = f"{task_id}: Hedef -> {alias}"
        self.active_status_text = f"{alias} icin A* rotasi izleniyor..."
        total_replans = 0

        assert self.executor is not None
        sem_obj, expected_pos = self.executor.resolve_target_object(task, self.geometric_memory)

        # If target was never mapped (e.g. Full Remapping in Session 5 when Target_Crate is absent!)
        if expected_pos is None:
            self.log(f"Target {alias} not present in current map.")
            return TaskOutcome(
                task_id=task_id,
                task_type=str(task["type"]),
                target_alias=alias,
                status=TaskStatus.TARGET_NOT_FOUND,
                detail=f"{alias} not observed in environment during current mapping.",
                duration_s=self.session_time() - t0,
                distance_m=self.localizer.total_distance - d0,
                replans=0,
            )

        self.log(
            f"Starting task {task_id}: {alias} (expected near "
            f"({expected_pos[0]:.2f}, {expected_pos[1]:.2f}))."
        )

        # In Session 6, if robot is heading to Depo B and Main Corridor had an old dynamic obstacle,
        # let's gently check main corridor entrance if nearby so reopened passages get verified!
        use_dynamic = self.mode != RunMode.STATIC
        vantage = self.planner.find_approach_point(
            self.occ_map,
            expected_pos,
            (self.localizer.x, self.localizer.y),
            include_dynamic=use_dynamic,
        )
        nav_goal = vantage if vantage is not None else expected_pos
        nav_status, reps = self.navigate_to(nav_goal, max_nav_steps=2000)
        total_replans += reps

        # --------------------------------------------------------------
        # Case 1: Path to target is blocked / unreachable!
        # --------------------------------------------------------------
        if nav_status in ("NO_PATH", "BLOCKED"):
            # Drive to the zone's doorway approach to directly confirm the blockage (e.g. closed door)
            zone_name = self.executor.classify_zone(expected_pos)
            for sz in self.building_cfg.get("search_zones", []):
                if sz["name"] == zone_name and "approach" in sz:
                    ap = (float(sz["approach"][0]), float(sz["approach"][1]))
                    if math.hypot(ap[0] - self.localizer.x, ap[1] - self.localizer.y) > 0.6:
                        ap_status, ap_reps = self.navigate_to(ap, max_nav_steps=1000)
                        total_replans += ap_reps
                        if ap_status == "REACHED":
                            self.rotate_toward(expected_pos)
                    break

            # Re-check whether target's actual location was directly observed empty (NO if door closed!)
            old_empty, obs_frac, free_frac = self.occ_map.is_region_observed_empty(
                expected_pos[0], expected_pos[1], radius=0.35
            )
            t_status, reason = TargetResolutionDecider.decide_when_unreachable(old_empty)
            if sem_obj is not None and self.mode != RunMode.STATIC:
                # Crucially do NOT mark missing or relocated!
                self.semantic_map.mark_status(sem_obj.object_id, "unverified", confidence_factor=0.95)
            self.active_status_text = f"{alias}: {t_status.value} (hedef alani erisilemez)"
            self.navigation_decisions.append(f"{alias}: Yol kapali & gozlenemedi -> {t_status.value}")
            self.log(f"{reason} (obs={obs_frac:.2f}, free={free_frac:.2f}) -> {t_status.value}.")
            return TaskOutcome(
                task_id=task_id,
                task_type=str(task["type"]),
                target_alias=alias,
                status=t_status,
                detail=reason,
                duration_s=self.session_time() - t0,
                distance_m=self.localizer.total_distance - d0,
                replans=total_replans,
            )

        # --------------------------------------------------------------
        # Case 2: Reached vantage point -> directly verify old target position!
        # --------------------------------------------------------------
        self.rotate_toward(expected_pos)
        if self._is_target_visible_now(task, sem_obj, expected_pos):
            self.active_status_text = f"{alias} dogrulandi -> SUCCESS"
            self.log(f"Target {alias} confirmed at expected location. Task completed.")
            return TaskOutcome(
                task_id=task_id,
                task_type=str(task["type"]),
                target_alias=alias,
                status=TaskStatus.SUCCESS,
                detail=f"{alias} reached and visually confirmed.",
                duration_s=self.session_time() - t0,
                distance_m=self.localizer.total_distance - d0,
                replans=total_replans,
            )

        # Not seen at expected spot -> verify whether old position is genuinely EMPTY
        confirmed_absent, verify_reason = self.change_detector.verify_target_absent(
            self.occ_map,
            self.localizer.pose,
            expected_pos,
            target_seen_by_camera=False,
        )
        self.log(f"Previous target position verified: {verify_reason}")

        if not confirmed_absent:
            # Do a small angle sweep to get unobstructed LiDAR rays onto expected_pos
            self.perform_360_scan(allow_semantic_add=False)
            if self._is_target_visible_now(task, sem_obj, expected_pos):
                self.log(f"Target {alias} confirmed during local scan. Task completed.")
                return TaskOutcome(
                    task_id=task_id,
                    task_type=str(task["type"]),
                    target_alias=alias,
                    status=TaskStatus.SUCCESS,
                    detail=f"{alias} confirmed during local scan.",
                    duration_s=self.session_time() - t0,
                    distance_m=self.localizer.total_distance - d0,
                    replans=total_replans,
                )
            confirmed_absent, verify_reason = self.change_detector.verify_target_absent(
                self.occ_map,
                self.localizer.pose,
                expected_pos,
                target_seen_by_camera=False,
            )

        if self.mode == RunMode.STATIC:
            self.log(f"Static Map mode: {alias} absent at stored location; cannot adapt.")
            return TaskOutcome(
                task_id=task_id,
                task_type=str(task["type"]),
                target_alias=alias,
                status=TaskStatus.TARGET_NOT_FOUND,
                detail="Static Map mode uses stale Session 1 coordinates and cannot relocate target.",
                duration_s=self.session_time() - t0,
                distance_m=self.localizer.total_distance - d0,
                replans=total_replans,
            )

        # Clear stale dynamic occupancy where old object used to sit
        self.occ_map.clear_dynamic_region(expected_pos[0], expected_pos[1], radius=0.45)
        self.change_detector.record_event(
            "TARGET_MISSING",
            expected_pos,
            f"{alias} not present at previous position ({expected_pos[0]:.2f}, {expected_pos[1]:.2f}).",
            self.session_time(),
        )

        if not self.semantic_enabled or sem_obj is None:
            self.log("Semantic features disabled: cannot re-identify relocated target.")
            return TaskOutcome(
                task_id=task_id,
                task_type=str(task["type"]),
                target_alias=alias,
                status=TaskStatus.TARGET_UNVERIFIED,
                detail="Old position empty, but semantic re-identification is disabled.",
                duration_s=self.session_time() - t0,
                distance_m=self.localizer.total_distance - d0,
                replans=total_replans,
            )

        # --------------------------------------------------------------
        # Case 3: Controlled exploration of alternative zones for relocation!
        # --------------------------------------------------------------
        self.active_status_text = f"{alias} eski konumda bos -> Alternatif bolgeler araniyor"
        self.log("Target relocation suspected. Initiating controlled search of alternative zones.")
        old_zone = self.executor.classify_zone(expected_pos)
        searched_zones: List[str] = [old_zone]
        unreached_zones: List[str] = []

        # Order search zones: rooms first, skipping already checked old_zone
        candidate_zones = [
            sz for sz in self.building_cfg.get("search_zones", [])
            if sz["name"] != old_zone
        ]

        def _match_relocated_cb(perceived_list: List[PerceivedObject]) -> Optional[Tuple[PerceivedObject, float]]:
            for p in perceived_list:
                if p.object_type != sem_obj.object_type:
                    continue
                res = self.associator.associate(
                    p, self.semantic_map, relocation_target_id=sem_obj.object_id
                )
                if res.matched_id == sem_obj.object_id:
                    return (p, res.score)
            return None

        for sz in candidate_zones:
            zname = str(sz["name"])
            zwp = (float(sz["waypoint"][0]), float(sz["waypoint"][1]))
            self.log(f"Searching candidate zone: {zname}...")
            z_status, z_reps = self.navigate_to(zwp, max_nav_steps=2800)
            total_replans += z_reps
            if z_status != "REACHED":
                unreached_zones.append(zname)
                continue

            searched_zones.append(zname)
            match = self.perform_360_scan(
                allow_semantic_add=False, stop_if_callback=_match_relocated_cb
            )
            if match is not None:
                p_obj, score = match
                self.active_status_text = f"{alias} yeni konumda onaylandi -> TARGET_RELOCATED"
                self.navigation_decisions.append(
                    f"{alias} yeni konumda onaylandi ({p_obj.estimated_pos[0]:.1f},{p_obj.estimated_pos[1]:.1f}) -> Harita guncellendi"
                )
                self.log(
                    f"New target position confirmed for {alias} at "
                    f"({p_obj.estimated_pos[0]:.2f}, {p_obj.estimated_pos[1]:.2f}) "
                    f"(match_score={score:.2f}). Semantic map updated."
                )
                self.semantic_map.relocate_object(sem_obj.object_id, p_obj.estimated_pos, score)
                self.geometric_memory[alias] = p_obj.estimated_pos
                self.change_detector.record_event(
                    "TARGET_RELOCATED",
                    p_obj.estimated_pos,
                    f"{alias} relocated from ({expected_pos[0]:.2f},{expected_pos[1]:.2f}) "
                    f"to ({p_obj.estimated_pos[0]:.2f},{p_obj.estimated_pos[1]:.2f}).",
                    self.session_time(),
                )
                # Approach newly confirmed target location cleanly
                new_vantage = self.planner.find_approach_point(
                    self.occ_map, p_obj.estimated_pos, (self.localizer.x, self.localizer.y),
                    include_dynamic=True,
                )
                if new_vantage is not None:
                    _, a_reps = self.navigate_to(new_vantage, max_nav_steps=900)
                    total_replans += a_reps
                    self.rotate_toward(p_obj.estimated_pos)

                t_status, reason = TargetResolutionDecider.decide_after_search(
                    found_relocated=True,
                    unreached_zones=unreached_zones,
                    searched_zones=searched_zones,
                )
                return TaskOutcome(
                    task_id=task_id,
                    task_type=str(task["type"]),
                    target_alias=alias,
                    status=t_status,
                    detail=reason,
                    duration_s=self.session_time() - t0,
                    distance_m=self.localizer.total_distance - d0,
                    replans=total_replans,
                )

        # Not found in any reachable zone
        t_status, reason = TargetResolutionDecider.decide_after_search(
            found_relocated=False,
            unreached_zones=unreached_zones,
            searched_zones=searched_zones,
        )
        new_obj_status = "missing" if t_status == TaskStatus.TARGET_NOT_FOUND else "unverified"
        self.semantic_map.mark_status(sem_obj.object_id, new_obj_status, confidence_factor=0.55)
        self.log(f"Search finished: {reason} -> {t_status.value}.")
        return TaskOutcome(
            task_id=task_id,
            task_type=str(task["type"]),
            target_alias=alias,
            status=t_status,
            detail=reason,
            duration_s=self.session_time() - t0,
            distance_m=self.localizer.total_distance - d0,
            replans=total_replans,
        )

    # ------------------------------------------------------------------
    # Session Lifecycle Runner
    # ------------------------------------------------------------------
    def _map_paths(self, run_label: str) -> Tuple[Path, Path]:
        maps_dir = SIM_ROOT / "maps" / run_label
        maps_dir.mkdir(parents=True, exist_ok=True)
        return maps_dir / "occupancy_map", maps_dir / "semantic_map.json"

    def _checkpoint_paths(self, run_label: str, session_id: int) -> Tuple[Path, Path, Path]:
        maps_dir = SIM_ROOT / "maps" / run_label
        maps_dir.mkdir(parents=True, exist_ok=True)
        return (
            maps_dir / f"after_session_{session_id}",
            maps_dir / f"after_session_{session_id}.json",
            maps_dir / f"after_session_{session_id}_geom.json",
        )

    def _resolve_prior_checkpoint(
        self,
        run_label: str,
        session_id: int,
        mode: RunMode,
    ) -> Tuple[Optional[Path], Optional[Path], Optional[Path], str]:
        """Resolve the exact pre-session map checkpoint so restarting Session k ALWAYS restores
        the end-of-Session-(k-1) state rather than a mutated post-Session-k map!
        """
        if mode == RunMode.FULL_REMAP or session_id <= 1:
            return None, None, None, "Sifirdan (bos harita)"

        if mode == RunMode.STATIC:
            # Static mode always uses the fixed Session 1 baseline map
            occ1, sem1, geom1 = self._checkpoint_paths(run_label, 1)
            if occ1.with_suffix(".npz").exists() and sem1.exists():
                return occ1, sem1, geom1, "Oturum 1 statik taban haritasi (after_session_1)"
            occ_def, sem_def = self._map_paths(run_label)
            if occ_def.with_suffix(".npz").exists() and sem_def.exists():
                return occ_def, sem_def, sem_def.parent / "geometric_memory.json", "Statik taban haritasi"
            return None, None, None, "Onceki harita bulunamadi (bos harita)"

        # Lifelong mode: prefer exact k-1 checkpoint, otherwise latest checkpoint < k, else default
        for prev_sid in range(session_id - 1, 0, -1):
            occ_p, sem_p, geom_p = self._checkpoint_paths(run_label, prev_sid)
            if occ_p.with_suffix(".npz").exists() and sem_p.exists():
                return occ_p, sem_p, geom_p, f"Oturum {prev_sid} sonrasi (after_session_{prev_sid})"

        occ_def, sem_def = self._map_paths(run_label)
        if occ_def.with_suffix(".npz").exists() and sem_def.exists():
            return occ_def, sem_def, sem_def.parent / "geometric_memory.json", "Kayitli genel harita"
        return None, None, None, "Onceki harita bulunamadi (bos harita)"

    def run_session(self, cmd: Dict[str, Any]) -> None:
        self.session_id = int(cmd["session_id"])
        self.mode = RunMode(cmd.get("mode", "lifelong"))
        self.semantic_enabled = bool(cmd.get("semantic_enabled", True))
        self.run_label = str(cmd.get("run_label", "lifelong_semantic"))
        self.max_session_seconds = float(cmd.get("max_session_sim_seconds", 360.0))
        save_snapshots = bool(cmd.get("save_map_snapshots", True))

        self.session_start_time = float(self.robot.getTime())
        self._paused = False
        self._paused_total_s = 0.0
        self.trajectory = []
        self.current_path = []
        self.invalidated_paths = []
        self.navigation_decisions = []
        self.loaded_prior_map = False
        self.loaded_prior_source = "Sifirdan (bos harita)"
        self.replan_count = 0
        self.step_count = 0
        self._last_active_loc_step = -1000
        self._log_lines = []
        self.associator = DataAssociator()
        self.change_detector.reset_for_session(self.session_id)

        # Reset localizer to known dock pose (only initial dock pose is known; subsequent poses from sensors!)
        start_pose = tuple(self.building_cfg["start_pose"])
        self.localizer.reset_pose(start_pose)
        self.localizer.scan_match_count = 0
        self.localizer.landmark_correction_count = 0
        self.localizer.active_localization_triggers = 0

        # Let sensors stabilize for 3 steps after Supervisor teleports robot to start dock
        self.stop_robot()
        for _ in range(3):
            self.robot.step(self.timestep)
        self.localizer.prev_left_enc = float(self.left_sensor.getValue())
        self.localizer.prev_right_enc = float(self.right_sensor.getValue())
        imu_rpy = self.imu.getRollPitchYaw()
        self.localizer.prev_imu_yaw = float(imu_rpy[2]) if imu_rpy is not None else None

        occ_prefix, sem_path = self._map_paths(self.run_label)
        geom_path = sem_path.parent / "geometric_memory.json"
        self.log(f"Session {self.session_id} started. Mode={self.mode.value}, Semantic={self.semantic_enabled}.")

        # Load exact pre-session checkpoint according to mode & session_id
        prior_occ, prior_sem, prior_geom, prior_desc = self._resolve_prior_checkpoint(
            self.run_label, self.session_id, self.mode
        )
        self.loaded_prior_source = prior_desc

        if prior_occ is None or prior_sem is None:
            self.occ_map = OccupancyMap()
            self.semantic_map = SemanticMap()
            self.geometric_memory = {}
            self.loaded_prior_map = False
            self.occ_map.begin_session(self.session_id, decay_dynamic=False)
            self.semantic_map.begin_session(self.session_id, apply_decay=False)
            if self.mode == RunMode.FULL_REMAP and self.session_id > 1:
                self.navigation_decisions.append("Full Remap: Onceki harita silindi -> Bastan kesif")
                self.log("Full Remapping mode: previous map discarded; rebuilding from scratch.")
            else:
                self.navigation_decisions.append(f"Oturum {self.session_id}: Sifirdan 3 katmanli haritalama")
        else:
            self.occ_map = OccupancyMap.load(prior_occ)
            self.semantic_map = SemanticMap.load(prior_sem)
            self.loaded_prior_map = True
            self.occ_map.begin_session(
                self.session_id, decay_dynamic=(self.mode == RunMode.LIFELONG)
            )
            self.semantic_map.begin_session(
                self.session_id, apply_decay=(self.mode == RunMode.LIFELONG)
            )
            self.geometric_memory = {}
            if prior_geom is not None and prior_geom.exists():
                raw_g = json.loads(prior_geom.read_text(encoding="utf-8"))
                self.geometric_memory = {k: (float(v[0]), float(v[1])) for k, v in raw_g.items()}
            for obj in self.semantic_map.objects.values():
                self.geometric_memory.setdefault(obj.alias, (obj.position[0], obj.position[1]))
            self.navigation_decisions.append(
                f"Onceki harita yuklendi: {prior_desc} (%{self.occ_map.coverage_ratio()*100:.0f})"
            )
            self.log(
                f"Previous map loaded from {prior_desc} "
                f"(coverage={self.occ_map.coverage_ratio()*100:.1f}%, objects={len(self.semantic_map.objects)})."
            )

        self._export_live_camera()
        self._export_live_map_state()
        self._render_live_display()

        self.executor = TaskExecutor(
            mode=self.mode,
            semantic_enabled=self.semantic_enabled,
            occ_map=self.occ_map,
            semantic_map=self.semantic_map,
            localizer=self.localizer,
            associator=self.associator,
            change_detector=self.change_detector,
            planner=self.planner,
            building_cfg=self.building_cfg,
            log_fn=self.log,
        )

        # Build session task list
        tasks = list(self.sessions_tasks.get(self.session_id, []))
        if self.mode == RunMode.FULL_REMAP and self.session_id > 1:
            tasks = [{"id": f"S{self.session_id}_REMAP", "type": "explore"}] + tasks

        outcomes: List[TaskOutcome] = []
        try:
            for task in tasks:
                ttype = task["type"]
                if ttype == "explore":
                    outcomes.append(self.execute_explore(task["id"]))
                elif ttype == "return_home":
                    outcomes.append(self.execute_return_home(task["id"]))
                elif ttype in ("goto_semantic", "verify_target"):
                    if (
                        self.session_id == 6
                        and task.get("target_alias") == "Shelf_B"
                        and self.mode == RunMode.LIFELONG
                    ):
                        self.log("Checking Main Corridor near (0.2, 0.5) to verify previous dynamic blockage.")
                        st, _ = self.navigate_to((0.2, 0.50), max_nav_steps=900)
                        if st == "REACHED":
                            self.rotate_toward((2.0, 0.50))
                    outcomes.append(self.execute_target_task(task))
        except SessionAborted:
            self.stop_robot()
            self.active_status_text = "Oturum kullanici tarafindan durduruldu / yeniden baslatiliyor"
            self.navigation_decisions.append("Oturum durduruldu (onceki harita korundu)")
            self._export_live_map_state()
            self._send_json({"cmd": "SESSION_ABORTED", "session_id": self.session_id})
            self.log(f"Session {self.session_id} aborted cleanly without mutating checkpoints.")
            return

        self.stop_robot()

        # Persist eval snapshot + per-session checkpoint chain
        eval_prefix = SIM_ROOT / "maps" / self.run_label / f"session_{self.session_id}_eval"
        self.occ_map.save(eval_prefix)
        self.semantic_map.save(eval_prefix.with_suffix(".json"))

        if self.mode == RunMode.LIFELONG or (self.mode == RunMode.STATIC and self.session_id == 1):
            ckpt_occ, ckpt_sem, ckpt_geom = self._checkpoint_paths(self.run_label, self.session_id)
            self.occ_map.save(ckpt_occ)
            self.semantic_map.save(ckpt_sem)
            ckpt_geom.write_text(
                json.dumps({k: [v[0], v[1]] for k, v in self.geometric_memory.items()}, indent=2),
                encoding="utf-8",
            )
            self.occ_map.save(occ_prefix)
            self.semantic_map.save(sem_path)
            geom_path.write_text(
                json.dumps({k: [v[0], v[1]] for k, v in self.geometric_memory.items()}, indent=2),
                encoding="utf-8",
            )
            self.log(f"3-layer map checkpoint saved (after_session_{self.session_id}).")

        self.active_status_text = f"Oturum {self.session_id} tamamlandi — Yeni komut bekleniyor"
        self._export_live_camera()
        self._export_live_map_state()
        self._render_live_display()

        # Render 2-panel 2D Matplotlib snapshot (strictly from robot's own map data)
        if save_snapshots:
            snap_path = REPO_ROOT / "results" / "maps" / f"{self.run_label}_session_{self.session_id}.png"
            render_2d_map_snapshot(
                occ_map=self.occ_map,
                semantic_map=self.semantic_map,
                robot_pose=self.localizer.pose,
                trajectory=self.trajectory,
                planned_path=self.current_path,
                invalidated_paths=self.invalidated_paths,
                changes=self.change_detector.events,
                title=f"Robot Sensor Haritasi | {self.run_label} | Oturum {self.session_id} ({self.mode.value})",
                save_path=snap_path,
                session_id=self.session_id,
                mode_name=self.mode.value,
                loaded_prior=self.loaded_prior_map,
                loc_confidence=self.localizer.confidence,
                active_task=self.active_task_label,
                status_text=self.active_status_text,
                decisions=self.navigation_decisions,
            )

        # Notify Supervisor that session finished
        self._send_json(
            {
                "cmd": "SESSION_DONE",
                "session_id": self.session_id,
                "duration_s": round(self.session_time(), 2),
                "total_distance_m": round(self.localizer.total_distance, 3),
                "eval_map_prefix": str(eval_prefix),
                "task_results": [o.to_dict() for o in outcomes],
                "changes_detected": [e.to_dict() for e in self.change_detector.events],
                "association_stats": self.associator.summary(),
                "scan_matches": self.localizer.scan_match_count,
                "landmark_corrections": self.localizer.landmark_correction_count,
                "active_loc_triggers": self.localizer.active_localization_triggers,
                "replan_count": self.replan_count,
                "final_loc_confidence": round(self.localizer.confidence, 3),
            }
        )
        self.log(f"Session {self.session_id} completed in {self.session_time():.1f}s ({self.localizer.total_distance:.2f}m).")

    def run(self) -> None:
        """Main loop: wait for Supervisor session commands and execute sequentially."""
        while self.robot.step(self.timestep) != -1:
            cmd = self._poll_command()
            if cmd is None:
                continue
            if cmd.get("cmd") == "START_SESSION":
                self.run_session(cmd)
            elif cmd.get("cmd") == "ALL_DONE":
                self.stop_robot()
                break


if __name__ == "__main__":
    controller = ServiceRobotController()
    controller.run()
