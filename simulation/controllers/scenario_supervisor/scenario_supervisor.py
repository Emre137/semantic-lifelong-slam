"""Webots Supervisor Controller for Environment Changes and Ground-Truth Evaluation.

Strictly separates simulation management from robot autonomy:
- Silently moves shelves, closes/opens doors, places/removes temporary obstacles
  between sessions without revealing any environment layout to the robot.
- Records ground-truth localization RMSE and occupancy map accuracy against the
  true building geometry for every session and mode.
- Exports metrics to JSON and CSV under results/.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SUPERVISOR_DIR = Path(__file__).resolve().parent
SIM_ROOT = SUPERVISOR_DIR.parent.parent
REPO_ROOT = SIM_ROOT.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from controller import Supervisor  # type: ignore

from mapping import OccupancyMap


# Expected academically correct task outcomes per session task ID
EXPECTED_TASK_STATUS: Dict[str, List[str]] = {
    "S1_T1": ["SUCCESS"],
    "S1_T2": ["SUCCESS"],
    "S2_T1": ["SUCCESS"],
    "S2_T2": ["SUCCESS"],
    "S2_T3": ["SUCCESS"],
    "S2_T4": ["SUCCESS"],
    "S3_T1": ["SUCCESS"],
    "S3_T2": ["PATH_BLOCKED"],
    "S3_T3": ["SUCCESS"],
    "S4_T1": ["TARGET_RELOCATED", "SUCCESS"],
    "S4_T2": ["SUCCESS"],
    "S5_T1": ["TARGET_NOT_FOUND"],
    "S5_T2": ["SUCCESS"],
    "S6_T1": ["SUCCESS"],
    "S6_T2": ["SUCCESS"],
    "S6_T3": ["SUCCESS"],
    "S6_T4": ["SUCCESS"],
}

# True permanent wall & island axis-aligned bounding boxes (cx, cy, sx, sy)
PERMANENT_BOXES: List[Tuple[float, float, float, float]] = [
    (0.0, 5.0, 14.16, 0.16),
    (0.0, -5.0, 14.16, 0.16),
    (-7.0, 0.0, 0.16, 10.16),
    (7.0, 0.0, 0.16, 10.16),
    (-2.3, 3.25, 0.16, 3.50),
    (2.3, 3.25, 0.16, 3.50),
    (-6.2, 1.5, 1.60, 0.16),
    (-3.1, 1.5, 1.60, 0.16),
    (-1.525, 1.5, 1.55, 0.16),
    (1.525, 1.5, 1.55, 0.16),
    (3.1, 1.5, 1.60, 0.16),
    (6.2, 1.5, 1.60, 0.16),
    (0.0, -1.3, 6.80, 1.80),
]

PERMANENT_CIRCLES: List[Tuple[float, float, float]] = [
    (-3.58, -0.40, 0.18),
    (3.58, -0.40, 0.18),
    (-3.58, -2.20, 0.18),
    (3.58, -2.20, 0.18),
]

DYNAMIC_SIZES: Dict[str, Tuple[float, float]] = {
    "DOOR_A": (1.44, 0.10),
    "DOOR_SVC": (1.44, 0.10),
    "DOOR_B": (1.44, 0.10),
    "TEMP_OBSTACLE_MAIN": (0.55, 1.76),
    "TEMP_OBSTACLE_ALT": (0.55, 2.66),
    "SHELF_A": (0.90, 0.45),
    "SHELF_B": (0.90, 0.45),
    "SHELF_C": (0.85, 0.45),
    "SERVICE_STATION": (1.00, 0.50),
    "TARGET_CRATE": (0.48, 0.48),
}


def build_ground_truth_grid(
    occ_map: OccupancyMap,
    env_state: Dict[str, Dict[str, Any]],
) -> np.ndarray:
    """Rasterize the exact ground-truth occupancy grid (0=free, 1=occupied) for evaluation."""
    gt = np.zeros((occ_map.height, occ_map.width), dtype=np.int8)
    xs = occ_map.x_min + (np.arange(occ_map.width) + 0.5) * occ_map.resolution
    ys = occ_map.y_min + (np.arange(occ_map.height) + 0.5) * occ_map.resolution
    xx, yy = np.meshgrid(xs, ys)

    for cx, cy, sx, sy in PERMANENT_BOXES:
        mask = (np.abs(xx - cx) <= 0.5 * sx + 0.03) & (np.abs(yy - cy) <= 0.5 * sy + 0.03)
        gt[mask] = 1

    for cx, cy, r in PERMANENT_CIRCLES:
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r + 0.03) ** 2
        gt[mask] = 1

    for def_name, info in env_state.items():
        if def_name not in DYNAMIC_SIZES:
            continue
        tx, ty, tz = info["translation"]
        if tz < 0.0 or abs(tx) > 8.0 or abs(ty) > 6.0:
            continue
        sx, sy = DYNAMIC_SIZES[def_name]
        mask = (np.abs(xx - tx) <= 0.5 * sx + 0.03) & (np.abs(yy - ty) <= 0.5 * sy + 0.03)
        gt[mask] = 1

    return gt


def evaluate_map_accuracy(
    occ_map: OccupancyMap,
    env_state: Dict[str, Dict[str, Any]],
) -> Dict[str, float]:
    """Compare robot's combined occupancy map against ground truth over observed cells."""
    gt = build_ground_truth_grid(occ_map, env_state)
    est = occ_map.get_combined_grid(include_dynamic=True)
    observed = est != -1
    if not np.any(observed):
        return {"map_accuracy_pct": 0.0, "coverage_pct": 0.0}

    # Allow 1-cell tolerance around obstacle boundaries to account for discretization & 1cm LiDAR noise
    from scipy.ndimage import binary_dilation
    gt_dil = binary_dilation(gt == 1, iterations=1)
    est_occ = est == 1
    est_free = est == 0

    correct_occ = est_occ & gt_dil
    correct_free = est_free & (gt == 0)
    correct = (correct_occ | correct_free) & observed
    acc = 100.0 * float(np.sum(correct)) / float(np.sum(observed))
    cov = 100.0 * float(np.mean(observed))
    return {"map_accuracy_pct": round(acc, 2), "coverage_pct": round(cov, 2)}


class ScenarioSupervisor:
    """Manages multi-session world reconfigurations and ground-truth metrics."""

    def __init__(self) -> None:
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())

        self.emitter = self.supervisor.getDevice("sup_emitter")
        self.receiver = self.supervisor.getDevice("sup_receiver")
        self.receiver.enable(self.timestep)

        self.sessions_cfg = json.loads(
            (SIM_ROOT / "scenarios" / "sessions.json").read_text(encoding="utf-8")
        )
        self.runtime_cfg = json.loads(
            (SIM_ROOT / "scenarios" / "runtime_config.json").read_text(encoding="utf-8")
        )
        self.robot_node = self.supervisor.getFromDef("SERVICE_ROBOT")
        self.managed_nodes: Dict[str, Any] = {}
        for def_name in self.sessions_cfg["default_environment"].keys():
            node = self.supervisor.getFromDef(def_name)
            if node is not None:
                self.managed_nodes[def_name] = node

        # 3D floor visualization overlay nodes (route dots, detected change rings, goal ring)
        self.route_dots = [
            self.supervisor.getFromDef(f"ROUTE_DOT_{i}") for i in range(16)
        ]
        self.change_rings = [
            self.supervisor.getFromDef(f"CHANGE_RING_{i}") for i in range(8)
        ]
        self.goal_ring = self.supervisor.getFromDef("ACTIVE_GOAL_RING")

        # Manual control IPC files (src/control_panel.py <-> scenario_supervisor.py)
        self.cmd_file = SIM_ROOT / "scenarios" / "control_command.json"
        self.status_file = SIM_ROOT / "maps" / "live_state" / "supervisor_status.json"
        self._last_cmd_seq: int = -1
        self._init_command_seq()

    def _maybe_launch_control_panel(self) -> None:
        """Auto-launch src/control_panel.py in manual GUI mode if not already running."""
        if not bool(self.runtime_cfg.get("auto_launch_panel", True)):
            return
        pid_file = SIM_ROOT / "maps" / "live_state" / "control_panel.pid"
        if pid_file.exists():
            try:
                pid = int(pid_file.read_text(encoding="utf-8").strip())
                # Check if process is still alive on Windows via tasklist
                out = subprocess.check_output(
                    ["tasklist", "/FI", f"PID eq {pid}"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                if str(pid) in out:
                    return  # Already running!
            except Exception:
                pass
        panel_script = REPO_ROOT / "src" / "control_panel.py"
        if panel_script.exists():
            try:
                subprocess.Popen(
                    [sys.executable, str(panel_script)],
                    cwd=str(REPO_ROOT),
                )
                print("[Supervisor] Control panel launched automatically.", flush=True)
            except Exception as exc:
                print(f"[Supervisor] Could not auto-launch control_panel.py: {exc}", flush=True)

    def _init_command_seq(self) -> None:
        """Ignore stale pre-launch commands by initializing seq from existing file if any."""
        if self.cmd_file.exists():
            try:
                raw = json.loads(self.cmd_file.read_text(encoding="utf-8"))
                self._last_cmd_seq = int(raw.get("seq", 0))
            except Exception:
                self._last_cmd_seq = 0

    def _poll_user_command(self) -> Optional[Dict[str, Any]]:
        """Read next manual control command written by control_panel.py (if seq increased)."""
        if not self.cmd_file.exists():
            return None
        try:
            raw = json.loads(self.cmd_file.read_text(encoding="utf-8"))
            seq = int(raw.get("seq", -1))
            if seq > self._last_cmd_seq:
                self._last_cmd_seq = seq
                return raw
        except Exception:
            return None
        return None

    def _write_supervisor_status(self, payload: Dict[str, Any]) -> None:
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp = self.status_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.status_file)
        except OSError:
            pass

    def _save_metrics(
        self,
        run_label: str,
        mode: str,
        semantic_enabled: bool,
        records_by_sid: Dict[int, Dict[str, Any]],
    ) -> None:
        session_records = [records_by_sid[k] for k in sorted(records_by_sid.keys())]
        results_dir = REPO_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        json_path = results_dir / f"{run_label}_metrics.json"
        json_path.write_text(
            json.dumps(
                {
                    "run_label": run_label,
                    "mode": mode,
                    "semantic_enabled": semantic_enabled,
                    "sessions": session_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        csv_path = results_dir / f"{run_label}_metrics.csv"
        if session_records:
            fields = [
                "run_label", "mode", "semantic_enabled", "session_id", "session_name",
                "duration_s", "total_distance_m", "task_success_rate_pct",
                "tasks_correct", "tasks_total", "map_accuracy_pct", "coverage_pct",
                "localization_rmse_m", "localization_max_err_m",
                "changes_detected_count", "replan_count", "active_loc_triggers",
            ]
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for r in session_records:
                    writer.writerow({k: r.get(k) for k in fields})

    def _clear_3d_overlays(self) -> None:
        for node in self.route_dots:
            if node is not None:
                node.getField("translation").setSFVec3f([0.0, 0.0, -2.0])
        for node in self.change_rings:
            if node is not None:
                node.getField("translation").setSFVec3f([0.0, 0.0, -2.0])
        if self.goal_ring is not None:
            self.goal_ring.getField("translation").setSFVec3f([0.0, 0.0, -2.0])

    def _update_3d_overlays_and_hud(
        self,
        sid: int,
        session_name: str,
        mode: str,
        semantic_enabled: bool,
        msg: Dict[str, Any],
    ) -> None:
        """Update 3D floor route breadcrumbs, change markers, and clean on-screen HUD labels."""
        # 1. Planned A* route breadcrumbs
        path_pts = msg.get("planned_path") or []
        for i, node in enumerate(self.route_dots):
            if node is None:
                continue
            if i < len(path_pts):
                px, py = float(path_pts[i][0]), float(path_pts[i][1])
                node.getField("translation").setSFVec3f([px, py, 0.014])
            else:
                node.getField("translation").setSFVec3f([0.0, 0.0, -2.0])

        # 2. Active goal beacon ring
        if self.goal_ring is not None:
            goal = msg.get("active_goal")
            if goal is not None:
                self.goal_ring.getField("translation").setSFVec3f([float(goal[0]), float(goal[1]), 0.012])
            else:
                self.goal_ring.getField("translation").setSFVec3f([0.0, 0.0, -2.0])

        # 3. Detected environmental change floor markers
        changes = msg.get("changes") or []
        for i, node in enumerate(self.change_rings):
            if node is None:
                continue
            if i < len(changes):
                cx, cy = float(changes[i]["pos"][0]), float(changes[i]["pos"][1])
                node.getField("translation").setSFVec3f([cx, cy, 0.012])
            else:
                node.getField("translation").setSFVec3f([0.0, 0.0, -2.0])

        # 4. Crisp on-screen academic HUD overlay (top-left + bottom-left legend)
        mode_tag = f"{mode.upper()}" + (" + SEMANTIC" if semantic_enabled else " (NO SEMANTIC)")
        active_task = str(msg.get("active_task", "Hazirlaniyor..."))
        status_text = str(msg.get("status_text", "Calisiyor..."))
        conf = float(msg.get("confidence", 1.0))
        cov = float(msg.get("coverage_pct", 0.0))
        replans = int(msg.get("replan_count", 0))

        if changes:
            latest = changes[-2:]
            ch_str = " | ".join(f"[{c['type']}]" for c in latest)
        else:
            ch_str = "Yok"

        self.supervisor.setLabel(
            0,
            f"OTURUM {sid}/6: {session_name}  |  Mod: {mode_tag}",
            0.015, 0.018, 0.068, 0x0F172A, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            1,
            f"Gorev: {active_task}",
            0.015, 0.056, 0.060, 0x1D4ED8, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            2,
            f"Durum: {status_text}",
            0.015, 0.090, 0.058, 0x0F766E, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            3,
            f"Konum Guveni: {conf:.2f}  |  Harita Kapsami: {cov:.1f}%  |  Yeniden Planlama: {replans}",
            0.015, 0.124, 0.054, 0x334155, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            4,
            f"Algilanan Degisimler ({len(changes)}): {ch_str}",
            0.015, 0.156, 0.054, 0xB91C1C if changes else 0x475569, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            5,
            "Gorunum: [Turkuaz Nokta] Planlanan A* Rota  |  [Yesil Halka] Aktif Hedef  |  [Kirmizi Halka] Algilanan Degisim  |  [Mor Kolon] Referans",
            0.015, 0.945, 0.050, 0x1E293B, 0.0, "Arial",
        )

    def apply_session_environment(self, session_id: int) -> Dict[str, Dict[str, Any]]:
        """Silently reposition doors, obstacles, shelves, and targets for the session."""
        env_state = {
            k: dict(v) for k, v in self.sessions_cfg["default_environment"].items()
        }
        overrides = self.sessions_cfg["sessions"][str(session_id)].get("environment_overrides", {})
        for k, v in overrides.items():
            env_state[k] = dict(v)

        for def_name, info in env_state.items():
            node = self.managed_nodes.get(def_name)
            if node is not None:
                node.getField("translation").setSFVec3f(list(info["translation"]))

        # Reset robot back to start dock cleanly
        start_pose = self.sessions_cfg["building"]["start_pose"]
        self.robot_node.getField("translation").setSFVec3f([float(start_pose[0]), float(start_pose[1]), 0.0])
        self.robot_node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, float(start_pose[2])])
        self.robot_node.resetPhysics()

        # Step a few ticks to settle physics
        for _ in range(5):
            self.supervisor.step(self.timestep)

        return env_state

    def _execute_single_session(
        self,
        sid: int,
        mode: str,
        semantic_enabled: bool,
        run_label: str,
        save_snapshots: bool,
        max_sec: float,
        manual_control: bool,
        records_by_sid: Dict[int, Dict[str, Any]],
    ) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Run a single session cleanly, supporting live PAUSE/RESUME/ABORT/RESTART.

        Returns (outcome_code, completed_record_or_None, pending_next_command_or_None).
        outcome_code in {"DONE", "ABORTED", "TIMEOUT", "QUIT"}.
        """
        self._clear_3d_overlays()
        env_state = self.apply_session_environment(sid)
        session_info = self.sessions_cfg["sessions"][str(sid)]
        session_name = session_info["name"]

        self._update_3d_overlays_and_hud(
            sid, session_name, mode, semantic_enabled,
            {"active_task": "Oturum baslatiliyor...", "status_text": "Harita yukleniyor / sensorler hazir"},
        )
        self._write_supervisor_status(
            {
                "state": "RUNNING",
                "session_id": sid,
                "session_name": session_name,
                "mode": mode,
                "semantic_enabled": semantic_enabled,
                "run_label": run_label,
                "paused": False,
                "last_completed": None,
                "completed_sessions": sorted(records_by_sid.keys()),
            }
        )
        print(f"[Supervisor] === Configuring Session {sid}: {session_name} ===", flush=True)

        # Drain any stale robot messages
        while self.receiver.getQueueLength() > 0:
            self.receiver.nextPacket()

        self.emitter.send(
            json.dumps(
                {
                    "cmd": "START_SESSION",
                    "session_id": sid,
                    "mode": mode,
                    "semantic_enabled": semantic_enabled,
                    "run_label": run_label,
                    "save_map_snapshots": save_snapshots,
                    "max_session_sim_seconds": max_sec,
                }
            ).encode("utf-8")
        )

        loc_errors_sq: List[float] = []
        max_loc_err: float = 0.0
        done_msg: Optional[Dict[str, Any]] = None
        aborted = False
        paused = False
        pending_cmd: Optional[Dict[str, Any]] = None
        sim_t0 = float(self.supervisor.getTime())
        pause_started_t: Optional[float] = None
        paused_total_s: float = 0.0

        while self.supervisor.step(self.timestep) != -1:
            # Check manual control commands from control_panel.py
            if manual_control:
                ucmd = self._poll_user_command()
                if ucmd is not None:
                    action = str(ucmd.get("action", "")).upper()
                    if action == "PAUSE" and not paused:
                        paused = True
                        pause_started_t = float(self.supervisor.getTime())
                        self.emitter.send(json.dumps({"cmd": "PAUSE"}).encode("utf-8"))
                        self.supervisor.setLabel(2, "Durum: DURAKLATILDI (Devam Et bekleniyor)", 0.015, 0.090, 0.058, 0xD97706, 0.0, "Arial")
                        self._write_supervisor_status(
                            {
                                "state": "PAUSED",
                                "session_id": sid,
                                "session_name": session_name,
                                "mode": mode,
                                "semantic_enabled": semantic_enabled,
                                "run_label": run_label,
                                "paused": True,
                                "last_completed": None,
                                "completed_sessions": sorted(records_by_sid.keys()),
                            }
                        )
                    elif action == "RESUME" and paused:
                        paused = False
                        if pause_started_t is not None:
                            paused_total_s += max(0.0, float(self.supervisor.getTime()) - pause_started_t)
                            pause_started_t = None
                        self.emitter.send(json.dumps({"cmd": "RESUME"}).encode("utf-8"))
                        self._write_supervisor_status(
                            {
                                "state": "RUNNING",
                                "session_id": sid,
                                "session_name": session_name,
                                "mode": mode,
                                "semantic_enabled": semantic_enabled,
                                "run_label": run_label,
                                "paused": False,
                                "last_completed": None,
                                "completed_sessions": sorted(records_by_sid.keys()),
                            }
                        )
                    elif action in ("RESTART", "START", "STOP", "START_AUTO", "PREVIEW_SESSION"):
                        self.emitter.send(json.dumps({"cmd": "ABORT_SESSION"}).encode("utf-8"))
                        pending_cmd = ucmd
                        aborted = True
                        # Wait briefly (up to 40 steps) for robot SESSION_ABORTED ack
                        for _ in range(40):
                            if self.supervisor.step(self.timestep) == -1:
                                return "QUIT", None, None
                            ack_got = False
                            while self.receiver.getQueueLength() > 0:
                                rraw = self.receiver.getString()
                                self.receiver.nextPacket()
                                try:
                                    rmsg = json.loads(rraw)
                                    if rmsg.get("cmd") in ("SESSION_ABORTED", "SESSION_DONE"):
                                        ack_got = True
                                except json.JSONDecodeError:
                                    pass
                            if ack_got:
                                break
                        return "ABORTED", None, pending_cmd

            while self.receiver.getQueueLength() > 0:
                raw = self.receiver.getString()
                self.receiver.nextPacket()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                if msg.get("cmd") == "POSE_TELEMETRY" and int(msg.get("session_id", -1)) == sid:
                    est_x, est_y, _ = msg["pose"]
                    true_pos = self.robot_node.getPosition()
                    err = math.hypot(est_x - float(true_pos[0]), est_y - float(true_pos[1]))
                    loc_errors_sq.append(err * err)
                    if err > max_loc_err:
                        max_loc_err = err
                    self._update_3d_overlays_and_hud(
                        sid, session_name, mode, semantic_enabled, msg
                    )
                elif msg.get("cmd") == "SESSION_DONE" and int(msg.get("session_id", -1)) == sid:
                    done_msg = msg
                    break

            if done_msg is not None:
                break
            active_elapsed = float(self.supervisor.getTime()) - sim_t0 - paused_total_s
            if not paused and active_elapsed > (max_sec + 35.0):
                print(f"[Supervisor] Session {sid} watchdog timeout.", flush=True)
                return "TIMEOUT", None, None

        if done_msg is None:
            return "QUIT", None, None

        # Evaluate ground-truth localization RMSE & map accuracy
        loc_rmse = math.sqrt(sum(loc_errors_sq) / len(loc_errors_sq)) if loc_errors_sq else 0.0
        eval_prefix = done_msg.get("eval_map_prefix")
        map_metrics = {"map_accuracy_pct": 0.0, "coverage_pct": 0.0}
        if eval_prefix and Path(eval_prefix).with_suffix(".npz").exists():
            loaded_map = OccupancyMap.load(eval_prefix)
            map_metrics = evaluate_map_accuracy(loaded_map, env_state)

        task_results = done_msg.get("task_results", [])
        graded_tasks = [t for t in task_results if t["task_id"] in EXPECTED_TASK_STATUS]
        correct_count = sum(
            1 for t in graded_tasks if t["status"] in EXPECTED_TASK_STATUS[t["task_id"]]
        )
        success_rate = 100.0 * correct_count / len(graded_tasks) if graded_tasks else 0.0

        rec = {
            "run_label": run_label,
            "mode": mode,
            "semantic_enabled": semantic_enabled,
            "session_id": sid,
            "session_name": session_name,
            "duration_s": done_msg.get("duration_s", 0.0),
            "total_distance_m": done_msg.get("total_distance_m", 0.0),
            "task_success_rate_pct": round(success_rate, 1),
            "tasks_correct": correct_count,
            "tasks_total": len(graded_tasks),
            "map_accuracy_pct": map_metrics["map_accuracy_pct"],
            "coverage_pct": map_metrics["coverage_pct"],
            "localization_rmse_m": round(loc_rmse, 4),
            "localization_max_err_m": round(max_loc_err, 4),
            "changes_detected_count": len(done_msg.get("changes_detected", [])),
            "changes_detected": done_msg.get("changes_detected", []),
            "association_stats": done_msg.get("association_stats", {}),
            "scan_matches": done_msg.get("scan_matches", 0),
            "landmark_corrections": done_msg.get("landmark_corrections", 0),
            "active_loc_triggers": done_msg.get("active_loc_triggers", 0),
            "replan_count": done_msg.get("replan_count", 0),
            "task_results": task_results,
        }
        records_by_sid[sid] = rec
        self._save_metrics(run_label, mode, semantic_enabled, records_by_sid)

        print(
            f"[Supervisor] Session {sid} Summary -> Success={rec['task_success_rate_pct']}% "
            f"| Time={rec['duration_s']}s | Dist={rec['total_distance_m']}m "
            f"| MapAcc={rec['map_accuracy_pct']}% | LocRMSE={rec['localization_rmse_m']}m",
            flush=True,
        )
        return "DONE", rec, None

    def run(self) -> None:
        manual_control = bool(self.runtime_cfg.get("manual_control", False))
        sessions_to_run = [int(s) for s in self.runtime_cfg.get("sessions_to_run", [1, 2, 3, 4, 5, 6])]
        mode = str(self.runtime_cfg.get("mode", "lifelong"))
        semantic_enabled = bool(self.runtime_cfg.get("semantic_enabled", True))
        run_label = str(self.runtime_cfg.get("run_label", f"{mode}_{'sem' if semantic_enabled else 'nosem'}"))
        save_snapshots = bool(self.runtime_cfg.get("save_map_snapshots", True))
        max_sec = float(self.runtime_cfg.get("max_session_sim_seconds", 360.0))
        auto_quit = bool(self.runtime_cfg.get("auto_quit_webots", False))

        print(
            f"[Supervisor] Starting run '{run_label}' | manual={manual_control} | mode={mode} | "
            f"semantic={semantic_enabled} | sessions={sessions_to_run}",
            flush=True,
        )

        # Wait 5 steps so service_robot finishes initializing
        for _ in range(5):
            if self.supervisor.step(self.timestep) == -1:
                return

        records_by_sid: Dict[int, Dict[str, Any]] = {}

        # ------------------------------------------------------------------
        # Mode 1: Automatic Experiment Sequence (unchanged for benchmarks!)
        # ------------------------------------------------------------------
        if not manual_control:
            for sid in sessions_to_run:
                outcome, _, _ = self._execute_single_session(
                    sid=sid,
                    mode=mode,
                    semantic_enabled=semantic_enabled,
                    run_label=run_label,
                    save_snapshots=save_snapshots,
                    max_sec=max_sec,
                    manual_control=False,
                    records_by_sid=records_by_sid,
                )
                if outcome == "QUIT":
                    return

            self.emitter.send(json.dumps({"cmd": "ALL_DONE"}).encode("utf-8"))
            for _ in range(5):
                self.supervisor.step(self.timestep)
            if auto_quit:
                self.supervisor.simulationQuit(0)
            return

        # ------------------------------------------------------------------
        # Mode 2: Manual Presentation Control Loop (waits after every session!)
        # ------------------------------------------------------------------
        self._maybe_launch_control_panel()
        preview_sid = sessions_to_run[0] if sessions_to_run else 1
        self._clear_3d_overlays()
        self.apply_session_environment(preview_sid)
        self.supervisor.setLabel(
            0,
            "MANUEL SUNUM MODU | Kontrol panelinden oturum secip BASLAT'a basin",
            0.015, 0.018, 0.068, 0x0F172A, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            1,
            f"Secili Onizleme: Oturum {preview_sid} | Mod: {mode.upper()}",
            0.015, 0.056, 0.058, 0x1D4ED8, 0.0, "Arial",
        )
        self.supervisor.setLabel(
            2,
            "Durum: HAZIR (Otomatik oturum gecisi kapali)",
            0.015, 0.090, 0.058, 0x0F766E, 0.0, "Arial",
        )
        self._write_supervisor_status(
            {
                "state": "IDLE",
                "session_id": preview_sid,
                "session_name": self.sessions_cfg["sessions"][str(preview_sid)]["name"],
                "mode": mode,
                "semantic_enabled": semantic_enabled,
                "run_label": run_label,
                "paused": False,
                "last_completed": None,
                "completed_sessions": [],
            }
        )

        auto_queue: List[int] = []
        pending_cmd: Optional[Dict[str, Any]] = None

        while self.supervisor.step(self.timestep) != -1:
            ucmd = pending_cmd if pending_cmd is not None else self._poll_user_command()
            pending_cmd = None

            if ucmd is not None:
                action = str(ucmd.get("action", "")).upper()
                if "mode" in ucmd:
                    mode = str(ucmd["mode"])
                if "semantic_enabled" in ucmd:
                    semantic_enabled = bool(ucmd["semantic_enabled"])
                if "run_label" in ucmd:
                    run_label = str(ucmd["run_label"])

                if action == "PREVIEW_SESSION":
                    auto_queue.clear()
                    psid = int(ucmd.get("session_id", 1))
                    self._clear_3d_overlays()
                    self.apply_session_environment(psid)
                    sname = self.sessions_cfg["sessions"][str(psid)]["name"]
                    self.supervisor.setLabel(1, f"Secili Onizleme: Oturum {psid} ({sname})", 0.015, 0.056, 0.058, 0x1D4ED8, 0.0, "Arial")
                    self.supervisor.setLabel(2, "Durum: HAZIR — BASLAT butonuna basin", 0.015, 0.090, 0.058, 0x0F766E, 0.0, "Arial")
                    self._write_supervisor_status(
                        {
                            "state": "IDLE",
                            "session_id": psid,
                            "session_name": sname,
                            "mode": mode,
                            "semantic_enabled": semantic_enabled,
                            "run_label": run_label,
                            "paused": False,
                            "last_completed": records_by_sid.get(psid),
                            "completed_sessions": sorted(records_by_sid.keys()),
                        }
                    )
                    continue

                if action == "STOP":
                    auto_queue.clear()
                    self._clear_3d_overlays()
                    self.supervisor.setLabel(2, "Durum: DURDURULDU — Yeni oturum secin", 0.015, 0.090, 0.058, 0xB91C1C, 0.0, "Arial")
                    self._write_supervisor_status(
                        {
                            "state": "IDLE",
                            "session_id": int(ucmd.get("session_id", preview_sid)),
                            "session_name": "",
                            "mode": mode,
                            "semantic_enabled": semantic_enabled,
                            "run_label": run_label,
                            "paused": False,
                            "last_completed": None,
                            "completed_sessions": sorted(records_by_sid.keys()),
                        }
                    )
                    continue

                if action == "START_AUTO":
                    auto_queue = [int(s) for s in ucmd.get("sessions", [1, 2, 3, 4, 5, 6])]
                elif action in ("START", "RESTART"):
                    auto_queue = [int(ucmd.get("session_id", 1))]

            if auto_queue:
                sid = auto_queue.pop(0)
                outcome, rec, next_cmd = self._execute_single_session(
                    sid=sid,
                    mode=mode,
                    semantic_enabled=semantic_enabled,
                    run_label=run_label,
                    save_snapshots=save_snapshots,
                    max_sec=max_sec,
                    manual_control=True,
                    records_by_sid=records_by_sid,
                )
                if outcome == "QUIT":
                    return
                if next_cmd is not None:
                    auto_queue.clear()
                    pending_cmd = next_cmd
                    continue
                if outcome == "DONE" and rec is not None and not auto_queue:
                    # Wait cleanly after completion — do NOT auto-advance!
                    sname = self.sessions_cfg["sessions"][str(sid)]["name"]
                    self.supervisor.setLabel(
                        2,
                        f"TAMAMLANDI: Basari %{rec['task_success_rate_pct']} | {rec['duration_s']}s | {rec['total_distance_m']}m — Sonraki oturumu secin",
                        0.015, 0.090, 0.058, 0x15803D, 0.0, "Arial",
                    )
                    self._write_supervisor_status(
                        {
                            "state": "COMPLETED_WAITING",
                            "session_id": sid,
                            "session_name": sname,
                            "mode": mode,
                            "semantic_enabled": semantic_enabled,
                            "run_label": run_label,
                            "paused": False,
                            "last_completed": rec,
                            "completed_sessions": sorted(records_by_sid.keys()),
                        }
                    )


if __name__ == "__main__":
    sup = ScenarioSupervisor()
    sup.run()
