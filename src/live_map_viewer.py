"""Standalone Real-Time 2D Sensor-Derived Occupancy & Semantic Map Viewer.

Runs in its own Matplotlib GUI window alongside Webots (without blocking the simulation)
OR in offline playback mode to compare saved maps across Sessions 1-6.

Strictly reads ONLY the robot's own saved/live OccupancyMap (.npz) and SemanticMap (.json)
data structures — NEVER reads ground-truth world files or Supervisor object coordinates!

Usage:
  # Live real-time viewer alongside Webots simulation:
  python src/live_map_viewer.py

  # Offline interactive session browser (use Left/Right arrow keys for Sessions 1-6):
  python src/live_map_viewer.py --playback --label lifelong_semantic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
SIM_ROOT = REPO_ROOT / "simulation"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from change_detection import ChangeEvent
from mapping import OccupancyMap
from semantic_map import SemanticMap
from visualization import draw_robot_map_figure


LIVE_DIR = SIM_ROOT / "maps" / "live_state"
LIVE_NPZ = LIVE_DIR / "live_grid.npz"
LIVE_META = LIVE_DIR / "live_meta.json"


def _parse_changes(raw_list: List[Dict[str, Any]]) -> List[ChangeEvent]:
    events: List[ChangeEvent] = []
    for item in raw_list:
        pos = item.get("position", [0.0, 0.0])
        events.append(
            ChangeEvent(
                session=int(item.get("session", 1)),
                sim_time=float(item.get("sim_time", 0.0)),
                event_type=str(item.get("event_type", "NEW_OBSTACLE")),
                position=(float(pos[0]), float(pos[1])),
                detail=str(item.get("detail", "")),
            )
        )
    return events


def run_live_viewer(refresh_ms: int = 400) -> None:
    """Poll robot's live internal map exports and redraw continuously."""
    fig = plt.figure(figsize=(14.6, 7.4))
    try:
        fig.canvas.manager.set_window_title("Canli Robot 2B Harita Goruntuleyici (Sensor Tabanli)")
    except Exception:
        pass

    last_mtime: float = -1.0

    def update(_frame: int) -> None:
        nonlocal last_mtime
        if not LIVE_NPZ.exists() or not LIVE_META.exists():
            fig.clear()
            ax = fig.add_subplot(111)
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Webots robot kontrolcusunden canli sensor haritasi bekleniyor...\n\n"
                "Webots'ta simulation/worlds/lifelong_building.wbt dosyasini baslatin\n"
                "veya 'python run_experiments.py --gui' komutunu calistirin.",
                ha="center",
                va="center",
                fontsize=12,
                color="#334155",
            )
            return

        try:
            mtime = LIVE_META.stat().st_mtime
            if mtime == last_mtime:
                return
            meta = json.loads(LIVE_META.read_text(encoding="utf-8"))
            occ_map = OccupancyMap.load(LIVE_NPZ)
            occ_map.has_prior_map = bool(meta.get("loaded_prior", False))
            sem_map = SemanticMap()
            sem_map.current_session = int(meta.get("session_id", 1))
            from semantic_map import SemanticObject
            for item in meta.get("semantic_objects", []):
                obj = SemanticObject.from_dict(item)
                sem_map.objects[obj.object_id] = obj
            last_mtime = mtime
        except Exception:
            # Skip transient frame if file is mid-replace
            return

        pose = tuple(meta.get("robot_pose", [-5.6, 0.45, 0.0]))
        traj = [tuple(p) for p in meta.get("trajectory", [])]
        plan = [tuple(p) for p in meta.get("planned_path", [])]
        inv_paths = [[tuple(p) for p in path] for path in meta.get("invalidated_paths", [])]
        changes = _parse_changes(meta.get("changes", []))
        sid = int(meta.get("session_id", 1))
        mode = str(meta.get("mode", "lifelong"))
        label = str(meta.get("run_label", "lifelong_semantic"))

        draw_robot_map_figure(
            fig=fig,
            occ_map=occ_map,
            semantic_map=sem_map,
            robot_pose=(float(pose[0]), float(pose[1]), float(pose[2])),
            trajectory=traj,
            planned_path=plan,
            invalidated_paths=inv_paths,
            changes=changes,
            title=f"CANLI ROBOT HARITASI (Sensor Tabanli) | {label} | Oturum {sid}",
            session_id=sid,
            mode_name=mode,
            loaded_prior=bool(meta.get("loaded_prior", False)),
            loc_confidence=float(meta.get("loc_confidence", 1.0)),
            active_task=str(meta.get("active_task", "")),
            status_text=str(meta.get("status_text", "")),
            decisions=list(meta.get("decisions", [])),
        )

    anim = FuncAnimation(fig, update, interval=refresh_ms, cache_frame_data=False)
    _ = anim  # Keep reference alive
    plt.show()


def run_playback_viewer(run_label: str, initial_session: int = 1) -> None:
    """Browse saved robot maps across Sessions 1-6 using Left/Right arrow keys."""
    maps_dir = SIM_ROOT / "maps" / run_label
    metrics_path = REPO_ROOT / "results" / f"{run_label}_metrics.json"
    metrics_by_sid: Dict[int, Dict[str, Any]] = {}
    if metrics_path.exists():
        raw_m = json.loads(metrics_path.read_text(encoding="utf-8"))
        for row in raw_m.get("sessions", []):
            metrics_by_sid[int(row["session_id"])] = row

    available = [
        sid for sid in range(1, 7)
        if (maps_dir / f"session_{sid}_eval.npz").exists()
        and (maps_dir / f"session_{sid}_eval.json").exists()
    ]
    if not available:
        print(f"No saved session maps found in {maps_dir}. Run an experiment first.")
        return

    state = {"idx": available.index(initial_session) if initial_session in available else 0}
    fig = plt.figure(figsize=(14.6, 7.4))
    try:
        fig.canvas.manager.set_window_title(
            f"Oturum Harita Gezgini ({run_label}) - Sol/Sag Ok Tuslariyla Gecis Yapin"
        )
    except Exception:
        pass

    def draw_current() -> None:
        sid = available[state["idx"]]
        occ = OccupancyMap.load(maps_dir / f"session_{sid}_eval.npz")
        occ.has_prior_map = sid > 1 and run_label != "full_remap"
        smap = SemanticMap.load(maps_dir / f"session_{sid}_eval.json")
        mrow = metrics_by_sid.get(sid, {})
        changes = _parse_changes(mrow.get("changes_detected", []))
        decisions = [
            f"{t['task_id']}: {t['status']} ({t['detail'][:52]})"
            for t in mrow.get("task_results", [])
        ]
        draw_robot_map_figure(
            fig=fig,
            occ_map=occ,
            semantic_map=smap,
            robot_pose=(-5.6, 0.45, 0.0),
            trajectory=[],
            planned_path=[],
            invalidated_paths=[],
            changes=changes,
            title=f"KAYITLI ROBOT HARITASI | {run_label} | Oturum {sid}  [Sol/Sag Ok: Oturum Degistir]",
            session_id=sid,
            mode_name=str(mrow.get("mode", run_label)),
            loaded_prior=(sid > 1 and run_label != "full_remap"),
            loc_confidence=1.0,
            active_task=str(mrow.get("session_name", f"Session {sid}")),
            status_text=f"Basari: %{mrow.get('task_success_rate_pct', 0)} | Yeniden Planlama: {mrow.get('replan_count', 0)}",
            decisions=decisions,
        )
        fig.canvas.draw_idle()

    def on_key(event: Any) -> None:
        if event.key == "right":
            state["idx"] = (state["idx"] + 1) % len(available)
            draw_current()
        elif event.key == "left":
            state["idx"] = (state["idx"] - 1) % len(available)
            draw_current()

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw_current()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate Sensor-Driven 2D Robot Map Viewer")
    parser.add_argument("--playback", action="store_true", help="Browse saved session maps offline")
    parser.add_argument("--label", type=str, default="lifelong_semantic", help="Run label for playback")
    parser.add_argument("--session", type=int, default=1, help="Initial session for playback")
    parser.add_argument("--refresh-ms", type=int, default=400, help="Live refresh period in ms")
    args = parser.parse_args()

    if args.playback:
        run_playback_viewer(args.label, args.session)
    else:
        run_live_viewer(args.refresh_ms)


if __name__ == "__main__":
    main()
