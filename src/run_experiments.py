"""CLI runner for manual presentation mode or automated multi-mode Webots experiments.

Usage examples:
  # Presentation mode (Webots GUI + Manual Session Control Panel with live 2D map & front camera):
  python src/run_experiments.py --gui

  # Automatic GUI playback across sessions 1..6 (optional auto mode):
  python src/run_experiments.py --gui --auto --mode lifelong --sessions 1 2 3 4 5 6

  # Run all 4 experimental modes across all 6 sessions in headless fast Webots + generate charts:
  python src/run_experiments.py --all-modes

  # Regenerate Matplotlib comparison plots from existing results/*.json:
  python src/run_experiments.py --plot-only
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
SIM_ROOT = REPO_ROOT / "simulation"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from visualization import plot_experiment_comparisons


def find_webots_exe() -> Path:
    candidates = [
        Path(os.environ.get("WEBOTS_HOME", r"C:\Program Files\Webots")) / "msys64" / "ucrt64" / "bin" / "webots.exe",
        Path(r"C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe"),
        Path(r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    which = shutil.which("webots")
    if which:
        return Path(which)
    raise FileNotFoundError("Webots executable not found. Please set WEBOTS_HOME.")


def write_runtime_config(
    mode: str,
    semantic_enabled: bool,
    sessions: List[int],
    run_label: str,
    auto_quit: bool,
    manual_control: bool = False,
    auto_launch_panel: bool = False,
    save_snapshots: bool = True,
) -> Path:
    cfg_path = SIM_ROOT / "scenarios" / "runtime_config.json"
    cfg = {
        "manual_control": manual_control,
        "auto_launch_panel": auto_launch_panel,
        "mode": mode,
        "semantic_enabled": semantic_enabled,
        "sessions_to_run": sessions,
        "run_label": run_label,
        "save_map_snapshots": save_snapshots,
        "interactive_plot": False,
        "auto_quit_webots": auto_quit,
        "max_session_sim_seconds": 360.0,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


def launch_webots(headless: bool = True) -> int:
    webots_exe = find_webots_exe()
    world_path = SIM_ROOT / "worlds" / "lifelong_building.wbt"
    cmd = [str(webots_exe)]
    if headless:
        cmd += ["--batch", "--mode=fast", "--minimize", "--stdout", "--stderr"]
    else:
        cmd += ["--mode=realtime"]
    cmd.append(str(world_path))
    print(f"[Runner] Executing: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    return proc.returncode


def generate_plots() -> None:
    results_dir = REPO_ROOT / "results"
    exp_files: Dict[str, Path] = {
        "Lifelong Semantic": results_dir / "lifelong_semantic_metrics.json",
        "Full Remapping": results_dir / "full_remap_metrics.json",
        "Static Map": results_dir / "static_map_metrics.json",
        "Lifelong (No Semantic)": results_dir / "lifelong_nosem_metrics.json",
    }
    saved = plot_experiment_comparisons(exp_files, results_dir / "plots")
    for p in saved:
        print(f"[Runner] Plot saved: {p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lifelong Semantic SLAM Webots Runner")
    parser.add_argument("--all-modes", action="store_true", help="Run all 4 modes automatically across Sessions 1-6")
    parser.add_argument("--mode", choices=["lifelong", "static", "full_remap"], default="lifelong")
    parser.add_argument("--no-semantic", action="store_true", help="Disable semantic features (ablation)")
    parser.add_argument("--sessions", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--gui", action="store_true", help="Launch Webots GUI + Presentation Control Panel")
    parser.add_argument("--auto", action="store_true", help="Run sessions automatically without manual waiting in --gui")
    parser.add_argument("--no-panel", action="store_true", help="Do not launch control_panel.py in --gui mode")
    parser.add_argument("--plot-only", action="store_true", help="Only generate Matplotlib plots")
    args = parser.parse_args()

    if args.plot_only:
        generate_plots()
        return

    if args.all_modes:
        runs = [
            ("lifelong", True, "lifelong_semantic"),
            ("full_remap", True, "full_remap"),
            ("static", True, "static_map"),
            ("lifelong", False, "lifelong_nosem"),
        ]
        for mode, sem, label in runs:
            map_dir = SIM_ROOT / "maps" / label
            if map_dir.exists():
                shutil.rmtree(map_dir)
            print(f"\n================ RUNNING {label} ================\n", flush=True)
            write_runtime_config(
                mode=mode,
                semantic_enabled=sem,
                sessions=[1, 2, 3, 4, 5, 6],
                run_label=label,
                auto_quit=not args.gui,
                manual_control=False,
            )
            rc = launch_webots(headless=not args.gui)
            if rc != 0:
                print(f"[Runner] Warning: Webots exited with code {rc} for {label}", flush=True)
        generate_plots()
    else:
        sem = not args.no_semantic
        default_labels = {
            ("lifelong", True): "lifelong_semantic",
            ("lifelong", False): "lifelong_nosem",
            ("static", True): "static_map",
            ("static", False): "static_nosem",
            ("full_remap", True): "full_remap",
            ("full_remap", False): "full_remap_nosem",
        }
        label = args.label or default_labels.get((args.mode, sem), f"{args.mode}_{'sem' if sem else 'nosem'}")
        # In GUI mode, default to manual presentation control unless --auto is explicitly given
        manual = bool(args.gui and not args.auto)
        write_runtime_config(
            mode=args.mode,
            semantic_enabled=sem,
            sessions=args.sessions,
            run_label=label,
            auto_quit=not args.gui,
            manual_control=manual,
            auto_launch_panel=bool(args.gui and manual and not args.no_panel),
        )
        panel_proc = None
        if args.gui and not args.no_panel:
            panel_script = SRC_DIR / "control_panel.py"
            if panel_script.exists():
                print("[Runner] Launching Presentation Control Panel (live map + front camera)...", flush=True)
                panel_proc = subprocess.Popen([sys.executable, str(panel_script)], cwd=str(REPO_ROOT))
        try:
            launch_webots(headless=not args.gui)
        finally:
            if panel_proc is not None and panel_proc.poll() is None:
                panel_proc.terminate()
        generate_plots()


if __name__ == "__main__":
    main()
