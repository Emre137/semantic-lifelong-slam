"""2D Sensor-Driven Robot Map Visualization, Inter-Session Diff & Experiment Plots.

CRITICAL ACADEMIC INVARIANT:
  Every 2D map and inter-session diff rendered here is fed EXCLUSIVELY from the robot's
  own OccupancyMap and SemanticMap data structures — NEVER from ground-truth world files!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import numpy as np

from change_detection import ChangeEvent
from mapping import OccupancyMap
from semantic_map import SemanticMap


def build_three_layer_rgb(occ_map: OccupancyMap) -> np.ndarray:
    """Build RGB image of the robot's sensor-derived 3-state/2-layer occupancy grid."""
    static_p = occ_map.get_static_probability()
    dyn_p = occ_map.get_dynamic_probability()

    # Unknown = cool slate gray, Free = crisp white, Static = dark charcoal, Dynamic = crimson
    rgb = np.full((occ_map.height, occ_map.width, 3), [0.80, 0.84, 0.88], dtype=np.float32)
    free_mask = occ_map.ever_observed & (static_p < 0.62) & (dyn_p < 0.62)
    rgb[free_mask] = [0.98, 0.99, 1.00]

    dyn_mask = dyn_p >= 0.62
    rgb[dyn_mask] = [0.88, 0.24, 0.18]

    static_mask = (static_p >= 0.62) | occ_map.static_locked
    rgb[static_mask] = [0.15, 0.20, 0.27]
    return rgb


def build_intersession_diff_rgb(occ_map: OccupancyMap) -> np.ndarray:
    """Build RGB diff image comparing previous session's loaded map vs current session's map.

    Clearly separates:
      - Preserved static structure (dark gray)
      - Inherited unchanged dynamic obstacles (amber)
      - Newly explored area (sky blue - NOT a change!)
      - True new obstacle / closed door (bright red)
      - True cleared obstacle / opened passage (bright green)
    """
    rgb = np.full((occ_map.height, occ_map.width, 3), [0.88, 0.90, 0.93], dtype=np.float32)

    if occ_map.has_prior_map:
        # Prior confirmed free
        rgb[occ_map.prior_state == 0] = [0.98, 0.99, 1.00]
        # Preserved static walls
        rgb[(occ_map.prior_state == 1) | occ_map.static_locked] = [0.22, 0.27, 0.34]
        # Inherited dynamic obstacles from previous session
        rgb[occ_map.prior_state == 2] = [0.95, 0.65, 0.15]
        # Newly explored cells (previously UNKNOWN -> observed this session, NOT a change!)
        rgb[occ_map.session_newly_explored] = [0.35, 0.76, 0.96]
        # True cleared dynamic obstacles (prior dynamic -> confirmed free now!)
        rgb[occ_map.session_newly_cleared] = [0.13, 0.77, 0.37]
        # True new obstacles / closed doors (prior confirmed free -> confirmed occupied now!)
        rgb[occ_map.session_newly_occupied] = [0.92, 0.14, 0.14]
    else:
        # Session 1 / Full Remap (no prior map loaded -> all observed cells are initial exploration)
        static_p = occ_map.get_static_probability()
        dyn_p = occ_map.get_dynamic_probability()
        rgb[occ_map.ever_observed] = [0.76, 0.91, 0.99]
        rgb[dyn_p >= 0.62] = [0.95, 0.65, 0.15]
        rgb[(static_p >= 0.62) | occ_map.static_locked] = [0.22, 0.27, 0.34]

    return rgb


def draw_robot_map_figure(
    fig: Any,
    occ_map: OccupancyMap,
    semantic_map: SemanticMap,
    robot_pose: Tuple[float, float, float],
    trajectory: List[Tuple[float, float]],
    planned_path: Optional[List[Tuple[float, float]]],
    invalidated_paths: Optional[List[List[Tuple[float, float]]]],
    changes: List[ChangeEvent],
    title: str,
    session_id: int = 1,
    mode_name: str = "lifelong",
    loaded_prior: bool = False,
    loc_confidence: float = 1.0,
    active_task: str = "",
    status_text: str = "",
    decisions: Optional[List[str]] = None,
) -> None:
    """Populate a Matplotlib figure with a rich 2-panel sensor-only Lifelong SLAM dashboard."""
    fig.clear()
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.15, 1.0], figure=fig)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_diff = fig.add_subplot(gs[0, 1])
    ax_info = fig.add_subplot(gs[1, 1])

    extent = [occ_map.x_min, occ_map.x_max, occ_map.y_min, occ_map.y_max]

    # ------------------------------------------------------------------
    # Panel A (Left): Live 3-Layer Robot Occupancy & Semantic Map
    # ------------------------------------------------------------------
    rgb_main = build_three_layer_rgb(occ_map)
    ax_main.imshow(rgb_main, origin="lower", extent=extent, interpolation="nearest")

    # Canceled / invalidated previous A* paths (shows impact of dynamic updates on navigation!)
    for idx, inv_p in enumerate(invalidated_paths or []):
        if len(inv_p) >= 2:
            ix = [p[0] for p in inv_p]
            iy = [p[1] for p in inv_p]
            ax_main.plot(
                ix, iy, ":", color="#ef4444", linewidth=1.8, alpha=0.75,
                label="Iptal Edilen Eski Rota" if idx == 0 else None,
            )

    # Robot trajectory trail
    if len(trajectory) >= 2:
        tx = [p[0] for p in trajectory]
        ty = [p[1] for p in trajectory]
        ax_main.plot(tx, ty, color="#2563eb", linewidth=1.8, alpha=0.80, label="Robot Izi")

    # Active planned A* path
    if planned_path and len(planned_path) >= 2:
        px = [p[0] for p in planned_path]
        py = [p[1] for p in planned_path]
        ax_main.plot(px, py, "--", color="#06b6d4", linewidth=2.3, label="Aktif A* Rota")

    # Semantic objects: current positions, previous positions, relocation arrows, missing marks
    for obj in semantic_map.objects.values():
        if obj.object_type in ("door", "obstacle"):
            continue
        ox, oy = obj.position
        c = [max(0.0, min(1.0, v)) for v in obj.color_rgb]
        if obj.status == "missing":
            ax_main.scatter(
                [ox], [oy], marker="X", s=125, facecolors="none",
                edgecolors="#dc2626", linewidths=2.2, zorder=6,
            )
            ax_main.text(
                ox, oy + 0.25, f"{obj.alias} [KAYIP]",
                fontsize=7.8, color="#b91c1c", ha="center", weight="bold",
            )
        else:
            marker = (
                "^" if obj.object_type == "landmark"
                else ("D" if obj.object_type == "target_crate" else "s")
            )
            ax_main.scatter(
                [ox], [oy], marker=marker, s=105, color=c,
                edgecolors="black", linewidths=1.1, zorder=6,
            )
            tag = f"{obj.alias} ({obj.confidence:.2f})"
            if obj.status == "relocated":
                tag += " [TASINDI]"
            ax_main.text(
                ox, oy + 0.26, tag, fontsize=7.6, color="#0f172a", ha="center", weight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72),
            )

        if obj.previous_position is not None:
            px, py = obj.previous_position
            ax_main.scatter(
                [px], [py], marker="s", s=95, facecolors="none",
                edgecolors="#f59e0b", linewidths=2.0, linestyle="--", zorder=5,
            )
            ax_main.text(
                px, py - 0.34, f"Eski {obj.alias}",
                fontsize=7.0, color="#b45309", ha="center", weight="bold",
            )
            ax_main.annotate(
                "",
                xy=(ox, oy),
                xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=2.0, ls="--"),
                zorder=5,
            )

    # Verified real environmental changes
    for ev in changes:
        cx, cy = ev.position
        if ev.event_type in ("NEW_OBSTACLE", "DOOR_CLOSED"):
            ax_main.scatter([cx], [cy], marker="*", s=185, color="#ef4444", edgecolors="black", zorder=7)
        elif ev.event_type in ("OBSTACLE_CLEARED", "DOOR_OPENED"):
            ax_main.scatter(
                [cx], [cy], marker="o", s=140, facecolors="none",
                edgecolors="#16a34a", linewidths=2.4, zorder=7,
            )

    # Robot estimated pose + heading arrow
    rx, ry, rth = robot_pose
    ax_main.scatter([rx], [ry], s=145, color="#0ea5e9", edgecolors="black", linewidths=1.5, zorder=8)
    ax_main.arrow(rx, ry, 0.48 * math.cos(rth), 0.48 * math.sin(rth), head_width=0.18, color="#f97316", zorder=9)

    legend_handles = [
        mpatches.Patch(color=[0.80, 0.84, 0.88], label="Bilinmeyen Alan"),
        mpatches.Patch(color=[0.15, 0.20, 0.27], label="Statik Engel"),
        mpatches.Patch(color=[0.88, 0.24, 0.18], label="Dinamik Engel"),
        Line2D([0], [0], color="#2563eb", lw=1.8, label="Robot Izi"),
        Line2D([0], [0], color="#06b6d4", lw=2.0, ls="--", label="Aktif A* Rota"),
        Line2D([0], [0], color="#ef4444", lw=1.8, ls=":", label="Iptal Edilen Rota"),
        Line2D([0], [0], color="#f59e0b", lw=2.0, ls="--", label="Eski -> Yeni Konum"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#ef4444", markersize=11, label="Yeni Engel / Kapali Kapi"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#16a34a", markeredgewidth=2, markersize=8, label="Temizlenen Engel"),
    ]
    ax_main.legend(handles=legend_handles, loc="lower right", fontsize=7.5, framealpha=0.93, ncol=2)
    ax_main.set_title(title, fontsize=11, weight="bold")
    ax_main.set_xlabel("X (metre)")
    ax_main.set_ylabel("Y (metre)")
    ax_main.set_xlim(occ_map.x_min, occ_map.x_max)
    ax_main.set_ylim(occ_map.y_min, occ_map.y_max)
    ax_main.set_aspect("equal")
    ax_main.grid(True, alpha=0.22, linestyle=":")

    # ------------------------------------------------------------------
    # Panel B (Top-Right): Inter-Session Diff (True Change vs New Exploration)
    # ------------------------------------------------------------------
    rgb_diff = build_intersession_diff_rgb(occ_map)
    ax_diff.imshow(rgb_diff, origin="lower", extent=extent, interpolation="nearest")

    n_new_exp = int(np.sum(occ_map.session_newly_explored))
    n_new_occ = int(np.sum(occ_map.session_newly_occupied))
    n_new_clr = int(np.sum(occ_map.session_newly_cleared))
    diff_title = (
        f"Oturumlar Arasi Harita Farki (S{session_id} - S{session_id - 1})"
        if loaded_prior
        else f"Ilk Kesif Haritasi (Oturum {session_id} - Onceki Harita Yok)"
    )
    ax_diff.set_title(diff_title, fontsize=9.8, weight="bold")
    ax_diff.set_xlim(occ_map.x_min, occ_map.x_max)
    ax_diff.set_ylim(occ_map.y_min, occ_map.y_max)
    ax_diff.set_aspect("equal")
    ax_diff.tick_params(labelsize=7.5)

    diff_handles = [
        mpatches.Patch(color=[0.22, 0.27, 0.34], label="Korunan Statik"),
        mpatches.Patch(color=[0.95, 0.65, 0.15], label="Miras Dinamik"),
        mpatches.Patch(color=[0.35, 0.76, 0.96], label=f"Yeni Kesif ({n_new_exp})"),
        mpatches.Patch(color=[0.92, 0.14, 0.14], label=f"Yeni Engel ({n_new_occ})"),
        mpatches.Patch(color=[0.13, 0.77, 0.37], label=f"Temizlenen ({n_new_clr})"),
    ]
    ax_diff.legend(handles=diff_handles, loc="lower right", fontsize=7.0, framealpha=0.92, ncol=2)

    # ------------------------------------------------------------------
    # Panel C (Bottom-Right): Lifelong Memory & Navigation Decision Summary
    # ------------------------------------------------------------------
    ax_info.axis("off")
    cov_pct = occ_map.coverage_ratio() * 100.0
    prior_str = "EVET (Onceki oturum haritasi yuklendi)" if loaded_prior else "HAYIR (Sifirdan haritalama)"
    lines = [
        f"OTURUM {session_id} | MOD: {mode_name.upper()} | KONUM GUVENI: {loc_confidence:.2f}",
        f"Gecmis Harita Kullanimi : {prior_str}",
        f"Harita Kapsami          : %{cov_pct:.1f}  |  Yeni Kesfedilen Hucre: {n_new_exp}",
        f"Gercek Degisim Hucreleri: +{n_new_occ} yeni engel, -{n_new_clr} temizlenen",
    ]
    if active_task:
        lines.append(f"Aktif Gorev             : {active_task}")
    if status_text:
        lines.append(f"Durum                   : {status_text}")

    lines.append("")
    lines.append("SEMANTIK HARITA BELLEGI (Sensor Tabanli):")
    sem_objs = [o for o in semantic_map.objects.values() if o.object_type not in ("door", "obstacle")]
    if sem_objs:
        for o in sem_objs[:6]:
            prev_txt = f" (eski: {o.previous_position[0]:.1f},{o.previous_position[1]:.1f})" if o.previous_position else ""
            lines.append(
                f"  - {o.alias:<15} [{o.status:<9}] ({o.position[0]:+.1f},{o.position[1]:+.1f}) guven={o.confidence:.2f}{prev_txt}"
            )
    else:
        lines.append("  (Semantik nesne kaydi yok / devre disi)")

    lines.append("")
    lines.append(f"ALGILANAN GERCEK DEGISIMLER ({len(changes)}) VE KARARLAR:")
    if changes:
        for ev in changes[-4:]:
            lines.append(f"  * [{ev.event_type}] {ev.detail}")
    else:
        lines.append("  * Gercek cevresel degisiklik algilanmadi.")

    if decisions:
        for dec in decisions[-3:]:
            lines.append(f"  > {dec}")

    ax_info.text(
        0.01,
        0.98,
        "\n".join(lines),
        transform=ax_info.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.0),
    )
    fig.tight_layout()


def render_2d_map_snapshot(
    occ_map: OccupancyMap,
    semantic_map: SemanticMap,
    robot_pose: Tuple[float, float, float],
    trajectory: List[Tuple[float, float]],
    planned_path: Optional[List[Tuple[float, float]]],
    changes: List[ChangeEvent],
    title: str,
    save_path: str | Path,
    invalidated_paths: Optional[List[List[Tuple[float, float]]]] = None,
    session_id: int = 1,
    mode_name: str = "lifelong",
    loaded_prior: bool = False,
    loc_confidence: float = 1.0,
    active_task: str = "",
    status_text: str = "",
    decisions: Optional[List[str]] = None,
) -> Path:
    """Save a crisp 2-panel 2D map PNG strictly from robot's own map data structures."""
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15.2, 7.6), dpi=135)
    draw_robot_map_figure(
        fig=fig,
        occ_map=occ_map,
        semantic_map=semantic_map,
        robot_pose=robot_pose,
        trajectory=trajectory,
        planned_path=planned_path,
        invalidated_paths=invalidated_paths,
        changes=changes,
        title=title,
        session_id=session_id,
        mode_name=mode_name,
        loaded_prior=loaded_prior,
        loc_confidence=loc_confidence,
        active_task=active_task,
        status_text=status_text,
        decisions=decisions,
    )
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_experiment_comparisons(
    experiment_files: Dict[str, str | Path],
    output_dir: str | Path,
) -> List[Path]:
    """Generate comparative Matplotlib charts across modes and all 6 sessions."""
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets: Dict[str, List[Dict[str, Any]]] = {}
    for label, path in experiment_files.items():
        p = Path(path)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            datasets[label] = raw.get("sessions", [])

    if not datasets:
        return []

    saved_paths: List[Path] = []
    colors = {
        "Lifelong Semantic": "#0284c7",
        "Full Remapping": "#16a34a",
        "Static Map": "#dc2626",
        "Lifelong (No Semantic)": "#d97706",
    }

    sessions = [1, 2, 3, 4, 5, 6]
    x = np.arange(len(sessions))
    labels = list(datasets.keys())
    n_modes = len(labels)
    width = 0.76 / max(1, n_modes)

    def _extract(mode_rows: List[Dict], key: str, default: float = 0.0) -> List[float]:
        by_sid = {int(r["session_id"]): r for r in mode_rows}
        return [float(by_sid.get(s, {}).get(key, default)) for s in sessions]

    # Figure 1: Distance, Duration, Task Success Rate, Map Accuracy across sessions
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=140)
    metrics_cfg = [
        ("total_distance_m", "Total Distance Traveled (m)", axes[0, 0]),
        ("duration_s", "Session Completion Time (s)", axes[0, 1]),
        ("task_success_rate_pct", "Task Success Rate (%)", axes[1, 0]),
        ("map_accuracy_pct", "Occupancy Map Accuracy (%)", axes[1, 1]),
    ]

    for key, ylabel, ax in metrics_cfg:
        for i, label in enumerate(labels):
            vals = _extract(datasets[label], key)
            offset = (i - (n_modes - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=label,
                color=colors.get(label, None),
                alpha=0.90,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"S{s}" for s in sessions])
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=10.5, weight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if "pct" in key:
            ax.set_ylim(0, 108)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Lifelong Semantic SLAM vs Static Map vs Full Remapping (6-Session Comparison)",
        fontsize=12.5,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = out_dir / "comparison_sessions_metrics.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # Figure 2: Localization RMSE & Cumulative Efficiency Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    for label in labels:
        rmse_vals = _extract(datasets[label], "localization_rmse_m")
        ax1.plot(
            sessions,
            rmse_vals,
            marker="o",
            linewidth=2.0,
            label=label,
            color=colors.get(label, None),
        )
    ax1.set_xticks(sessions)
    ax1.set_xticklabels([f"S{s}" for s in sessions])
    ax1.set_ylabel("Localization RMSE (m)")
    ax1.set_title("Localization Error per Session", fontsize=11, weight="bold")
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(fontsize=8.5)

    avg_succ = [float(np.mean(_extract(datasets[l], "task_success_rate_pct"))) for l in labels]
    tot_dist = [float(np.sum(_extract(datasets[l], "total_distance_m"))) for l in labels]

    ax2_twin = ax2.twinx()
    idx = np.arange(len(labels))
    b1 = ax2.bar(idx - 0.18, avg_succ, width=0.34, color="#0284c7", label="Mean Success Rate (%)")
    b2 = ax2_twin.bar(idx + 0.18, tot_dist, width=0.34, color="#f97316", label="Total 6-Session Distance (m)")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, rotation=12, fontsize=8.5)
    ax2.set_ylabel("Mean Success Rate (%)", color="#0284c7")
    ax2.set_ylim(0, 112)
    ax2_twin.set_ylabel("Total 6-Session Distance (m)", color="#f97316")
    ax2.set_title("Overall Accuracy vs Travel Cost (Sessions 1-6)", fontsize=11, weight="bold")
    ax2.grid(axis="y", alpha=0.22, linestyle="--")
    ax2.legend(handles=[b1, b2], loc="upper right", fontsize=8)

    fig.tight_layout()
    p2 = out_dir / "comparison_localization_and_summary.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    return saved_paths
