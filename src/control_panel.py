"""Simple Presentation Control Panel for Lifelong Semantic SLAM (Webots + Tkinter).

Features:
- Manual session selection (Sessions 1-6), Start, Pause/Resume, Restart, Stop, and optional Auto (1->6).
- Waits after each completed session instead of auto-advancing; preserves per-session map checkpoints
  so restarting Session k cleanly restores the exact pre-Session-k map state.
- Embedded live 2D sensor-derived Occupancy + Semantic Map & Inter-Session Diff (strictly from
  robot's own internal map data structures — NEVER ground truth).
- Live front camera preview panel (+ optional pop-out larger camera window).
- Clear display of selected session purpose, environment changes, live robot decisions, and
  completion metrics (task outcomes, duration, distance, detected changes, map accuracy, RMSE).

Usage:
  python src/control_panel.py
  (Or automatically launched via: python src/run_experiments.py --gui)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
SIM_ROOT = REPO_ROOT / "simulation"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

from change_detection import ChangeEvent
from mapping import OccupancyMap
from semantic_map import SemanticMap, SemanticObject
from visualization import draw_robot_map_figure


CMD_FILE = SIM_ROOT / "scenarios" / "control_command.json"
SESSIONS_FILE = SIM_ROOT / "scenarios" / "sessions.json"
LIVE_DIR = SIM_ROOT / "maps" / "live_state"
LIVE_NPZ = LIVE_DIR / "live_grid.npz"
LIVE_META = LIVE_DIR / "live_meta.json"
LIVE_CAM = LIVE_DIR / "live_camera.jpg"
SUP_STATUS = LIVE_DIR / "supervisor_status.json"

MODE_CHOICES: Dict[str, Dict[str, Any]] = {
    "Lifelong Semantic": {"mode": "lifelong", "semantic_enabled": True, "run_label": "lifelong_semantic"},
    "Static Map": {"mode": "static", "semantic_enabled": True, "run_label": "static_map"},
    "Full Remapping": {"mode": "full_remap", "semantic_enabled": True, "run_label": "full_remap"},
    "Lifelong (Semantik Kapalı)": {"mode": "lifelong", "semantic_enabled": False, "run_label": "lifelong_nosem"},
}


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


class PresentationControlPanel:
    """Clean, lightweight presentation dashboard controlling Webots sessions."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Lifelong Semantic SLAM – Sunum ve Oturum Kontrol Paneli")
        self.root.geometry("1420x840")
        self.root.configure(bg="#f1f5f9")

        self.sessions_cfg = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))["sessions"]
        self.selected_session = tk.IntVar(value=1)
        self.selected_mode = tk.StringVar(value="Lifelong Semantic")

        self._cmd_seq = self._read_existing_seq()
        self._is_paused = False
        self._sup_state = "IDLE"
        self._last_meta_mtime = -1.0
        self._last_cam_mtime = -1.0
        self._last_status_mtime = -1.0
        self._cam_photo: Optional[ImageTk.PhotoImage] = None
        self._popout_win: Optional[tk.Toplevel] = None
        self._popout_label: Optional[tk.Label] = None
        self._popout_photo: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        self._refresh_session_info_box()
        self._schedule_poll()

    def _read_existing_seq(self) -> int:
        if CMD_FILE.exists():
            try:
                return int(json.loads(CMD_FILE.read_text(encoding="utf-8")).get("seq", 0))
            except Exception:
                return 0
        return 0

    def _send_command(self, action: str, extra: Optional[Dict[str, Any]] = None) -> None:
        self._cmd_seq += 1
        mcfg = MODE_CHOICES[self.selected_mode.get()]
        payload: Dict[str, Any] = {
            "seq": self._cmd_seq,
            "action": action,
            "session_id": int(self.selected_session.get()),
            "mode": mcfg["mode"],
            "semantic_enabled": mcfg["semantic_enabled"],
            "run_label": mcfg["run_label"],
        }
        if extra:
            payload.update(extra)
        CMD_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CMD_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, CMD_FILE)

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Top Control Bar
        top_bar = tk.Frame(self.root, bg="#0f172a", padx=12, pady=8)
        top_bar.pack(fill=tk.X)

        tk.Label(
            top_bar,
            text="OTURUM SEÇİMİ:",
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.session_btns: Dict[int, tk.Button] = {}
        for sid in range(1, 7):
            btn = tk.Button(
                top_bar,
                text=f"Oturum {sid}",
                width=9,
                font=("Segoe UI", 9, "bold"),
                relief=tk.FLAT,
                cursor="hand2",
                command=lambda s=sid: self._on_select_session(s),
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.session_btns[sid] = btn

        tk.Label(
            top_bar,
            text="  MOD:",
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(10, 4))

        mode_box = ttk.Combobox(
            top_bar,
            textvariable=self.selected_mode,
            values=list(MODE_CHOICES.keys()),
            state="readonly",
            width=24,
        )
        mode_box.pack(side=tk.LEFT, padx=(0, 12))

        self.state_badge = tk.Label(
            top_bar,
            text="DURUM: HAZIR",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.state_badge.pack(side=tk.RIGHT)

        # Second Bar: Action Buttons
        ctrl_bar = tk.Frame(self.root, bg="#e2e8f0", padx=12, pady=6)
        ctrl_bar.pack(fill=tk.X)

        self.btn_start = tk.Button(
            ctrl_bar,
            text="▶ Oturumu Başlat",
            bg="#16a34a",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._on_start,
        )
        self.btn_start.pack(side=tk.LEFT, padx=3)

        self.btn_pause = tk.Button(
            ctrl_bar,
            text="⏸ Duraklat",
            bg="#d97706",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._on_pause_resume,
        )
        self.btn_pause.pack(side=tk.LEFT, padx=3)

        self.btn_restart = tk.Button(
            ctrl_bar,
            text="↻ Yeniden Başlat",
            bg="#0284c7",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._on_restart,
        )
        self.btn_restart.pack(side=tk.LEFT, padx=3)

        self.btn_stop = tk.Button(
            ctrl_bar,
            text="■ Durdur",
            bg="#dc2626",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self._on_stop,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=3)

        ttk.Separator(ctrl_bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        self.btn_auto = tk.Button(
            ctrl_bar,
            text="⚡ Otomatik Deney (1→6)",
            bg="#4f46e5",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self._on_auto_sequence,
        )
        self.btn_auto.pack(side=tk.LEFT, padx=3)

        self.btn_cam_pop = tk.Button(
            ctrl_bar,
            text="📷 Büyük Kamera Penceresi",
            bg="#334155",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self._open_camera_popout,
        )
        self.btn_cam_pop.pack(side=tk.RIGHT, padx=3)

        self.live_clock_lbl = tk.Label(
            ctrl_bar,
            text="Süre: 0.0 s  |  Mesafe: 0.00 m  |  Harita Kaynağı: —",
            bg="#e2e8f0",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
        )
        self.live_clock_lbl.pack(side=tk.RIGHT, padx=12)

        # Main 2-Column Workspace
        main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#cbd5e1", sashwidth=5)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Left Panel: Live 2D Sensor Map Canvas
        left_frame = tk.Frame(main_pane, bg="white", bd=1, relief=tk.SOLID)
        main_pane.add(left_frame, width=930)

        self.fig = Figure(figsize=(9.6, 6.8), dpi=96)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_placeholder_map()

        # Right Column: Front Camera + Session Purpose + Decisions + Completion Summary
        right_frame = tk.Frame(main_pane, bg="#f8fafc", bd=1, relief=tk.SOLID, padx=8, pady=6)
        main_pane.add(right_frame, width=450)

        # 1. Front Camera Preview
        cam_box = tk.LabelFrame(
            right_frame,
            text="Robot Ön Kamerası (Canlı Algılama)",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
            padx=4,
            pady=4,
        )
        cam_box.pack(fill=tk.X, pady=(0, 6))
        self.cam_label = tk.Label(
            cam_box,
            text="Kamera görüntüsü bekleniyor...\n(Oturum başlatıldığında güncellenir)",
            bg="#0f172a",
            fg="#94a3b8",
            width=36,
            height=10,
            font=("Segoe UI", 8),
        )
        self.cam_label.pack()

        # 2. Session Purpose & Environment Changes
        info_box = tk.LabelFrame(
            right_frame,
            text="Seçili Oturumun Amacı ve Ortam Değişiklikleri",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        info_box.pack(fill=tk.X, pady=(0, 6))
        self.session_info_text = tk.Text(
            info_box,
            height=6,
            wrap=tk.WORD,
            bg="#ffffff",
            fg="#1e293b",
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.session_info_text.pack(fill=tk.X)

        # 3. Live Robot Decisions
        dec_box = tk.LabelFrame(
            right_frame,
            text="Robotun Aldığı Kararlar (Sensör Tabanlı)",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        dec_box.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.decisions_text = tk.Text(
            dec_box,
            height=6,
            wrap=tk.WORD,
            bg="#ffffff",
            fg="#0f172a",
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.decisions_text.pack(fill=tk.BOTH, expand=True)

        # 4. Completion Summary & Metrics
        res_box = tk.LabelFrame(
            right_frame,
            text="Görev Sonucu, Süre, Mesafe ve Algılanan Değişiklikler",
            bg="#f8fafc",
            fg="#0f172a",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        res_box.pack(fill=tk.BOTH, expand=True)
        self.results_text = tk.Text(
            res_box,
            height=8,
            wrap=tk.WORD,
            bg="#ffffff",
            fg="#0f172a",
            font=("Consolas", 9),
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)

        self._highlight_selected_session()

    def _highlight_selected_session(self) -> None:
        sel = self.selected_session.get()
        for sid, btn in self.session_btns.items():
            if sid == sel:
                btn.configure(bg="#0284c7", fg="white")
            else:
                btn.configure(bg="#334155", fg="#e2e8f0")

    def _set_text(self, widget: tk.Text, content: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert("1.0", content)
        widget.configure(state=tk.DISABLED)

    def _refresh_session_info_box(self) -> None:
        sid = str(self.selected_session.get())
        sinfo = self.sessions_cfg.get(sid, {})
        title = sinfo.get("title_tr", sinfo.get("name", f"Oturum {sid}"))
        obj = sinfo.get("objective_tr", sinfo.get("description", ""))
        ch = sinfo.get("changes_summary_tr", "")
        txt = f"{title}\n\nAmaç: {obj}\n\nOrtam Değişiklikleri:\n{ch}"
        self._set_text(self.session_info_text, txt)

    def _draw_placeholder_map(self) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5,
            0.52,
            "Canlı 2B Robot Sensör Haritası Hazır\n\n"
            "Üstten bir oturum seçip '▶ Oturumu Başlat' butonuna basın.\n"
            "(Webots 3B penceresinde simülasyonun Play durumunda olduğundan emin olun.)",
            ha="center",
            va="center",
            fontsize=11,
            color="#334155",
        )
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Button Handlers
    # ------------------------------------------------------------------
    def _on_select_session(self, sid: int) -> None:
        self.selected_session.set(sid)
        self._highlight_selected_session()
        self._refresh_session_info_box()
        if self._sup_state in ("IDLE", "COMPLETED_WAITING"):
            self._send_command("PREVIEW_SESSION")

    def _on_start(self) -> None:
        self._is_paused = False
        self.btn_pause.configure(text="⏸ Duraklat", bg="#d97706")
        self._send_command("START")

    def _on_restart(self) -> None:
        self._is_paused = False
        self.btn_pause.configure(text="⏸ Duraklat", bg="#d97706")
        self._send_command("RESTART")

    def _on_pause_resume(self) -> None:
        if self._sup_state not in ("RUNNING", "PAUSED"):
            return
        if not self._is_paused:
            self._is_paused = True
            self.btn_pause.configure(text="▶ Devam Et", bg="#16a34a")
            self._send_command("PAUSE")
        else:
            self._is_paused = False
            self.btn_pause.configure(text="⏸ Duraklat", bg="#d97706")
            self._send_command("RESUME")

    def _on_stop(self) -> None:
        self._is_paused = False
        self.btn_pause.configure(text="⏸ Duraklat", bg="#d97706")
        self._send_command("STOP")

    def _on_auto_sequence(self) -> None:
        self._is_paused = False
        self.btn_pause.configure(text="⏸ Duraklat", bg="#d97706")
        self._send_command("START_AUTO", extra={"sessions": [1, 2, 3, 4, 5, 6]})

    def _open_camera_popout(self) -> None:
        if self._popout_win is not None and self._popout_win.winfo_exists():
            self._popout_win.lift()
            return
        self._popout_win = tk.Toplevel(self.root)
        self._popout_win.title("Robot Ön Kamerası (Büyük Görünüm)")
        self._popout_win.geometry("500x390")
        self._popout_win.configure(bg="#0f172a")
        self._popout_label = tk.Label(
            self._popout_win,
            text="Kamera bekleniyor...",
            bg="#0f172a",
            fg="#94a3b8",
        )
        self._popout_label.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self._last_cam_mtime = -1.0  # Force immediate redraw

    # ------------------------------------------------------------------
    # Periodic Live Polling (Non-blocking Tkinter timer)
    # ------------------------------------------------------------------
    def _schedule_poll(self) -> None:
        self._poll_camera()
        self._poll_supervisor_status()
        self._poll_live_map()
        self.root.after(350, self._schedule_poll)

    def _poll_camera(self) -> None:
        if not LIVE_CAM.exists():
            return
        try:
            mtime = LIVE_CAM.stat().st_mtime
            if mtime == self._last_cam_mtime:
                return
            pil_img = Image.open(LIVE_CAM).convert("RGB")
            small = pil_img.resize((256, 192), Image.Resampling.BILINEAR)
            self._cam_photo = ImageTk.PhotoImage(small)
            self.cam_label.configure(image=self._cam_photo, text="", width=256, height=192)

            if self._popout_win is not None and self._popout_win.winfo_exists() and self._popout_label is not None:
                big = pil_img.resize((480, 360), Image.Resampling.BILINEAR)
                self._popout_photo = ImageTk.PhotoImage(big)
                self._popout_label.configure(image=self._popout_photo, text="")
            self._last_cam_mtime = mtime
        except Exception:
            pass

    def _poll_supervisor_status(self) -> None:
        if not SUP_STATUS.exists():
            return
        try:
            mtime = SUP_STATUS.stat().st_mtime
            if mtime == self._last_status_mtime:
                return
            st = json.loads(SUP_STATUS.read_text(encoding="utf-8"))
            self._last_status_mtime = mtime
        except Exception:
            return

        state = str(st.get("state", "IDLE"))
        self._sup_state = state
        sid = int(st.get("session_id", self.selected_session.get()))

        # Sync selected button if running in auto sequence
        if state == "RUNNING" and sid != self.selected_session.get():
            self.selected_session.set(sid)
            self._highlight_selected_session()
            self._refresh_session_info_box()

        badge_map = {
            "IDLE": ("DURUM: HAZIR", "#1e293b", "#38bdf8"),
            "RUNNING": (f"ÇALIŞIYOR – OTURUM {sid}", "#14532d", "#4ade80"),
            "PAUSED": (f"DURAKLATILDI – OTURUM {sid}", "#78350f", "#fbbf24"),
            "COMPLETED_WAITING": (f"OTURUM {sid} TAMAMLANDI (BEKLİYOR)", "#1e3a8a", "#93c5fd"),
        }
        b_txt, b_bg, b_fg = badge_map.get(state, (state, "#1e293b", "#e2e8f0"))
        self.state_badge.configure(text=b_txt, bg=b_bg, fg=b_fg)

        if state == "PAUSED":
            self._is_paused = True
            self.btn_pause.configure(text="▶ Devam Et", bg="#16a34a")
        elif state in ("RUNNING", "IDLE", "COMPLETED_WAITING"):
            self._is_paused = False
            self.btn_pause.configure(text="⏸ Duraklat", bg="#d97706")

        rec = st.get("last_completed")
        if rec:
            lines = [
                f"=== OTURUM {rec['session_id']} TAMAMLANDI ===",
                f"Başarı Oranı : %{rec['task_success_rate_pct']} ({rec['tasks_correct']}/{rec['tasks_total']} görev)",
                f"Görev Süresi : {rec['duration_s']} s  |  Mesafe: {rec['total_distance_m']} m",
                f"Harita Doğr. : %{rec['map_accuracy_pct']}  |  Konum RMSE: {rec['localization_rmse_m']} m",
                f"Yeniden Plan : {rec['replan_count']}  |  Algılanan Değişim: {rec['changes_detected_count']}",
                "",
                "Görev Sonuçları:",
            ]
            for t in rec.get("task_results", []):
                alias = t.get("target_alias") or t.get("task_type")
                lines.append(
                    f"  • {t['task_id']} ({alias}): {t['status']} [{t['duration_s']}s, {t['distance_m']}m]"
                )
            lines.append("")
            lines.append("Algılanan Çevre Değişiklikleri:")
            changes = rec.get("changes_detected", [])
            if changes:
                for ch in changes[-6:]:
                    lines.append(f"  * [{ch['event_type']}] {ch['detail']}")
            else:
                lines.append("  * Gerçek çevresel değişiklik algılanmadı.")
            self._set_text(self.results_text, "\n".join(lines))

    def _poll_live_map(self) -> None:
        if not LIVE_NPZ.exists() or not LIVE_META.exists():
            return
        try:
            mtime = LIVE_META.stat().st_mtime
            if mtime == self._last_meta_mtime:
                return
            meta = json.loads(LIVE_META.read_text(encoding="utf-8"))
            occ_map = OccupancyMap.load(LIVE_NPZ)
            occ_map.has_prior_map = bool(meta.get("loaded_prior", False))
            sem_map = SemanticMap()
            sem_map.current_session = int(meta.get("session_id", 1))
            for item in meta.get("semantic_objects", []):
                obj = SemanticObject.from_dict(item)
                sem_map.objects[obj.object_id] = obj
            self._last_meta_mtime = mtime
        except Exception:
            return

        sid = int(meta.get("session_id", 1))
        sim_t = float(meta.get("sim_time", 0.0))
        dist = float(meta.get("total_distance_m", 0.0))
        prior_src = str(meta.get("loaded_prior_source", "—"))
        self.live_clock_lbl.configure(
            text=f"Süre: {sim_t:.1f} s  |  Mesafe: {dist:.2f} m  |  Harita: {prior_src}"
        )

        # Update decisions panel
        decs = list(meta.get("decisions", []))
        dec_lines = [f"Aktif Görev : {meta.get('active_task', '—')}", f"Anlık Durum : {meta.get('status_text', '—')}", ""]
        if decs:
            for d in decs[-8:]:
                dec_lines.append(f"▸ {d}")
        else:
            dec_lines.append("▸ Karar bekleniyor...")
        self._set_text(self.decisions_text, "\n".join(dec_lines))

        # Live results preview while running
        if self._sup_state in ("RUNNING", "PAUSED"):
            changes = meta.get("changes", [])
            live_lines = [
                f"OTURUM {sid} DEVAM EDİYOR...",
                f"Geçen Süre : {sim_t:.1f} s  |  Mesafe: {dist:.2f} m",
                f"Konum Güveni: {meta.get('loc_confidence', 1.0):.2f}  |  Yeniden Plan: {meta.get('replan_count', 0)}",
                f"Yüklenen Harita: {prior_src}",
                "",
                f"Şu Ana Kadar Algılanan Değişiklikler ({len(changes)}):",
            ]
            if changes:
                for ch in changes[-5:]:
                    live_lines.append(f"  * [{ch['event_type']}] {ch['detail']}")
            else:
                live_lines.append("  * Henüz gerçek değişim algılanmadı.")
            self._set_text(self.results_text, "\n".join(live_lines))

        # Redraw embedded 2D sensor map
        pose = tuple(meta.get("robot_pose", [-5.6, 0.45, 0.0]))
        traj = [tuple(p) for p in meta.get("trajectory", [])]
        plan = [tuple(p) for p in meta.get("planned_path", [])]
        inv_paths = [[tuple(p) for p in path] for path in meta.get("invalidated_paths", [])]
        changes_ev = _parse_changes(meta.get("changes", []))

        draw_robot_map_figure(
            fig=self.fig,
            occ_map=occ_map,
            semantic_map=sem_map,
            robot_pose=(float(pose[0]), float(pose[1]), float(pose[2])),
            trajectory=traj,
            planned_path=plan,
            invalidated_paths=inv_paths,
            changes=changes_ev,
            title=f"CANLI ROBOT 2B HARİTASI (Sensör Tabanlı) | Oturum {sid} ({meta.get('mode', 'lifelong')})",
            session_id=sid,
            mode_name=str(meta.get("mode", "lifelong")),
            loaded_prior=bool(meta.get("loaded_prior", False)),
            loc_confidence=float(meta.get("loc_confidence", 1.0)),
            active_task=str(meta.get("active_task", "")),
            status_text=str(meta.get("status_text", "")),
            decisions=decs,
        )
        self.canvas.draw_idle()


PID_FILE = LIVE_DIR / "control_panel.pid"


def main() -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    root = tk.Tk()
    PresentationControlPanel(root)
    try:
        root.mainloop()
    finally:
        try:
            if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID_FILE.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
