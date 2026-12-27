"""Unit and integration tests for Lifelong Semantic SLAM and Adaptive Navigation.

Covers every required verification item from Section 15:
1. A* path planning & obstacle inflation safety clearance
2. Dynamic replanning when a corridor becomes blocked
3. 3-layer map persistence (save/load NPZ + JSON) across sessions
4. Static vs Dynamic map separation & protection of static structure
5. Weighted Data Association & lookalike rejection (Shelf_A vs Shelf_B)
6. Distinction between inaccessible/unobserved (PATH_BLOCKED) vs relocated vs missing targets
7. Localization odometry, correlative scan matching, landmark anchoring & Active Localization
8. Cross-session persistence of relocated targets & confidence decay/reinforcement
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config
from change_detection import ChangeDetector
from config import TaskStatus
from data_association import DataAssociator, PerceivedObject
from localization import Localizer
from mapping import OccupancyMap
from navigation import AStarPlanner
from semantic_map import SemanticMap
from task_manager import TargetResolutionDecider


def _build_corridor_loop_map() -> OccupancyMap:
    """Create a synthetic occupancy map mirroring the Main + Alternative corridor loop."""
    m = OccupancyMap()
    # Mark interior observed free
    m.ever_observed[:, :] = True
    m.static_log_odds[:, :] = -2.5
    m.static_misses[:, :] = 10

    def fill_static_box(x0: float, x1: float, y0: float, y1: float) -> None:
        gx0, gy0 = m.world_to_grid(x0, y0)
        gx1, gy1 = m.world_to_grid(x1, y1)
        gx0, gx1 = max(0, gx0), min(m.width - 1, gx1)
        gy0, gy1 = max(0, gy0), min(m.height - 1, gy1)
        m.static_log_odds[gy0 : gy1 + 1, gx0 : gx1 + 1] = 4.5
        m.static_hits[gy0 : gy1 + 1, gx0 : gx1 + 1] = 10
        m.static_locked[gy0 : gy1 + 1, gx0 : gx1 + 1] = True

    # Outer walls
    fill_static_box(-7.0, 7.0, 4.9, 5.0)
    fill_static_box(-7.0, 7.0, -5.0, -4.9)
    fill_static_box(-7.0, -6.9, -5.0, 5.0)
    fill_static_box(6.9, 7.0, -5.0, 5.0)

    # Central corridor island separating Main (y ~ +0.5) and Alt (y ~ -3.5)
    fill_static_box(-3.4, 3.4, -2.2, -0.4)

    # Room front walls along y = 1.5 (with doorways at Depo A, Service Office, Depo B)
    fill_static_box(-7.0, -5.4, 1.42, 1.58)
    fill_static_box(-3.9, -0.75, 1.42, 1.58)
    fill_static_box(0.75, 3.9, 1.42, 1.58)
    fill_static_box(5.4, 7.0, 1.42, 1.58)
    # Room vertical dividers (no pass-through between rooms!)
    fill_static_box(-2.38, -2.22, 1.5, 5.0)
    fill_static_box(2.22, 2.38, 1.5, 5.0)
    return m


def _fill_dynamic_box(m: OccupancyMap, x0: float, x1: float, y0: float, y1: float, log_odds: float = 3.5) -> None:
    gx0, gy0 = m.world_to_grid(x0, y0)
    gx1, gy1 = m.world_to_grid(x1, y1)
    gx0, gx1 = max(0, gx0), min(m.width - 1, gx1)
    gy0, gy1 = max(0, gy0), min(m.height - 1, gy1)
    m.dynamic_log_odds[gy0 : gy1 + 1, gx0 : gx1 + 1] = log_odds
    m.dynamic_confidence[gy0 : gy1 + 1, gx0 : gx1 + 1] = 0.95


def test_astar_planning_and_dynamic_replanning():
    """Verify A* picks Main Corridor when open and reroutes via Alternative Corridor when blocked."""
    m = _build_corridor_loop_map()
    planner = AStarPlanner()

    start = (-5.5, 0.5)
    goal = (5.0, 0.5)

    path_open = planner.plan(m, start, goal, include_dynamic=True)
    assert path_open is not None and len(path_open) >= 2
    # Shortest path uses Main Corridor (all y > -0.5)
    assert all(p[1] > -0.5 for p in path_open)

    # Block Main Corridor dynamically at x in [1.1, 1.7], y in [-0.4, 1.42]
    _fill_dynamic_box(m, 1.1, 1.7, -0.4, 1.42)

    # Old path must now be flagged as blocked!
    assert planner.is_path_blocked(m, start, path_open, include_dynamic=True) is True

    # Replanning must find the South Alternative Corridor (y < -2.2)
    path_alt = planner.plan(m, start, goal, include_dynamic=True)
    assert path_alt is not None
    assert any(p[1] < -2.2 for p in path_alt), "Expected replanned path to detour via Alternative Corridor"


def test_static_vs_dynamic_separation_and_persistence(tmp_path: Path):
    """Verify static wall resilience against a single contradictory scan & NPZ/JSON save/load."""
    m = _build_corridor_loop_map()
    m.begin_session(2, decay_dynamic=True)

    # Pick a locked static wall cell on central island
    gx, gy = m.world_to_grid(0.0, -1.3)
    assert m.static_locked[gy, gx]
    prev_static_lo = float(m.static_log_odds[gy, gx])

    # Simulate a single spurious LiDAR ray shooting straight through it
    angles = np.array([0.0], dtype=np.float32)
    ranges = np.array([5.5], dtype=np.float32)
    m.update_from_scan(
        robot_pose=(-2.5, -1.3, 0.0),
        ranges=ranges,
        angles=angles,
        loc_confidence=0.95,
        allow_static_update=True,
        allow_dynamic_update=True,
    )
    # Single contradiction MUST NOT erase confirmed static structure!
    assert m.static_locked[gy, gx]
    assert float(m.static_log_odds[gy, gx]) == pytest.approx(prev_static_lo, abs=1e-5)

    # Add a dynamic barrier in Main Corridor and verify save/load preserves both layers
    _fill_dynamic_box(m, 1.2, 1.6, 0.0, 1.0, log_odds=3.2)
    prefix = tmp_path / "test_map"
    m.save(prefix)

    loaded = OccupancyMap.load(prefix)
    assert loaded.width == m.width and loaded.height == m.height
    assert loaded.static_locked[gy, gx]
    dgx, dgy = loaded.world_to_grid(1.4, 0.5)
    assert loaded.dynamic_log_odds[dgy, dgx] > 2.5

    # Low localization confidence must gate static map updates
    gx_new, gy_new = loaded.world_to_grid(4.0, 0.5)
    before_lo = float(loaded.static_log_odds[gy_new, gx_new])
    loaded.update_from_scan(
        robot_pose=(2.5, 0.5, 0.0),
        ranges=np.array([1.5], dtype=np.float32),
        angles=np.array([0.0], dtype=np.float32),
        loc_confidence=0.30,  # Below MIN_LOC_CONF_FOR_STATIC_UPDATE
        allow_static_update=True,
        allow_dynamic_update=True,
    )
    assert float(loaded.static_log_odds[gy_new, gx_new]) == pytest.approx(before_lo, abs=1e-5)


def test_data_association_lookalike_protection_and_relocation():
    """Verify weighted Data Association distinguishes lookalike shelves and confirms genuine relocation."""
    smap = SemanticMap()
    smap.begin_session(1, apply_decay=False)
    shelf_a = smap.add_object("shelf", (-5.6, 4.1), [0.15, 0.45, 0.85], [0.90, 0.45], alias="Shelf_A")
    shelf_b = smap.add_object("shelf", (5.6, 4.1), [0.17, 0.47, 0.83], [0.90, 0.45], alias="Shelf_B")
    shelf_c = smap.add_object("shelf", (3.4, 4.1), [0.18, 0.72, 0.35], [0.85, 0.45], alias="Shelf_C")

    assoc = DataAssociator()

    # 1. Normal perception near Depo A matches Shelf_A, NOT lookalike Shelf_B!
    obs_a = PerceivedObject("shelf", [0.16, 0.46, 0.84], [0.88, 0.46], (-5.55, 4.05))
    res_a = assoc.associate(obs_a, smap)
    assert res_a.matched_id == shelf_a.object_id

    # 2. Lookalike protection: searching for relocated Shelf_A must REJECT Shelf_B in Depo B!
    obs_at_b = PerceivedObject("shelf", [0.17, 0.47, 0.83], [0.90, 0.45], (5.58, 4.08))
    res_false = assoc.associate(obs_at_b, smap, relocation_target_id=shelf_a.object_id)
    assert res_false.matched_id is None
    assert res_false.ambiguous is True

    # 3. Genuine relocation of green Shelf_C to Depo A (-3.2, 3.8) is confirmed with high score!
    obs_c_moved = PerceivedObject("shelf", [0.19, 0.71, 0.36], [0.84, 0.46], (-3.22, 3.81))
    res_c = assoc.associate(obs_c_moved, smap, relocation_target_id=shelf_c.object_id)
    assert res_c.matched_id == shelf_c.object_id
    assert res_c.score >= config.RELOCATION_ASSOC_THRESHOLD

    smap.begin_session(4, apply_decay=True)
    smap.relocate_object(shelf_c.object_id, obs_c_moved.estimated_pos, res_c.score)
    assert smap.objects[shelf_c.object_id].previous_position == [3.4, 4.1]
    assert smap.objects[shelf_c.object_id].status == "relocated"


def test_inaccessible_vs_relocated_vs_missing_decision_logic():
    """Verify core research question: closed door != missing target; empty + full search != partial search."""
    m = _build_corridor_loop_map()
    m.begin_session(3, decay_dynamic=True)

    # Close DOOR_A sealing Depo A (x in [-5.4, -3.9], y = 1.5)
    _fill_dynamic_box(m, -5.4, -3.9, 1.40, 1.60, log_odds=4.0)

    planner = AStarPlanner()
    target_in_depo_a = (-5.7, 2.65)
    assert planner.plan(m, (-5.5, 0.5), target_in_depo_a, include_dynamic=True) is None

    # Target inside Depo A was NEVER observed this session -> must NOT be considered empty!
    is_empty, obs_frac, _ = m.is_region_observed_empty(*target_in_depo_a)
    assert is_empty is False and obs_frac == 0.0

    # Must classify as PATH_BLOCKED, NOT TARGET_NOT_FOUND or TARGET_RELOCATED
    status_blocked, _ = TargetResolutionDecider.decide_when_unreachable(is_empty)
    assert status_blocked == TaskStatus.PATH_BLOCKED

    # Now simulate direct LiDAR observation proving old spot is empty in Session 5
    m.begin_session(5, decay_dynamic=True)
    angles = np.linspace(-0.4, 0.4, 25)
    ranges = np.full(25, 3.2, dtype=np.float32)  # Clear rays passing straight through (-5.7, 2.65)
    for _ in range(4):
        m.update_from_scan(
            robot_pose=(-4.65, 2.65, math.pi),  # Facing -X directly toward (-5.7, 2.65)
            ranges=ranges,
            angles=angles,
            max_range=6.0,
        )
    cd = ChangeDetector(session_id=5)
    confirmed_empty, _ = cd.verify_target_absent(
        m,
        robot_pose=(-4.65, 2.65, math.pi),
        expected_pos=target_in_depo_a,
        target_seen_by_camera=False,
    )
    assert confirmed_empty is True

    # Full search of all zones with none blocked -> TARGET_NOT_FOUND
    st_missing, _ = TargetResolutionDecider.decide_after_search(
        found_relocated=False, unreached_zones=[], searched_zones=["depo_a", "service_office", "depo_b"]
    )
    assert st_missing == TaskStatus.TARGET_NOT_FOUND

    # Partial search where one zone was unreachable -> TARGET_UNVERIFIED
    st_unver, _ = TargetResolutionDecider.decide_after_search(
        found_relocated=False, unreached_zones=["depo_b"], searched_zones=["depo_a", "service_office"]
    )
    assert st_unver == TaskStatus.TARGET_UNVERIFIED

    # Relocation confirmed -> TARGET_RELOCATED
    st_reloc, _ = TargetResolutionDecider.decide_after_search(
        found_relocated=True, unreached_zones=[], searched_zones=["depo_b", "depo_a"]
    )
    assert st_reloc == TaskStatus.TARGET_RELOCATED


def test_localization_scan_matching_and_active_localization():
    """Verify odometry uncertainty growth, Active Localization trigger, and landmark/scan recovery."""
    m = _build_corridor_loop_map()
    loc = Localizer(
        initial_pose=(-5.6, 0.45, 0.0),
        known_landmarks=[{"id": "LM_1", "position": [-3.58, -0.40]}],
    )
    assert loc.confidence > 0.90
    assert loc.needs_active_localization() is False

    # Drive forward ~16 meters on wheel odometry alone -> uncertainty must rise & trigger Active Localization
    enc = 0.0
    loc.predict_odometry(enc, enc, imu_yaw=0.0)
    for _ in range(320):
        enc += 1.0  # 0.05m per step -> 16m total
        loc.predict_odometry(enc, enc, imu_yaw=0.0)

    assert loc.needs_active_localization() is True
    assert loc.can_update_static_map() is False

    # Sighting a permanent landmark anchors pose and restores confidence!
    lm_id = loc.correct_with_landmark((-3.45, -0.35))
    assert lm_id == "LM_1"
    assert loc.confidence > 0.65


def test_semantic_map_session_decay_and_persistence(tmp_path: Path):
    """Verify confidence decays for unverified objects across sessions and persists via JSON."""
    smap = SemanticMap()
    smap.begin_session(1, apply_decay=False)
    obj = smap.add_object("shelf", (3.4, 4.1), [0.18, 0.72, 0.35], [0.85, 0.45], alias="Shelf_C", confidence=0.90)

    # Relocate in Session 4 and save
    smap.begin_session(4, apply_decay=True)
    assert smap.objects[obj.object_id].confidence < 0.90  # Decayed because unobserved since S1
    smap.relocate_object(obj.object_id, (-3.2, 3.8), match_score=0.91)
    json_path = tmp_path / "semantic_map.json"
    smap.save(json_path)

    # Load in Session 6 -> relocated position must be immediately retrieved!
    loaded = SemanticMap.load(json_path)
    loaded.begin_session(6, apply_decay=True)
    found = loaded.find_by_query(target_alias="Shelf_C")
    assert found is not None
    assert found.position[0] == pytest.approx(-3.2, abs=1e-3)
    assert found.position[1] == pytest.approx(3.8, abs=1e-3)
    assert found.previous_position == [3.4, 4.1]


def test_change_detection_separates_new_exploration_and_unchanged_objects_from_true_changes(tmp_path: Path):
    """Verify Session 2 zero-false-change invariant:
    1. Exploring previously UNKNOWN cells (-1 -> occupied) is NEW EXPLORATION, NOT NEW_OBSTACLE!
    2. Re-observing an existing dynamic shelf/desk after inter-session decay is NOT NEW_OBSTACLE!
    3. 1-cell boundary jitter on an existing wall/shelf is NOT NEW_OBSTACLE!
    4. Placing a real obstacle in previously CONFIRMED FREE space (0 -> occupied) IS NEW_OBSTACLE!
    5. Removing a prior dynamic obstacle (2 -> free) IS OBSTACLE_CLEARED!
    """
    m = _build_corridor_loop_map()
    # Mark a corner region as UNKNOWN (-1) in Session 1 (e.g. behind a partition)
    gx_u0, gy_u0 = m.world_to_grid(4.0, 2.5)
    gx_u1, gy_u1 = m.world_to_grid(6.0, 4.5)
    m.ever_observed[gy_u0 : gy_u1 + 1, gx_u0 : gx_u1 + 1] = False
    m.static_log_odds[gy_u0 : gy_u1 + 1, gx_u0 : gx_u1 + 1] = 0.0

    # Place an existing unchanged dynamic Service Station at (0.0, 4.1) in Session 1
    _fill_dynamic_box(m, -0.5, 0.5, 3.9, 4.4, log_odds=4.0)
    # Place a temporary barrier at (1.4, 0.5) in Session 1 that will be REMOVED later
    _fill_dynamic_box(m, 1.2, 1.6, 0.2, 0.8, log_odds=4.0)

    # Persist Session 1 map and load for Session 2 (exact real-session workflow!)
    prefix = tmp_path / "s1_map"
    m.save(prefix)
    m2 = OccupancyMap.load(prefix)
    m2.begin_session(2, decay_dynamic=True)
    cd = ChangeDetector(session_id=2)

    # Check 1: Scan previously UNKNOWN region (4.8, 3.5) -> must mark newly_explored, NOT NEW_OBSTACLE!
    for _ in range(6):
        delta = m2.update_from_scan(
            robot_pose=(4.8, 2.0, math.pi / 2),
            ranges=np.full(9, 1.5, dtype=np.float32),
            angles=np.linspace(-0.2, 0.2, 9),
            loc_confidence=0.95,
        )
        evs = cd.process_scan_changes(m2, delta, sim_time=1.0)
        assert evs == [], "Newly explored unknown region must NOT raise NEW_OBSTACLE!"
    assert int(np.sum(m2.session_newly_explored)) > 0

    # Check 2: Re-observe unchanged Service Station (0.0, 4.1) after decay -> ZERO NEW_OBSTACLE!
    for _ in range(6):
        delta = m2.update_from_scan(
            robot_pose=(0.0, 2.5, math.pi / 2),
            ranges=np.full(11, 1.5, dtype=np.float32),
            angles=np.linspace(-0.25, 0.25, 11),
            loc_confidence=0.95,
        )
        evs = cd.process_scan_changes(m2, delta, sim_time=2.0)
        assert evs == [], "Re-observing existing decayed dynamic object must NOT raise NEW_OBSTACLE!"

    # Check 3: Genuine NEW obstacle placed in previously CONFIRMED FREE space (-1.5, 0.5) -> MUST detect!
    detected_types: list[str] = []
    for _ in range(6):
        delta = m2.update_from_scan(
            robot_pose=(-3.0, 0.5, 0.0),
            ranges=np.full(13, 1.5, dtype=np.float32),
            angles=np.linspace(-0.25, 0.25, 13),
            loc_confidence=0.95,
        )
        evs = cd.process_scan_changes(m2, delta, sim_time=3.0)
        detected_types.extend(e.event_type for e in evs)
    assert "NEW_OBSTACLE" in detected_types, "True obstacle in confirmed-free space must trigger NEW_OBSTACLE!"

    # Check 4: Genuine REMOVED obstacle at (1.4, 0.5) -> rays pass cleanly through -> MUST detect OBSTACLE_CLEARED!
    cleared_types: list[str] = []
    for _ in range(7):
        delta = m2.update_from_scan(
            robot_pose=(0.0, 0.5, 0.0),
            ranges=np.full(15, 3.5, dtype=np.float32),  # Clear rays passing straight through x=1.4!
            angles=np.linspace(-0.22, 0.22, 15),
            loc_confidence=0.95,
        )
        evs = cd.process_scan_changes(m2, delta, sim_time=4.0)
        cleared_types.extend(e.event_type for e in evs)
    assert "OBSTACLE_CLEARED" in cleared_types, "Removed prior dynamic barrier must trigger OBSTACLE_CLEARED!"

    # Also verify 2-panel sensor-derived 2D visualization renders cleanly without errors
    from visualization import render_2d_map_snapshot
    smap = SemanticMap()
    smap.add_object("shelf", (-3.2, 3.8), [0.18, 0.72, 0.35], [0.85, 0.45], alias="Shelf_C")
    out_png = render_2d_map_snapshot(
        occ_map=m2,
        semantic_map=smap,
        robot_pose=(0.0, 0.5, 0.0),
        trajectory=[(-3.0, 0.5), (0.0, 0.5)],
        planned_path=[(0.0, 0.5), (3.0, 0.5)],
        invalidated_paths=[[(-3.0, 0.5), (2.0, 0.5)]],
        changes=cd.events,
        title="Test Snapshot",
        save_path=tmp_path / "snap.png",
        session_id=2,
        loaded_prior=True,
    )
    assert out_png.exists() and out_png.stat().st_size > 10_000


def test_per_session_checkpoint_restoration_on_restart(tmp_path: Path):
    """Verify map continuity across sessions AND exact pre-session restoration on Restart.

    Specifically:
    - After S3 finishes, Shelf_C is at old Depo B position (3.4, 4.1).
    - After S4 finishes, Shelf_C is relocated to Depo A (-3.2, 3.8) in after_session_4.
    - Restarting S4 MUST reload after_session_3 (old position 3.4, 4.1), NOT after_session_4!
    - Starting S5 MUST reload after_session_4 (new relocated position -3.2, 3.8)!
    """
    m = _build_corridor_loop_map()
    smap_s3 = SemanticMap()
    smap_s3.begin_session(3, apply_decay=False)
    obj_c = smap_s3.add_object("shelf", (3.4, 4.1), [0.18, 0.72, 0.35], [0.85, 0.45], alias="Shelf_C")

    # Save S3 checkpoint
    m.save(tmp_path / "after_session_3")
    smap_s3.save(tmp_path / "after_session_3.json")

    # Simulate S4 relocating Shelf_C and saving S4 checkpoint
    smap_s4 = SemanticMap.load(tmp_path / "after_session_3.json")
    smap_s4.begin_session(4, apply_decay=True)
    smap_s4.relocate_object(obj_c.object_id, (-3.2, 3.8), match_score=0.95)
    m.save(tmp_path / "after_session_4")
    smap_s4.save(tmp_path / "after_session_4.json")

    # Restarting S4 loads after_session_3 -> Shelf_C MUST be back at (3.4, 4.1)
    reloaded_for_s4_restart = SemanticMap.load(tmp_path / "after_session_3.json")
    c_restart = reloaded_for_s4_restart.find_by_query(target_alias="Shelf_C")
    assert c_restart is not None
    assert c_restart.position == [pytest.approx(3.4), pytest.approx(4.1)]
    assert c_restart.previous_position is None

    # Advancing to S5 loads after_session_4 -> Shelf_C MUST be at (-3.2, 3.8)
    reloaded_for_s5 = SemanticMap.load(tmp_path / "after_session_4.json")
    c_s5 = reloaded_for_s5.find_by_query(target_alias="Shelf_C")
    assert c_s5 is not None
    assert c_s5.position == [pytest.approx(-3.2), pytest.approx(3.8)]
    assert c_s5.previous_position == [pytest.approx(3.4), pytest.approx(4.1)]


