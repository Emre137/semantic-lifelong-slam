"""Shared configuration constants and enums for the Lifelong Semantic SLAM robot."""

from enum import Enum
import math


class RunMode(str, Enum):
    STATIC = "static"
    FULL_REMAP = "full_remap"
    LIFELONG = "lifelong"


class TaskStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PATH_BLOCKED = "PATH_BLOCKED"
    TARGET_RELOCATED = "TARGET_RELOCATED"
    TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
    TARGET_UNVERIFIED = "TARGET_UNVERIFIED"


# Robot physical parameters (must match simulation/worlds/lifelong_building.wbt)
WHEEL_RADIUS = 0.05          # meters
WHEEL_SEPARATION = 0.33      # meters (left y=+0.165, right y=-0.165)
ROBOT_RADIUS = 0.185         # meters physical envelope
SAFETY_MARGIN = 0.10         # meters extra clearance for A* planning
INFLATION_RADIUS = ROBOT_RADIUS + SAFETY_MARGIN  # 0.285 m (leaves ~0.93m clear in 1.50m doors)

MAX_WHEEL_SPEED = 11.0       # rad/s (max linear speed ~0.55 m/s)
CRUISE_LINEAR_SPEED = 0.42   # m/s
MAX_ANGULAR_SPEED = 2.0      # rad/s

# Sensor mounting offsets in robot frame (+X forward, +Y left)
LIDAR_OFFSET_X = 0.0
LIDAR_OFFSET_Y = 0.0
CAMERA_OFFSET_X = 0.12
CAMERA_OFFSET_Y = 0.0
CAMERA_FOV = 1.3962634       # 80 deg
CAMERA_MAX_RANGE = 5.5       # meters

# Occupancy Grid Map parameters
MAP_X_MIN = -7.0
MAP_X_MAX = 7.0
MAP_Y_MIN = -5.0
MAP_Y_MAX = 5.0
MAP_RESOLUTION = 0.10        # 10 cm/cell -> 140 x 100 grid

# Log-odds & confidence parameters
LOG_ODDS_HIT = 0.85
LOG_ODDS_MISS = -0.45
STATIC_LOG_ODDS_MIN = -4.0
STATIC_LOG_ODDS_MAX = 6.0
DYNAMIC_LOG_ODDS_MIN = -3.5
DYNAMIC_LOG_ODDS_MAX = 4.5

STATIC_CONFIRM_OBS = 6       # Minimum consistent hits to lock cell as static structure
STATIC_LOCK_PROB = 0.78      # Probability threshold for confirmed static wall
OCCUPIED_THRESH = 0.62
FREE_THRESH = 0.38

# Localization & Active Localization parameters
MIN_LOC_CONF_FOR_STATIC_UPDATE = 0.55
ACTIVE_LOC_TRIGGER_CONF = 0.60
ACTIVE_LOC_RECOVERY_CONF = 0.82
ODOM_DRIFT_PER_METER = 0.035     # Uncertainty growth per meter traveled
ODOM_DRIFT_PER_RAD = 0.045       # Uncertainty growth per radian rotated
SCAN_MATCH_EVERY_N_STEPS = 8

# Data Association parameters
ASSOCIATION_THRESHOLD = 0.70
RELOCATION_ASSOC_THRESHOLD = 0.68
AMBIGUITY_MARGIN = 0.07

# Change Detection & Verification parameters
VERIFY_MAX_DIST = 2.4            # Max distance to verify an old target spot
VERIFY_FREE_RATIO = 0.65         # Fraction of old target footprint cells observed free
CONFIDENCE_SESSION_DECAY = 0.88  # Confidence multiplier per unverified session


def normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
