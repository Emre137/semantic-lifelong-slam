"""Semantic Map Layer: persistent object-level memory across sessions.

Stores semantic object identity, type, estimated & previous position, visual features,
last observed session, confidence score, and status (active/relocated/missing/unverified).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config


@dataclass
class SemanticObject:
    object_id: str
    alias: str
    object_type: str
    position: List[float]
    color_rgb: List[float]
    size: List[float]
    last_observed_session: int = 1
    confidence: float = 0.70
    status: str = "active"  # active, relocated, missing, unverified, blocked
    previous_position: Optional[List[float]] = None
    observation_count: int = 1
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "alias": self.alias,
            "object_type": self.object_type,
            "position": [round(float(self.position[0]), 4), round(float(self.position[1]), 4)],
            "previous_position": (
                [round(float(self.previous_position[0]), 4), round(float(self.previous_position[1]), 4)]
                if self.previous_position is not None
                else None
            ),
            "color_rgb": [round(float(c), 3) for c in self.color_rgb],
            "size": [round(float(s), 3) for s in self.size],
            "last_observed_session": int(self.last_observed_session),
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "observation_count": int(self.observation_count),
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SemanticObject":
        return cls(
            object_id=str(d["object_id"]),
            alias=str(d["alias"]),
            object_type=str(d["object_type"]),
            position=[float(d["position"][0]), float(d["position"][1])],
            previous_position=(
                [float(d["previous_position"][0]), float(d["previous_position"][1])]
                if d.get("previous_position") is not None
                else None
            ),
            color_rgb=[float(c) for c in d["color_rgb"]],
            size=[float(s) for s in d["size"]],
            last_observed_session=int(d.get("last_observed_session", 1)),
            confidence=float(d.get("confidence", 0.7)),
            status=str(d.get("status", "active")),
            observation_count=int(d.get("observation_count", 1)),
            history=list(d.get("history", [])),
        )


class SemanticMap:
    """Manages persistent semantic objects across multi-session robot operation."""

    def __init__(self) -> None:
        self.objects: Dict[str, SemanticObject] = {}
        self._next_id: int = 1
        self.current_session: int = 1

    def begin_session(self, session_id: int, apply_decay: bool = True) -> None:
        """Advance session index and decay confidence of objects not yet re-verified."""
        self.current_session = int(session_id)
        if apply_decay and session_id > 1:
            for obj in self.objects.values():
                if obj.object_type == "landmark":
                    continue  # Permanent structural landmarks keep high confidence
                sessions_elapsed = max(1, session_id - obj.last_observed_session)
                obj.confidence = max(
                    0.20,
                    obj.confidence * (config.CONFIDENCE_SESSION_DECAY ** min(sessions_elapsed, 2)),
                )

    def add_object(
        self,
        object_type: str,
        position: Tuple[float, float],
        color_rgb: List[float],
        size: List[float],
        alias: Optional[str] = None,
        confidence: float = 0.72,
    ) -> SemanticObject:
        obj_id = f"obj_{self._next_id:03d}"
        self._next_id += 1
        assigned_alias = alias or self._infer_alias(object_type, position, color_rgb)
        obj = SemanticObject(
            object_id=obj_id,
            alias=assigned_alias,
            object_type=object_type,
            position=[float(position[0]), float(position[1])],
            color_rgb=[float(c) for c in color_rgb],
            size=[float(s) for s in size],
            last_observed_session=self.current_session,
            confidence=float(confidence),
            status="active",
            observation_count=1,
            history=[
                {
                    "session": self.current_session,
                    "event": "created",
                    "position": [round(float(position[0]), 3), round(float(position[1]), 3)],
                }
            ],
        )
        self.objects[obj_id] = obj
        return obj

    def _infer_alias(
        self,
        object_type: str,
        position: Tuple[float, float],
        color_rgb: List[float],
    ) -> str:
        """Assign an intuitive human-readable label based purely on perceived class, color, and zone."""
        x, y = position
        r, g, b = color_rgb[0], color_rgb[1], color_rgb[2]

        if object_type == "service_station":
            return "Service_Station"
        if object_type == "target_crate":
            return "Target_Crate"
        if object_type == "shelf":
            # Green shelf vs Blue shelves in Depo A / Depo B
            if g > b and g > 0.55:
                return "Shelf_C"
            if x < 0.0:
                return "Shelf_A"
            return "Shelf_B"
        if object_type == "landmark":
            return f"Landmark_{self._next_id - 1}"
        if object_type == "door":
            if x < -2.3:
                return "Door_A"
            if x > 2.3:
                return "Door_B"
            return "Door_Svc"
        if object_type == "obstacle":
            return f"Obstacle_{self._next_id - 1}"
        return f"{object_type}_{self._next_id - 1}"

    def reinforce_object(
        self,
        obj_id: str,
        observed_pos: Tuple[float, float],
        observed_color: Optional[List[float]] = None,
        observed_size: Optional[List[float]] = None,
    ) -> SemanticObject:
        """Update an existing object confirmed near its expected location."""
        obj = self.objects[obj_id]
        # Exponential moving average smooths noisy sensor measurements
        alpha = 0.25 if obj.observation_count >= 3 else 0.45
        obj.position[0] = (1.0 - alpha) * obj.position[0] + alpha * float(observed_pos[0])
        obj.position[1] = (1.0 - alpha) * obj.position[1] + alpha * float(observed_pos[1])
        if observed_color is not None:
            obj.color_rgb = [
                (1.0 - 0.15) * old + 0.15 * new
                for old, new in zip(obj.color_rgb, observed_color)
            ]
        if observed_size is not None:
            obj.size = [
                (1.0 - 0.15) * old + 0.15 * new
                for old, new in zip(obj.size, observed_size)
            ]
        obj.observation_count += 1
        obj.last_observed_session = self.current_session
        obj.confidence = min(0.99, obj.confidence + 0.08)
        if obj.status in ("missing", "unverified", "blocked"):
            obj.status = "active"
            obj.history.append(
                {
                    "session": self.current_session,
                    "event": "reverified",
                    "position": [round(obj.position[0], 3), round(obj.position[1], 3)],
                }
            )
        return obj

    def relocate_object(
        self,
        obj_id: str,
        new_position: Tuple[float, float],
        match_score: float,
    ) -> SemanticObject:
        """Confirm relocation of an existing semantic object to a new position."""
        obj = self.objects[obj_id]
        obj.previous_position = [float(obj.position[0]), float(obj.position[1])]
        obj.position = [float(new_position[0]), float(new_position[1])]
        obj.status = "relocated"
        obj.last_observed_session = self.current_session
        obj.confidence = min(0.98, max(0.75, float(match_score)))
        obj.observation_count += 1
        obj.history.append(
            {
                "session": self.current_session,
                "event": "relocated",
                "from": [round(obj.previous_position[0], 3), round(obj.previous_position[1], 3)],
                "to": [round(obj.position[0], 3), round(obj.position[1], 3)],
                "match_score": round(float(match_score), 3),
            }
        )
        return obj

    def mark_status(self, obj_id: str, new_status: str, confidence_factor: float = 1.0) -> None:
        if obj_id not in self.objects:
            return
        obj = self.objects[obj_id]
        obj.status = new_status
        obj.confidence = max(0.10, min(0.99, obj.confidence * confidence_factor))
        obj.history.append(
            {
                "session": self.current_session,
                "event": f"status_{new_status}",
                "confidence": round(obj.confidence, 3),
            }
        )

    def find_by_query(
        self,
        target_alias: Optional[str] = None,
        object_type: Optional[str] = None,
        color_rgb: Optional[List[float]] = None,
    ) -> Optional[SemanticObject]:
        """Find best matching semantic object for a mission task query."""
        # 1. Exact alias match (primary lookup)
        if target_alias:
            for obj in self.objects.values():
                if obj.alias.lower() == target_alias.lower():
                    return obj

        # 2. Fallback by type + color similarity
        candidates = [
            obj for obj in self.objects.values()
            if (object_type is None or obj.object_type == object_type)
        ]
        if not candidates:
            return None
        if color_rgb is None:
            return max(candidates, key=lambda o: o.confidence)

        def color_dist(o: SemanticObject) -> float:
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(o.color_rgb, color_rgb)))

        return min(candidates, key=color_dist)

    def get_movable_footprints(self) -> List[Tuple[float, float, float]]:
        """Return (x, y, radius) for movable semantic objects (kept out of Static layer)."""
        footprints: List[Tuple[float, float, float]] = []
        for obj in self.objects.values():
            if obj.object_type in ("shelf", "target_crate", "door", "obstacle", "service_station"):
                if obj.status != "missing":
                    rad = max(0.45, 0.55 * max(obj.size))
                    footprints.append((obj.position[0], obj.position[1], rad))
        return footprints

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "current_session": self.current_session,
            "next_id": self._next_id,
            "objects": [obj.to_dict() for obj in self.objects.values()],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "SemanticMap":
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        smap = cls()
        smap.current_session = int(payload.get("current_session", 1))
        smap._next_id = int(payload.get("next_id", 1))
        for item in payload.get("objects", []):
            obj = SemanticObject.from_dict(item)
            smap.objects[obj.object_id] = obj
        return smap
