import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from graph_physics.typing.phys_types import PhysType, UNKNOWN, make_dim


@dataclass
class TypeEnv:
    feature_types: Dict[str, PhysType]
    frames: Dict[str, str]
    axes: Dict[str, str]

    def get_type(self, name: str) -> PhysType:
        key = name or ""
        return self.feature_types.get(key, UNKNOWN)

    @classmethod
    def from_json(cls, path: Optional[str]) -> "TypeEnv":
        if not path:
            return cls(feature_types={}, frames={}, axes={})
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        frames = {str(f).upper(): str(f).upper() for f in data.get("frames", [])}
        axes = {str(a).upper(): str(a).upper() for a in data.get("axes", [])}
        features = {}
        for name, info in data.get("features", {}).items():
            dim = make_dim(info.get("dim", {}))
            frame = str(info.get("frame", "UNKNOWN")).upper()
            axis = str(info.get("axis", "UNKNOWN")).upper()
            if frame not in frames:
                frame = "UNKNOWN"
            if axis not in axes:
                axis = "UNKNOWN"
            kind = str(info.get("kind", "scalar")).lower()
            if kind not in ("scalar", "vec3"):
                kind = "scalar"
            features[str(name)] = PhysType(kind=kind, dim=dim, frame=frame, axis=axis)
        return cls(feature_types=features, frames=frames, axes=axes)
