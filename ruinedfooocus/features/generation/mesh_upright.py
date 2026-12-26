"""Stands a figure upright that a 3D model built leaning.

From one picture a model cannot know how high the camera stood. Drawn feet are often seen
a little from above, so it takes the whole picture for such a view: from the front the
figure is right, from the side it leans forward like a plank.
"""

from pathlib import Path

import numpy as np

LEAST, MOST = 5.0, 25.0  # Degrees: below nothing to see, above it is a pose.
TALL = 1.9  # Times its depth: what is not that tall does not stand.


def lean(points):
    """How far a standing figure leans towards the viewer (+z), in degrees; 0 when it
    stands, or is no standing figure."""
    low, high = points.min(0), points.max(0)
    height = high[1] - low[1]
    if height <= 0:
        return 0.0
    level = (points[:, 1] - low[1]) / height
    # The depth of the body: a long ponytail or a lantern held out in front is not it.
    legs = points[(level > 0.05) & (level < 0.45), 2]
    depth = np.ptp(np.percentile(legs, (10, 90))) if len(legs) > 50 else high[2] - low[2]
    if height < TALL * depth:
        return 0.0
    # The middle of the body in level slices: without the feet, which point forward, and
    # by the slice's middle half, which hair and capes behind the body move little.
    places, middles = [], []
    for start in np.arange(0.12, 0.96, 0.04):
        part = points[(level >= start) & (level < start + 0.04), 2]
        if len(part) < 20:
            continue
        near, far = np.percentile(part, (10, 90))
        places.append(low[1] + (start + 0.02) * height)
        middles.append((near + far) / 2)
    if len(places) < 12:
        return 0.0
    places, middles = np.array(places), np.array(middles)
    slope, base = np.polyfit(places, middles, 1)
    rest = middles - (slope * places + base)
    angle = float(np.degrees(np.arctan(slope)))
    # A plank: the slices lie on a line. A bent or sitting figure does not lean.
    if not LEAST <= abs(angle) <= MOST or np.abs(rest).max() > 0.09 * height:
        return 0.0
    return angle


def turned(points, angle):
    """Points turned about the left-right axis: ``lean`` degrees more upright."""
    a = np.radians(angle)
    y, z = points[:, 1], points[:, 2]
    return np.stack([points[:, 0], y * np.cos(a) + z * np.sin(a), z * np.cos(a) - y * np.sin(a)], 1)


def stand(path):
    """Turn a leaning figure in a GLB upright, in place, feet and size where they were.
    Returns the angle; 0 when nothing changed."""
    from ruinedfooocus.features.generation.mesh_paint import points_of
    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb, _write_glb

    path = Path(path)
    points = np.asarray(points_of(path), np.float64)
    angle = lean(points)
    read = _read_glb(path.read_bytes()) if angle else None
    if read is None:
        return 0.0
    document, binary = read
    nodes = document.get("nodes") or []
    if any(set(node) & {"matrix", "rotation", "scale", "translation", "skin"} for node in nodes):
        return 0.0  # The models' own files place nothing.
    binary = bytearray(binary)
    done = set()
    # One size and place for all of its meshes: a head on its own must stay on its neck.
    after = turned(points, angle)
    size = np.ptp(points[:, 1]) / max(np.ptp(after[:, 1]), 1e-9)
    after = after * size
    shift = (points.min(0) + points.max(0)) / 2 - (after.min(0) + after.max(0)) / 2
    for mesh in document.get("meshes") or []:
        for part in mesh.get("primitives") or []:
            for name in ("POSITION", "NORMAL", "TANGENT"):
                index = part["attributes"].get(name)
                if index is None or index in done:
                    continue
                done.add(index)
                accessor = document["accessors"][index]
                view = document["bufferViews"][accessor["bufferView"]]
                width = {"VEC3": 3, "VEC4": 4}.get(accessor["type"])
                if accessor["componentType"] != 5126 or not width or view.get("byteStride"):
                    return 0.0
                start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
                values = np.frombuffer(
                    binary, np.float32, accessor["count"] * width, start
                ).reshape(-1, width)
                moved = values.copy()
                moved[:, :3] = turned(values[:, :3].astype(np.float64), angle)
                if name == "POSITION":
                    # As high as it was, in the middle where it was.
                    moved = (moved * size + shift).astype(np.float32)
                    accessor["min"], accessor["max"] = (
                        moved.min(0).tolist(),
                        moved.max(0).tolist(),
                    )
                binary[start : start + moved.nbytes] = moved.astype(np.float32).tobytes()
    _write_glb(path, document, bytes(binary))
    return angle
