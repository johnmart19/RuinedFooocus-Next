"""Automatic humanoid rigging and geodesic heat skinning for 3D character GLBs.

Builds a standard 19-bone humanoid glTF 2.0 skeleton (``Hips``, ``Spine``,
``Chest``, ``Neck``, ``Head``, and mirrored ``Shoulder`` / ``UpperArm`` /
``LowerArm`` / ``Hand`` / ``UpperLeg`` / ``LowerLeg`` / ``Foot`` joints)
directly from the character's 3D silhouette, computes UV-seam-consistent
geodesic + Laplacian-smoothed skin weights on CPU (``numpy`` + ``scipy``),
and writes a standard skinned ``.glb`` that opens in Blender, Godot, Unity
and Unreal ready to pose and animate.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile
import uuid

import numpy as np

from ruinedfooocus.features.generation import mesh_tools_pipeline as mt

log = logging.getLogger(__name__)

# Standard 19-bone humanoid hierarchy: (name, parent_name or None).
BONE_HIERARCHY: tuple[tuple[str, str | None], ...] = (
    ("Hips", None),
    ("Spine", "Hips"),
    ("Chest", "Spine"),
    ("Neck", "Chest"),
    ("Head", "Neck"),
    ("Shoulder.L", "Chest"),
    ("UpperArm.L", "Shoulder.L"),
    ("LowerArm.L", "UpperArm.L"),
    ("Hand.L", "LowerArm.L"),
    ("Shoulder.R", "Chest"),
    ("UpperArm.R", "Shoulder.R"),
    ("LowerArm.R", "UpperArm.R"),
    ("Hand.R", "LowerArm.R"),
    ("UpperLeg.L", "Hips"),
    ("LowerLeg.L", "UpperLeg.L"),
    ("Foot.L", "LowerLeg.L"),
    ("UpperLeg.R", "Hips"),
    ("LowerLeg.R", "UpperLeg.R"),
    ("Foot.R", "LowerLeg.R"),
)

ARM_BONES = ("UpperArm", "LowerArm", "Hand")
ARM_RADIUS = 0.035  # Of the height: a sleeve's half width.

BONE_INDEX = {name: i for i, (name, _) in enumerate(BONE_HIERARCHY)}


@dataclass(frozen=True)
class SkeletonSpec:
    """Detected bone head/tail positions in glTF Y-up metres plus pose diagnostics."""

    heads: np.ndarray  # (19, 3) float64
    tails: np.ndarray  # (19, 3) float64
    pose: str  # "t-pose", "a-pose", or "standing"
    arms_fused: bool
    height: float


def _read_accessor_positions(doc: dict, binary: bytes, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    stride = int(bv.get("byteStride") or 12)
    if stride == 12:
        return (
            np.frombuffer(binary, dtype="<f4", count=count * 3, offset=offset)
            .reshape(count, 3)
            .copy()
        )
    out = np.empty((count, 3), dtype=np.float32)
    for i in range(count):
        base = offset + i * stride
        out[i] = np.frombuffer(binary, dtype="<f4", count=3, offset=base)
    return out


def _read_accessor_indices(doc: dict, binary: bytes, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    ctype = int(acc["componentType"])
    dtype = {5121: "<u1", 5123: "<u2", 5125: "<u4"}[ctype]
    return np.frombuffer(binary, dtype=dtype, count=count, offset=offset).astype(np.int64)


def _extract_mesh_geometry(
    doc: dict, binary: bytes
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Return concatenated (positions, triangles, primitive_spans).

    Each entry in ``primitive_spans`` is ``(mesh_idx, prim_idx, v_start, v_count)``.
    """
    pos_parts: list[np.ndarray] = []
    tri_parts: list[np.ndarray] = []
    spans: list[tuple[int, int, int, int]] = []
    v_offset = 0
    for m_idx, mesh in enumerate(doc.get("meshes") or ()):
        for p_idx, prim in enumerate(mesh.get("primitives") or ()):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor_positions(doc, binary, int(attrs["POSITION"]))
            v_count = len(pos)
            pos_parts.append(pos)
            spans.append((m_idx, p_idx, v_offset, v_count))
            if "indices" in prim:
                idx = _read_accessor_indices(doc, binary, int(prim["indices"]))
                if len(idx) >= 3:
                    tris = idx[: (len(idx) // 3) * 3].reshape(-1, 3) + v_offset
                    tri_parts.append(tris)
            else:
                n_tri = v_count // 3
                if n_tri > 0:
                    tris = np.arange(n_tri * 3, dtype=np.int64).reshape(-1, 3) + v_offset
                    tri_parts.append(tris)
            v_offset += v_count
    if not pos_parts:
        raise ValueError("This 3D file contains no mesh vertices to rig.")
    positions = np.concatenate(pos_parts, axis=0)
    triangles = np.concatenate(tri_parts, axis=0) if tri_parts else np.zeros((0, 3), dtype=np.int64)
    return positions, triangles, spans


def weld_positions(positions: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Weld duplicate UV-seam vertices by quantized 3D position.

    Returns ``(welded_positions, orig_to_welded)`` so all vertices sharing a
    3D point receive identical skin weights (zero UV-seam cracks).
    """
    tol = max(float(tolerance), 1e-6)
    quant = np.round(positions.astype(np.float64) / tol).astype(np.int64)
    _, first_idx, inverse = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    return positions[first_idx].astype(np.float64), inverse.astype(np.int64)


def _median_or(values: np.ndarray, default: float) -> float:
    return float(np.median(values)) if len(values) > 0 else float(default)


def detect_humanoid_skeleton(positions: np.ndarray) -> SkeletonSpec:
    """Detect 19 humanoid bone heads/tails from a grounded Y-up character mesh."""
    pos = positions.astype(np.float64)
    mins = pos.min(axis=0)
    maxs = pos.max(axis=0)
    min_y = float(mins[1])
    height = float(maxs[1] - min_y)
    if height < 1e-4:
        raise ValueError("Mesh height is too small to place a humanoid skeleton.")

    # Normalized Y in [0, 1] relative to feet.
    yn = (pos[:, 1] - min_y) / height
    cx = (
        float(np.median(pos[(yn >= 0.45) & (yn <= 0.78), 0]))
        if np.any((yn >= 0.45) & (yn <= 0.78))
        else 0.0
    )
    cz_body = _median_or(pos[(yn >= 0.45) & (yn <= 0.78), 2], 0.0)

    def center_z(y0: float, y1: float, x_max: float = 0.25) -> float:
        m = (yn >= y0) & (yn <= y1) & (np.abs(pos[:, 0] - cx) <= x_max * height)
        return _median_or(pos[m, 2], cz_body)

    # Locate the neck pinch in y in [0.76, 0.86] (smallest inner X span).
    neck_y = 0.815
    best_span = float("inf")
    for y_try in np.linspace(0.76, 0.86, 11):
        m = (
            (yn >= y_try - 0.015)
            & (yn <= y_try + 0.015)
            & (np.abs(pos[:, 0] - cx) <= 0.14 * height)
        )
        if np.count_nonzero(m) >= 12:
            xs = pos[m, 0]
            span = float(np.percentile(xs, 90) - np.percentile(xs, 10))
            if span < best_span:
                best_span = span
                neck_y = float(y_try)

    shoulder_y = max(0.70, neck_y - 0.045)
    head_y = min(0.92, neck_y + 0.065)
    chest_y = 0.68
    spine_y = 0.58
    hips_y = 0.50

    # Measure torso core half-width in chest/waist band.
    waist_m = (yn >= 0.56) & (yn <= 0.72) & (np.abs(pos[:, 0] - cx) <= 0.22 * height)
    if np.count_nonzero(waist_m) >= 20:
        waist_dx = np.abs(pos[waist_m, 0] - cx)
        torso_hw = float(np.clip(np.percentile(waist_dx, 75), 0.065 * height, 0.115 * height))
    else:
        torso_hw = 0.085 * height

    # Detect leg X offsets at knee (0.27) and ankle (0.06).
    def leg_offset(y0: float, y1: float, side: float, default_x: float) -> tuple[float, float]:
        m = (yn >= y0) & (yn <= y1) & ((pos[:, 0] - cx) * side > 0.005 * height)
        if np.count_nonzero(m) < 8:
            return cx + side * default_x * height, center_z(y0, y1)
        pts = pos[m]
        lx = float(np.median(pts[:, 0]))
        lx = cx + side * float(np.clip(abs(lx - cx), 0.035 * height, 0.12 * height))
        return lx, float(np.median(pts[:, 2]))

    knee_lx, knee_lz = leg_offset(0.24, 0.31, +1.0, 0.065)
    knee_rx, knee_rz = leg_offset(0.24, 0.31, -1.0, 0.065)
    ankle_lx, ankle_lz = leg_offset(0.03, 0.10, +1.0, 0.07)
    ankle_rx, ankle_rz = leg_offset(0.03, 0.10, -1.0, 0.07)

    hip_lx = cx + max(0.05 * height, abs(knee_lx - cx) * 0.85)
    hip_rx = cx - max(0.05 * height, abs(knee_rx - cx) * 0.85)
    hip_z = center_z(0.45, 0.54)

    # Trace arms outward on +X (.L) and -X (.R) to adapt to T-pose, A-pose, or standing.
    shoulder_x = max(torso_hw * 1.05, 0.095 * height)
    arm_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
    max_arm_reach = 0.0
    arm_drop_angles: list[float] = []

    for suffix, side in (("L", +1.0), ("R", -1.0)):
        sh_start = np.array(
            [
                cx + side * (shoulder_x * 0.45),
                min_y + shoulder_y * height,
                center_z(shoulder_y - 0.03, shoulder_y + 0.03),
            ]
        )
        ua_head = np.array(
            [
                cx + side * shoulder_x,
                min_y + shoulder_y * height,
                center_z(shoulder_y - 0.03, shoulder_y + 0.03),
            ]
        )

        # Outer-arm vertices beyond the torso core.
        arm_m = (
            ((pos[:, 0] - cx) * side > torso_hw * 1.25)
            & (yn >= 0.32)
            & (yn <= min(0.95, neck_y + 0.08))
        )
        if np.count_nonzero(arm_m) >= 6:
            arm_pts = pos[arm_m]
            signed_x = (arm_pts[:, 0] - cx) * side
            tip_x = float(np.percentile(signed_x, 97))
            reach = tip_x - shoulder_x
            if reach > 0.10 * height:
                max_arm_reach = max(max_arm_reach, reach / height)
                tip_band = arm_pts[signed_x >= tip_x - 0.04 * height]
                tip_pos = np.array(
                    [
                        cx + side * tip_x,
                        float(np.median(tip_band[:, 1])),
                        float(np.median(tip_band[:, 2])),
                    ]
                )
                # Pull hand bone slightly inward from fingertip into palm/wrist.
                vec = tip_pos - ua_head
                hand_head = ua_head + vec * 0.84
                hand_tail = tip_pos
                # Measure actual elbow centerline at midpoint of signed_x.
                mid_x = 0.5 * (shoulder_x + float(abs(hand_head[0] - cx)))
                # Near the line from shoulder to hand: a wide skirt below the arm took the elbow.
                along = (mid_x - shoulder_x) / max(abs(hand_head[0] - cx) - shoulder_x, 1e-6)
                line_y = ua_head[1] + along * (hand_head[1] - ua_head[1])
                mid_band = arm_pts[
                    (np.abs(signed_x - mid_x) <= 0.045 * height)
                    & (np.abs(arm_pts[:, 1] - line_y) <= 0.08 * height)
                ]
                if len(mid_band) >= 8:
                    la_head = np.array(
                        [
                            cx + side * mid_x,
                            float(np.median(mid_band[:, 1])),
                            float(np.median(mid_band[:, 2])),
                        ]
                    )
                else:
                    la_head = 0.5 * (ua_head + hand_head)
                dy = ua_head[1] - hand_head[1]
                dx = max(abs(hand_head[0] - ua_head[0]), 1e-6)
                arm_drop_angles.append(float(np.degrees(np.arctan2(dy, dx))))
                arm_data[suffix] = (
                    sh_start,
                    ua_head,
                    la_head,
                    hand_head,
                    float(np.linalg.norm(hand_tail - hand_head)),
                )
                continue

        # Standing fallback: arms hanging close to sides, so they are the outermost part.
        def beside(level: float, usual: float, side: float = side) -> np.ndarray:
            band = pos[np.abs(yn - level) <= 0.03]
            out = (band[:, 0] - cx) * side
            edge = float(np.percentile(out, 98)) if len(band) >= 8 else 0.0
            x = float(np.clip(edge - 0.025 * height, usual, 0.2 * height))
            near = band[np.abs(out - x) <= 0.03 * height]
            z = _median_or(near[:, 2], center_z(level - 0.04, level + 0.04))
            return np.array([cx + side * x, min_y + level * height, z])

        la_head = beside(0.62, shoulder_x * 1.15)
        hand_head = beside(0.49, shoulder_x * 1.18)
        arm_drop_angles.append(80.0)
        arm_data[suffix] = (sh_start, ua_head, la_head, hand_head, 0.07 * height)

    avg_drop = float(np.mean(arm_drop_angles)) if arm_drop_angles else 80.0
    if max_arm_reach >= 0.22 and avg_drop <= 22.0:
        pose = "t-pose"
    elif max_arm_reach >= 0.14 and avg_drop <= 62.0:
        pose = "a-pose"
    else:
        pose = "standing"

    # Detect whether arms appear fused to the torso/skirt below the armpit.
    arms_fused = pose == "standing"
    if not arms_fused:
        # Check if there is a gap between torso and lower arm at mid-arm height.
        mid_arm_y = 0.5 * (arm_data["L"][2][1] + arm_data["L"][3][1])
        gap_band = np.abs(pos[:, 1] - mid_arm_y) <= 0.03 * height
        if np.any(gap_band):
            dx_band = np.abs(pos[gap_band, 0] - cx)
            # In a clean A/T-pose, there is an empty gap between torso edge and forearm.
            inner_arm = min(abs(arm_data["L"][2][0] - cx), abs(arm_data["R"][2][0] - cx))
            if inner_arm > torso_hw * 1.35:
                in_gap = np.count_nonzero(
                    (dx_band > torso_hw * 1.05) & (dx_band < inner_arm * 0.85)
                )
                if in_gap > 0.25 * np.count_nonzero(gap_band):
                    arms_fused = True

    heads = np.zeros((len(BONE_HIERARCHY), 3), dtype=np.float64)
    tails = np.zeros((len(BONE_HIERARCHY), 3), dtype=np.float64)

    def set_bone(name: str, head, tail):
        idx = BONE_INDEX[name]
        heads[idx] = np.asarray(head, dtype=np.float64)
        tails[idx] = np.asarray(tail, dtype=np.float64)

    hips_p = [cx, min_y + hips_y * height, hip_z]
    spine_p = [cx, min_y + spine_y * height, center_z(0.54, 0.62)]
    chest_p = [cx, min_y + chest_y * height, center_z(0.65, 0.75)]
    neck_p = [cx, min_y + neck_y * height, center_z(neck_y - 0.02, neck_y + 0.02)]
    head_p = [cx, min_y + head_y * height, center_z(head_y - 0.03, 0.96)]
    head_tip = [cx, min_y + 0.98 * height, head_p[2]]

    set_bone("Hips", hips_p, spine_p)
    set_bone("Spine", spine_p, chest_p)
    set_bone("Chest", chest_p, neck_p)
    set_bone("Neck", neck_p, head_p)
    set_bone("Head", head_p, head_tip)

    for suffix in ("L", "R"):
        sh_start, ua_head, la_head, hand_head, hand_len = arm_data[suffix]
        arm_dir = hand_head - la_head
        norm = float(np.linalg.norm(arm_dir))
        hand_dir = (
            (arm_dir / norm)
            if norm > 1e-6
            else np.array([1.0 if suffix == "L" else -1.0, 0.0, 0.0])
        )
        hand_tail = hand_head + hand_dir * max(hand_len, 0.05 * height)
        set_bone(f"Shoulder.{suffix}", sh_start, ua_head)
        set_bone(f"UpperArm.{suffix}", ua_head, la_head)
        set_bone(f"LowerArm.{suffix}", la_head, hand_head)
        set_bone(f"Hand.{suffix}", hand_head, hand_tail)

    set_bone(
        "UpperLeg.L",
        [hip_lx, min_y + (hips_y - 0.03) * height, hip_z],
        [knee_lx, min_y + 0.27 * height, knee_lz],
    )
    set_bone(
        "LowerLeg.L",
        [knee_lx, min_y + 0.27 * height, knee_lz],
        [ankle_lx, min_y + 0.06 * height, ankle_lz],
    )
    set_bone(
        "Foot.L",
        [ankle_lx, min_y + 0.06 * height, ankle_lz],
        [ankle_lx, min_y + 0.01 * height, ankle_lz + 0.07 * height],
    )

    set_bone(
        "UpperLeg.R",
        [hip_rx, min_y + (hips_y - 0.03) * height, hip_z],
        [knee_rx, min_y + 0.27 * height, knee_rz],
    )
    set_bone(
        "LowerLeg.R",
        [knee_rx, min_y + 0.27 * height, knee_rz],
        [ankle_rx, min_y + 0.06 * height, ankle_rz],
    )
    set_bone(
        "Foot.R",
        [ankle_rx, min_y + 0.06 * height, ankle_rz],
        [ankle_rx, min_y + 0.01 * height, ankle_rz + 0.07 * height],
    )

    return SkeletonSpec(heads=heads, tails=tails, pose=pose, arms_fused=arms_fused, height=height)


def _point_to_segments_distance(
    points: np.ndarray, heads: np.ndarray, tails: np.ndarray
) -> np.ndarray:
    """Compute Euclidean distances from (N, 3) points to (B, 3) bone segments -> (N, B)."""
    seg = tails - heads  # (B, 3)
    seg_len_sq = np.sum(seg * seg, axis=1)  # (B,)
    seg_len_sq = np.where(seg_len_sq < 1e-12, 1e-12, seg_len_sq)
    # Vectorized over B (19 bones is tiny):
    out = np.empty((len(points), len(heads)), dtype=np.float64)
    for b in range(len(heads)):
        v = points - heads[b]
        t = np.clip(np.dot(v, seg[b]) / seg_len_sq[b], 0.0, 1.0)
        closest = heads[b] + t[:, None] * seg[b]
        diff = points - closest
        out[:, b] = np.sqrt(np.sum(diff * diff, axis=1))
    return out


def compute_skin_weights(
    positions: np.ndarray,
    triangles: np.ndarray,
    skeleton: SkeletonSpec,
    smooth_iterations: float = 12.0,
    check=lambda: None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute geodesic + Laplacian-diffused skin weights on position-welded vertices.

    Returns ``(joints, weights)`` for every original vertex with shapes
    ``(N, 4) uint16`` and ``(N, 4) float32`` (normalized so each row sums to 1.0).
    """
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve

    welded_pos, orig_to_welded = weld_positions(positions, tolerance=skeleton.height * 1e-4)
    n_w = len(welded_pos)
    n_b = len(skeleton.heads)

    # Build sparse edge-length graph on welded vertices.
    if len(triangles) > 0:
        w_tris = orig_to_welded[triangles]
        e0 = np.concatenate([w_tris[:, 0], w_tris[:, 1], w_tris[:, 2]])
        e1 = np.concatenate([w_tris[:, 1], w_tris[:, 2], w_tris[:, 0]])
        valid = e0 != e1
        e0, e1 = e0[valid], e1[valid]
        # Undirected graph:
        rows = np.concatenate([e0, e1])
        cols = np.concatenate([e1, e0])
        lengths = np.linalg.norm(welded_pos[rows] - welded_pos[cols], axis=1)
        lengths = np.maximum(lengths, 1e-6)
        # An edge two triangles share is listed twice, and csr adds the two: it counts double
        # beside an open border. The constants below are tuned with that.
        graph = sparse.csr_matrix((lengths, (rows, cols)), shape=(n_w, n_w))
        # Uniform adjacency for Laplacian smoothing:
        adj = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_w, n_w)
        )
        adj.data[:] = 1.0
    else:
        graph = sparse.csr_matrix((n_w, n_w), dtype=np.float64)
        adj = sparse.csr_matrix((n_w, n_w), dtype=np.float64)

    # Euclidean distance from each welded vertex to each bone segment.
    d_euc = _point_to_segments_distance(welded_pos, skeleton.heads, skeleton.tails)
    nearest_bone = np.argmin(d_euc, axis=1)

    # Multi-source geodesic distance per bone from its core surface vertices.
    # This prevents weights from jumping across empty air (e.g. left leg <-> right leg
    # or A-pose arm <-> skirt).
    d_geo = np.full((n_w, n_b), np.inf, dtype=np.float64)
    if graph.nnz > 0:
        for b in range(n_b):
            check()
            owned = np.flatnonzero(nearest_bone == b)
            if len(owned) == 0:
                # Pick closest 8 vertices to this bone segment.
                owned = np.argpartition(d_euc[:, b], min(8, n_w - 1))[: min(8, n_w)]
            else:
                # Use the tight inner 35% of vertices closest to the bone as seeds so
                # boundary vertices near joints get smooth geodesic transitions.
                thresh = float(np.percentile(d_euc[owned, b], 35))
                if BONE_HIERARCHY[b][0].startswith(ARM_BONES):
                    # What merely hangs beside an arm (a skirt, long hair) is not the arm.
                    closest = float(d_euc[owned, b].min())
                    thresh = min(thresh, max(ARM_RADIUS * skeleton.height, closest))
                seeds = owned[d_euc[owned, b] <= max(thresh, 1e-4)]
                if len(seeds) > 0:
                    owned = seeds
            dist = dijkstra(graph, directed=False, indices=owned, min_only=True)
            d_geo[:, b] = dist

    # Combine geodesic distance (primary) with Euclidean fallback for disconnected islands.
    disconnected = ~np.isfinite(d_geo)
    d_comb = np.where(disconnected, d_euc * 2.5, d_geo + 0.25 * d_euc)

    # Convert distances into sharp initial bone affinities (softmin).
    sigma = max(skeleton.height * 0.035, 1e-4)
    d_min = np.min(d_comb, axis=1, keepdims=True)
    seed_w = np.exp(-(((d_comb - d_min) / sigma) ** 2))
    seed_sum = np.sum(seed_w, axis=1, keepdims=True)
    seed_w = np.where(seed_sum > 1e-12, seed_w / np.maximum(seed_sum, 1e-12), 1.0 / n_b)

    # Implicit Laplacian heat diffusion: (I + alpha * L_norm) W = seed_w.
    if adj.nnz > 0 and smooth_iterations > 0:
        deg = np.asarray(adj.sum(axis=1)).ravel()
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
        lap = sparse.eye(n_w, format="csc") - sparse.diags(inv_deg) @ adj
        check()
        system = (sparse.eye(n_w, format="csc") + float(smooth_iterations) * lap).tocsc()
        smooth_w = np.asarray(spsolve(system, seed_w), dtype=np.float64)
        smooth_w = np.clip(smooth_w, 0.0, None)
    else:
        smooth_w = seed_w

    # Keep top 4 influences per welded vertex and normalize.
    k = min(4, n_b)
    top_idx = np.argpartition(smooth_w, -k, axis=1)[:, -k:]
    top_val = np.take_along_axis(smooth_w, top_idx, axis=1)
    # Sort descending so the dominant bone is in slot 0.
    order = np.argsort(-top_val, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_val = np.take_along_axis(top_val, order, axis=1)
    top_val = np.where(top_val < 1e-4, 0.0, top_val)
    row_sum = np.sum(top_val, axis=1, keepdims=True)
    zero_rows = row_sum[:, 0] <= 1e-12
    if np.any(zero_rows):
        top_idx[zero_rows, 0] = nearest_bone[zero_rows]
        top_val[zero_rows, 0] = 1.0
        top_val[zero_rows, 1:] = 0.0
        row_sum = np.sum(top_val, axis=1, keepdims=True)
    top_val = (top_val / row_sum).astype(np.float32)

    w_joints = np.zeros((n_w, 4), dtype=np.uint16)
    w_weights = np.zeros((n_w, 4), dtype=np.float32)
    w_joints[:, :k] = top_idx.astype(np.uint16)
    w_weights[:, :k] = top_val

    # Scatter back to every original glTF vertex index (UV-seam twins match exactly).
    return w_joints[orig_to_welded], w_weights[orig_to_welded]


def _append_buffer(buf: bytearray, raw: bytes) -> tuple[int, int]:
    while len(buf) % 4 != 0:
        buf.append(0)
    offset = len(buf)
    buf.extend(raw)
    return offset, len(raw)


def _inverse_bind_matrices(heads: np.ndarray) -> bytes:
    """Column-major 4x4 inverse bind matrices for identity-rotated rest joints."""
    mats = np.zeros((len(heads), 4, 4), dtype="<f4")
    mats[:, 0, 0] = 1.0
    mats[:, 1, 1] = 1.0
    mats[:, 2, 2] = 1.0
    mats[:, 3, 3] = 1.0
    # In glTF column-major layout, translation sits in row 3 of C-order (cols 12,13,14).
    mats[:, 3, 0] = -heads[:, 0].astype("<f4")
    mats[:, 3, 1] = -heads[:, 1].astype("<f4")
    mats[:, 3, 2] = -heads[:, 2].astype("<f4")
    return mats.tobytes()


def rig_glb(
    source: Path,
    target: Path,
    *,
    ground_pivot: bool = True,
    target_height: float = 1.65,
    smooth_weights: float = 12.0,
    check=lambda: None,
) -> SkeletonSpec:
    """Auto-rig a character GLB and write a skinned glTF 2.0 GLB to ``target``. ``check``
    is called between the steps and raises to stop."""
    target.write_bytes(Path(source).read_bytes())
    # The bones are placed among the points, and a skinned mesh ignores its node.
    mt.bake_transforms(target)
    mt.finalize_game_glb(
        target,
        ground_pivot=ground_pivot,
        target_height=target_height,
        single_sided_if_closed=True,
    )
    doc, binary = mt._read_glb(target.read_bytes())
    positions, triangles, spans = _extract_mesh_geometry(doc, binary)
    skeleton = detect_humanoid_skeleton(positions)
    joints, weights = compute_skin_weights(
        positions, triangles, skeleton, smooth_iterations=smooth_weights, check=check
    )

    buf = bytearray(binary)
    buffer_views = doc.setdefault("bufferViews", [])
    accessors = doc.setdefault("accessors", [])

    # 1. Append JOINTS_0 and WEIGHTS_0 per mesh primitive.
    for m_idx, p_idx, v_start, v_count in spans:
        prim = doc["meshes"][m_idx]["primitives"][p_idx]
        attrs = prim.setdefault("attributes", {})

        j_raw = np.ascontiguousarray(joints[v_start : v_start + v_count], dtype="<u2").tobytes()
        j_off, j_len = _append_buffer(buf, j_raw)
        j_bv = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": j_off, "byteLength": j_len, "target": 34962}
        )
        j_acc = len(accessors)
        accessors.append(
            {
                "bufferView": j_bv,
                "byteOffset": 0,
                "componentType": 5123,  # UNSIGNED_SHORT
                "count": v_count,
                "type": "VEC4",
            }
        )
        attrs["JOINTS_0"] = j_acc

        w_raw = np.ascontiguousarray(weights[v_start : v_start + v_count], dtype="<f4").tobytes()
        w_off, w_len = _append_buffer(buf, w_raw)
        w_bv = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": w_off, "byteLength": w_len, "target": 34962}
        )
        w_acc = len(accessors)
        accessors.append(
            {
                "bufferView": w_bv,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": v_count,
                "type": "VEC4",
            }
        )
        attrs["WEIGHTS_0"] = w_acc

    # 2. Append inverseBindMatrices accessor.
    ibm_raw = _inverse_bind_matrices(skeleton.heads)
    ibm_off, ibm_len = _append_buffer(buf, ibm_raw)
    ibm_bv = len(buffer_views)
    buffer_views.append({"buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len})
    ibm_acc = len(accessors)
    accessors.append(
        {
            "bufferView": ibm_bv,
            "byteOffset": 0,
            "componentType": 5126,
            "count": len(BONE_HIERARCHY),
            "type": "MAT4",
        }
    )

    # 3. Create the 19 joint nodes with relative local translations.
    nodes = doc.setdefault("nodes", [])
    base_node_idx = len(nodes)
    joint_node_indices = [base_node_idx + i for i in range(len(BONE_HIERARCHY))]
    children_map: dict[int, list[int]] = {i: [] for i in range(len(BONE_HIERARCHY))}
    for i, (_name, parent_name) in enumerate(BONE_HIERARCHY):
        if parent_name is not None:
            children_map[BONE_INDEX[parent_name]].append(joint_node_indices[i])

    for i, (name, parent_name) in enumerate(BONE_HIERARCHY):
        if parent_name is None:
            trans = skeleton.heads[i]
        else:
            trans = skeleton.heads[i] - skeleton.heads[BONE_INDEX[parent_name]]
        node_entry: dict = {
            "name": name,
            "translation": [round(float(x), 6) for x in trans],
        }
        if children_map[i]:
            node_entry["children"] = children_map[i]
        nodes.append(node_entry)

    # 4. Attach skin to mesh nodes and add Hips root to the active scene.
    doc["skins"] = [
        {
            "name": "Armature",
            "joints": joint_node_indices,
            "skeleton": joint_node_indices[0],
            "inverseBindMatrices": ibm_acc,
        }
    ]
    for node in nodes[:base_node_idx]:
        if "mesh" in node:
            node["skin"] = 0

    scenes = doc.setdefault("scenes", [{"nodes": []}])
    scene_idx = int(doc.get("scene", 0))
    if scene_idx >= len(scenes):
        scene_idx = 0
        doc["scene"] = 0
    scene_nodes = scenes[scene_idx].setdefault("nodes", [])
    if joint_node_indices[0] not in scene_nodes:
        scene_nodes.append(joint_node_indices[0])

    # Update buffer byteLength and write GLB.
    buffers = doc.setdefault("buffers", [{}])
    buffers[0]["byteLength"] = len(buf)
    mt._write_glb(target, doc, bytes(buf))
    return skeleton


def run(source: Path, values: dict, gen_data: dict):
    """Run ``mesh:rig`` as a RuinedFooocus 3D Editor job."""
    from ruinedfooocus.core import media_files

    folder = Path(tempfile.gettempdir()) / "rf-mesh-tools"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{uuid.uuid4().hex}.glb"
    ground = mt._bool(values, "ground_pivot", True)
    height_m = mt._number(values, "height_m", 1.65, 0.0, 100.0)
    smooth = mt._number(values, "smooth_weights", 12.0, 0.0, 60.0)
    try:
        skeleton = rig_glb(
            source,
            target,
            ground_pivot=ground,
            target_height=height_m,
            smooth_weights=smooth,
            check=lambda: mt._raise_if_stopped(gen_data),
        )
    except BaseException:  # A stopped job too: ComfyUI's interrupt is no Exception.
        target.unlink(missing_ok=True)
        raise
    if skeleton.arms_fused:
        note = (
            f"Added 19-bone humanoid rig ({skeleton.pose}, {skeleton.height:.2f} m). "
            "Arms appear close to or fused with the torso/skirt — for clean arm "
            "animation, generate the character in an A-pose or T-pose."
        )
    else:
        note = f"Added 19-bone humanoid rig ({skeleton.pose}, {skeleton.height:.2f} m)."
    gen_data[mt.NOTE_KEY] = note
    log.info("%s", note)
    return [media_files.MediaResult(target, "3d", media_files.mesh_info(target))]
