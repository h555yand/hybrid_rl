# Copyright 2026 [Aleksey Isaev]
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Единый surface-follow модуль.

Инкапсулирует всю логику tangential move + snap + edge traversal + hollow,
перенесённую 1:1 из LightweightEnv. Работает в CAD frame (mm).

Используется как единый источник истины для:
- LightweightEnv._move_tangentially (wrapper)
- MuJoCoEnvAdapter._do_move_tangentially (wrapper с CAD↔MJ конвертацией)
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)


class MeshSurfaceSnapper:
    """Surface-follow engine operating on a trimesh in CAD frame (mm)."""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        *,
        up_direction: np.ndarray,
        height_axis: int,
        up_sign: float,
        open_edge_height: float,
        is_hollow: bool,
    ):
        self.mesh = mesh
        self.up_direction = np.asarray(up_direction, dtype=float)
        self.height_axis = int(height_axis)
        self.up_sign = float(up_sign)
        self.open_edge_height = float(open_edge_height)
        self._is_hollow = bool(is_hollow)

        self._mesh_centroid = np.array(self.mesh.centroid, dtype=float)

        # Curvature caches (lazy, computed once)
        self._vertex_mean_curvature: Optional[np.ndarray] = None
        self._vertex_gaussian_curvature: Optional[np.ndarray] = None

    # ═══════════════════════════════════════════════════
    # Public API
    # ═══════════════════════════════════════════════════
    def is_reachable_by_surface(
        self,
        start_pos: np.ndarray,
        goal_pos: np.ndarray,
    ) -> bool:
        """Check if start and goal are on the same side of the object.
        
        Same logic as _is_reachable_by_surface in lightweight_env.py,
        but uses snapper's mesh and parameters.
        """
        if not self._is_hollow:
            extents = self.mesh.bounds[1] - self.mesh.bounds[0]
            min_extent = float(np.min(extents))
            max_extent = float(np.max(extents))
            
            if min_extent < max_extent * 0.15:
                thin_axis = int(np.argmin(extents))
                center_val = float(self.mesh.centroid[thin_axis])
                start_side = start_pos[thin_axis] > center_val
                goal_side = goal_pos[thin_axis] > center_val
                return start_side == goal_side
            
            return True
        
        center = self._mesh_centroid
        h = self.height_axis
        up = self.up_direction
        FAR_THRESHOLD = 10.0
        
        _, start_dist, start_face = self.mesh.nearest.on_surface([start_pos])
        _, goal_dist, goal_face = self.mesh.nearest.on_surface([goal_pos])
        
        start_normal = self.mesh.face_normals[start_face[0]]
        goal_normal = self.mesh.face_normals[goal_face[0]]
        
        start_n = start_normal.copy()
        start_n[h] = 0.0
        goal_n = goal_normal.copy()
        goal_n[h] = 0.0
        
        start_from_center = start_pos - center
        start_from_center[h] = 0.0
        goal_from_center = goal_pos - center
        goal_from_center[h] = 0.0
        
        if start_dist[0] > FAR_THRESHOLD:
            start_outward = True
        elif np.linalg.norm(start_n) >= 0.3:
            start_outward = np.dot(start_n, start_from_center) > 0
        else:
            start_outward = np.dot(start_normal, up) < 0
        
        if goal_dist[0] > FAR_THRESHOLD:
            goal_outward = True
        elif np.linalg.norm(goal_n) >= 0.3:
            goal_outward = np.dot(goal_n, goal_from_center) > 0
        else:
            goal_outward = np.dot(goal_normal, up) < 0
        
        return start_outward == goal_outward

    def move_tangentially(
        self,
        pose: np.ndarray,
        direction_degrees: float,
        step_size: float,
        snap_to_surface: bool = True,
        goal_pos: Optional[np.ndarray] = None,
    ) -> dict:
        """Move agent along surface tangent with snap.

        Args:
            pose: [x, y, z, rx, ry, rz] in mesh frame (mm, degrees).
            direction_degrees: Tangent direction angle.
            step_size: Step size in mm.
            snap_to_surface: Whether to snap after move.
            goal_pos: Optional goal position [x, y, z] for hollow
                      wall-side correction.

        Returns:
            dict with keys:
                pose: new [x, y, z, rx, ry, rz]
                edge_traversed: bool
                snap_debug: str
                wall_side_debug: str
        """
        pos = pose[:3].copy()
        rot_euler = pose[3:6].copy()

        # 1. Compute movement
        old_pos, old_normal, world_dir, pos_after_move = (
            self._compute_tangent_move(pos, rot_euler, direction_degrees, step_size)
        )

        if old_normal is None:
            # No surface — raw move already computed
            new_euler = rot_euler.copy()
            return {
                "pose": np.concatenate([pos_after_move, new_euler]),
                "edge_traversed": False,
                "snap_debug": "no_surface",
                "wall_side_debug": "",
            }

        if not snap_to_surface:
            return {
                "pose": np.concatenate([pos_after_move, rot_euler]),
                "edge_traversed": False,
                "snap_debug": "no_snap",
                "wall_side_debug": "",
            }

        # Get curvature at current point for _is_horizontal check
        curv_k1 = self._estimate_curvature_k1(pos, rot_euler)

        # 2. Find snap target
        snap = self._find_snap_target(
            old_pos, old_normal, world_dir, step_size,
            pos_after_move, curv_k1, goal_pos,
        )

        wall_side_debug = snap.get("wall_side_debug", "") if snap else ""

        if snap is None:
            return {
                "pose": np.concatenate([old_pos, rot_euler]),
                "edge_traversed": False,
                "snap_debug": "too_far",
                "wall_side_debug": wall_side_debug,
            }

        # 3. Validate: through-wall check
        snap = self._validate_snap(
            old_pos, old_normal, world_dir, snap, step_size
        )

        # 4. Build result
        if snap["valid"]:
            new_pos = snap["position"]
            new_normal = snap["normal"]
            new_euler = self._look_at_direction(-new_normal)
            edge_traversed = snap.get("edge_traversed", False)

            # Snap debug info
            center = self._mesh_centroid
            from_c = new_pos - center
            from_c[self.height_axis] = 0
            dist_c = float(np.linalg.norm(from_c))
            move_d = float(np.linalg.norm(new_pos - old_pos))
            ws = wall_side_debug
            ws_str = f"|ws={ws}" if ws else ""

            snap_debug = (
                f"ok|dc={dist_c:.1f}"
                f"|md={move_d:.1f}"
                f"|edge={int(edge_traversed)}"
                f"{ws_str}"
            )

            return {
                "pose": np.concatenate([new_pos, new_euler]),
                "edge_traversed": edge_traversed,
                "snap_debug": snap_debug,
                "wall_side_debug": wall_side_debug,
            }
        else:
            return {
                "pose": np.concatenate([old_pos, rot_euler]),
                "edge_traversed": False,
                "snap_debug": f"blocked|ws={wall_side_debug}",
                "wall_side_debug": wall_side_debug,
            }

    # ═══════════════════════════════════════════════════
    # Surface normal (replaces get_sensor_data call)
    # ═══════════════════════════════════════════════════
    def _get_surface_normal(self, pos, rot_euler):
        """Get surface normal at point agent is looking at.

        Lightweight replacement for LightweightEnv.get_sensor_data()
        — only computes point_normal via ray cast.
        """
        rot = R.from_euler("xyz", rot_euler, degrees=True)
        ray_dir = rot.apply([0, 0, -1])

        locations, _, index_tri = self.mesh.ray.intersects_location(
            ray_origins=[pos],
            ray_directions=[ray_dir],
        )

        if len(locations) == 0:
            return None

        distances = np.linalg.norm(locations - pos, axis=1)
        nearest_idx = np.argmin(distances)
        face_idx = index_tri[nearest_idx]

        normal = self.mesh.face_normals[face_idx].copy()
        normal /= np.linalg.norm(normal) + 1e-12
        return normal

    # ═══════════════════════════════════════════════════
    # Curvature (lazy cached)
    # ═══════════════════════════════════════════════════

    def _ensure_curvature_cache(self):
        """Compute vertex curvature arrays once."""
        if self._vertex_mean_curvature is not None:
            return
        _curv_radius = 5.0
        _curv_area = np.pi * _curv_radius ** 2
        self._vertex_mean_curvature = (
            trimesh.curvature.discrete_mean_curvature_measure(
                self.mesh, self.mesh.vertices, radius=_curv_radius
            ) / _curv_area
        )
        self._vertex_gaussian_curvature = (
            trimesh.curvature.discrete_gaussian_curvature_measure(
                self.mesh, self.mesh.vertices, radius=_curv_radius
            ) / _curv_area
        )

    def _estimate_curvature_k1(self, pos, rot_euler):
        """Estimate k1 (max principal curvature) at gaze point.

        Returns float or None if no surface visible.
        """
        rot = R.from_euler("xyz", rot_euler, degrees=True)
        ray_dir = rot.apply([0, 0, -1])

        locations, _, index_tri = self.mesh.ray.intersects_location(
            ray_origins=[pos],
            ray_directions=[ray_dir],
        )
        if len(locations) == 0:
            return None

        distances = np.linalg.norm(locations - pos, axis=1)
        nearest_idx = np.argmin(distances)
        face_idx = index_tri[nearest_idx]
        vertex_indices = self.mesh.faces[face_idx]

        self._ensure_curvature_cache()

        H = float(np.mean(self._vertex_mean_curvature[vertex_indices]))
        K = float(np.mean(self._vertex_gaussian_curvature[vertex_indices]))

        discriminant = max(H * H - K, 0.0)
        k1 = H + np.sqrt(discriminant)
        return float(k1)

    def _get_face_k1(self, face_id):
        """Get k1 for a specific face (used in _find_snap_target)."""
        self._ensure_curvature_cache()
        vertex_indices = self.mesh.faces[face_id]
        H = float(np.mean(self._vertex_mean_curvature[vertex_indices]))
        K = float(np.mean(self._vertex_gaussian_curvature[vertex_indices]))
        disc = max(H * H - K, 0.0)
        return float(H + np.sqrt(disc))

    # ═══════════════════════════════════════════════════
    # Helpers (1:1 from LightweightEnv)
    # ═══════════════════════════════════════════════════

    @staticmethod
    def _look_at_direction(direction):
        """Return euler angles [rx, ry, rz] in degrees such that
        R.from_euler('xyz', euler, degrees=True).apply([0,0,-1]) ≈ direction.
        """
        d = np.asarray(direction, dtype=float)
        d /= (np.linalg.norm(d) + 1e-12)
        rot, _ = R.align_vectors([d], [[0, 0, -1]])
        return rot.as_euler("xyz", degrees=True)

    def _is_horizontal(self, normal, curvature_k1=None):
        """Check if surface is horizontal (rim, bottom, top)."""
        return abs(float(np.dot(normal, self.up_direction))) > 0.85

    def _align_normal(self, hit_n, old_normal, is_from_horiz):
        """Align snap normal with agent's current orientation."""
        if np.dot(hit_n, old_normal) < 0:
            if not is_from_horiz:
                hit_n = -hit_n
            elif self._is_horizontal(hit_n):
                hit_n = -hit_n
        return hit_n

    def _can_transition(self, hit_n, old_normal, is_from_horiz, is_new_horiz):
        """Check if transition to new face is allowed."""
        if is_from_horiz and not is_new_horiz:
            return True
        return float(np.dot(hit_n, old_normal)) > -0.1

    # ═══════════════════════════════════════════════════
    # Tangent move computation
    # ═══════════════════════════════════════════════════

    def _compute_tangent_move(self, pos, rot_euler, direction_degrees, step_size):
        """Compute tangent direction and new position after move.

        Returns:
            (old_pos, old_normal, world_dir, pos_after_move)
            old_normal is None if no surface visible.
        """
        rot = R.from_euler("xyz", rot_euler, degrees=True)

        normal = self._get_surface_normal(pos, rot_euler)

        if normal is None:
            # No surface — raw move
            angle_rad = np.radians(direction_degrees)
            local_dir = np.array([
                np.sin(angle_rad), 0.0, -np.cos(angle_rad)
            ])
            local_dir /= np.linalg.norm(local_dir) + 1e-12
            old_pos = pos.copy()
            pos_after_move = pos + rot.apply(local_dir) * step_size
            return old_pos, None, None, pos_after_move

        n = normal.copy()
        n /= np.linalg.norm(n) + 1e-12

        world_dir = self._build_tangent_direction(rot, n, direction_degrees)

        old_pos = pos.copy()
        pos_after_move = pos + world_dir * step_size

        return old_pos, n, world_dir, pos_after_move

    def _build_tangent_direction(self, rot, normal, direction_degrees):
        """Build tangent direction from rotation and surface normal."""
        right = rot.apply([1.0, 0.0, 0.0])
        t1 = right - np.dot(right, normal) * normal
        t1_len = np.linalg.norm(t1)

        if t1_len < 1e-8:
            up = rot.apply([0.0, 1.0, 0.0])
            t1 = up - np.dot(up, normal) * normal
            t1_len = np.linalg.norm(t1)

        if t1_len < 1e-8:
            tmp = np.array([0.0, 1.0, 0.0])
            if abs(np.dot(tmp, normal)) > 0.9:
                tmp = np.array([0.0, 0.0, 1.0])
            t1 = np.cross(normal, tmp)
            t1_len = np.linalg.norm(t1)

        t1 /= t1_len + 1e-12
        t2 = np.cross(normal, t1)
        t2 /= np.linalg.norm(t2) + 1e-12

        a = np.radians(direction_degrees)
        d = np.cos(a) * t1 + np.sin(a) * t2
        return d / (np.linalg.norm(d) + 1e-12)

# ═══════════════════════════════════════════════════
    # Through-wall checks
    # ═══════════════════════════════════════════════════

    def _check_through_wall(self, old_pos, new_pos, margin=None):
        """Check if path passes through mesh geometry."""
        if margin is None:
            margin = 0.5 if self._is_hollow else 2.5

        move_vec = new_pos - old_pos
        move_dist = float(np.linalg.norm(move_vec))

        if move_dist <= margin * 2:
            return False

        move_dir = move_vec / move_dist
        locs, _, _ = self.mesh.ray.intersects_location(
            ray_origins=[old_pos],
            ray_directions=[move_dir],
        )
        if len(locs) == 0:
            return False

        dists = np.linalg.norm(locs - old_pos, axis=1)
        return int(np.sum(
            (dists > margin) & (dists < move_dist - margin)
        )) > 0

    def _check_through_wall_bundle(
        self,
        old_pos: np.ndarray,
        new_pos: np.ndarray,
        old_normal: np.ndarray | None,
        eps: float = 0.30,
        delta: float = 0.40,
    ) -> bool:
        """Robust segment-mesh intersection test with ray bundle."""
        old_pos = np.asarray(old_pos, dtype=float)
        new_pos = np.asarray(new_pos, dtype=float)

        v = new_pos - old_pos
        dist = float(np.linalg.norm(v))
        if dist < 1e-6:
            return False

        d = v / dist
        eps_local = min(eps, dist * 0.1)

        offsets = [np.zeros(3)]

        if old_normal is not None:
            n = np.asarray(old_normal, dtype=float)
            n /= (np.linalg.norm(n) + 1e-12)

            t = np.cross(d, n)
            t_norm = float(np.linalg.norm(t))
            if t_norm < 1e-6:
                a = np.array([1.0, 0.0, 0.0])
                if abs(float(np.dot(a, d))) > 0.9:
                    a = np.array([0.0, 1.0, 0.0])
                t = np.cross(d, a)
                t_norm = float(np.linalg.norm(t))
            t /= (t_norm + 1e-12)

            offsets += [n * delta, -n * delta, t * delta, -t * delta]
        else:
            a = np.array([1.0, 0.0, 0.0])
            if abs(float(np.dot(a, d))) > 0.9:
                a = np.array([0.0, 1.0, 0.0])
            t = np.cross(d, a)
            t /= (np.linalg.norm(t) + 1e-12)
            offsets += [t * delta, -t * delta]

        for off in offsets:
            origin = old_pos + off
            locs, _, _ = self.mesh.ray.intersects_location(
                ray_origins=[origin],
                ray_directions=[d],
            )
            if len(locs) == 0:
                continue

            hit_dists = np.linalg.norm(locs - origin, axis=1)
            inside = (hit_dists > eps_local) & (hit_dists < dist - eps_local)
            if np.any(inside):
                return True

        return False

    # ═══════════════════════════════════════════════════
    # Edge probing
    # ═══════════════════════════════════════════════════

    def _probe_for_edge(self, old_normal, world_dir, snap_point, step_size,
                        agent_pos):
        """Probe for adjacent perpendicular face near edges."""
        bbox_min = self.mesh.bounds[0]
        bbox_max = self.mesh.bounds[1]

        best = None
        best_dist = float('inf')

        for axis in range(3):
            if abs(old_normal[axis]) > 0.7:
                continue

            agent_coord = agent_pos[axis]
            move_comp = world_dir[axis]

            for boundary, sign_threshold in [
                (bbox_max[axis], 0.15),
                (bbox_min[axis], -0.15),
            ]:
                dist_to_boundary = abs(agent_coord - boundary)
                moving_toward = (
                    (boundary == bbox_max[axis] and move_comp > sign_threshold)
                    or (boundary == bbox_min[axis]
                        and move_comp < -abs(sign_threshold))
                )

                if dist_to_boundary < step_size * 2.5 and moving_toward:
                    probe = agent_pos.copy()
                    offset = 1.0 if boundary == bbox_max[axis] else -1.0
                    probe[axis] = boundary + offset

                    cl, d, f = self.mesh.nearest.on_surface([probe])
                    n_probe = self.mesh.face_normals[f[0]].copy()
                    n_probe /= np.linalg.norm(n_probe) + 1e-12

                    dot_probe_old = float(np.dot(n_probe, old_normal))
                    normals_different = (
                        abs(dot_probe_old) < 0.5
                        and dot_probe_old > -0.3
                    )

                    face_near_boundary = any(
                        abs(cl[0][ax] - bbox_max[ax]) < step_size
                        or abs(cl[0][ax] - bbox_min[ax]) < step_size
                        for ax in range(3) if abs(old_normal[ax]) < 0.7
                    )

                    if (
                        normals_different
                        and d[0] < step_size * 3.0
                        and face_near_boundary
                        and dist_to_boundary < best_dist
                    ):
                        agent_to = agent_pos - cl[0]
                        if np.dot(n_probe, agent_to) < 0:
                            n_probe = -n_probe

                        best_dist = dist_to_boundary
                        best = {"point": cl[0], "normal": n_probe}

        return best

    def _try_intermediate_edge(self, old_pos, old_normal, world_dir,
                               step_size, is_from_horiz):
        """Try edge traversal via intermediate half-step."""
        locs, _, _ = self.mesh.ray.intersects_location(
            ray_origins=[old_pos], ray_directions=[world_dir]
        )
        if len(locs) > 0:
            if np.min(np.linalg.norm(locs - old_pos, axis=1)) < step_size * 0.5:
                return None

        half = old_pos + world_dir * step_size * 0.5
        cl_h, d_h, f_h = self.mesh.nearest.on_surface([half])
        n_h = self.mesh.face_normals[f_h[0]].copy()
        n_h /= np.linalg.norm(n_h) + 1e-12

        if np.dot(n_h, old_normal) < 0:
            if not is_from_horiz:
                n_h = -n_h

        if np.dot(n_h, old_normal) <= -0.1 or d_h[0] >= step_size * 2.0:
            return None

        inter = cl_h[0] + n_h * 2.0
        full = inter + world_dir * step_size * 0.5
        cl_f, d_f, f_f = self.mesh.nearest.on_surface([full])
        n_f = self.mesh.face_normals[f_f[0]].copy()
        n_f /= np.linalg.norm(n_f) + 1e-12

        if np.dot(n_f, n_h) < 0:
            n_f = -n_f

        if np.dot(n_f, n_h) <= -0.1 or d_f[0] >= step_size * 2.0:
            return None

        new_pos = cl_f[0] + n_f * 2.0

        if self._check_through_wall(old_pos, new_pos):
            return None

        # Side consistency: wall → horizontal
        new_is_h = self._is_horizontal(n_f)
        if not is_from_horiz and new_is_h:
            old_n_h = old_normal.copy()
            old_n_h[self.height_axis] = 0.0
            old_rad = old_pos - self._mesh_centroid
            old_rad[self.height_axis] = 0.0

            if (
                np.linalg.norm(old_n_h) > 0.3
                and np.linalg.norm(old_rad) > 1e-8
            ):
                was_inner = float(np.dot(old_n_h, old_rad)) < 0
                bottom_outer = (
                    n_f[self.height_axis] * self.up_sign < 0
                )

                if was_inner and bottom_outer:
                    probe = cl_f[0] + old_normal * 5.0
                    cl_fb, _, f_fb = self.mesh.nearest.on_surface([probe])
                    n_fb = self.mesh.face_normals[f_fb[0]].copy()
                    n_fb /= np.linalg.norm(n_fb) + 1e-12

                    if (
                        self._is_horizontal(n_fb)
                        and n_fb[self.height_axis] * self.up_sign > 0
                    ):
                        return {
                            "position": cl_fb[0] + n_fb * 2.0,
                            "normal": n_fb,
                            "edge_traversed": True,
                            "valid": True,
                        }
                    return None

        return {
            "position": new_pos,
            "normal": n_f,
            "edge_traversed": True,
            "valid": True,
        }

    # ═══════════════════════════════════════════════════
    # Validate snap
    # ═══════════════════════════════════════════════════
    
    def _validate_snap_old(self, old_pos, old_normal, world_dir, snap, step_size):
        """Validate snap doesn't pass through walls."""
        if not snap["valid"]:
            return snap

        if snap.get("edge_traversed", False):
            return snap

        new_pos = snap["position"]

        # Hollow-flip check
        if self._is_hollow and self.mesh.is_watertight:
            inside_old = bool(self.mesh.contains([old_pos])[0])
            inside_new = bool(self.mesh.contains([new_pos])[0])
            if inside_old != inside_new:
                snap["valid"] = False
                return snap

        # Ray-bundle segment intersection
        if self._check_through_wall_bundle(
            old_pos, new_pos, old_normal, eps=0.30, delta=0.40
        ):
            # Same-side fallback
            probe = old_pos + world_dir * step_size + old_normal * 3.0
            cl, d, f = self.mesh.nearest.on_surface([probe])
            n_fb = self.mesh.face_normals[f[0]].copy()
            n_fb /= np.linalg.norm(n_fb) + 1e-12

            if np.dot(n_fb, old_normal) < 0:
                n_fb = -n_fb

            fallback_pos = cl[0] + n_fb * 2.0

            if (
                not self._check_through_wall_bundle(
                    old_pos, fallback_pos, old_normal, eps=0.30, delta=0.40
                )
                and np.dot(n_fb, old_normal) > -0.1
                and d[0] < step_size * 3.0
            ):
                snap["position"] = fallback_pos
                snap["normal"] = n_fb
            else:
                snap["valid"] = False

        return snap

    def _validate_snap(self, old_pos, old_normal, world_dir, snap, step_size):
        if not snap["valid"]:
            return snap

        if snap.get("edge_traversed", False):
            return snap

        new_pos = snap["position"]
        
        # ═══ NEW: Skip through-wall for small moves on curved surfaces ═══
        # Tessellation artifacts on cylinders/spheres cause false positives
        # in ray-bundle check. Safe to skip when move is small and normals
        # are not opposite (not a real through-wall jump).
        move_dist = float(np.linalg.norm(new_pos - old_pos))
        if move_dist < step_size * 2.5:
            dot_normals = float(np.dot(snap["normal"], old_normal))
            if dot_normals > -0.3:
                return snap

        # Hollow-flip check (unchanged)
        if self._is_hollow and self.mesh.is_watertight:
            inside_old = bool(self.mesh.contains([old_pos])[0])
            inside_new = bool(self.mesh.contains([new_pos])[0])
            if inside_old != inside_new:
                snap["valid"] = False
                return snap

        # Ray-bundle segment intersection
        if self._check_through_wall_bundle(
            old_pos, new_pos, old_normal, eps=0.30, delta=0.40
        ):
            # Same-side fallback
            probe = old_pos + world_dir * step_size + old_normal * 3.0
            cl, d, f = self.mesh.nearest.on_surface([probe])
            n_fb = self.mesh.face_normals[f[0]].copy()
            n_fb /= np.linalg.norm(n_fb) + 1e-12

            if np.dot(n_fb, old_normal) < 0:
                n_fb = -n_fb

            fallback_pos = cl[0] + n_fb * 2.0

            if (
                not self._check_through_wall_bundle(
                    old_pos, fallback_pos, old_normal, eps=0.30, delta=0.40
                )
                and np.dot(n_fb, old_normal) > -0.1
                and d[0] < step_size * 3.0
            ):
                snap["position"] = fallback_pos
                snap["normal"] = n_fb
            else:
                snap["valid"] = False

        return snap

    # ═══════════════════════════════════════════════════
    # Main snap target finder
    # ═══════════════════════════════════════════════════

    def _find_snap_target(self, old_pos, old_normal, world_dir, step_size,
                          pos_after_move, curvature_k1, goal_pos):
        """Find the best surface point to snap to.

        This is the core method — 1:1 port from LightweightEnv._find_snap_target
        with self.agent_pos replaced by pos_after_move and
        self._current_goal replaced by goal_pos parameter.
        """
        wall_side_debug = ""
        w2h_str = ""
        stall_debug = ""

        closest, dist, face_id = self.mesh.nearest.on_surface(
            [pos_after_move]
        )

        if dist[0] > 15.0:
            return None

        hit_n = self.mesh.face_normals[face_id[0]].copy()
        hit_n /= np.linalg.norm(hit_n) + 1e-12

        is_from_horiz = self._is_horizontal(old_normal, curvature_k1)

        # Curvature at snap point
        snap_k1 = self._get_face_k1(face_id[0])
        is_new_horiz = self._is_horizontal(hit_n, snap_k1)

        hit_n = self._align_normal(hit_n, old_normal, is_from_horiz)

        can_transition = self._can_transition(
            hit_n, old_normal, is_from_horiz, is_new_horiz
        )

        edge_traversed = False

        # Detect being near rim/open edge
        near_rim = False
        try:
            h = self.height_axis
            rim_h = self.open_edge_height
            rim_tol = 4.0
            near_rim = abs(float(old_pos[h] - rim_h)) <= rim_tol
        except Exception:
            near_rim = False

        # Rim → wall as edge traversal
        if can_transition and is_from_horiz and (not is_new_horiz) and near_rim:
            edge_traversed = True

        # Edge transition: opposite-facing horizontal surfaces
        if (
            not can_transition
            and is_from_horiz
            and is_new_horiz
            and float(np.dot(hit_n, old_normal)) < -0.5
            and dist[0] < step_size * 2.0
        ):
            candidate_pos = closest[0] + hit_n * 2.0
            if not self._check_through_wall(old_pos, candidate_pos):
                can_transition = True
                edge_traversed = True

        # Wall-to-wall edge probe
        if (
            can_transition
            and not is_from_horiz
            and not is_new_horiz
        ):
            edge_result = self._probe_for_edge(
                old_normal, world_dir, closest[0], step_size,
                agent_pos=pos_after_move,
            )
            if edge_result is not None:
                closest = [edge_result["point"]]
                hit_n = edge_result["normal"]
                edge_traversed = True

        # Wall → horizontal transition
        if (
            not can_transition
            and not is_from_horiz
            and is_new_horiz
            and dist[0] < step_size * 2.0
        ):
            vert = abs(float(np.dot(world_dir, self.up_direction)))
            if vert > 0.2:
                can_transition = True
                edge_traversed = True

        if not can_transition:
            edge_result = self._try_intermediate_edge(
                old_pos, old_normal, world_dir, step_size, is_from_horiz
            )
            if edge_result is not None:
                edge_result["wall_side_debug"] = wall_side_debug
                return edge_result
            result = {
                "position": old_pos,
                "normal": old_normal,
                "valid": False,
                "wall_side_debug": wall_side_debug,
            }
            return result

        # ═══ Correct side for hollow objects ═══
        if is_from_horiz and not is_new_horiz:
            if goal_pos is not None:
                hit_n_h = hit_n.copy()
                hit_n_h[self.height_axis] = 0.0
                hn_len = np.linalg.norm(hit_n_h)

                if hn_len > 1e-8:
                    old_h = old_pos[self.height_axis]
                    bmin_h = self.mesh.bounds[0][self.height_axis]
                    bmax_h = self.mesh.bounds[1][self.height_axis]

                    from_rim = abs(old_h - bmax_h) < 5.0
                    from_bottom = abs(old_h - bmin_h) < 5.0

                    snap_radial = closest[0] - self._mesh_centroid
                    snap_radial[self.height_axis] = 0.0
                    sr_len = float(np.linalg.norm(snap_radial))

                    need_flip = False
                    nf_info = "none"
                    gr_len = 0.0

                    if from_bottom:
                        from_inner_bottom = (
                            old_normal[self.height_axis]
                            * self.up_sign > 0
                        )
                        if sr_len > 1e-8:
                            normal_is_outward = (
                                float(np.dot(
                                    hit_n_h / hn_len,
                                    snap_radial / sr_len,
                                )) > 0
                            )
                            if from_inner_bottom:
                                need_flip = normal_is_outward
                            else:
                                need_flip = not normal_is_outward
                        nf_info = (
                            f"bot|ib={int(from_inner_bottom)}"
                            f"|nio={int(normal_is_outward if sr_len > 1e-8 else -1)}"
                        )

                    elif from_rim:
                        agent_radial = old_pos - self._mesh_centroid
                        agent_radial[self.height_axis] = 0.0
                        ar_len = float(np.linalg.norm(agent_radial))

                        if sr_len > 1e-8 and ar_len > 1e-8:
                            normal_is_outward = (
                                float(np.dot(
                                    hit_n_h / hn_len,
                                    snap_radial / sr_len,
                                )) > 0
                            )

                            radial_dir = agent_radial / ar_len

                            probe_out = old_pos.copy()
                            probe_out += radial_dir * 5.0
                            cl_out, _, _ = self.mesh.nearest.on_surface(
                                [probe_out]
                            )
                            out_radial = cl_out[0] - self._mesh_centroid
                            out_radial[self.height_axis] = 0.0
                            outer_radius = float(np.linalg.norm(out_radial))

                            probe_in = old_pos.copy()
                            probe_in -= radial_dir * 5.0
                            cl_in, _, _ = self.mesh.nearest.on_surface(
                                [probe_in]
                            )
                            in_radial = cl_in[0] - self._mesh_centroid
                            in_radial[self.height_axis] = 0.0
                            inner_radius = float(np.linalg.norm(in_radial))

                            wall_midline = (
                                (outer_radius + inner_radius) / 2.0
                            )
                            agent_on_inner_edge = ar_len < wall_midline

                            goal_radial = goal_pos - self._mesh_centroid
                            goal_radial[self.height_axis] = 0.0
                            gr_len = float(np.linalg.norm(goal_radial))

                            if agent_on_inner_edge:
                                need_flip = not normal_is_outward
                            else:
                                need_flip = normal_is_outward

                            nf_info = (
                                f"rim|ar={ar_len:.1f}"
                                f"|sr={sr_len:.1f}"
                                f"|or={outer_radius:.1f}"
                                f"|ir={inner_radius:.1f}"
                                f"|mid={wall_midline:.1f}"
                                f"|inner={int(agent_on_inner_edge)}"
                                f"|nio={int(normal_is_outward)}"
                                f"|flip={int(need_flip)}"
                            )
                        else:
                            nf_info = (
                                f"rim|skip"
                                f"|sr={sr_len:.1f}"
                                f"|ar={ar_len:.1f}"
                            )

                    gdc_str = f"|gdc={gr_len:.1f}" if from_rim else ""
                    wall_side_debug = (
                        f"nf={int(need_flip)}"
                        f"|{nf_info}"
                        f"|sdc={sr_len:.1f}"
                        f"{gdc_str}"
                    )

                    if need_flip:
                        opp_pos = closest[0] - hit_n * 5.0
                        cl_opp, d_opp, f_opp = (
                            self.mesh.nearest.on_surface([opp_pos])
                        )
                        n_opp = self.mesh.face_normals[f_opp[0]].copy()
                        n_opp /= np.linalg.norm(n_opp) + 1e-12

                        if not self._is_horizontal(n_opp):
                            n_opp_h = n_opp.copy()
                            n_opp_h[self.height_axis] = 0.0
                            nol = np.linalg.norm(n_opp_h)
                            if nol > 1e-8:
                                opp_r = cl_opp[0] - self._mesh_centroid
                                opp_r[self.height_axis] = 0.0
                                opp_sr = float(np.linalg.norm(opp_r))
                                if opp_sr > 1e-8:
                                    opp_outward = (
                                        float(np.dot(
                                            n_opp_h / nol,
                                            opp_r / opp_sr,
                                        )) > 0
                                    )
                                    if from_bottom:
                                        if from_inner_bottom:
                                            ok = not opp_outward
                                        else:
                                            ok = opp_outward
                                    else:
                                        if agent_on_inner_edge:
                                            ok = opp_outward
                                        else:
                                            ok = not opp_outward
                                    if ok:
                                        hit_n = n_opp
                                        closest = cl_opp
                else:
                    wall_side_debug = "hn0"
            else:
                wall_side_debug = "nogoal"

        # Recompute is_new_horiz after edge traversal
        is_new_horiz = self._is_horizontal(hit_n)

        # ═══ Side consistency: wall → horizontal ═══
        if not is_from_horiz and is_new_horiz:
            snap_h = closest[0][self.height_axis]
            bmin_h = self.mesh.bounds[0][self.height_axis]
            bmax_h = self.mesh.bounds[1][self.height_axis]

            rim_tol = 4.0
            near_rim_new = abs(
                float(snap_h - self.open_edge_height)
            ) <= rim_tol

            if self._is_hollow and near_rim_new:
                edge_traversed = True
                wrim_str = "|wrim=1"
            else:
                wrim_str = ""

            old_n_h = old_normal.copy()
            old_n_h[self.height_axis] = 0.0
            old_radial = old_pos - self._mesh_centroid
            old_radial[self.height_axis] = 0.0

            # Debug: wall → horizontal snap info
            try:
                snap_h_val = float(closest[0][self.height_axis])
                bmin_h_val = float(self.mesh.bounds[0][self.height_axis])
                bmax_h_val = float(self.mesh.bounds[1][self.height_axis])
                bottom_h = bmin_h_val if self.up_sign > 0 else bmax_h_val
                rim_h = float(self.open_edge_height)
                near_bottom = abs(snap_h_val - bottom_h) < 5.0
                du = float(np.dot(world_dir, self.up_direction))
                w2h_str = (
                    f"|w2h=1"
                    f"{wrim_str}"
                    f"|nb={int(near_bottom)}"
                    f"|du={du:.3f}"
                    f"|sh={snap_h_val:.1f}"
                    f"|bh={bottom_h:.1f}"
                    f"|rh={rim_h:.1f}"
                    f"|sdist={float(dist[0]):.2f}"
                )
            except Exception:
                w2h_str = "|w2h=1|err=1"

            wall_side_debug = f"{wall_side_debug}{w2h_str}"

            if (
                np.linalg.norm(old_n_h) > 0.3
                and np.linalg.norm(old_radial) > 1e-8
            ):
                was_inner = float(np.dot(old_n_h, old_radial)) < 0
                snap_near_bbox_min = abs(snap_h - bmin_h) < 3.0
                is_outer_bottom = snap_near_bbox_min and was_inner

                if is_outer_bottom:
                    probe = closest[0] + self.up_direction * 5.0
                    cl_fb, d_fb, f_fb = (
                        self.mesh.nearest.on_surface([probe])
                    )
                    n_fb = self.mesh.face_normals[f_fb[0]].copy()
                    n_fb /= np.linalg.norm(n_fb) + 1e-12

                    fb_z = cl_fb[0][self.height_axis]
                    is_above_outer = (
                        (fb_z - bmin_h) * self.up_sign > 1.0
                    )

                    if self._is_horizontal(n_fb) and is_above_outer:
                        agent_to_fb = old_pos - cl_fb[0]
                        if np.dot(n_fb, agent_to_fb) < 0:
                            n_fb = -n_fb
                        hit_n = n_fb
                        closest = cl_fb
                    else:
                        return {
                            "position": old_pos,
                            "normal": old_normal,
                            "valid": False,
                            "wall_side_debug": wall_side_debug,
                        }

        # ═══ Side consistency: wall → wall ═══
        if not is_from_horiz and not is_new_horiz:
            dot_normals = float(np.dot(old_normal, hit_n))
            if dot_normals < -0.5:
                return {
                    "position": old_pos,
                    "normal": old_normal,
                    "valid": False,
                    "wall_side_debug": wall_side_debug,
                }

        # ═══ Edge stall detection ═══
        if (
            can_transition
            and is_from_horiz
            and float(np.dot(hit_n, old_normal)) > 0.8
        ):
            probe_away = pos_after_move - old_normal * step_size
            cl_away, d_away, f_away = self.mesh.nearest.on_surface(
                [probe_away]
            )
            n_away = self.mesh.face_normals[f_away[0]].copy()
            n_away /= np.linalg.norm(n_away) + 1e-12
            dot_away = float(np.dot(n_away, old_normal))

            stall_debug = (
                f"probe={[round(x, 1) for x in probe_away.tolist()]}"
                f"|cl={[round(x, 1) for x in cl_away[0].tolist()]}"
                f"|na={[round(x, 3) for x in n_away.tolist()]}"
                f"|da={dot_away:.3f}"
                f"|dist={d_away[0]:.2f}"
            )

            if (
                dot_away < 0.5
                and dot_away > -0.3   # ← NEW: reject opposite normals
                and d_away[0] < step_size * 3.0
            ):
                candidate_pos = cl_away[0] + n_away * 2.0
                tw = self._check_through_wall(old_pos, candidate_pos)
                stall_debug += (
                    f"|tw={int(tw)}"
                    f"|cand={[round(x, 1) for x in candidate_pos.tolist()]}"
                )

                if not tw:
                    final_pos = cl_away[0] + n_away * 2.0

                    stall_debug += (
                        f"|ACCEPT"
                        f"|fn={[round(x, 3) for x in n_away.tolist()]}"
                        f"|fp={[round(x, 1) for x in final_pos.tolist()]}"
                    )

                    wall_side_debug = (
                        f"PRE|fh={int(is_from_horiz)}"
                        f"|nh={int(is_new_horiz)}"
                        f"|hn={[round(x, 2) for x in hit_n.tolist()]}"
                        f"|edge={int(edge_traversed)}"
                        f"|stall={stall_debug}"
                        f"{w2h_str}"
                    )

                    return {
                        "position": final_pos,
                        "normal": n_away,
                        "edge_traversed": True,
                        "valid": True,
                        "wall_side_debug": wall_side_debug,
                    }

        wall_side_debug = (
            f"PRE|fh={int(is_from_horiz)}"
            f"|nh={int(is_new_horiz)}"
            f"|hn={[round(x, 2) for x in hit_n.tolist()]}"
            f"|edge={int(edge_traversed)}"
            f"|stall={stall_debug}"
            f"{w2h_str}"
        )

        new_pos = closest[0] + hit_n * 2.0

        return {
            "position": new_pos,
            "normal": hit_n,
            "edge_traversed": edge_traversed,
            "valid": True,
            "wall_side_debug": wall_side_debug,
        }
