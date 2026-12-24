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

"""HNSW-based State Store for Q-Learning.

Universal Q-value store using Hierarchical Navigable Small World
graphs for fast KNN lookup and Gaussian kernel interpolation.

Used by both drone and surface controllers.
Environment-specific details (state indices, feature weights)
are configured via config dict, not hardcoded.
"""

import logging
import pathlib
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional

import hnswlib
import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Default config (environment-agnostic)
# ══════════════════════════════════════════════════════════

HNSW_DEFAULT_CONFIG = {
    "state_dim": 28,
    "num_actions": 18,
    "max_points": 500_000,
    "k_neighbors": 7,
    "sigma": 1.0,
    "insert_threshold": 0.50,
    "evict_fraction": 0.1,
    "adaptive_sigma": True,
    "auto_calibrate": True,
    "calibration_percentile": 25,
    "min_calibration_samples": 200,
    "min_weight_threshold": 0.01,
    "td_error_clip": 0.0,
    "norm_warmup_steps": 50_000,
    "norm_min_std": 1e-4,
    "rebuild_on_freeze": True,
    # Index of phase/context feature in state vector.
    # Used only for diagnostic tagging (on_object / flight_phase).
    # Set to None to disable.
    "phase_state_index": None,
    "phase_threshold": 0.5,
}


@dataclass
class StatePoint:
    """Single point in state space with associated Q-values.

    Attributes:
        raw_state: Original unnormalized state for index rebuild.
        norm_state: Normalized state stored in HNSW index.
        q_values: Q-values for each discrete action.
        visit_count: How many times this point was accessed/updated.
        last_step: Global step when this point was last touched.
        phase_tag: Optional integer tag from state vector
            (e.g. on_object for surface, flight_phase for drone).
            Used for diagnostics only, not for Q-learning logic.
    """
    raw_state: np.ndarray
    norm_state: np.ndarray
    q_values: np.ndarray
    visit_count: int = 0
    last_step: int = 0
    phase_tag: int = 0


class HNSWStateStore:
    """Q-value store using HNSW index for nearest neighbor lookup.

    Key properties:
        - Linear memory growth (only visited states stored)
        - Smooth Q-function (kernel interpolation)
        - Local generalization (similar states share Q-values)

    Environment-agnostic: all environment-specific details
    (state dimensions, feature weights, phase indices) are
    configured via the config dict.

    Args:
        config: Configuration dict. See HNSW_DEFAULT_CONFIG for keys.
        name: Human-readable name for logging.
    """

    def __init__(
        self,
        config: Optional[Dict] = None,
        name: str = "unnamed",
    ):
        self.config = {**HNSW_DEFAULT_CONFIG, **(config or {})}
        self.name = name
        self.state_dim = self.config["state_dim"]
        self.num_actions = self.config["num_actions"]
        self.max_points = self.config["max_points"]
        self.k_neighbors = self.config["k_neighbors"]
        self.sigma = self.config["sigma"]
        self.insert_threshold = self.config["insert_threshold"]
        self.evict_fraction = self.config["evict_fraction"]
        self.adaptive_sigma = self.config["adaptive_sigma"]
        self.auto_calibrate = self.config["auto_calibrate"]
        self.calibration_percentile = self.config["calibration_percentile"]
        self.min_calibration_samples = self.config["min_calibration_samples"]
        self.min_weight_threshold = self.config["min_weight_threshold"]
        self.td_error_clip = float(
            self.config.get("td_error_clip", 0.0) or 0.0
        )

        # Phase tagging (diagnostic only)
        self._phase_state_index: Optional[int] = self.config.get(
            "phase_state_index", None
        )
        self._phase_threshold: float = self.config.get(
            "phase_threshold", 0.5
        )

        # HNSW index
        self.norm_warmup_steps = int(
            self.config.get("norm_warmup_steps", 5000)
        )
        self.norm_min_std = float(
            self.config.get("norm_min_std", 1e-4)
        )
        self.rebuild_on_freeze = bool(
            self.config.get("rebuild_on_freeze", True)
        )
        self._norm_frozen = False
        self._freeze_done = False

        self._init_index()

        # Point storage
        self.points: Dict[int, StatePoint] = {}
        self.next_id: int = 0
        self.global_step: int = 0
        self._updates_existing_count: int = 0
        self._insert_count: int = 0
        self._deleted_count: int = 0
        self._rebuild_threshold: float = 0.3

        # Running normalization
        self._state_mean = np.zeros(self.state_dim)
        self._state_std = np.ones(self.state_dim)
        self._state_buffer: deque = deque(
            maxlen=max(self.norm_warmup_steps, 5000)
        )
        self._norm_update_interval: int = max(self.norm_warmup_steps * 0.01, 1)
        self._norm_min_samples: int = self._norm_update_interval

        # Feature weights
        self._feature_weights = np.ones(self.state_dim)
        feature_weights_config = self.config.get(
            "feature_weights", None
        )
        if feature_weights_config is not None:
            for idx, weight in feature_weights_config.items():
                self._feature_weights[int(idx)] = float(weight)

        # Calibration
        self._nn_distances: deque = deque(maxlen=2000)
        self._is_calibrated = False
        self._calibration_interval = 500

    # ══════════════════════════════════════════════════════════
    # PHASE TAGGING (diagnostic only)
    # ══════════════════════════════════════════════════════════

    def _extract_phase_tag(self, raw_state: np.ndarray) -> int:
        """Extract phase tag from state vector for diagnostics.

        Configured via phase_state_index in config:
        - Surface: index=11 (on_object)
        - Drone: index=14 (flight_phase)
        - None: always returns 0

        Returns:
            Integer phase tag (0 or 1).
        """
        if self._phase_state_index is None:
            return 0
        if len(raw_state) <= self._phase_state_index:
            return 0
        return int(
            raw_state[self._phase_state_index] > self._phase_threshold
        )

    # ══════════════════════════════════════════════════════════
    # NORMALIZATION
    # ══════════════════════════════════════════════════════════

    def _update_normalization(self, state: np.ndarray):
        self._state_buffer.append(state.copy())

        if self._norm_frozen:
            return

        n = len(self._state_buffer)
        if n < self._norm_min_samples:
            return
        if n % self._norm_update_interval != 0:
            return

        buf = np.array(self._state_buffer)
        self._state_mean = buf.mean(axis=0)
        self._state_std = np.maximum(
            buf.std(axis=0), self.norm_min_std
        )

        if (not self._freeze_done) and n >= self.norm_warmup_steps:
            self._norm_frozen = True
            self._freeze_done = True
            logger.info(
                "Normalization frozen on %d samples for %s",
                n, self.name,
            )
            if self.rebuild_on_freeze and self.next_id > 0:
                self._rebuild_index_with_renorm()

    def _normalize(self, state: np.ndarray) -> np.ndarray:
        """Normalize and apply feature weights for HNSW distance."""
        normalized = (
            (state - self._state_mean) / (self._state_std + 1e-8)
        )
        normalized *= self._feature_weights
        return normalized

    def _rebuild_index_with_renorm(self):
        """Rebuild HNSW index after normalization change."""
        logger.info(
            "Rebuilding HNSW index with re-normalization: "
            "points=%d for %s",
            len(self.points), self.name,
        )
        if len(self.points) > self.max_points:
            self.max_points = len(self.points) + 1000
        self._init_index()
        self._deleted_count = 0

        if not self.points:
            return

        ids = np.array(list(self.points.keys()), dtype=np.int64)
        data = np.vstack([
            self._normalize(self.points[i].raw_state) for i in ids
        ])

        for j, pid in enumerate(ids):
            self.points[int(pid)].norm_state = data[j].copy()

        self._index.add_items(data, ids)
        logger.info(
            "Rebuild with re-normalization done for %s", self.name
        )

    # ══════════════════════════════════════════════════════════
    # CALIBRATION
    # ══════════════════════════════════════════════════════════

    def _record_distance(self, nearest_distance_sq: float):
        self._nn_distances.append(
            np.sqrt(max(nearest_distance_sq, 0))
        )

    def _maybe_recalibrate(self):
        if not self.auto_calibrate:
            return
        n = len(self._nn_distances)
        if n < self.min_calibration_samples:
            return
        if n % self._calibration_interval != 0:
            return

        distances = np.array(self._nn_distances)
        new_threshold = np.percentile(
            distances, self.calibration_percentile
        )
        new_threshold = np.clip(new_threshold, 0.01, 5.0)

        old_threshold = self.insert_threshold
        self.insert_threshold = new_threshold

        if (
            not self._is_calibrated
            or abs(new_threshold - old_threshold) > 0.01
        ):
            logger.info(
                "Insert threshold %s: %.4f → %.4f "
                "(from %d samples, median=%.4f)",
                self.name, old_threshold, new_threshold,
                n, float(np.median(distances)),
            )
        self._is_calibrated = True

    # ══════════════════════════════════════════════════════════
    # INDEX MANAGEMENT
    # ══════════════════════════════════════════════════════════

    def _init_index(self):
        self._index = hnswlib.Index(
            space="l2", dim=self.state_dim
        )
        self._index.init_index(
            max_elements=self.max_points,
            ef_construction=200,
            M=16,
            allow_replace_deleted=True,
        )
        self._index.set_ef(50)

    # ══════════════════════════════════════════════════════════
    # GET Q-VALUES
    # ══════════════════════════════════════════════════════════

    def get_q_values_with_confidence(
        self, state: np.ndarray,
    ) -> tuple:
        """Get Q-values and confidence via KNN interpolation.

        Returns:
            (q_values, confidence_info) where confidence_info contains:
            - proximity: fraction of max kernel weight
            - experience: weighted visit count
            - consistency: neighbor agreement on best action
            - top2_spread: gap between best and 2nd-best Q
            - overall: t2s gated by proximity
        """
        empty_confidence = {
            "proximity": 0.0,
            "experience": 0.0,
            "consistency": 0.0,
            "top2_spread": 0.0,
            "overall": 0.0,
            "v_mean": 0.0,
            "v_max": 0.0,
            "v_spread": 0.0,
        }

        if self.next_id == 0:
            return np.zeros(self.num_actions), empty_confidence

        norm_state = self._normalize(state)
        k = min(self.k_neighbors, self.next_id)

        labels, distances = self._index.knn_query(
            norm_state.reshape(1, -1), k=k
        )
        labels = labels[0]
        distances = distances[0]

        # ═══ Exact match ═══
        if (
            distances[0] < self.insert_threshold ** 2
            and labels[0] in self.points
        ):
            point = self.points[labels[0]]
            point.visit_count += 1
            point.last_step = self.global_step

            visit_conf = min(point.visit_count / 10.0, 1.0)

            q = point.q_values
            valid_q = q[q > -1e8]
            if len(valid_q) >= 2:
                sorted_q = np.sort(valid_q)[::-1]
                t2s = float(sorted_q[0] - sorted_q[1])
            else:
                t2s = 0.0

            t2s_norm = float(np.clip(t2s / 1.0, 0.0, 1.0))
            overall = float(np.clip(t2s_norm, 0.0, 0.95))

            return point.q_values.copy(), {
                "proximity": 1.0,
                "experience": visit_conf,
                "consistency": 1.0,
                "top2_spread": t2s,
                "overall": overall,
                "v_mean": float(np.mean(q)),
                "v_max": float(np.max(q)),
                "v_spread": float(np.max(q) - np.min(q)),
            }

        # ═══ Kernel weights ═══
        sigma = self._get_sigma(distances)
        weights = self._gaussian_kernel(distances, sigma)
        weight_sum = weights.sum()

        if weight_sum < self.min_weight_threshold:
            return np.zeros(self.num_actions), empty_confidence

        # ═══ Confidence components ═══
        proximity = float(min(weight_sum / k, 1.0))

        visit_counts = np.array([
            self.points[l].visit_count if l in self.points else 0
            for l in labels
        ], dtype=float)
        weighted_visits = float(
            np.sum(weights * visit_counts) / weight_sum
        )
        experience = float(min(weighted_visits / 10.0, 1.0))

        neighbor_best_actions = [
            int(np.argmax(self.points[l].q_values))
            for l in labels
            if l in self.points
        ]
        if not neighbor_best_actions:
            return np.zeros(self.num_actions), empty_confidence

        from collections import Counter
        action_counts = Counter(neighbor_best_actions)
        most_common_count = action_counts.most_common(1)[0][1]
        consistency = float(
            most_common_count / len(neighbor_best_actions)
        )

        valid_steps = [
            self.points[l].last_step for l in labels
            if l in self.points
        ]
        max_last_step = (
            float(max(valid_steps)) if valid_steps else 0.0
        )
        age = self.global_step - max_last_step
        window = max(self.global_step * 0.15, 1000.0)
        recency = float(max(1.0 - age / window, 0.0))

        # ═══ Q-value interpolation ═══
        weights /= weight_sum
        q_values = np.zeros(self.num_actions)
        for i, label in enumerate(labels):
            if label in self.points:
                q_values += weights[i] * self.points[label].q_values

        valid_q = q_values[q_values > -1e8]
        if len(valid_q) >= 2:
            sorted_q = np.sort(valid_q)[::-1]
            t2s = float(sorted_q[0] - sorted_q[1])
        else:
            t2s = 0.0

        t2s_norm = float(np.clip(t2s / 1.0, 0.0, 1.0))
        prox_gate = float(np.clip(proximity / 0.3, 0.0, 1.0))
        overall = float(np.clip(t2s_norm * prox_gate, 0.0, 0.95))

        return q_values, {
            "proximity": proximity,
            "experience": experience,
            "consistency": consistency,
            "recency": recency,
            "top2_spread": t2s,
            "overall": overall,
            "v_mean": float(np.mean(q_values)),
            "v_max": float(np.max(q_values)),
            "v_spread": float(np.max(q_values) - np.min(q_values)),
        }

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values via KNN interpolation (no confidence)."""
        if self.next_id == 0:
            return np.zeros(self.num_actions)

        norm_state = self._normalize(state)
        k = min(self.k_neighbors, self.next_id)

        labels, distances = self._index.knn_query(
            norm_state.reshape(1, -1), k=k
        )
        labels = labels[0]
        distances = distances[0]

        if (
            distances[0] < self.insert_threshold ** 2
            and labels[0] in self.points
        ):
            point = self.points[labels[0]]
            point.visit_count += 1
            point.last_step = self.global_step
            return point.q_values.copy()

        sigma = self._get_sigma(distances)
        weights = self._gaussian_kernel(distances, sigma)
        weight_sum = weights.sum()

        if weight_sum < self.min_weight_threshold:
            return np.zeros(self.num_actions)

        weights /= weight_sum
        q_values = np.zeros(self.num_actions)
        for i, label in enumerate(labels):
            if label in self.points:
                q_values += weights[i] * self.points[label].q_values

        return q_values

    # ══════════════════════════════════════════════════════════
    # UPDATE Q-VALUES
    # ══════════════════════════════════════════════════════════

    def update_q_value(
        self,
        state: np.ndarray,
        action: int,
        td_target: float,
        alpha: float = 0.1,
        update_q: bool = True,
        allow_insert: bool = True,
        count_visit: bool = True,
        touch_recency: bool = True,
    ):
        """Update Q(state, action) toward td_target.

        If nearby point exists: update in-place.
        If no nearby point: insert new point with interpolated init.
        """
        self.global_step += 1
        self._update_normalization(state)
        norm_state = self._normalize(state)

        if self.next_id == 0:
            if not allow_insert:
                return
            self._insert_point(
                state, norm_state, action, td_target, alpha
            )
            return

        k = min(self.k_neighbors, self.next_id)
        labels, distances = self._index.knn_query(
            norm_state.reshape(1, -1), k=k
        )
        labels = labels[0]
        distances = distances[0]

        self._record_distance(distances[0])
        self._maybe_recalibrate()

        # Find nearest valid (non-ghost) point
        nearest_valid_idx = None
        for _i in range(len(labels)):
            if labels[_i] in self.points:
                nearest_valid_idx = _i
                break

        if (
            nearest_valid_idx is not None
            and distances[nearest_valid_idx]
            < self.insert_threshold ** 2
        ):
            point = self.points[labels[nearest_valid_idx]]

            if update_q:
                q_sa = float(point.q_values[action])
                td_error = float(td_target - q_sa)

                if self.td_error_clip and self.td_error_clip > 0.0:
                    td_error = float(np.clip(
                        td_error,
                        -self.td_error_clip,
                        self.td_error_clip,
                    ))

                point.q_values[action] = q_sa + alpha * td_error
                self._updates_existing_count += 1

            if count_visit:
                point.visit_count += 1
            if touch_recency:
                point.last_step = self.global_step
        else:
            if allow_insert:
                self._insert_point(
                    state, norm_state, action, td_target, alpha
                )

    # ══════════════════════════════════════════════════════════
    # POINT INSERTION
    # ══════════════════════════════════════════════════════════

    def _insert_point(
        self,
        raw_state: np.ndarray,
        norm_state: np.ndarray,
        action: int,
        td_target: float,
        alpha: float,
    ):
        if len(self.points) >= self.max_points:
            self._evict_points()

        q_init = np.zeros(self.num_actions)
        interpolated_q = self._interpolate_q_init(norm_state)
        q_init[action] = interpolated_q[action]
        td_error = float(td_target - float(q_init[action]))

        if self.td_error_clip and self.td_error_clip > 0.0:
            td_error = float(np.clip(
                td_error,
                -self.td_error_clip,
                self.td_error_clip,
            ))

        q_init[action] = float(q_init[action]) + alpha * td_error

        point_id = self.next_id
        phase_tag = self._extract_phase_tag(raw_state)

        point = StatePoint(
            raw_state=np.array(raw_state, copy=True),
            norm_state=norm_state.copy(),
            q_values=q_init,
            visit_count=1,
            last_step=self.global_step,
            phase_tag=phase_tag,
        )

        do_replace = self._deleted_count > 0
        self._index.add_items(
            norm_state.reshape(1, -1),
            np.array([point_id]),
            replace_deleted=do_replace,
        )
        if do_replace:
            self._deleted_count -= 1

        self.points[point_id] = point
        self.next_id += 1
        self._insert_count += 1

        if self.next_id % 1000 == 0:
            logger.info(
                "HNSW store %s: %d points, step %d",
                self.name, self.next_id, self.global_step,
            )

    def _interpolate_q_init(
        self, norm_state: np.ndarray,
    ) -> np.ndarray:
        if self.next_id == 0:
            return np.zeros(self.num_actions)

        k = min(self.k_neighbors, self.next_id)
        labels, distances = self._index.knn_query(
            norm_state.reshape(1, -1), k=k
        )

        sigma = self._get_sigma(distances[0])
        weights = self._gaussian_kernel(distances[0], sigma)
        weight_sum = weights.sum()

        if weight_sum < 1e-10:
            return np.zeros(self.num_actions)

        weights /= weight_sum
        q_init = np.zeros(self.num_actions)
        for i, label in enumerate(labels[0]):
            if label in self.points:
                q_init += weights[i] * self.points[label].q_values

        return q_init

    # ══════════════════════════════════════════════════════════
    # KERNEL
    # ══════════════════════════════════════════════════════════

    def _gaussian_kernel(
        self,
        squared_distances: np.ndarray,
        sigma: float,
    ) -> np.ndarray:
        return np.exp(
            -squared_distances / (2.0 * sigma ** 2)
        )

    def _get_sigma(self, distances: np.ndarray) -> float:
        if not self.adaptive_sigma:
            return self.sigma
        actual_distances = np.sqrt(np.maximum(distances, 0))
        median_dist = np.median(actual_distances)
        adaptive = max(median_dist * 0.5, 0.1)
        return 0.7 * adaptive + 0.3 * self.sigma

    # ══════════════════════════════════════════════════════════
    # EVICTION
    # ══════════════════════════════════════════════════════════

    def _evict_points(self):
        n_active = len(self.points)
        n_evict = max(1, int(n_active * self.evict_fraction))

        logger.info(
            "HNSW eviction %s: removing %d of %d active points",
            self.name, n_evict, n_active,
        )

        scores = self._compute_eviction_scores()
        sorted_ids = sorted(scores, key=scores.get)

        for pid in sorted_ids[:n_evict]:
            self._index.mark_deleted(pid)
            del self.points[pid]
            self._deleted_count += 1

        ghost_ratio = self._deleted_count / max(self.next_id, 1)
        if ghost_ratio > self._rebuild_threshold:
            logger.info(
                "Ghost ratio %.1f%% > %.0f%%, triggering rebuild for %s",
                ghost_ratio * 100,
                self._rebuild_threshold * 100,
                self.name,
            )
            self._rebuild_from_active()
            return

        if self.next_id >= self._index.get_max_elements():
            new_max = self.next_id + max(
                1000, int(self.max_points * 0.1)
            )
            self._index.resize_index(new_max)

        logger.info(
            "HNSW eviction complete %s: %d active, %d ghosts",
            self.name, len(self.points), self._deleted_count,
        )

    def _compute_eviction_scores(self) -> Dict[int, float]:
        scores = {}
        for pid, point in self.points.items():
            age = self.global_step - point.last_step + 1
            recency = 1.0 / age
            scores[pid] = point.visit_count * recency
        return scores

    def _rebuild_from_active(self):
        surviving = dict(self.points)
        self._rebuild_index(surviving)
        logger.info(
            "HNSW full rebuild %s: %d points",
            self.name, len(self.points),
        )

    def _rebuild_index(
        self, surviving_points: Dict[int, StatePoint],
    ):
        if len(self.points) > self.max_points:
            self.max_points = len(self.points) + 1000
        self._init_index()
        self.points = {}
        self.next_id = 0
        self._deleted_count = 0

        for old_id, point in surviving_points.items():
            new_id = self.next_id
            self._index.add_items(
                point.norm_state.reshape(1, -1),
                np.array([new_id]),
            )
            self.points[new_id] = StatePoint(
                raw_state=point.raw_state.copy(),
                norm_state=point.norm_state.copy(),
                q_values=point.q_values.copy(),
                visit_count=point.visit_count,
                last_step=point.last_step,
                phase_tag=point.phase_tag,
            )
            self.next_id += 1

    # ══════════════════════════════════════════════════════════
    # DIAGNOSTICS
    # ══════════════════════════════════════════════════════════

    def get_stats(self) -> dict:
        total_updates = (
            self._updates_existing_count + self._insert_count
        )

        if not self.points:
            return {
                "num_points": 0,
                "global_step": self.global_step,
                "update_hit_rate": 0.0,
                "active_to_created_ratio": 0.0,
            }

        visit_counts = [
            p.visit_count for p in self.points.values()
        ]
        q_magnitudes = [
            np.max(np.abs(p.q_values))
            for p in self.points.values()
        ]
        q_spreads = [
            np.max(p.q_values) - np.min(p.q_values)
            for p in self.points.values()
        ]

        stats = {
            "num_points": len(self.points),
            "global_step": self.global_step,
            "updates_existing": self._updates_existing_count,
            "inserts": self._insert_count,
            "update_hit_rate": (
                self._updates_existing_count
                / max(total_updates, 1)
            ),
            "active_to_created_ratio": (
                len(self.points) / max(self.next_id, 1)
            ),
            "visits_mean": float(np.mean(visit_counts)),
            "visits_max": int(np.max(visit_counts)),
            "visits_median": float(np.median(visit_counts)),
            "q_magnitude_mean": float(np.mean(q_magnitudes)),
            "q_magnitude_max": float(np.max(q_magnitudes)),
            "q_spread_mean": float(np.mean(q_spreads)),
            "q_spread_max": float(np.max(q_spreads)),
            "insert_threshold": self.insert_threshold,
            "is_calibrated": self._is_calibrated,
            "points_per_update_ratio": (
                self.next_id / max(self.global_step, 1)
            ),
            "adaptive_sigma": self.adaptive_sigma,
        }

        if self._nn_distances:
            distances = np.array(self._nn_distances)
            stats.update({
                "nn_distance_median": float(np.median(distances)),
                "nn_distance_p10": float(
                    np.percentile(distances, 10)
                ),
                "nn_distance_p90": float(
                    np.percentile(distances, 90)
                ),
            })

        return stats

    def get_nearest_points_info(
        self,
        state: np.ndarray,
        k: Optional[int] = None,
    ) -> list:
        """Get info about nearest neighbors for debugging."""
        if self.next_id == 0:
            return []

        if k is None:
            k = self.k_neighbors
        k = min(k, self.next_id)

        norm_state = self._normalize(state)
        labels, distances = self._index.knn_query(
            norm_state.reshape(1, -1), k=k
        )
        labels = labels[0]
        distances = distances[0]

        sigma = self._get_sigma(distances)
        weights = self._gaussian_kernel(distances, sigma)
        weight_sum = weights.sum()
        if weight_sum > 1e-10:
            normalized_weights = weights / weight_sum
        else:
            normalized_weights = np.zeros_like(weights)

        result = []
        for i, label in enumerate(labels):
            if label not in self.points:
                continue
            point = self.points[label]
            result.append({
                "point_id": int(label),
                "squared_distance": float(distances[i]),
                "distance": float(
                    np.sqrt(max(distances[i], 0))
                ),
                "weight": float(normalized_weights[i]),
                "q_values": point.q_values.tolist(),
                "best_action": int(np.argmax(point.q_values)),
                "visit_count": point.visit_count,
                "last_step": point.last_step,
            })

        return result

    def get_nearest_visits(self, state: np.ndarray) -> int:
        """Get visit count of nearest neighbor."""
        if self.next_id == 0:
            return 0

        norm_state = self._normalize(state)
        labels, distances = self._index.knn_query(
            norm_state.reshape(1, -1), k=1
        )

        label = labels[0][0]
        dist_sq = distances[0][0]

        if dist_sq > (self.insert_threshold * 3.0) ** 2:
            return 0
        if label not in self.points:
            return 0
        return self.points[label].visit_count

    # ══════════════════════════════════════════════════════════
    # PERSISTENCE
    # ══════════════════════════════════════════════════════════

    def save(self, filepath: str):
        if not self.points:
            np.savez(
                filepath,
                config=np.array([
                    self.state_dim, self.num_actions,
                    self.max_points, self.k_neighbors,
                    self.global_step, self.next_id,
                ]),
                sigma=np.array([self.sigma]),
                state_mean=self._state_mean,
                state_std=self._state_std,
                feature_weights=self._feature_weights,
            )
            return

        ids = sorted(self.points.keys())
        np.savez(
            filepath,
            config=np.array([
                self.state_dim, self.num_actions,
                self.max_points, self.k_neighbors,
                self.global_step, self.next_id,
            ]),
            sigma=np.array([self.sigma]),
            state_mean=self._state_mean,
            state_std=self._state_std,
            feature_weights=self._feature_weights,
            point_ids=np.array(ids),
            norm_states=np.array([
                self.points[i].norm_state for i in ids
            ]),
            q_values=np.array([
                self.points[i].q_values for i in ids
            ]),
            visit_counts=np.array([
                self.points[i].visit_count for i in ids
            ]),
            last_steps=np.array([
                self.points[i].last_step for i in ids
            ]),
            raw_states=np.array([
                self.points[i].raw_state for i in ids
            ]),
            phase_tags=np.array([
                self.points[i].phase_tag for i in ids
            ]),
        )
        logger.info(
            "HNSW store %s saved: %d points to %s",
            self.name, len(ids), filepath,
        )

    def save_with_index(self, filepath: str):
        """Save store + native HNSW index binary."""
        if self.next_id == 0:
            logger.info(
                "No data to save HNSW %s: next_id=0", self.name
            )
            return

        base = (
            filepath[:-4] if filepath.endswith(".npz")
            else filepath
        )
        npz_path = base + ".npz"
        hnsw_path = base + ".hnsw"
        cal_path = base + ".cal.npz"

        self.save(npz_path)

        if self.next_id > 0:
            self._index.save_index(hnsw_path)
            logger.info(
                "HNSW index %s saved: %d points to %s",
                self.name, self.next_id, hnsw_path,
            )

        cal_data = {
            "insert_threshold": np.array([self.insert_threshold]),
            "is_calibrated": np.array([self._is_calibrated]),
            "deleted_count": np.array([self._deleted_count]),
        }
        if self._nn_distances:
            cal_data["nn_distances"] = np.array(self._nn_distances)
        np.savez(cal_path, **cal_data)

    @classmethod
    def load_with_index(
        cls,
        filepath: str,
        extra_cfg: dict | None = None,
        name: str = "unnamed",
    ) -> "HNSWStateStore":
        """Load store with native HNSW index (fast)."""
        base = (
            filepath[:-4] if filepath.endswith(".npz")
            else filepath
        )
        npz_path = base + ".npz"
        hnsw_path = base + ".hnsw"
        cal_path = base + ".cal.npz"

        if not pathlib.Path(hnsw_path).exists():
            logger.warning(
                "No HNSW index at %s, falling back to rebuild",
                hnsw_path,
            )
            return cls.load(npz_path, extra_cfg, name)

        data = np.load(npz_path, allow_pickle=False)
        config_arr = data["config"]

        store_cfg = {
            "state_dim": int(config_arr[0]),
            "num_actions": int(config_arr[1]),
            "max_points": int(config_arr[2]),
            "k_neighbors": int(config_arr[3]),
            "sigma": float(data["sigma"][0]),
        }
        store_cfg.update(extra_cfg or {})

        store = cls(config=store_cfg, name=name)
        store.global_step = int(config_arr[4])
        store._state_mean = data["state_mean"]
        store._state_std = data["state_std"]
        if "feature_weights" in data:
            store._feature_weights = data["feature_weights"]

        # Load HNSW index
        try:
            store._index = hnswlib.Index(
                space="l2", dim=store_cfg["state_dim"]
            )
            store._index.load_index(
                hnsw_path,
                max_elements=store_cfg["max_points"],
                allow_replace_deleted=True,
            )
            store._index.set_ef(50)
        except Exception as exc:
            logger.warning(
                "Failed to load HNSW index (%s), rebuilding", exc
            )
            return cls.load(npz_path, extra_cfg, name)

        # Load points
        if "norm_states" in data:
            store._load_points_from_data(data)

        # Load calibration
        if pathlib.Path(cal_path).exists():
            store._load_calibration(cal_path)

        logger.info(
            "HNSW store %s loaded (fast): %d points from %s",
            name, store.next_id, npz_path,
        )
        return store

    @classmethod
    def load(
        cls,
        filepath: str,
        extra_cfg: dict | None = None,
        name: str = "unnamed",
    ) -> "HNSWStateStore":
        """Load store and rebuild HNSW index from points."""
        data = np.load(filepath, allow_pickle=False)
        config_arr = data["config"]

        store_cfg = {
            "state_dim": int(config_arr[0]),
            "num_actions": int(config_arr[1]),
            "max_points": int(config_arr[2]),
            "k_neighbors": int(config_arr[3]),
            "sigma": float(data["sigma"][0]),
        }
        store_cfg.update(extra_cfg or {})

        store = cls(config=store_cfg, name=name)
        store.global_step = int(config_arr[4])
        store._state_mean = data["state_mean"]
        store._state_std = data["state_std"]
        if "feature_weights" in data:
            store._feature_weights = data["feature_weights"]

        if "norm_states" in data:
            store._load_points_from_data(data, rebuild_index=True)

        logger.info(
            "HNSW store %s loaded: %d points from %s",
            name, store.next_id, filepath,
        )
        return store

    def _load_points_from_data(
        self,
        data: dict,
        rebuild_index: bool = False,
    ):
        """Load points from npz data arrays."""
        norm_states = data["norm_states"]
        q_values_arr = data["q_values"]
        visit_counts = data["visit_counts"]
        last_steps = data["last_steps"]
        raw_states = (
            data["raw_states"]
            if "raw_states" in data
            else None
        )
        phase_tags = (
            data["phase_tags"]
            if "phase_tags" in data
            else None
        )
        point_ids = (
            data["point_ids"]
            if "point_ids" in data
            else np.arange(len(norm_states))
        )

        for i in range(len(norm_states)):
            pid = int(point_ids[i])
            rs = (
                raw_states[i]
                if raw_states is not None
                else norm_states[i].copy()
            )

            if phase_tags is not None:
                pt = int(phase_tags[i])
            else:
                pt = self._extract_phase_tag(rs)

            self.points[pid] = StatePoint(
                raw_state=rs,
                norm_state=norm_states[i],
                q_values=q_values_arr[i],
                visit_count=int(visit_counts[i]),
                last_step=int(last_steps[i]),
                phase_tag=pt,
            )

            if rebuild_index:
                self._index.add_items(
                    norm_states[i].reshape(1, -1),
                    np.array([pid], dtype=np.int64),
                )

        self.next_id = int(data["config"][5])
        self._norm_frozen = True
        self._freeze_done = True

    def _load_calibration(self, cal_path: str):
        """Load calibration state from file."""
        try:
            cal = np.load(cal_path, allow_pickle=False)
            self.insert_threshold = float(
                cal["insert_threshold"][0]
            )
            self._is_calibrated = bool(cal["is_calibrated"][0])
            if "nn_distances" in cal:
                self._nn_distances = deque(
                    cal["nn_distances"].tolist(), maxlen=2000
                )
            if "deleted_count" in cal:
                self._deleted_count = int(
                    cal["deleted_count"][0]
                )
        except Exception as exc:# В config:
# "phase_state_index": 14  (flight_phase в state[14])
            logger.warning(
                "Could not restore calibration: %s", exc
            )
