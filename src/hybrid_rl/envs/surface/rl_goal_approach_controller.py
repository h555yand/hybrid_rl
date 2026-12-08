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

"""RL Goal Approach Controller.

Receives goal_pose, uses current proprioceptive state + sensor data to choose
actions, and learns from dense reward (distance reduction to goal).
"""

import json
import logging
import os
import pathlib
from typing import Any, Dict, List, Optional, Tuple
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation as R

from .action_space import ActionSpace
from .config import DEFAULT_CONFIG
from .hnsw_state_store import HNSWStateStore
from .strategic_sac import StrategicSAC
from .experience_extractor import ExperienceExtractor

logger = logging.getLogger(__name__)


class RunningQStats:
    """Running Q-value statistics with optional sliding window.

    When window is None: classic Welford (accumulates all history).
    When window is set: sliding window mean/std that adapts to
    distribution shifts (e.g. new object in adaptive mode).

    The warmup period ensures statistics are stable before use.
    Before warmup completes, all normalization is identity.

    Args:
        warmup: Minimum samples before normalization is active.
        window: Sliding window size. None = unlimited (Welford).
    """
    def __init__(self, warmup: int = 200, window: Optional[int] = None):
        self.warmup = warmup
        self.window = window

        # Sliding window storage
        if window is not None:
            self._buffer: Optional[deque] = deque(maxlen=window)
            self._cached_mean: float = 0.0
            self._cached_std: float = 1.0
            self._cache_interval: int = max(window // 20, 100)
            self._updates_since_cache: int = 0
        else:
            self._buffer = None

        # Welford state (used when window is None,
        # also as public attributes for compatibility)
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: int = 0

    def update(self, q_values: np.ndarray):
        """Update running statistics with a new Q-value vector.

        Args:
            q_values: Q-values array [num_actions] from one query.
        """
        if self._buffer is not None:
            for q in q_values:
                self._buffer.append(float(q))
            self.count = len(self._buffer)
            self._updates_since_cache += len(q_values)

            if (
                self._updates_since_cache >= self._cache_interval
                and self.count >= self.warmup
            ):
                self._recompute_cache()
        else:
            for q in q_values:
                self.count += 1
                delta = q - self.mean
                self.mean += delta / self.count
                delta2 = q - self.mean
                self.var += (delta * delta2 - self.var) / self.count

    def _recompute_cache(self):
        """Recompute mean/std from sliding window buffer."""
        arr = np.array(self._buffer)
        self._cached_mean = float(arr.mean())
        self._cached_std = float(max(arr.std(), 1e-4))
        self.mean = self._cached_mean
        self.var = self._cached_std ** 2
        self._updates_since_cache = 0

    @property
    def std(self) -> float:
        if self._buffer is not None:
            return self._cached_std
        return max(np.sqrt(max(self.var, 0.0)), 1e-4)

    @property
    def is_warmed_up(self) -> bool:
        return self.count >= self.warmup

    def normalize_value(self, v: float) -> float:
        """Normalize a single value relative to Q distribution.

        Args:
            v: Raw value (typically V = mean of Q-values for a state).

        Returns:
            Z-score of v. Returns 0.0 if not warmed up.
        """
        if not self.is_warmed_up:
            return 0.0
        if self._buffer is not None:
            return (v - self._cached_mean) / self._cached_std
        return (v - self.mean) / self.std

    def normalize_advantage(self, advantage: np.ndarray) -> np.ndarray:
        """Normalize advantage vector by Q std.

        Args:
            advantage: Raw advantage array (Q - V).

        Returns:
            Advantage divided by std. Identity if not warmed up.
        """
        if not self.is_warmed_up:
            return advantage
        return advantage / self.std


class RLGoalApproachController:
    """Q-learning controller that moves agent toward goal pose.

    State vector (18D):
        local_pos_error  [3D]: direction to goal in agent's local frame
        rot_error        [3D]: orientation error (normalized angles)
        local_normal     [3D]: surface normal in agent's local frame
        k1               [1D]: principal curvature (max absolute)
        k2               [1D]: principal curvature (min absolute)
        on_object        [1D]: whether sensor sees object surface
        alignment        [1D]: dot(goal_direction, point_normal)
        distance         [1D]: Euclidean distance to goal
        norm_depth       [1D]: normalized depth to nearest surface
        goal_normal_local[3D]: goal surface normal in agent's local frame
    """

    def __init__(self, agent_id: str, config: Optional[Dict] = None):
        # Merge config with defaults
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.agent_id = agent_id
        # Mode
        self.mode = self.config.get("mode", "auto")
        self.eval_epsilon = self.config.get("eval_epsilon", 0.02)
        self.eval_alpha_multiplier = self.config.get("eval_alpha_multiplier", 0.1)
        self.auto_train_threshold = self.config.get("auto_train_threshold", 100)

        # Action space
        self.action_space = ActionSpace(
            agent_id=agent_id,
            surface_step=self.config["surface_step"],
            free_step=self.config["free_step"],
            rotation_step=self.config["rotation_step"],
            free_step_small=self.config.get("free_step_small", 2.0),
            rotation_step_big=self.config.get("rotation_step_big", 15.0),
            free_step_backward=self.config.get("free_step_backward", 2.0),
        )
        self.num_actions = self.action_space.NUM_ACTIONS

        # HNSW Q-store with per-store feature weights
        free_weights = self.config.get(
            "feature_weights_free", None
        )
        surface_weights = self.config.get(
            "feature_weights_surface", None
        )

        self.q_store_free = HNSWStateStore(
            config={
                **self.config,
                "feature_weights": free_weights,
            },
            name="free",
        )
        self.q_store_surface = HNSWStateStore(
            config={
                **self.config,
                "feature_weights": surface_weights,
            },
            name="surface",
        )

        bypass_weights = self.config.get(
            "feature_weights_bypass", None
        )
        self.q_store_surface_bypass = HNSWStateStore(
            config={
                **self.config,
                "feature_weights": bypass_weights,
            },
            name="surface_bypass",
        )

        # Strategic Q-stores (2 actions: stay=0, switch=1)
        strategic_detach_config = {
            **self.config,
            "state_dim": 5,
            "num_actions": 2,
            "max_points": self.config.get("transition_max_points", 10000),
            "k_neighbors": self.config.get("transition_k_neighbors", 5),
            "insert_threshold": self.config.get(
                "transition_insert_threshold", 0.5
            ),
            "norm_warmup_steps": 500,
        }
        self.strategic_detach = HNSWStateStore(
            config=strategic_detach_config, name="strategic_detach"
        )

        strategic_direction_config = {
            **self.config,
            "state_dim": 5,
            "num_actions": 2,
            "max_points": self.config.get(
                "transition_max_points", 10000
            ),
            "k_neighbors": self.config.get(
                "transition_k_neighbors", 5
            ),
            "insert_threshold": self.config.get(
                "transition_insert_threshold", 0.5
            ) * 0.5,
            "norm_warmup_steps": 500,
        }
        self.strategic_direction = HNSWStateStore(
            config=strategic_direction_config, name="strategic_direction"
        )

        # Strategic epsilon
        self.strategic_epsilon = float(
            self.config.get("strategic_epsilon_start", 1.0)
        )
        self.strategic_epsilon_min = float(
            self.config.get("strategic_epsilon_min", 0.3)
        )
        self.strategic_epsilon_decay = None

        # Strategic SAC (optional, created when available)
        self.strategic_sac: Optional[StrategicSAC] = None
        self._strategic_sac_pending: List[Dict[str, Any]] = []

        # Q-learning parameters
        self.gamma = self.config["gamma"]
        self.alpha = self.config["alpha"]
        self.epsilon = self.config["epsilon_start"]
        self.epsilon_min = self.config["epsilon_min"]
        self.epsilon_decay = self.config["epsilon_decay"]
        self.success_backup_enabled = bool(
            self.config.get("success_backup_enabled", True)
        )
        self.success_backup_steps = int(
            self.config.get(
                "success_backup_steps",
                self.config.get("max_steps_per_goal", -1),
            )
        )
        self.success_backup_lambda = float(
            self.config.get("success_backup_lambda", 0.9)
        )
        self.success_backup_alpha_multiplier = float(
            self.config.get("success_backup_alpha_multiplier", 0.5)
        )
        if self.mode == "train_adapt_epsilon":
            total_episodes = max(1, int(self.config.get("num_episodes", 1)))
            warmup_episodes = int(self.config.get("warmup_episodes", 0))
            
            # Считаем уровни из конфига
            curriculum_levels = self.config.get("curriculum_levels", [])
            num_levels = max(1, len(curriculum_levels))
            total_warmup = warmup_episodes * num_levels
            
            effective_episodes = max(1, total_episodes - total_warmup)
            
            eps_start = float(self.config.get("epsilon_start", self.epsilon))
            eps_min = float(self.config.get("epsilon_min", self.epsilon_min))
            if eps_start > eps_min > 0.0:
                self.epsilon_decay = (eps_min / eps_start) ** (1.0 / effective_episodes)

            s_start = float(self.config.get("strategic_epsilon_start", 1.0))
            s_min = float(self.config.get("strategic_epsilon_min", 0.3))
            if s_start > s_min > 0.0:
                self.strategic_epsilon_decay = (s_min / s_start) ** (1.0 / effective_episodes)
                
        # Episode state (reset each new goal)
        self._prev_state: Optional[np.ndarray] = None
        self._prev_sensor_data: Optional[Dict] = None
        self._last_action: Optional[int] = None
        self._prev_action: Optional[int] = None
        self._steps: int = 0
        self._current_goal: Optional[np.ndarray] = None
        self._episode_reward: float = 0.0
        self._episode_transitions: List[Dict[str, Any]] = []
        self.success_trails = []
        self.start_pos: Optional[np.ndarray] = None
        self._current_max_extent: Optional[float] = None
        self._prev_phase: Optional[str] = None
        self._pending_strategic_detach: List[Dict[str, Any]] = []
        self._pending_strategic_direction: Optional[Dict[str, Any]] = None
        self._path_clear_streak: int = 0

        # Distance tracking for flyby detection
        self._distance_history: List[float] = []
        self._position_history: List[np.ndarray] = []
        # No-effect action tracking for orientation cooldown
        self._action_no_effect_count: Dict[int, int] = {}

        # Lifetime stats
        self._total_episodes: int = 0
        self._total_steps: int = 0
        self._total_goals_reached: int = 0
        self._termination_counts: Dict[str, int] = {
            "goal_reached": 0,
            "timeout": 0,
            "collision_surface_violation": 0,
            "collision_lost_object": 0,
            "collision_other": 0,
        }
        self.temperature_override = self.config.get("temperature_override", 0.05)
        # Running Q statistics for advantage-based action selection (v2)
        self._running_q_stats_free = RunningQStats(warmup=200)
        self._running_q_stats_surface = RunningQStats(warmup=200)
        self._collision_stats = {}
        self._last_detach_sub_steps = 1
        self._consecutive_detach_count = 0
        self._global_action_counts: Dict[str, int] = {}
        self._flyby_count = 0
        self._cached_fly_direction = None
        self._fly_direction_age = 0
        self._cached_orbit_direction = None
        self._orbit_direction_age = 0
        self._current_phase = "CRAWL_TO_GOAL"
        self._current_source = None
        self._strategic_stats = {
            # Detach decisions
            "detach_memory_triggered": 0,
            "detach_memory_suppressed": 0,
            "detach_heuristic_fallback": 0,
            "detach_total": 0,
            # Direction decisions
            "direction_memory_to_goal": 0,
            "direction_memory_keep_edge": 0,
            "direction_heuristic_fallback": 0,
            # Outcomes
            "detach_led_to_success": 0,
            "detach_led_to_collision": 0,
            "detach_led_to_timeout": 0,
            # Phase counts per episode (reset each episode)
            "phase_counts": {},
        }
        self._episode_phase_counts: Dict[str, int] = {}
        self._episode_steps_history: List[int] = []
        self._success_steps_history: List[int] = []
        self._prev_pose_height = None
        self.learning_enabled = True
        self._prev_edge_dist = None
        self._bottom_orbit_sign = None
        self._bottom_wall_lock = 0

        logger.info(
            f"RLGoalApproachController initialized: "
            f"{self.num_actions} actions, "
            f"state_dim={self.config['state_dim']}, "
            f"epsilon={self.epsilon}"
        )

    def _select_store(
        self,
        state: np.ndarray,
        sensor_data: Optional[Dict[str, Any]] = None,
    ) -> HNSWStateStore:
        on_object = state[11] > 0.5
        if not on_object:
            return self.q_store_free
        else:
            return self.q_store_surface

        # check for surface store
        # Prefer explicit same_side from env (more reliable for hollow objects)
        path_blocked = bool(
            sensor_data.get("path_blocked", False)
            if sensor_data is not None
            else (state[18] > 0.5)
        )
        same_side = bool(
            sensor_data.get("same_side", True)
            if sensor_data is not None
            else True
        )

        is_hollow = bool(sensor_data.get("is_hollow", False))  # NEW

        if is_hollow and path_blocked and (not same_side):
            return self.q_store_surface_bypass

        # Fallback (when same_side not available / legacy logs):
        # keep old heuristic based on normal_agreement
        if sensor_data is None:
            normal_agreement = float(state[22]) if len(state) > 22 else 0.0
            if path_blocked and normal_agreement < 0:
                return self.q_store_surface_bypass

        return self.q_store_surface

    # ══════════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════════
    def get_state_debug_info(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
        *,
        # Optional Q diagnostics (pass from _choose_action when explain=True)
        store: Optional["HNSWStateStore"] = None,
        q_values: Optional[np.ndarray] = None,
        q_confidence: Optional[Dict[str, float]] = None,
        nn_debug: Optional[str] = None,
        probs: Optional[np.ndarray] = None,
        chosen_action: Optional[int] = None,
        strategic_source: Optional[str] = None,
    ) -> str:
        """Heavy debug string builder.

        Works in two modes:
        - Base (adaptive/external chooser): call with only (state, pose, sensor_data).
        - Full (_choose_action explain): pass store/q_values/q_confidence/nn_debug/probs.

        Returns:
        One debug string with as much info as available.
        """
        # ─────────────────────────────────────────────
        # Phase/subgoal (always)
        # ─────────────────────────────────────────────
        phase, subgoal_dir, phase_desc = self._determine_phase(
            state, sensor_data, current_pose
        )
        self._current_phase = phase
        self._current_subgoal_dir = subgoal_dir
        self._current_phase_desc = phase_desc

        same_side = bool(sensor_data.get("same_side", True))
        path_blocked = bool(sensor_data.get("path_blocked", False))
        depth = float(sensor_data.get("depth", 100.0))
        alignment = float(state[12]) if len(state) > 12 else 0.0
        eff = float(self._compute_movement_efficiency(window=20))

        # ─────────────────────────────────────────────
        # Store name (prefer actual store if passed)
        # ─────────────────────────────────────────────
        if store is None:
            try:
                store = self._select_store(state, sensor_data)
            except Exception:
                store = None
        store_name = getattr(store, "name", None)
        if store_name is None:
            # fallback to readable labels
            on_object = bool(state[11] > 0.5) if len(state) > 11 else False
            store_name = (
                "bypass"
                if (on_object and path_blocked and (not same_side))
                else ("direct" if on_object else "free")
            )

        # ─────────────────────────────────────────────
        # Common strings: normals/pos/subgoal/fly/snap
        # ─────────────────────────────────────────────
        normal_str = ""
        pn = sensor_data.get("point_normal")
        if pn is not None:
            normal_str = f"|n=[{pn[0]:.2f},{pn[1]:.2f},{pn[2]:.2f}]"

        pos_str = (
            f"|pos=[{current_pose[0]:.1f},"
            f"{current_pose[1]:.1f},"
            f"{current_pose[2]:.1f}]"
        )

        subgoal_str = ""
        if subgoal_dir is not None:
            subgoal_str = (
                f"|sd=[{subgoal_dir[0]:.2f},"
                f"{subgoal_dir[1]:.2f},"
                f"{subgoal_dir[2]:.2f}]"
            )

        fly_debug_str = ""
        if phase == "FLY_TO_EDGE":
            if getattr(self, "_fly_edge_debug", None):
                fly_debug_str = f"|fly={self._fly_edge_debug}"
            if getattr(self, "_cross_side_debug", None):
                fly_debug_str += f"|cs={self._cross_side_debug}"

        snap_dbg = sensor_data.get("snap_debug", "")
        snap_str = f"|snap={snap_dbg}" if snap_dbg else ""

        # ─────────────────────────────────────────────
        # Crawl diagnostics (reused from old _choose_action)
        # ─────────────────────────────────────────────
        pos_len = len(getattr(self, "_position_history", []))

        crawl_debug = ""
        if phase in ("CRAWL_TO_EDGE", "CRAWL_TO_GOAL"):
            goal = getattr(self, "_current_goal", None)
            if goal is not None:
                goal_dir_dbg = goal[:3] - current_pose[:3]
                pn2 = sensor_data.get("point_normal")
                if pn2 is not None:
                    n_dbg = np.asarray(pn2, dtype=float)
                    n_len_dbg = float(np.linalg.norm(n_dbg))
                    if n_len_dbg > 1e-8:
                        n_dbg /= n_len_dbg
                        dist_dbg = float(np.linalg.norm(goal_dir_dbg))
                        crawl_proj = goal_dir_dbg - np.dot(goal_dir_dbg, n_dbg) * n_dbg
                        cl = float(np.linalg.norm(crawl_proj))
                        ratio = cl / max(dist_dbg, 1e-8)
                        al_dbg = float(np.dot(goal_dir_dbg / max(dist_dbg, 1e-8), n_dbg))
                        k1_dbg = float(sensor_data.get("k1", 0.0))
                        k2_dbg = float(sensor_data.get("k2", 0.0))
                        is_flat_dbg = abs(k1_dbg) < 0.01 and abs(k2_dbg) < 0.01
                        degen = (
                            cl < 1.0
                            or (dist_dbg > 10.0 and ratio < 0.15)
                            or (is_flat_dbg and al_dbg < -0.85)
                        )
                        crawl_debug = (
                            f"|cl={cl:.1f}"
                            f"|ratio={ratio:.3f}"
                            f"|flat={int(is_flat_dbg)}"
                            f"|degen={int(degen)}"
                            f"|k1={k1_dbg:.4f}"
                        )

        crawl_edge_dbg = getattr(self, "_crawl_edge_debug", "")
        ce_str = f"|ce={crawl_edge_dbg}" if crawl_edge_dbg else ""

        # ─────────────────────────────────────────────
        # State quick fields
        # ─────────────────────────────────────────────
        # p2d still printed even if zeros
        p2d_str = ""
        if len(state) > 21:
            p2d_str = (
                f"|p2d=[{float(state[20]):.2f},{float(state[21]):.2f}]"
                f"|lpe=[{float(state[0]):.1f},{float(state[1]):.1f},{float(state[2]):.1f}]"
            )

        na_val = float(state[22]) if len(state) > 22 else 0.0
        nh_val = float(state[23]) if len(state) > 23 else 0.0

        # up_local and same_side flag (if you added them)
        up_local_str = ""
        if len(state) > 26:
            up_local_str = (
                f"|ul=[{float(state[24]):.2f},{float(state[25]):.2f},{float(state[26]):.2f}]"
            )
        ss_state_str = ""
        if len(state) > 27:
            ss_state_str = f"|ssS={int(float(state[27]) > 0.5)}"

        # ─────────────────────────────────────────────
        # Q diagnostics (optional)
        # ─────────────────────────────────────────────
        conf_str = ""
        t2s_str = ""
        norm_str = ""
        nn_str = ""

        if q_values is not None and q_confidence is not None:
            # surface-only top3
            surface_q = q_values[:8] if len(q_values) >= 8 else q_values
            if len(surface_q) > 0:
                top3_idx = np.argsort(surface_q)[-3:][::-1]
                top3_str = "|".join(f"a{i}={surface_q[i]:.2f}" for i in top3_idx)
            else:
                top3_str = ""

            # top2 spread for surface actions
            valid_sq = surface_q[surface_q > -1e8]
            if len(valid_sq) >= 2:
                sorted_sq = np.sort(valid_sq)[::-1]
                top2_spread = float(sorted_sq[0] - sorted_sq[1])
            else:
                top2_spread = 0.0
            t2s_str = f"|t2s={top2_spread:.2f}"

            conf_str = (
                f"|prox={q_confidence.get('proximity', 0.0):.2f}"
                f"|exp={q_confidence.get('experience', 0.0):.2f}"
                f"|cons={q_confidence.get('consistency', 0.0):.1f}"
                f"|ovr={q_confidence.get('overall', 0.0):.2f}"
                f"|vm={q_confidence.get('v_mean', 0.0):.1f}"
                f"|vs={q_confidence.get('v_spread', 0.0):.1f}"
                f"|qtop=[{top3_str}]"
            )

            if store is not None and hasattr(store, "_normalize"):
                try:
                    norm_state = store._normalize(state)
                    norm_str = (
                        f"|np2d=[{float(norm_state[20]):.1f},{float(norm_state[21]):.1f}]"
                        f"|nlpe=[{float(norm_state[0]):.1f},{float(norm_state[1]):.1f},{float(norm_state[2]):.1f}]"
                    )
                except Exception:
                    norm_str = ""

            if nn_debug:
                nn_str = f"|nn={nn_debug}"

        # Chosen probability (optional)
        p_chosen_str = ""
        if probs is not None and chosen_action is not None:
            try:
                p_chosen_str = f"|p={float(probs[int(chosen_action)]):.2f}"
            except Exception:
                p_chosen_str = ""

        # Phase efficiency debug (kept from old)
        phase_eff = float(self._compute_movement_efficiency(window=20))
        phase_thr = float(self.config.get("stuck_threshold", 0.15))

        # ─────────────────────────────────────────────
        # Final assembly (single heavy string)
        # ─────────────────────────────────────────────
        base = (
            f"[phase={phase}"
            f"{conf_str}"
            f"{t2s_str}"
            f"{p2d_str}"
            f"{norm_str}"
            f"ss={int(same_side)}{ss_state_str}|"
            f"pb={int(path_blocked)}|"
            f"d={depth:.1f}"
            f"|al={alignment:.2f}"
            f"|eff={eff:.2f}"
            f"|plen={pos_len}"
            f"{crawl_debug}"
            f"{ce_str}"
            f"{up_local_str}"
            f"{subgoal_str}"
            f"{normal_str}"
            f"{pos_str}"
            f"{snap_str}"
            f"{nn_str}"
            f"|na={na_val:.2f}|nh={nh_val:.2f}|store={store_name}"
            f"{fly_debug_str}"
            f"{p_chosen_str}"
            f"]"
            f"|peff={phase_eff:.2f}|pthr={phase_thr}"
            # f"|_last_surface_debug: {self._last_surface_debug}"
            f"|_wall_side_debug: {sensor_data.get('wall_side_debug')}"
        )

        if strategic_source:
            base += f"[strat={strategic_source}]"

        return base

    def get_state_debug_info_old(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> str:
        """Build debug prefix string for logging (no action selection).

        Used by adaptive loop where action is chosen by Arbitrator,
        but we still want phase/sensor context in logs.

        Args:
            state: Current state vector.
            current_pose: Agent pose.
            sensor_data: Current sensor readings.

        Returns:
            Debug string like "[phase=CRAWL_TO_GOAL|ss=1|pb=0|...]"
        """
        phase, subgoal_dir, phase_desc = self._determine_phase(
            state, sensor_data, current_pose
        )
        self._current_phase = phase
        self._current_subgoal_dir = subgoal_dir

        same_side = sensor_data.get("same_side", True)
        path_blocked = sensor_data.get("path_blocked", False)
        depth = sensor_data.get("depth", 100.0)
        alignment = float(state[12])
        eff = self._compute_movement_efficiency(window=20)

        normal_str = ""
        pn = sensor_data.get("point_normal")
        if pn is not None:
            normal_str = f"|n=[{pn[0]:.2f},{pn[1]:.2f},{pn[2]:.2f}]"

        pos_str = (
            f"|pos=[{current_pose[0]:.1f},"
            f"{current_pose[1]:.1f},"
            f"{current_pose[2]:.1f}]"
        )

        subgoal_str = ""
        if subgoal_dir is not None:
            subgoal_str = (
                f"|sd=[{subgoal_dir[0]:.2f},"
                f"{subgoal_dir[1]:.2f},"
                f"{subgoal_dir[2]:.2f}]"
            )

        fly_debug_str = ""
        if phase == "FLY_TO_EDGE":
            if hasattr(self, '_fly_edge_debug') and self._fly_edge_debug:
                fly_debug_str = f"|fly={self._fly_edge_debug}"
            if hasattr(self, '_cross_side_debug') and self._cross_side_debug:
                fly_debug_str += f"|cs={self._cross_side_debug}"
                
        snap_dbg = sensor_data.get("snap_debug", "")
        snap_str = f"|{snap_dbg}" if snap_dbg else ""

        na_val = float(state[22]) if len(state) > 22 else 0.0
        nh_val = float(state[23]) if len(state) > 23 else 0.0
        on_object = state[11] > 0.5
        store_name1 = "bypass" if (path_blocked and na_val < 0 and on_object) else ("direct" if on_object else "free")
        store_name2 = "bypass" if (path_blocked and (not same_side) and on_object) else  ("direct" if on_object else "free")

        return (
            f"[phase={phase}"
            f"|pb={int(path_blocked)}"
            f"|d={depth:.1f}"
            f"|al={alignment:.2f}"
            f"|eff={eff:.2f}"
            f"{normal_str}"
            f"{pos_str}"
            f"{subgoal_str}"
            f"{fly_debug_str}"
            f"{snap_str}]"
            f"|na={na_val:.2f}|nh={nh_val:.2f}|store={store_name1}/{store_name2}"
        )
    
    @property
    def is_training(self):
        if self.mode in ("train", "train_adapt_epsilon", "adaptive"):
            return True
        if self.mode == "eval":
            return False
        return self.q_store_free.next_id < self.auto_train_threshold

    def set_new_goal(self, goal_pose: np.ndarray, start_pos: np.ndarray):
        self._current_goal = goal_pose.copy()
        self._prev_state = None
        self._prev_sensor_data = None
        self._last_action = None
        self._prev_action = None
        self._steps = 0
        self._episode_reward = 0.0
        self._episode_transitions = []
        self._distance_history = []
        self._position_history = []
        self._action_no_effect_count = {}
        self._total_episodes += 1
        self.start_pos = start_pos.copy()
        self._current_max_extent = None
        self._last_detach_sub_steps = 1
        self._consecutive_detach_count = 0
        self._flyby_count = 0
        self._fly_direction_age = 0
        self._cached_fly_direction = None
        self._cached_orbit_direction = None
        self._orbit_direction_age = 0
        self._current_phase = "CRAWL_TO_GOAL"
        self._current_source = None
        self._prev_phase = None
        self._pending_strategic_detach = []
        self._pending_strategic_direction = None
        self._path_clear_streak = 0

        if self.is_training and self.mode != "adaptive":
            is_level_warmup = getattr(
                self, "_force_warmup", False
            )
            if not is_level_warmup:
                self.epsilon = max(
                    self.epsilon_min,
                    self.epsilon
                    * self.epsilon_decay,
                )
                if (
                    self.strategic_epsilon_decay
                    is not None
                ):
                    self.strategic_epsilon = max(
                        self.strategic_epsilon_min,
                        self.strategic_epsilon
                        * self.strategic_epsilon_decay,
                    )

        self._episode_phase_counts = {}
        self._strategic_sac_pending = []
        self._prev_subgoal_alignment = None
        self._prev_goal_alignment = None
        self._prev_pose_height = None
        self._prev_edge_dist = None
        self._bottom_orbit_sign = None
        self._bottom_wall_lock = 0
        
    def step(
        self,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
        source: str = None
    ) -> Tuple[Optional[str], Optional[Dict]]:
        if self._current_goal is None:
            logger.warning(
                "step() called without goal. Call set_new_goal() first."
            )
            return None, None

        self._last_detach_sub_steps = sensor_data.get("detach_sub_steps", 1)
        self._steps += 1
        self._total_steps += 1
        deterministic = True

        state = self._compute_state(current_pose, sensor_data)
        logger.debug(
            f"STEP {self._steps}: action={self._last_action}, "
            f"dist={state[13]:.1f}, on={state[11]:.0f}, "
            f"depth={sensor_data.get('depth',0):.1f}, "
            f"pos={current_pose[:3]}"
        )

        # Cache fly direction while on surface — used after detach
        if sensor_data.get("on_object", False):
            if not sensor_data.get("same_side", True):
                cached = self._compute_detach_fly_direction(
                    current_pose, sensor_data
                )
                if cached is not None:
                    self._cached_fly_direction = cached

        collision = self._detect_collision(sensor_data)
        if collision:
            logger.debug(f"COLLISION: {collision} at step {self._steps}")

        done = False

        if self._prev_state is not None:
            prev_store = self._select_store(self._prev_state, self._prev_sensor_data)
        next_store = self._select_store(state, sensor_data)

        if self._prev_state is not None:
            reward, done, termination_reason, rinfo = self._compute_reward(
                state, self._prev_state, self._last_action, collision,
                sensor_data=sensor_data,
                prev_sensor_data=self._prev_sensor_data,
                current_pose=current_pose,
            )
            self._episode_reward += reward
            self._episode_transitions.append(
                {
                    "state": self._prev_state.copy(),
                    "action": int(self._last_action),
                    "reward": float(reward),
                    "path_blocked": sensor_data.get("path_blocked", False),
                    "same_side": sensor_data.get("same_side", True),
                    "movement_efficiency": self._compute_movement_efficiency(window=20),
                    "rinfo": rinfo,
                    "distance_progress": float(rinfo.get("distance_progress", 0.0)),
                    "rim_progress": float(rinfo.get("rim_progress", 0.0)),
                    "used_rim_shaping": bool(rinfo.get("used_rim_shaping", False)),
                    "source": str(source),
                    #"allow_update": bool(allow_update),
                    #"allow_insert": bool(allow_insert),
                }
            )
            if self.is_training and getattr(self, "learning_enabled", True):
                deterministic = False
                if done:
                    td_target = reward
                else:
                    next_q, next_conf = next_store.get_q_values_with_confidence(state)
                    next_q = self.apply_action_mask(next_q, state)
                    max_next_q = float(np.max(next_q))
                    # NEW: cap bootstrap to prevent Q blow-up
                    q_cap = float(self.config.get("bootstrap_q_cap", 0.0) or 0.0)
                    if q_cap > 0.0:
                        max_next_q = float(np.clip(max_next_q, -q_cap, q_cap))

                    prox = float(next_conf.get("proximity", 0.0)) if next_conf else 0.0
                    # proximity gate like in confidence: prox/p0 clipped
                    p0 = float(self.config.get("bootstrap_proximity_p0", 0.3))
                    prox_gate = float(np.clip(prox / max(p0, 1e-8), 0.0, 1.0))

                    progress = self._progress_for_insertion(rinfo)
                    prog_gate = 1.0 if progress > float(self.config.get("bootstrap_progress_eps", 0.0)) else 0.0

                    beta = prox_gate * prog_gate
                    beta = float(np.clip(beta, 0.0, 1.0))

                    td_target = reward + self.gamma * beta * max_next_q

                # check progress for allow_insert
                progress = self._progress_for_insertion(rinfo)
                eps_prog = float(self.config.get("insert_progress_eps", 0.05))  # мм
                allow_insert = (progress > eps_prog) and (collision is None)

                prev_store.update_q_value(
                    self._prev_state,
                    self._last_action,
                    td_target,
                    self._get_learning_rate(),
                    update_q=True,
                    allow_insert=allow_insert,
                    count_visit=allow_insert,
                    touch_recency=True,
                )

            if done:
                if termination_reason == "goal_reached":
                    if self.is_training:
                        self._apply_success_backup_updates()
                    self.success_trails = self._episode_transitions.copy()
                self._on_episode_done(state, termination_reason)
                return None, None

        if self.config.get(
            "action_selection_version", "v1"
        ) == "v2":
            print("no v2")
        else:
            action_index, explanation = self.select_action(
                state=state,
                current_pose=current_pose,
                sensor_data=sensor_data,
                explain=True,
                deterministic=deterministic,
            )

        self._prev_state = state
        self._prev_sensor_data = sensor_data
        self._prev_action = self._last_action
        self._last_action = action_index
        action_name = self.action_space.get_info(action_index).name
        self._global_action_counts[action_name] = (
            self._global_action_counts.get(action_name, 0) + 1
        )

        if not self.is_training:
            self.epsilon = self.eval_epsilon
            self.strategic_epsilon = self.config.get("strategic_eval_epsilon", 0.3)

        action_info = self.action_space.get_info(action_index)
        action = action_info.name
        dist_to_goal = np.linalg.norm(state[0:3])
        logger.debug(
            f"Step: {self._steps}: "
            f"Action: {action_info}, "
            f"dist={dist_to_goal:.1f}mm, eps={self.epsilon:.3f}"
        )
        return action, explanation

    @property
    def is_active(self) -> bool:
        return self._current_goal is not None

    # ══════════════════════════════════════════════════════════
    # STATE COMPUTATION
    # ══════════════════════════════════════════════════════════
    def _compute_state(self, current_pose, sensor_data):
        goal = self._current_goal

        pos_error_world = goal[:3] - current_pose[:3]
        local_pos_error = self._world_to_local(pos_error_world, current_pose)

        rot_error_deg = self._normalize_angles_deg(
            goal[3:] - current_pose[3:]
        )

        raw_normal = sensor_data.get("point_normal", None)
        if raw_normal is not None:
            local_normal = self._world_to_local(
                np.array(raw_normal), current_pose
            )
        else:
            local_normal = np.zeros(3)

        on_object = float(sensor_data.get("on_object", False))

        distance = np.linalg.norm(local_pos_error)

        normal_len = np.linalg.norm(local_normal)
        if distance > 1e-8 and normal_len > 1e-8:
            goal_dir = local_pos_error / distance
            alignment = np.dot(goal_dir, local_normal)
        else:
            alignment = 0.0

        depth = sensor_data.get("depth", self.config["max_sensor_range"])
        norm_depth = min(depth / self.config["max_sensor_range"], 1.0)

        # Principal curvatures
        k1_raw = float(sensor_data.get("k1", 0.0))
        k2_raw = float(sensor_data.get("k2", 0.0))
        if abs(k1_raw) < abs(k2_raw):
            k1, k2 = k2_raw, k1_raw
        else:
            k1, k2 = k1_raw, k2_raw
        if on_object < 0.5:
            k1, k2 = 0.0, 0.0

        # Goal normal in agent's local frame
        raw_goal_normal = sensor_data.get("goal_normal", None)
        if raw_goal_normal is not None:
            goal_normal_local = self._world_to_local(
                np.array(raw_goal_normal), current_pose
            )
        else:
            goal_normal_local = np.zeros(3)

        # Path blocked
        path_blocked_val = float(
            sensor_data.get("path_blocked", False)
        )

        # Movement efficiency
        #movement_efficiency = (
        #    self._compute_movement_efficiency(window=20)
        #)
        movement_efficiency = 0.0

        # Projected goal direction on tangent plane
        # path_blocked=0: project goal direction (crawl to goal)
        # path_blocked=1: project edge direction (crawl to edge/bypass)
        # dont use, needs to remove
        projected_2d = np.zeros(2)

        if distance > 1e-8:
            local_pos_direction = local_pos_error / distance
        else:
            local_pos_direction = np.zeros(3)
        
        # ═══ Normal agreement (world frame) ═══
        # dot(agent_normal, goal_normal) — detects same/different side
        raw_normal = sensor_data.get("point_normal")
        raw_goal_normal = sensor_data.get("goal_normal")
        if raw_normal is not None and raw_goal_normal is not None:
            an = np.array(raw_normal, dtype=float)
            gn = np.array(raw_goal_normal, dtype=float)
            an_len = np.linalg.norm(an)
            gn_len = np.linalg.norm(gn)
            if an_len > 1e-8 and gn_len > 1e-8:
                normal_agreement = float(np.dot(an / an_len, gn / gn_len))
            else:
                normal_agreement = 0.0
        else:
            normal_agreement = 0.0
        
        if on_object < 0.5:
            normal_agreement = 0.0

        # ═══ Normalized height on object ═══
        center_raw = sensor_data.get("object_center")
        extents_raw = sensor_data.get("object_extents")
        up_dir_raw = sensor_data.get("up_direction", [0, 0, 1])

        if center_raw is not None and extents_raw is not None:
            _center = np.array(center_raw, dtype=float)
            _extents = np.array(extents_raw, dtype=float)
            _up_dir = np.array(up_dir_raw, dtype=float)
            _height_axis = int(np.argmax(np.abs(_up_dir)))

            _agent_h = current_pose[_height_axis]
            _obj_min = _center[_height_axis] - _extents[_height_axis] / 2.0
            _obj_max = _center[_height_axis] + _extents[_height_axis] / 2.0
            _h_range = _obj_max - _obj_min

            if _h_range > 1e-8:
                norm_height = float(np.clip(
                    (_agent_h - _obj_min) / _h_range, -0.5, 1.5
                ))
            else:
                norm_height = 0.5
        else:
            norm_height = 0.5

        # ── Up direction in agent local frame (NEW) ──
        up_world = np.array(sensor_data.get("up_direction", [0, 0, 1]), dtype=float)
        up_len = np.linalg.norm(up_world)
        if up_len > 1e-8:
            up_world /= up_len
        else:
            up_world = np.array([0.0, 0.0, 1.0], dtype=float)
        up_local = self._world_to_local(up_world, current_pose)

        same_side_flag = float(sensor_data.get("same_side", True))

        state = np.concatenate(
            [
                local_pos_direction,      # [0:3]   3D
                rot_error_deg,        # [3:6]   3D
                local_normal,         # [6:9]   3D
                [k1],                 # [9]     1D
                [k2],                 # [10]    1D
                [on_object],          # [11]    1D
                [alignment],          # [12]    1D
                [distance],           # [13]    1D
                [norm_depth],         # [14]    1D
                goal_normal_local,    # [15:18] 3D
                [path_blocked_val],   # [18]    1D
                [movement_efficiency],# [19]    1D
                projected_2d,         # [20:22]
                [normal_agreement],       # [22]    1D  NEW
                [norm_height],            # [23]    1D  NEW
                up_local,                 # [24:27]  NEW
                [same_side_flag],         # [27]   NEW
            ]
        )

        # Cache object extent for retrospective computations
        if self._current_max_extent is None:
            extents = sensor_data.get("object_extents", [84, 84, 84])
            self._current_max_extent = float(max(extents))

        # Track distance for flyby detection
        self._distance_history.append(distance)
        self._position_history.append(current_pose[:3].copy())

        # Track no-effect orientation actions for cooldown
        if (self._last_action is not None
                and len(self._distance_history) >= 2):
            dist_change = abs(
                self._distance_history[-1] - self._distance_history[-2]
            )
            action = self._last_action
            orientation_actions = {
                self.action_space.IDX_LOOK_UP,
                self.action_space.IDX_LOOK_DOWN,
                self.action_space.IDX_LOOK_UP_BIG,
                self.action_space.IDX_LOOK_DOWN_BIG,
                self.action_space.IDX_TURN_LEFT,
                self.action_space.IDX_TURN_RIGHT,
                self.action_space.IDX_TURN_LEFT_BIG,
                self.action_space.IDX_TURN_RIGHT_BIG,
                self.action_space.IDX_ORIENT_HOR,
                self.action_space.IDX_ORIENT_VERT,
                self.action_space.IDX_ROTATE_POS,
                self.action_space.IDX_ROTATE_NEG,
            }
            if (
                action in orientation_actions
                and dist_change < 0.1
                and on_object > 0.5
            ):
                self._action_no_effect_count[action] = (
                    self._action_no_effect_count.get(action, 0) + 1
                )
            else:
                self._action_no_effect_count[action] = 0

        return state

    def _compute_detach_transition_state(
        self,
        state: np.ndarray,
        sensor_data: Dict[str, Any],
        movement_efficiency: float = 0.5,
    ) -> np.ndarray:
        """Compact state for detach decision (5D)."""
        agent_normal = state[6:9]
        goal_normal = state[15:18]

        an_len = np.linalg.norm(agent_normal)
        gn_len = np.linalg.norm(goal_normal)
        if an_len > 1e-8 and gn_len > 1e-8:
            normal_agreement = float(
                np.dot(agent_normal / an_len, goal_normal / gn_len)
            )
        else:
            normal_agreement = 0.0

        alignment = float(state[12])

        extents = sensor_data.get("object_extents", [84, 84, 84])
        max_extent = float(max(extents))
        norm_distance = float(state[13]) / max(max_extent, 1.0)

        path_blocked = float(
            sensor_data.get("path_blocked", False)
        )

        return np.array([
            normal_agreement,
            alignment,
            norm_distance,
            path_blocked,
            movement_efficiency,
        ], dtype=float)

    def _compute_direction_transition_state(
        self,
        state: np.ndarray,
        sensor_data: Dict[str, Any],
        current_pose: np.ndarray,
    ) -> np.ndarray:
        """Compact state for direction decision in air (5D).

        Features:
            lateral_deviation: how far off-axis the goal is (0=ahead, 1=side)
            alignment: dot(goal_dir, agent_normal)
            norm_distance: distance / object_extent
            angle_to_goal: dot(forward, goal_dir)
            path_blocked: is direct path to goal blocked
        """
        alignment = float(state[12])

        extents = sensor_data.get("object_extents", [84, 84, 84])
        max_extent = float(max(extents))
        norm_distance = float(state[13]) / max(max_extent, 1.0)

        rot = R.from_euler("xyz", current_pose[3:6], degrees=True)
        forward = rot.apply([0, 0, -1])
        goal_dir = self._current_goal[:3] - current_pose[:3]
        goal_dist = np.linalg.norm(goal_dir)
        if goal_dist > 1e-8:
            goal_dir /= goal_dist
        angle_to_goal = float(np.dot(forward, goal_dir))

        # Lateral deviation: how far goal is from forward axis
        # 0.0 = goal directly ahead, 1.0 = goal to the side/behind
        lateral_deviation = float(np.sqrt(max(0.0, 1.0 - angle_to_goal ** 2)))

        path_blocked = float(sensor_data.get("path_blocked", False))

        return np.array([
            lateral_deviation,
            alignment,
            norm_distance,
            angle_to_goal,
            path_blocked,
        ], dtype=float)

    def _compute_direction_state_from_full(
        self,
        full_state: np.ndarray,
        path_blocked: Optional[float] = None,
    ) -> np.ndarray:
        """Compute direction state from stored 18D state.

        Generates the same 5 features as
        _compute_direction_transition_state() but using
        surrogate computations from the stored full state.

        Args:
            full_state: Stored 18D state vector.
            path_blocked: Real path_blocked from transition dict.
                If None, uses heuristic fallback.

        Returns:
            5D direction state vector.
        """
        alignment = float(full_state[12])
        max_extent = getattr(self, "_current_max_extent", None) or 84.0
        norm_distance = float(full_state[13]) / max(max_extent, 1.0)

        local_pos = full_state[0:3]
        pos_len = np.linalg.norm(local_pos)

        # angle_to_goal surrogate: forward component of goal direction
        # in local frame. local_pos = goal - agent in agent frame,
        # forward = -Z, so dot(forward, goal_dir) ≈ -local_pos[2]/pos_len
        if pos_len > 1e-8:
            angle_to_goal = float(-local_pos[2] / pos_len)
        else:
            angle_to_goal = 1.0

        # lateral_deviation surrogate: how far goal is from forward axis
        # sqrt(local_pos[0]² + local_pos[1]²) / pos_len
        if pos_len > 1e-8:
            lateral_deviation = float(
                np.sqrt(local_pos[0] ** 2 + local_pos[1] ** 2) / pos_len
            )
        else:
            lateral_deviation = 0.0

        # path_blocked: use real value from transition if available
        if path_blocked is None:
            path_blocked = 1.0 if alignment < -0.3 else 0.0
        else:
            path_blocked = float(path_blocked)

        return np.array([
            lateral_deviation,
            alignment,
            norm_distance,
            angle_to_goal,
            path_blocked,
        ], dtype=float)

    def _compute_detach_state_from_full(
        self,
        full_state: np.ndarray,
        path_blocked: float = 1.0,
        movement_efficiency=0.5,
    ) -> np.ndarray:
        """Compute detach transition state from stored full state.

        Note: path_blocked not available from stored state,
        defaults to 1.0 (assume blocked — conservative).
        """
        agent_normal = full_state[6:9]
        goal_normal = full_state[15:18]

        an_len = np.linalg.norm(agent_normal)
        gn_len = np.linalg.norm(goal_normal)
        if an_len > 1e-8 and gn_len > 1e-8:
            normal_agreement = float(
                np.dot(agent_normal / an_len, goal_normal / gn_len)
            )
        else:
            normal_agreement = 0.0

        alignment = float(full_state[12])
        max_extent = getattr(self, "_current_max_extent", None) or 84.0
        norm_distance = float(full_state[13]) / max(max_extent, 1.0)

        return np.array([
            normal_agreement,
            alignment,
            norm_distance,
            path_blocked,
            movement_efficiency,
        ], dtype=float)
    
    def _compute_strategic_heuristic(
        self,
        current_phase: str,
        on_object: bool,
    ) -> np.ndarray:
        """Heuristic bias for strategic decision [stay, switch].

        On surface: stay=crawl, switch=detach
        In air: stay=FLY_TO_EDGE, switch=FLY_TO_GOAL

        Args:
            current_phase: Current phase from _determine_phase.
            on_object: Whether agent is on surface.

        Returns:
            Array [2]: [H_stay, H_switch].
        """
        h = np.zeros(2, dtype=float)

        if on_object:
            if current_phase == "DETACH_NEEDED":
                h[1] += 5.0
                h[0] -= 2.0
            elif current_phase == "CRAWL_TO_GOAL":
                h[0] += 3.0
                h[1] -= 3.0
            elif current_phase == "CRAWL_TO_EDGE":
                h[0] += 3.0   # stay — crawling to edge is productive
                h[1] -= 3.0   # don't detach while making progress to edge
        else:
            if current_phase == "FLY_TO_GOAL" or current_phase == "LAND":
                h[1] += 3.0
                h[0] -= 1.0
            elif current_phase == "FLY_TO_EDGE":
                h[0] += 3.0
                h[1] -= 1.0

        return h
    
    def _compute_strategic_state(
        self,
        state: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> np.ndarray:
        """Compact state for Strategic SAC (6D).

        Used by Strategic SAC to decide phase transitions.
        Same features visible to both TransitionMemory and
        Strategic SAC, enabling fair arbitration.

        Features:
            normal_agreement: dot(agent_normal, goal_normal)
            alignment: dot(goal_dir, agent_normal)
            norm_distance: distance / object_extent
            path_blocked: is direct path blocked (0/1)
            on_object: on surface or in air (0/1)
            norm_depth: normalized depth to surface

        Args:
            state: Full 18D state vector.
            sensor_data: Current sensor readings.

        Returns:
            6D strategic state vector.
        """
        agent_normal = state[6:9]
        goal_normal = state[15:18]

        an_len = np.linalg.norm(agent_normal)
        gn_len = np.linalg.norm(goal_normal)
        if an_len > 1e-8 and gn_len > 1e-8:
            normal_agreement = float(
                np.dot(agent_normal / an_len, goal_normal / gn_len)
            )
        else:
            normal_agreement = 0.0

        alignment = float(state[12])

        extents = sensor_data.get("object_extents", [84, 84, 84])
        max_extent = float(max(extents))
        norm_distance = float(state[13]) / max(max_extent, 1.0)

        path_blocked = float(sensor_data.get("path_blocked", False))
        on_object = float(state[11])
        norm_depth = float(state[14])

        return np.array([
            normal_agreement,
            alignment,
            norm_distance,
            path_blocked,
            on_object,
            norm_depth,
        ], dtype=float)    

    def _compute_fly_around_obstacle(
        self,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Compute fly direction to bypass obstacle between agent and goal.

        Universal potential field approach:
        fly = goal_pull + repulsion + orbit + vertical

        Works for all object types (solid, hollow) without needing
        inside/outside detection.

        Components:
        goal_pull:  weak attraction toward goal (always present)
        repulsion:  push away from nearby surface (depth-based,
                    prevents collision)
        orbit:      tangent around object center biased toward goal
                    (main bypass force when far from surface)
        vertical:   pull toward goal height (helps with 3D bypass)

        Anti-reversal safety: if repulsion would reverse the fly
        direction, only the perpendicular component is kept.

        Args:
            current_pose: Agent pose [x, y, z, rx, ry, rz].
            sensor_data: Current sensor readings.

        Returns:
            Unit direction vector in world space, or None.
        """
        goal_pos = self._current_goal[:3]
        agent_pos = current_pose[:3]
        depth = sensor_data.get("depth", 100.0)
        normal = sensor_data.get("point_normal")

        center_raw = sensor_data.get("object_center")
        if center_raw is None:
            goal_dir = goal_pos - agent_pos
            g_len = np.linalg.norm(goal_dir)
            if g_len > 1e-8:
                return goal_dir / g_len
            return None

        center = np.array(center_raw, dtype=float)
        up_raw = sensor_data.get("up_direction", [0, 0, 1])
        up = np.array(up_raw, dtype=float)
        height_axis = int(np.argmax(np.abs(up)))

        # ═══ 1. Goal attraction ═══
        goal_dir = goal_pos - agent_pos
        goal_dist = np.linalg.norm(goal_dir)
        if goal_dist < 1e-8:
            return None
        goal_dir_norm = goal_dir / goal_dist
        goal_weight = 0.3

        # ═══ 2. Obstacle repulsion ═══
        repulsion = np.zeros(3)
        if normal is not None and depth < 50.0:
            n = np.array(normal, dtype=float)
            n_len = np.linalg.norm(n)
            if n_len > 1e-8:
                n = n / n_len
                free_step = self.action_space.free_step
                strength = np.clip(
                    free_step / max(depth, 1.0), 0.0, 3.0
                )
                repulsion = n * strength

        # ═══ 3. Orbit component ═══
        center_to_agent = agent_pos - center
        center_to_agent[height_axis] = 0.0
        ca_len = np.linalg.norm(center_to_agent)

        orbit = np.zeros(3)
        if ca_len > 1e-8:
            radial = center_to_agent / ca_len

            tangent1 = np.cross(up, center_to_agent)
            t1_len = np.linalg.norm(tangent1)
            if t1_len > 1e-8:
                tangent1 /= t1_len
                tangent2 = -tangent1

                center_to_goal = goal_pos - center
                center_to_goal[height_axis] = 0.0
                dot1 = float(np.dot(tangent1, center_to_goal))
                dot2 = float(np.dot(tangent2, center_to_goal))
                tangent = tangent1 if dot1 >= dot2 else tangent2

                orbit = tangent * 0.6 + radial * 0.2

        # ═══ 4. Vertical component ═══
        vertical = np.zeros(3)
        height_diff = goal_pos[height_axis] - agent_pos[height_axis]
        if abs(height_diff) > 5.0:
            v_strength = np.clip(
                abs(height_diff) / 50.0, 0.0, 0.8
            )
            vertical[height_axis] = (
                np.sign(height_diff) * v_strength
            )

        # ═══ 5. Stuck escape ═══
        escape = np.zeros(3)
        if len(self._distance_history) >= 20:
            recent = self._distance_history[-20:]
            net_progress = recent[0] - recent[-1]
            if net_progress < 1.0:
                # Not making progress — add perpendicular kick
                perp = np.cross(goal_dir_norm, up)
                perp_len = np.linalg.norm(perp)
                if perp_len > 1e-8:
                    escape = (perp / perp_len) * 0.7
                else:
                    escape = up * 0.5

        # ═══ Combine ═══
        fly_dir = (
            goal_dir_norm * goal_weight
            + repulsion
            + orbit
            + vertical
            + escape
        )

        # ═══ Anti-reversal safety ═══
        # If repulsion reversed the direction relative to orbit+goal,
        # keep only perpendicular component of repulsion.
        base_dir = (
            goal_dir_norm * goal_weight + orbit + vertical + escape
        )
        base_len = np.linalg.norm(base_dir)
        if (
            base_len > 1e-8
            and np.linalg.norm(repulsion) > 1e-8
            and np.dot(fly_dir, base_dir) < 0.1 * base_len
        ):
            base_norm = base_dir / base_len
            rep_parallel = np.dot(repulsion, base_norm) * base_norm
            rep_perp = repulsion - rep_parallel
            fly_dir = base_dir + rep_perp

        fly_len = np.linalg.norm(fly_dir)
        if fly_len < 1e-8:
            return goal_dir_norm

        result = fly_dir / fly_len

        # ═══ Debug ═══
        self._fly_edge_debug = (
            f"strat=pf"
            f"|goal=[{goal_dir_norm[0]:.2f},"
            f"{goal_dir_norm[1]:.2f},"
            f"{goal_dir_norm[2]:.2f}]"
            f"|rep=[{repulsion[0]:.2f},"
            f"{repulsion[1]:.2f},"
            f"{repulsion[2]:.2f}]"
            f"|orb=[{orbit[0]:.2f},"
            f"{orbit[1]:.2f},"
            f"{orbit[2]:.2f}]"
            f"|vert=[{vertical[0]:.2f},"
            f"{vertical[1]:.2f},"
            f"{vertical[2]:.2f}]"
            f"|esc=[{escape[0]:.2f},"
            f"{escape[1]:.2f},"
            f"{escape[2]:.2f}]"
            f"|d={depth:.1f}"
        )

        return result

    def _determine_phase(
        self,
        state: np.ndarray,
        sensor_data: Dict[str, Any],
        current_pose: np.ndarray,
    ) -> Tuple[str, Optional[np.ndarray], str]:
        on_object = float(state[11]) > 0.5
        path_blocked = sensor_data.get("path_blocked", False)
        distance = float(state[13])
        depth = sensor_data.get("depth", 100.0)

        # ═══ ON SURFACE ═══
        if on_object:
            self._cached_orbit_direction = None
            self._orbit_direction_age = 0

            if path_blocked:
                stuck_threshold = self.config.get(
                    "stuck_threshold", 0.15
                )
                eff = self._compute_movement_efficiency(window=20)

                if eff < stuck_threshold:
                    fly_dir = self._compute_detach_fly_direction(
                        current_pose, sensor_data,
                    )
                    return (
                        "DETACH_NEEDED",
                        fly_dir,
                        f"stuck, consider detach "
                        f"(dist={distance:.0f}, "
                        f"eff={eff:.2f}, "
                        f"pb={path_blocked})",
                    )

                edge_dir = self._compute_crawl_to_edge_direction(
                    current_pose, sensor_data,
                )
                return (
                    "CRAWL_TO_EDGE",
                    edge_dir,
                    f"crawling to edge "
                    f"(dist={distance:.0f}, "
                    f"pb={path_blocked})",
                )

            return (
                "CRAWL_TO_GOAL",
                None,
                f"crawl to goal "
                f"(dist={distance:.0f}, "
                f"pb={path_blocked})",
            )

        # ═══ IN AIR ═══
        else:
            landing_threshold = 8.0 * self.action_space.free_step

            # EMERGENCY LANDING
            if depth < self.action_space.free_step:
                return (
                    "LAND",
                    None,
                    f"emergency landing, "
                    f"depth={depth:.1f}mm "
                    f"(dist={distance:.0f})",
                )

            # Close to goal + path clear → land
            if distance < landing_threshold and not path_blocked:
                self._cached_orbit_direction = None
                self._orbit_direction_age = 0
                return (
                    "LAND",
                    None,
                    f"near goal, landing "
                    f"(dist={distance:.0f})",
                )

            # Path blocked → bypass obstacle
            if path_blocked:
                pf_dir = self._compute_fly_around_obstacle(
                    current_pose, sensor_data
                )
                if pf_dir is not None:
                    return (
                        "FLY_TO_EDGE",
                        pf_dir,
                        f"pf_bypass "
                        f"(dist={distance:.0f}, "
                        f"depth={depth:.1f})",
                    )

                return (
                    "FLY_TO_GOAL",
                    None,
                    f"bypass fallback "
                    f"(dist={distance:.0f})",
                )

            # ═══ Path NOT blocked — hysteresis ═══
            path_clear_streak = getattr(
                self, "_path_clear_streak", 0
            )

            if path_clear_streak >= 3:
                self._cached_orbit_direction = None
                self._orbit_direction_age = 0
                return (
                    "FLY_TO_GOAL",
                    None,
                    f"path clear "
                    f"{path_clear_streak} steps "
                    f"(dist={distance:.0f})",
                )

            prev_phase = getattr(self, "_prev_phase", None)
            if prev_phase == "FLY_TO_EDGE":
                cached_dir = getattr(
                    self, "_cached_fly_direction", None,
                )
                if cached_dir is None:
                    cached_dir = getattr(
                        self, "_cached_orbit_direction", None,
                    )
                return (
                    "FLY_TO_EDGE",
                    cached_dir,
                    f"path clear but hysteresis "
                    f"(streak={path_clear_streak}, "
                    f"dist={distance:.0f})",
                )

            # Default: fly to goal
            self._cached_orbit_direction = None
            self._orbit_direction_age = 0
            return (
                "FLY_TO_GOAL",
                None,
                f"path clear, fly to goal "
                f"(dist={distance:.0f})",
            )
    
    # ══════════════════════════════════════════════════════════
    # COLLISION DETECTION
    # ══════════════════════════════════════════════════════════
    def _detect_collision(self, sensor_data):
        if sensor_data.get("passed_through", False):
            print(f"COLL_DIAG: passed_through")
            return "surface_violation"

        if sensor_data.get("detach_had_collision", False):
            print(f"COLL_DIAG: detach_collision")
            return "detach_collision"

        depth = sensor_data.get("depth", self.config["max_sensor_range"])

        was_on = (
            self._prev_sensor_data is not None
            and self._prev_sensor_data.get("on_object", False)
        )
        now_on = sensor_data.get("on_object", False)

        prev_depth = (
            self._prev_sensor_data.get(
                "depth", self.config["max_sensor_range"]
            )
            if self._prev_sensor_data is not None
            else self.config["max_sensor_range"]
        )

        if (
            was_on
            and prev_depth > 1.5
            and depth < self.config["min_valid_depth"]
        ):
            print(f"COLL_DIAG: depth_violation depth={depth:.3f}, "
                  f"prev_depth={prev_depth:.3f}, "
                  f"min_valid={self.config['min_valid_depth']}")
            return "surface_violation"

        if self._prev_sensor_data is not None and was_on and now_on:
            if sensor_data.get("edge_traversed", False):
                pass
            else:
                prev_normal = self._prev_sensor_data.get("point_normal")
                curr_normal = sensor_data.get("point_normal")
                if prev_normal is not None and curr_normal is not None:
                    dot = np.dot(np.array(prev_normal), np.array(curr_normal))
                    if dot < self.config["normal_flip_threshold"]:
                        print(f"COLL_DIAG: normal_flip dot={dot:.4f}, "
                              f"threshold={self.config['normal_flip_threshold']}, "
                              f"prev_n={[round(x,3) for x in prev_normal]}, "
                              f"curr_n={[round(x,3) for x in curr_normal]}, "
                              f"depth={depth:.1f}, prev_depth={prev_depth:.1f}")
                        return "surface_violation"

        if self._prev_sensor_data is not None:
            if was_on and not now_on:
                print(f"COLL_DIAG: lost_object depth={depth:.1f}")
                return "lost_object"

        return None

    # ══════════════════════════════════════════════════════════
    # REWARD
    # ══════════════════════════════════════════════════════════
    def compute_common_reward(
        self,
        state: np.ndarray,
        prev_state: np.ndarray,
        action_type: int,
        collision: Optional[str] = None,
        sensor_data: Optional[Dict] = None,
        prev_sensor_data: Optional[Dict] = None,
        current_pose: Optional[np.ndarray] = None,
    ) -> Tuple[float, bool, Optional[str], Dict[str, Any]]:
        """Common reward function for Q-store and SAC.

        Same logic as _compute_reward but accepts
        action_type (0-7) instead of discrete action
        index (0-23).

        Args:
            state: Current raw state vector.
            prev_state: Previous raw state vector.
            action_type: PSAC action type (0-7).
            collision: Collision string or None.
            sensor_data: Current sensor readings.
            prev_sensor_data: Previous sensor readings.
            current_pose: Current agent pose.

        Returns:
            (reward, done, termination_reason)
        """
        cfg = self.config
        reward = 0.0
        done = False
        termination_reason = None

        distance = state[13]
        prev_distance = prev_state[13]
        on_object = state[11]
        prev_on_object = prev_state[11]
        prev_alignment = prev_state[12]

        surface_step = self.action_space.surface_step

        curr_same_side = (
            sensor_data.get("same_side", True)
            if sensor_data is not None
            else True
        )

        phase = getattr(
            self, "_current_phase",
            "CRAWL_TO_GOAL",
        )

        # ═══ 1. Progress ═══
        progress_raw = prev_distance - distance
        progress = progress_raw

        distance_progress = float(prev_distance - distance)
        rim_progress = 0.0
        used_rim_shaping = False

        if (
            on_object < 0.5
            and phase == "FLY_TO_EDGE"
            and progress_raw < 0
        ):
            progress = progress_raw * 0.2

        if phase in (
            "CRAWL_TO_EDGE", "DETACH_NEEDED"
        ):
            # Bypass (diff_side): height progress instead of distance
            # before: progress_raw = prev_distance - distance
            progress_raw = prev_distance - distance
            progress = progress_raw

            same_side = True
            if sensor_data is not None:
                same_side = bool(sensor_data.get("same_side", True))

            # ...
            if phase in ("CRAWL_TO_EDGE", "DETACH_NEEDED"):
                if (on_object > 0.5) and (not same_side):
                    progress = 0.0  # disable distance shaping entirely

                    if sensor_data is not None and current_pose is not None:
                        is_hollow = bool(sensor_data.get("is_hollow", False))

                        # ─────────────────────────────────────────────
                        # HOLLOW: rim-based shaping (as before)
                        # ─────────────────────────────────────────────
                        if is_hollow:
                            up_dir = np.asarray(sensor_data.get("up_direction", [0, 0, 1]), dtype=float)
                            height_axis = int(np.argmax(np.abs(up_dir)))
                            up_sign = float(np.sign(up_dir[height_axis])) if abs(up_dir[height_axis]) > 1e-8 else 1.0

                            rim_h = sensor_data.get("open_edge_height", None)
                            if rim_h is not None:
                                prev_h = getattr(self, "_prev_pose_height", None)
                                if prev_h is None:
                                    h_prev = float(current_pose[height_axis])
                                else:
                                    h_prev = float(prev_h)

                                h_curr = float(current_pose[height_axis])

                                drim_prev = (float(rim_h) - h_prev) * up_sign
                                drim_curr = (float(rim_h) - h_curr) * up_sign
                                rim_progress = drim_prev - drim_curr  # >0 when moving toward rim

                                RIM_SCALE = float(cfg.get("reward_rim_progress_scale", 2.0))
                                reward += (rim_progress / max(surface_step, 1e-6)) * RIM_SCALE

                                used_rim_shaping = True
                                if rim_progress < 0:
                                    reward += -0.2

                        # ─────────────────────────────────────────────
                        # NON-HOLLOW THIN: edge-based shaping (NEW)
                        # ─────────────────────────────────────────────
                        else:
                            center_raw = sensor_data.get("object_center", None)
                            extents_raw = sensor_data.get("object_extents", None)
                            if center_raw is not None and extents_raw is not None:
                                center = np.asarray(center_raw, dtype=float)
                                extents = np.asarray(extents_raw, dtype=float)

                                # thin detection (same rule as _is_reachable_by_surface)
                                min_extent = float(np.min(extents))
                                max_extent = float(np.max(extents))
                                is_thin = (max_extent > 1e-8) and (min_extent < max_extent * 0.15)

                                if is_thin:
                                    thin_axis = int(np.argmin(extents))
                                    bbox_min = center - extents / 2.0
                                    bbox_max = center + extents / 2.0

                                    pos = np.asarray(current_pose[:3], dtype=float)

                                    # distance to nearest edge in the 2 non-thin axes
                                    edge_dist = None
                                    for ax in range(3):
                                        if ax == thin_axis:
                                            continue
                                        d1 = abs(pos[ax] - bbox_min[ax])
                                        d2 = abs(pos[ax] - bbox_max[ax])
                                        d = float(min(d1, d2))
                                        edge_dist = d if edge_dist is None else min(edge_dist, d)

                                    prev_edge = getattr(self, "_prev_edge_dist", None)
                                    if prev_edge is None or edge_dist is None:
                                        edge_progress = 0.0
                                    else:
                                        edge_progress = float(prev_edge - edge_dist)  # >0 when moving toward edge
                                    
                                    # store current for next step
                                    self._prev_edge_dist = float(edge_dist) if edge_dist is not None else None
                                    
                                    # NEW: reuse rim_progress for insertion/td_debug pipeline
                                    rim_progress = float(edge_progress)

                                    EDGE_SCALE = float(cfg.get("reward_edge_progress_scale", 2.0))
                                    reward += (edge_progress / max(surface_step, 1e-6)) * EDGE_SCALE
                                    used_rim_shaping = True  # reuse the flag meaning "used bypass shaping"

                                    if edge_progress < 0:
                                        reward += -0.2

                                else:
                                    # Not thin and not hollow: fall back to weak distance shaping (or do nothing)
                                    # Keeping your previous behavior: same-side bypass uses weak distance shaping.
                                    progress = (prev_distance - distance) * 0.1

                    else:
                        # Fallback (legacy): keep old norm_height shaping
                        if len(state) > 23 and len(prev_state) > 23:
                            height_progress = float(state[23] - prev_state[23])
                            reward += height_progress * 30.0

        detour_mode = (
            prev_alignment
            < cfg["detour_alignment_threshold"]
            and (
                prev_on_object > 0.5
                or collision == "lost_object"
            )
        )
        if detour_mode and progress_raw < 0.0:
            min_progress = (
                -surface_step
                * cfg[
                    "detour_negative_progress_clip_steps"
                ]
            )
            progress = max(
                progress_raw, min_progress
            )

        reward += (
            progress
            / surface_step
            * cfg["reward_progress"]
        )

        if on_object > 0.5:
            efficiency = (
                self._compute_movement_efficiency(
                    window=20
                )
            )
            if efficiency < 0.1:
                reward += -0.3

        # ═══ 1.5 Subgoal shaping ═══
        use_alignment_potential = True
        if sensor_data is not None:
            if (state[11] > 0.5) and (not sensor_data.get("same_side", True)) and (phase in ("CRAWL_TO_EDGE","DETACH_NEEDED")):
                use_alignment_potential = False  # rim shaping handles it better

        if use_alignment_potential:
            phi_current = self._subgoal_potential(state)
            phi_prev = self._subgoal_potential(prev_state)
            subgoal_shaping = self.gamma * phi_current - phi_prev
            subgoal_shaping = float(np.clip(subgoal_shaping, -3.0, 3.0))
            reward += subgoal_shaping

        # ═══ 2. Goal reached ═══
        if distance < cfg["goal_threshold"]:
            reward += cfg["reward_goal_reached"]
            done = True
            termination_reason = "goal_reached"

        # ═══ 3. Step penalty ═══
        reward += cfg["reward_step_penalty"]

        # ═══ 3.5 Risky free on surface ═══
        # action_type=1 is MoveLinear
        if (
            action_type == 1
            and prev_on_object > 0.5
        ):
            reward += -2.0

        # ═══ 3.6 Flying too far ═══
        if (
            on_object < 0.5
            and sensor_data is not None
        ):
            extents = sensor_data.get(
                "object_extents", [84, 84, 84]
            )
            max_extent = float(max(extents))
            if distance > max_extent * 1.5:
                reward += -2.0

        # ═══ 4. Collision ═══
        if collision == "surface_violation":
            reward += cfg[
                "reward_surface_violation"
            ]
            done = True
            termination_reason = (
                "collision_surface_violation"
            )
        elif collision == "detach_collision":
            reward += cfg[
                "reward_surface_violation"
            ]
            done = True
            termination_reason = (
                "collision_surface_violation"
            )
        elif collision == "lost_object":
            if action_type != 7:  # not Detach
                reward += cfg[
                    "reward_drifted_away"
                ]

        # ═══ 4.6 Detach in air ═══
        if (
            action_type == 7
            and prev_on_object < 0.5
        ):
            reward += -5.0

        # ═══ 5. Near goal on surface ═══
        near_radius = surface_step * 3
        if distance < near_radius and on_object > 0.5:
            if sensor_data is None or sensor_data.get("same_side", True):
                reward += cfg["reward_near_goal_on_surface"]

        # ═══ 6.2 Successful landing ═══
        curr_path_blocked = (
            sensor_data.get("path_blocked", False)
            if sensor_data is not None
            else False
        )
        successful_landing = (
            prev_on_object < 0.5
            and on_object > 0.5
            and collision is None
            and not curr_path_blocked
        )
        if successful_landing:
            landing_radius = 8.0 * surface_step
            landing_quality = max(
                0.0,
                1.0 - distance / landing_radius,
            )
            reward += 8.0 * landing_quality

        # ═══ 6.5 Correct crawl bonus ═══
        if (
            on_object > 0.5
            and phase == "CRAWL_TO_GOAL"
            and progress_raw > 0.1
        ):
            reward += 0.2

        # ═══ 6.6/6.7 Fly alignment ═══
        if (
            on_object < 0.5
            and current_pose is not None
        ):
            from scipy.spatial.transform import (
                Rotation as R,
            )

            if (
                phase == "FLY_TO_EDGE"
            ):
                subgoal_dir = getattr(
                    self,
                    "_current_subgoal_dir",
                    None,
                )
                if subgoal_dir is not None:
                    rot = R.from_euler(
                        "xyz",
                        current_pose[3:6],
                        degrees=True,
                    )
                    forward = rot.apply(
                        [0, 0, -1]
                    )
                    curr_a = float(
                        np.dot(
                            forward, subgoal_dir
                        )
                    )
                    prev_a = getattr(
                        self,
                        "_prev_subgoal_alignment",
                        None,
                    )
                    if prev_a is not None:
                        reward += (
                            (curr_a - prev_a)
                            * 2.0
                        )
                    self._prev_subgoal_alignment = (
                        curr_a
                    )
                else:
                    self._prev_subgoal_alignment = (
                        None
                    )

            elif phase in (
                "FLY_TO_GOAL", "LAND"
            ):
                goal = self._current_goal
                if goal is not None:
                    goal_dir = (
                        goal[:3]
                        - current_pose[:3]
                    )
                    goal_dist = np.linalg.norm(
                        goal_dir
                    )
                    if goal_dist > 1e-8:
                        goal_dir /= goal_dist
                        rot = R.from_euler(
                            "xyz",
                            current_pose[3:6],
                            degrees=True,
                        )
                        forward = rot.apply(
                            [0, 0, -1]
                        )
                        curr_a = float(
                            np.dot(
                                forward,
                                goal_dir,
                            )
                        )
                        prev_a = getattr(
                            self,
                            "_prev_goal_alignment",
                            None,
                        )
                        if prev_a is not None:
                            reward += (
                                (curr_a - prev_a)
                                * 2.0
                            )
                        self._prev_goal_alignment = (
                            curr_a
                        )
                    else:
                        self._prev_goal_alignment = (
                            None
                        )
                self._prev_subgoal_alignment = (
                    None
                )
            else:
                self._prev_subgoal_alignment = (
                    None
                )
                self._prev_goal_alignment = None

        # ═══ 7. Timeout ═══
        if self._steps >= cfg["max_steps_per_goal"]:
            reward += cfg["reward_timeout"]
            done = True
            if termination_reason is None:
                termination_reason = "timeout"

        if current_pose is not None and sensor_data is not None:
            up_dir = np.asarray(sensor_data.get("up_direction", [0, 0, 1]), dtype=float)
            height_axis = int(np.argmax(np.abs(up_dir)))
            self._prev_pose_height = float(current_pose[height_axis])

        info = {
            "phase": phase,
            "distance_progress": float(distance_progress),
            "rim_progress": float(rim_progress),
            "used_rim_shaping": bool(used_rim_shaping),
            "same_side": bool(curr_same_side),
            "path_blocked": bool(curr_path_blocked),
            "on_object": bool(on_object > 0.5),
            "depth": float(sensor_data.get("depth", 100.0)) if sensor_data is not None else None,
        }

        return reward, done, termination_reason, info
    
    def _compute_reward(
        self, state, prev_state, action,
        collision, sensor_data=None,
        prev_sensor_data=None,
        current_pose=None,
    ):
        """Q-store reward = common + Q-specific."""
        # Map discrete action to action_type
        action_type, _ = (
            ExperienceExtractor.DISCRETE_TO_PSAC
            .get(action, (0, lambda c: []))
        )
        # Вызвать только тип, не params
        action_type = (
            ExperienceExtractor
            .DISCRETE_TO_PSAC[action][0]
        )

        reward, done, termination_reason, info = (
            self.compute_common_reward(
                state=state,
                prev_state=prev_state,
                action_type=action_type,
                collision=collision,
                sensor_data=sensor_data,
                prev_sensor_data=prev_sensor_data,
                current_pose=current_pose,
            )
        )

        # ═══ Q-specific: collision stats ═══
        if collision in (
            "surface_violation",
            "detach_collision",
        ):
            action_name = (
                self.action_space.get_info(action)
                .name
                if action is not None
                else "unknown"
            )
            self._collision_stats[action_name] = (
                self._collision_stats.get(
                    action_name, 0
                )
                + 1
            )

        return reward, done, termination_reason, info
    
    def _subgoal_potential(self, state: np.ndarray) -> float:
        """Potential function for subgoal reward shaping.

        Encourages agent to move toward object edge (alignment -> 0)
        when goal is behind the object (alignment < 0).

        Based on Ng et al. (1999): potential-based shaping preserves
        optimal policy while accelerating learning.
        """
        alignment = float(state[12])
        on_object = float(state[11])

        if alignment >= 0.0:
            return 0.0

        SHAPING_SCALE = 2.0

        if on_object > 0.5:
            # On surface: potential grows as alignment approaches 0 (edge)
            potential = (1.0 + alignment) * SHAPING_SCALE
            return max(potential, 0.0)
        else:
            # In air: smaller potential for flying toward edge
            potential = (1.0 + alignment) * SHAPING_SCALE * 0.3
            return max(potential, 0.0)

    # ══════════════════════════════════════════════════════════
    # ACTION SELECTION
    # ══════════════════════════════════════════════════════════
    def select_heuristic_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
        *,
        explain: bool = False,
    ):
        """
        Unified heuristic-only policy proposal (may include forced detach logic).
        Returns discrete 24-action index.
        """
        action_index, _ = self.select_action(
            state=state,
            current_pose=current_pose,
            sensor_data=sensor_data,
            epsilon=1.0,
            strategic_epsilon=1.0,
            temperature_override=self.temperature_override,
            explain=explain,
            deterministic=True,
        )

        if not explain:
            return action_index, None

        # Lightweight explanation: reuse state debug builder
        dbg = self.get_state_debug_info(
            state=state,
            current_pose=current_pose,
            sensor_data=sensor_data,
            chosen_action=action_index,
            probs=None,
            q_values=None,
            q_confidence=None,
            strategic_source="heuristic_only",
        )
        return action_index, {"interpretation": dbg, "chosen_action": action_index}

    def _choose_action_heuristic_old(self, state, current_pose, sensor_data):
        heuristic, _ = self._compute_heuristic_bias(
            state=state,
            current_pose=current_pose,
            sensor_data=sensor_data,
            prev_action=self._last_action,
        )
        combined = self.apply_action_mask(heuristic, state)
        action_index = None
        current_phase = getattr(self, "_current_phase", "CRAWL_TO_GOAL")
        on_object = state[11] > 0.5
        self._episode_phase_counts[current_phase] = self._episode_phase_counts.get(current_phase, 0) + 1

        if on_object:
            same_side = sensor_data.get("same_side", True)
            path_blocked = sensor_data.get("path_blocked", False)
            strategic_h = self._compute_strategic_heuristic(current_phase, on_object=True)
            if (
                strategic_h[1] > strategic_h[0]
                and self._can_detach(state)
                and (path_blocked)
            ):
                action_index = self.action_space.IDX_DETACH
                self._strategic_stats["detach_memory_triggered"] += 1
                t_state = self._compute_detach_transition_state(
                    state, sensor_data,
                    movement_efficiency=self._compute_movement_efficiency(window=20),
                )
                self._pending_strategic_detach.append({
                    "state": t_state.copy(),
                    "step": len(self._episode_transitions),
                    "phase_was_detach_needed": current_phase == "DETACH_NEEDED",
                    "path_blocked_before": path_blocked,
                    "dist_before": float(state[13]),
                })
            else:
                if path_blocked:
                    self._strategic_stats["detach_heuristic_fallback"] += 1

        elif not on_object:
            path_blocked = sensor_data.get("path_blocked", False)
            if path_blocked:
                if self._current_phase != "FLY_TO_EDGE":
                    self._current_phase = "FLY_TO_EDGE"
                self._strategic_stats["direction_memory_keep_edge"] += 1
            else:
                if self._current_phase == "FLY_TO_EDGE":
                    self._current_phase = "FLY_TO_GOAL"
                    self._cached_fly_direction = None
                self._strategic_stats["direction_memory_to_goal"] += 1
            if not path_blocked:
                self._path_clear_streak += 1
            else:
                self._path_clear_streak = 0

        self._prev_phase = current_phase

        if action_index is None:
            action_index = int(np.argmax(combined))

        if action_index == self.action_space.IDX_DETACH and on_object:
            already_recorded = (
                self._pending_strategic_detach
                and self._pending_strategic_detach[-1]["step"] == len(self._episode_transitions)
            )
            if not already_recorded:
                same_side = sensor_data.get("same_side", True)
                path_blocked = sensor_data.get("path_blocked", False)
                t_state = self._compute_detach_transition_state(
                    state, sensor_data,
                    movement_efficiency=self._compute_movement_efficiency(window=20),
                )
                self._pending_strategic_detach.append({
                    "state": t_state.copy(),
                    "step": len(self._episode_transitions),
                    "phase_was_detach_needed": current_phase == "DETACH_NEEDED",
                    "same_side_before": same_side,
                    "path_blocked_before": path_blocked,
                    "dist_before": float(state[13]),
                })

        chosen_name = self.action_space.get_info(action_index).name
        if chosen_name == "detach":
            self._consecutive_detach_count += 1
        else:
            self._consecutive_detach_count = 0

        return action_index

    def apply_action_mask(
        self, values: np.ndarray, state: np.ndarray
    ) -> np.ndarray:
        """Apply physical action masks."""
        masked = values.copy()
        on_object = state[11] > 0.5

        if on_object:
            masked[self.action_space.IDX_FREE_FORWARD] = -1e9
            masked[self.action_space.IDX_FREE_FORWARD_SMALL] = -1e9
            masked[self.action_space.IDX_FREE_BACKWARD] = -1e9
            masked[self.action_space.IDX_DETACH] = -1e9
        else:
            for idx in range(8):
                masked[idx] = -1e9
            masked[self.action_space.IDX_DETACH] = -1e9

        if self._consecutive_detach_count >= 3:
            masked[self.action_space.IDX_DETACH] = -1e9

        return masked
    
    def _get_learning_rate(self) -> float:
        if self.is_training:
            return self.alpha
        return self.alpha * self.eval_alpha_multiplier

    def _apply_success_backup_updates(self) -> None:
        """Apply backward updates along successful trajectory.

        Lambda-return: propagates discounted return backward
        through the trajectory with exponential decay.
        
        Critical Action Bonus REMOVED — credit assignment for detach
        is handled by strategic level in _on_episode_done.
        """
        if not self.success_backup_enabled:
            return
        if not self._episode_transitions:
            return

        # ═══ Standard lambda-return backup ═══
        if self.success_backup_steps > 0:
            k = min(
                self.success_backup_steps, len(self._episode_transitions)
            )
        else:
            k = len(self._episode_transitions)
        tail = self._episode_transitions[-k:]
        base_alpha = (
            self._get_learning_rate()
            * self.success_backup_alpha_multiplier
        )
        if base_alpha <= 0.0:
            return

        g_return = 0.0
        for depth, tr in enumerate(reversed(tail)):
            g_return = tr["reward"] + self.gamma * g_return
            lr = base_alpha * (self.success_backup_lambda ** depth)
            fake_sd = {
                "path_blocked": bool(tr.get("path_blocked", False)),
                "same_side": bool(tr.get("same_side", True)),
            }
            store = self._select_store(tr["state"], fake_sd)
            store.update_q_value(
                tr["state"],
                tr["action"],
                g_return,
                lr,
                update_q=True,
                allow_insert=False,
                count_visit=False,
                touch_recency=True,
            )

        # ═══ Critical Action Bonus — REMOVED ═══
        # Was: directly boosting Q-values for detach actions.
        # Now handled by strategic_detach store in _on_episode_done
        # with proper same_side/path_blocked based rewards.

        logger.debug(
            "Applied success backup: k=%d, base_alpha=%.4f, "
            "lambda=%.3f",
            k,
            base_alpha,
            self.success_backup_lambda,
        )

    def _get_current_epsilon(self):
        if self.is_training:
            return self.epsilon
        return self.eval_epsilon

    def _generate_choice_interpretation(
        self,
        action_index,
        is_random,
        q_recommends,
        h_recommends,
        dominant_heuristic,
        eps,
        confidence,
        blend,
        is_strategic_override,
    ) -> str:
        action_name = self.action_space.get_info(action_index).name
        q_action_name = self.action_space.get_info(q_recommends).name
        h_action_name = self.action_space.get_info(h_recommends).name

        if is_random:
            return (
                f"##### Random: {action_name} - {action_index} "
                f"epsilon {eps}."
            )
        if is_strategic_override:
            return (
                f"##### Strategic: {action_name} - {action_index} "
                f"epsilon {eps}."
            )

        return (
            f"##### Softmax; {action_name}, confidence {confidence:.0%}). "
            f"blend: {blend}. "
            f"Q recommends: {q_action_name} - {q_recommends}; "
            f"Heuristics: {h_action_name} - {h_recommends}. "
        )

    def _build_tangent_basis(
        self,
        rot: R,
        normal: np.ndarray,
    ) -> tuple:
        """Build tangent basis (tb1, tb2) from agent rotation and surface normal.
        
        Used by both _compute_state (for p2d) and _compute_heuristic_bias
        (for action scoring). Must be identical in both places so that
        p2d coordinates directly correspond to action directions.
        
        tb1 corresponds to action 0° direction.
        tb2 corresponds to action 90° direction.
        Action i at angle a: v = cos(a)*tb1 + sin(a)*tb2
        
        Args:
            rot: Agent rotation (scipy Rotation).
            normal: Unit surface normal in world frame.
        
        Returns:
            (tb1, tb2) - orthonormal vectors in tangent plane (world frame).
            Returns (None, None) if degenerate.
        """
        n_hat = normal
        
        right_world = rot.apply([1.0, 0.0, 0.0])
        tb1 = right_world - np.dot(right_world, n_hat) * n_hat
        tb1_norm = np.linalg.norm(tb1)
        
        if tb1_norm < 1e-8:
            up_world = rot.apply([0.0, 1.0, 0.0])
            tb1 = up_world - np.dot(up_world, n_hat) * n_hat
            tb1_norm = np.linalg.norm(tb1)
        
        if tb1_norm < 1e-8:
            tmp = np.array([0.0, 1.0, 0.0])
            if abs(np.dot(tmp, n_hat)) > 0.9:
                tmp = np.array([0.0, 0.0, 1.0])
            tb1 = np.cross(n_hat, tmp)
            tb1_norm = np.linalg.norm(tb1)
        
        if tb1_norm < 1e-8:
            return None, None
        
        tb1 = tb1 / tb1_norm
        tb2 = np.cross(n_hat, tb1)
        tb2_norm = np.linalg.norm(tb2)
        if tb2_norm < 1e-8:
            return None, None
        tb2 = tb2 / tb2_norm
        
        return tb1, tb2

    def _choose_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
        explain: bool = False,
        deterministic: bool = False,
    ):
        store = self._select_store(state, sensor_data)
        if store.name == "surface_bypass" and store.next_id == 0:
            store = self.q_store_surface
        # q_values = store.get_q_values(state)
        q_values, q_confidence = store.get_q_values_with_confidence(state)

        # ═══ DEBUG: nearest point info ═══
        if store.next_id > 0:
            _dbg_norm = store._normalize(state)
            _dbg_k = min(3, store.next_id)
            _dbg_labels, _dbg_dists = store._index.knn_query(
                _dbg_norm.reshape(1, -1), k=_dbg_k
            )
            _dbg_nn_info = []
            for _i in range(_dbg_k):
                _lbl = _dbg_labels[0][_i]
                if _lbl in store.points:
                    _pt = store.points[_lbl]
                    _raw_p2d = _pt.raw_state[20:22] if len(_pt.raw_state) > 21 else [0, 0]
                    _sq = _pt.q_values[:8]
                    _si = np.argsort(_sq)[::-1]
                    _t3 = "/".join(f"a{_si[j]}={_sq[_si[j]]:.1f}" for j in range(3))
                    _spr = float(_sq[_si[0]] - _sq[_si[1]])
                    _dbg_nn_info.append(
                        f"id={_lbl}"
                        f"|d={_dbg_dists[0][_i]:.3f}"
                        f"|p2d=[{_raw_p2d[0]:.2f},{_raw_p2d[1]:.2f}]"
                        f"|q=[{_t3}]"
                        f"|spr={_spr:.1f}"
                        f"|vis={_pt.visit_count}"
                    )
            _dbg_nn_str = " | ".join(_dbg_nn_info)
        else:
            _dbg_nn_str = "empty"
            
        heuristic, heuristic_components = (
            self._compute_heuristic_bias(
                state=state,
                current_pose=current_pose,
                sensor_data=sensor_data,
                prev_action=self._last_action,
            )
        )
        phase_eff = self._compute_movement_efficiency(window=20)
        phase_thr = self.config.get("stuck_threshold", 0.15)

        q_norm = self._normalize_values(q_values)
        h_norm = self._normalize_values(heuristic)

        best_q_action = int(np.argmax(q_values))
        best_h_action = int(np.argmax(heuristic))

        eps = self._get_current_epsilon()

        has_q_data = (
            store.next_id > 0
            and np.max(np.abs(q_values)) > 1e-6
        )

        if has_q_data:
            combined = (1 - eps) * q_norm + eps * h_norm
            temperature = np.clip(0.5 * eps, 0.01, 0.5)
        else:
            combined = h_norm.copy()
            temperature = 0.02

        # Warmup: pure heuristic with greedy selection
        warmup_episodes = int(
            self.config.get("warmup_episodes", 0)
        )
        if (
            warmup_episodes > 0
            and self._total_episodes <= warmup_episodes
            and self.is_training
        ):
            combined = h_norm.copy()
            temperature = 0.001

        if self.temperature_override is not None:
            temperature = self.temperature_override

        # ═══ ACTION MASK ═══
        combined = self.apply_action_mask(combined, state)

        is_random_override = False
        is_strategic_override = False
        action_index = None
        strategic_source = None

        current_phase = getattr(self, "_current_phase", "CRAWL_TO_GOAL")
        on_object = state[11] > 0.5

        self._episode_phase_counts[current_phase] = (
            self._episode_phase_counts.get(current_phase, 0) + 1
        )

        # ═══ DETACH_NEEDED: forced detach, bypasses strategic Q ═══
        if (
            current_phase == "DETACH_NEEDED"
            and on_object
            and self._can_detach(state)
        ):
            same_side = sensor_data.get("same_side", True)
            path_blocked = sensor_data.get("path_blocked", False)
            if path_blocked:
                action_index = self.action_space.IDX_DETACH
                strategic_source = "forced_detach(phase=DETACH_NEEDED)"

                # Record for retrospective learning
                t_state = self._compute_detach_transition_state(
                    state, sensor_data,
                    movement_efficiency=self._compute_movement_efficiency(window=20),
                )
                self._pending_strategic_detach.append({
                    "state": t_state.copy(),
                    "step": len(self._episode_transitions),
                    "phase_was_detach_needed": True,
                    "same_side_before": same_side,
                    "path_blocked_before": path_blocked,
                    "dist_before": float(state[13]),
                })
                self._strategic_stats["detach_memory_triggered"] += 1

        # ═══ Strategic level (only when NOT forced) ═══
        if action_index is None:

            s_eps = self.strategic_epsilon
            cfg = self.config

            if on_object:
                same_side = sensor_data.get("same_side", True)
                path_blocked = sensor_data.get("path_blocked", False)

                t_state = self._compute_detach_transition_state(
                    state, sensor_data,
                    movement_efficiency=self._compute_movement_efficiency(window=20),
                )
                strategic_q = self.strategic_detach.get_q_values(t_state)
                strategic_h = self._compute_strategic_heuristic(
                    current_phase, on_object=True
                )

                strategic_combined, blend_debug = self._strategic_blend(
                    q_values=strategic_q,
                    h_values=strategic_h,
                    epsilon=s_eps,
                    store=self.strategic_detach,
                    t_state=t_state,
                    q_scale=0.3,
                    h_scale=3.0,
                    min_visits=15,
                )

                should_switch = (
                    strategic_combined[1] > strategic_combined[0]
                )

                if (
                    should_switch
                    and self._can_detach(state)
                    and path_blocked
                ):
                    action_index = self.action_space.IDX_DETACH
                    strategic_source = (
                        f"detach_switch("
                        f"q=[{strategic_q[0]:.2f},"
                        f"{strategic_q[1]:.2f}],"
                        f"h=[{strategic_h[0]:.1f},"
                        f"{strategic_h[1]:.1f}],"
                        f"vis={blend_debug['nn_visits']},"
                        f"qw={blend_debug['q_weight']:.2f},"
                        f"bm={blend_debug['blended_margin']:.3f},"
                        f"eps={s_eps:.2f})"
                    )
                    self._strategic_stats["detach_memory_triggered"] += 1

                    self._pending_strategic_detach.append({
                        "state": t_state.copy(),
                        "step": len(self._episode_transitions),
                        "phase_was_detach_needed": (
                            current_phase == "DETACH_NEEDED"
                        ),
                        "same_side_before": same_side,
                        "path_blocked_before": path_blocked,
                        "dist_before": float(state[13]),
                    })
                else:
                    if path_blocked:
                        strategic_source = (
                            f"detach_stay("
                            f"q=[{strategic_q[0]:.2f},"
                            f"{strategic_q[1]:.2f}],"
                            f"vis={blend_debug['nn_visits']},"
                            f"qw={blend_debug['q_weight']:.2f},"
                            f"bm={blend_debug['blended_margin']:.3f},"
                            f"eps={s_eps:.2f})"
                        )
                        self._strategic_stats[
                            "detach_heuristic_fallback"
                        ] += 1

            elif not on_object:
                d_state = self._compute_direction_transition_state(
                    state, sensor_data, current_pose
                )
                strategic_q = self.strategic_direction.get_q_values(
                    d_state
                )

                path_blocked = sensor_data.get("path_blocked", False)

                strategic_h = np.zeros(2)
                if path_blocked:
                    strategic_h[1] += 3.0
                    strategic_h[0] -= 1.0
                else:
                    strategic_h[0] += 3.0
                    strategic_h[1] -= 3.0

                dir_combined, dir_blend_debug = self._strategic_blend(
                    q_values=strategic_q,
                    h_values=strategic_h,
                    epsilon=s_eps,
                    store=self.strategic_direction,
                    t_state=d_state,
                    q_scale=0.2,
                    h_scale=3.0,
                    min_visits=10,
                )

                should_bypass = dir_combined[1] > dir_combined[0]

                if should_bypass:
                    if self._current_phase != "FLY_TO_EDGE":
                        self._current_phase = "FLY_TO_EDGE"
                    strategic_source = (
                        f"direction_bypass("
                        f"q=[{strategic_q[0]:.2f},"
                        f"{strategic_q[1]:.2f}],"
                        f"h=[{strategic_h[0]:.1f},"
                        f"{strategic_h[1]:.1f}],"
                        f"vis={dir_blend_debug['nn_visits']},"
                        f"qw={dir_blend_debug['q_weight']:.2f},"
                        f"bm={dir_blend_debug['blended_margin']:.3f},"
                        f"eps={s_eps:.2f})"
                    )
                    self._strategic_stats[
                        "direction_memory_keep_edge"
                    ] += 1
                else:
                    if self._current_phase == "FLY_TO_EDGE":
                        self._current_phase = "FLY_TO_GOAL"
                        self._cached_fly_direction = None
                    strategic_source = (
                        f"direction_goal("
                        f"q=[{strategic_q[0]:.2f},"
                        f"{strategic_q[1]:.2f}],"
                        f"h=[{strategic_h[0]:.1f},"
                        f"{strategic_h[1]:.1f}],"
                        f"vis={dir_blend_debug['nn_visits']},"
                        f"qw={dir_blend_debug['q_weight']:.2f},"
                        f"bm={dir_blend_debug['blended_margin']:.3f},"
                        f"eps={s_eps:.2f})"
                    )
                    self._strategic_stats[
                        "direction_memory_to_goal"
                    ] += 1

                if not path_blocked:
                    self._path_clear_streak += 1
                else:
                    self._path_clear_streak = 0

            self._prev_phase = current_phase

        # ═══ SOFTMAX SAMPLING (tactical level) ═══
        if action_index is None:
            if deterministic:
                # Fully deterministic: greedy argmax on combined
                action_index = int(np.argmax(combined))
                probs = np.zeros(self.num_actions)
                probs[action_index] = 1.0
                is_random_override = False
            else:
                v = combined / temperature
                v = v - np.max(v)
                exp_v = np.exp(v)
                probs = exp_v / exp_v.sum()

                p_random = 0.02 * eps
                if np.random.random() < p_random:
                    is_random_override = True
                    valid_mask = np.ones(
                        self.num_actions, dtype=bool
                    )
                    masked_check = self.apply_action_mask(
                        np.zeros(self.num_actions), state
                    )
                    valid_mask[masked_check < -1e8] = False
                    if (
                        state[11] > 0.5
                        and state[13] < 5.0 * self.action_space.surface_step
                    ):
                        valid_mask[self.action_space.IDX_DETACH] = False

                    valid_indices = np.where(valid_mask)[0]
                    action_index = int(np.random.choice(valid_indices))
                    probs = np.zeros(self.num_actions)
                    probs[action_index] = 1.0
                else:
                    action_index = int(
                        np.random.choice(len(probs), p=probs)
                    )
        else:
            probs = np.zeros(self.num_actions)
            probs[action_index] = 1.0

        # ═══ RECORD PENDING TRANSITIONS ═══
        if (
            action_index == self.action_space.IDX_DETACH
            and on_object
        ):
            already_recorded = (
                self._pending_strategic_detach
                and self._pending_strategic_detach[-1]["step"]
                == len(self._episode_transitions)
            )
            if not already_recorded:
                same_side = sensor_data.get("same_side", True)
                path_blocked = sensor_data.get("path_blocked", False)
                t_state = self._compute_detach_transition_state(
                    state,
                    sensor_data,
                    movement_efficiency=self._compute_movement_efficiency(window=20),
                )
                self._pending_strategic_detach.append({
                    "state": t_state.copy(),
                    "step": len(self._episode_transitions),
                    "phase_was_detach_needed": (
                        current_phase == "DETACH_NEEDED"
                    ),
                    "same_side_before": same_side,
                    "path_blocked_before": path_blocked,
                    "dist_before": float(state[13]),
                })

        self._prev_phase = current_phase

        if not explain:
            return action_index, None

        # Heuristic contribution summary (kept for explanation dict)
        contributions = {
            name: float(np.max(bias))
            for name, bias in heuristic_components.items()
        }
        dominant_heuristic = (
            max(contributions, key=contributions.get)
            if contributions
            else "none"
        )

        confidence = float(probs[action_index])

        explanation = {
            "chosen_action": {
                "index": action_index,
                "name": self.action_space.get_info(action_index).name,
                "probability": confidence,
            },
            "sampling_method": (
                "strategic_override"
                if is_strategic_override
                else "random_exploration"
                if is_random_override
                else "softmax_sampling"
            ),
            "strategic_source": strategic_source,
            "temperature": temperature,
            "epsilon": eps,
            "has_q_data": has_q_data,
            "blend": (
                f"{(1-eps)*100:.0f}% Q + {eps*100:.0f}% heuristic"
                if has_q_data
                else "100% heuristic"
            ),
            "is_random_override": is_random_override,
            "action_probabilities": {
                self.action_space.get_info(i).name: float(probs[i])
                for i in range(self.num_actions)
            },
            "advice": {
                "q_recommends": {
                    "index": best_q_action,
                    "name": self.action_space.get_info(best_q_action).name,
                },
                "heuristic_recommends": {
                    "index": best_h_action,
                    "name": self.action_space.get_info(best_h_action).name,
                },
            },
            "dominant_heuristic": dominant_heuristic,
            "heuristic_contributions": contributions,
            "confidence": confidence,
            "is_confident": confidence > 0.7,
            "interpretation": self._generate_choice_interpretation(
                action_index=action_index,
                is_random=is_random_override,
                q_recommends=best_q_action,
                h_recommends=best_h_action,
                dominant_heuristic=dominant_heuristic,
                eps=eps,
                confidence=confidence,
                blend=(
                    f"{(1-eps)*100:.0f}% Q + {eps*100:.0f}% heuristic"
                    if has_q_data
                    else "100% heuristic"
                ),
                is_strategic_override=is_strategic_override,
            ),
        }

        # consecutive detach tracking (kept)
        chosen_name = self.action_space.get_info(action_index).name
        if chosen_name == "detach":
            self._consecutive_detach_count += 1
        else:
            self._consecutive_detach_count = 0

        # Keep phase/strategic tags (kept)
        explanation["interpretation"] = (
            f"[phase={current_phase}] " + explanation["interpretation"]
        )
        if strategic_source:
            explanation["interpretation"] = (
                f"[strategic={strategic_source}] " + explanation["interpretation"]
            )

        # ═══ Unified heavy debug prefix (NEW единственный) ═══
        debug_prefix = self.get_state_debug_info(
            state=state,
            current_pose=current_pose,
            sensor_data=sensor_data,
            store=store,
            q_values=q_values,
            q_confidence=q_confidence,
            nn_debug=_dbg_nn_str,
            probs=probs,
            chosen_action=action_index,
            strategic_source=strategic_source,
        )

        explanation["interpretation"] = (
            debug_prefix + " " + explanation["interpretation"]
        )
        return action_index, explanation
        
    def _can_detach(self, state: np.ndarray) -> bool:
        """Check if detach is allowed (anti-spam guards)."""
        recent_detach = sum(
            1
            for tr in self._episode_transitions[-5:]
            if tr["action"] == self.action_space.IDX_DETACH
        )
        last_was_detach = (
            self._last_action == self.action_space.IDX_DETACH
        )
        close_to_goal = (
            float(state[13]) < 3.0 * self.action_space.surface_step
        )
        return (
            recent_detach < 1
            and not last_was_detach
            and not close_to_goal
        )

    def _strategic_blend(
        self,
        q_values: np.ndarray,      # [q_stay, q_switch] raw from store
        h_values: np.ndarray,      # [h_stay, h_switch] from heuristic
        epsilon: float,             # strategic epsilon
        store: HNSWStateStore,      # for visit count
        t_state: np.ndarray,        # query state (5D)
        q_scale: float = 0.3,      # typical Q margin magnitude
        h_scale: float = 3.0,      # typical H margin magnitude
        min_visits: int = 15,       # visits needed for full Q trust
    ) -> Tuple[np.ndarray, dict]:
        """Blend Q and heuristic for binary strategic decision.
        
        Solves two problems:
        1. Scale mismatch: Q in [-1,+1], H in [-3,+3] — tanh normalizes both
        2. Low data: visit-based confidence gates Q influence
        
        At low visits: pure heuristic (safe default)
        At high visits + low epsilon: Q dominates (learned behavior)
        """
        q_margin = float(q_values[1] - q_values[0])
        h_margin = float(h_values[1] - h_values[0])
        
        # Normalize margins to [-1, +1] via tanh
        q_signal = float(np.tanh(q_margin / max(q_scale, 1e-8)))
        h_signal = float(np.tanh(h_margin / max(h_scale, 1e-8)))
        
        # Visit-based confidence: 0 at 0 visits, 1.0 at min_visits
        nn_visits = store.get_nearest_visits(t_state)

        # Store must have minimum coverage to be trusted
        MIN_STORE_POINTS = 10
        if store.next_id < MIN_STORE_POINTS:
            q_confidence = 0.0
        else:
            q_confidence = float(np.clip(nn_visits / max(min_visits, 1), 0.0, 1.0))
        
        # Weights: Q gets weight only when confident AND epsilon allows
        q_weight = (1.0 - epsilon) * q_confidence
        h_weight = 1.0 - q_weight
        
        blended_margin = q_weight * q_signal + h_weight * h_signal
        
        result = np.array([-blended_margin / 2.0, blended_margin / 2.0])
        
        debug = {
            "q_margin": round(q_margin, 4),
            "h_margin": round(h_margin, 4),
            "q_signal": round(q_signal, 3),
            "h_signal": round(h_signal, 3),
            "nn_visits": nn_visits,
            "q_confidence": round(q_confidence, 3),
            "q_weight": round(q_weight, 3),
            "h_weight": round(h_weight, 3),
            "blended_margin": round(blended_margin, 4),
        }
        
        return result, debug

    def _is_making_orbit_progress(self, window: int = 5) -> bool:
        """Check if agent is making progress while orbiting.

        Uses distance history: if min distance in last N steps
        is less than min distance in N steps before that,
        the orbit is productive.

        Args:
            window: Number of steps to check.

        Returns:
            True if orbit is productive.
        """
        if len(self._distance_history) < window * 2:
            return False  # Not enough data, don't assume progress

        recent = self._distance_history[-window:]
        previous = self._distance_history[-window * 2:-window]

        min_recent = min(recent)
        min_previous = min(previous)

        # Require real improvement, no tolerance
        return min_recent < min_previous
    
    # ══════════════════════════════════════════════════════════
    # HEURISTIC BIAS
    # ══════════════════════════════════════════════════════════
    def _compute_heuristic_bias(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
        prev_action: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:

        bias = np.zeros(self.num_actions, dtype=float)
        components: Dict[str, np.ndarray] = {}
        self._last_surface_debug = None

        local_pos_direction = state[0:3]
        local_pos_error = local_pos_direction * state[13]  # restore raw mm
        on_object = float(state[11])
        alignment = float(state[12])
        distance = float(state[13])
        norm_depth = float(state[14])
        point_normal = sensor_data.get("point_normal")

        eps = 1e-8
        rot = R.from_euler(
            "xyz", current_pose[3:6], degrees=True
        )

        # ═══ Determine phase ═══
        phase, subgoal_dir, phase_desc = (
            self._determine_phase(
                state, sensor_data, current_pose
            )
        )

        self._current_phase = phase
        self._current_subgoal_dir = subgoal_dir
        self._current_phase_desc = phase_desc

        logger.debug(
            f"PHASE: step={self._steps}, "
            f"phase={phase}, "
            f"desc={phase_desc}, "
            f"on_object={on_object:.0f}, "
            f"distance={distance:.1f}, "
            f"alignment={alignment:.3f}"
        )

        if on_object > 0.5:
            self._flyby_count = 0

        if on_object > 0.5 and phase == "DETACH_NEEDED":
            cached = (
                self._compute_detach_fly_direction(
                    current_pose, sensor_data
                )
            )
            if cached is not None:
                self._cached_fly_direction = cached
                self._fly_direction_age = 0

        if on_object < 0.5:
            self._fly_direction_age = getattr(
                self, "_fly_direction_age", 0
            ) + 1

            if phase == "FLY_TO_EDGE":
                center_raw = sensor_data.get(
                    "object_center"
                )
                extents_raw = sensor_data.get(
                    "object_extents"
                )
                if (
                    center_raw is not None
                    and extents_raw is not None
                ):
                    center = np.asarray(
                        center_raw, dtype=float
                    )
                    dist_from_center = float(
                        np.linalg.norm(
                            current_pose[:3] - center
                        )
                    )
                    max_ext = float(max(extents_raw))
                    if dist_from_center > max_ext * 2.0:
                        self._cached_fly_direction = None
                        logger.debug(
                            f"FLY_SAFETY_ABORT: "
                            f"dist_from_center="
                            f"{dist_from_center:.1f}"
                        )

        close_to_goal = (
            distance
            < 3.0 * self.action_space.surface_step
        )

        # ────────────────────────────────────────
        # 0) SUPPRESS — always-on suppressions
        # ────────────────────────────────────────
        suppress = np.zeros(
            self.num_actions, dtype=float
        )
        suppress[self.action_space.IDX_ROTATE_POS] -= 2.0
        suppress[self.action_space.IDX_ROTATE_NEG] -= 2.0

        if not (on_object > 0.5 and close_to_goal):
            suppress[
                self.action_space.IDX_ORIENT_HOR
            ] -= 2.0
            suppress[
                self.action_space.IDX_ORIENT_VERT
            ] -= 2.0

        suppress[self.action_space.IDX_DETACH] -= 10.0

        if (
            self._last_action
            == self.action_space.IDX_DETACH
        ):
            suppress[
                self.action_space.IDX_DETACH
            ] -= 5.0

        recent_detach = sum(
            1
            for tr in self._episode_transitions[-3:]
            if tr["action"]
            == self.action_space.IDX_DETACH
        )
        if recent_detach >= 1:
            suppress[
                self.action_space.IDX_DETACH
            ] -= 5.0

        if (
            on_object > 0.5
            and phase == "CRAWL_TO_GOAL"
            and distance
            < 5.0 * self.action_space.surface_step
        ):
            suppress[
                self.action_space.IDX_DETACH
            ] -= 8.0

        bias += suppress
        components["suppress"] = suppress

        # ────────────────────────────────────────
        # 1) SURFACE MOVE — phase-aware
        # ────────────────────────────────────────
        surface_move = np.zeros(
            self.num_actions, dtype=float
        )
        if on_object > 0.5 and phase == "CRAWL_TO_EDGE":
            SURFACE_STRENGTH = 8.0

            n_world = sensor_data.get("point_normal")
            if n_world is not None:
                n_world = np.asarray(n_world, dtype=float)
                n_len = float(np.linalg.norm(n_world))
                if n_len > eps:
                    n_hat = n_world / n_len
                    step = float(self.action_space.surface_step)

                    if subgoal_dir is not None:
                        e_t = subgoal_dir * step * 3.0
                    else:
                        e_t = None

                    if e_t is not None:
                        tangential_dist = float(np.linalg.norm(e_t))
                        if tangential_dist > 0.1:
                            tb1, tb2 = self._build_tangent_basis(rot, n_hat)
                            if tb1 is not None:
                                best = None
                                best_score = -1e18
                                scores = np.full(8, -1e18, dtype=float)

                                up_dir = np.asarray(
                                    sensor_data.get("up_direction", [0, 0, 1]),
                                    dtype=float,
                                )
                                up_len = float(np.linalg.norm(up_dir))
                                if up_len > 1e-8:
                                    up_dir = up_dir / up_len
                                else:
                                    up_dir = np.array([0.0, 0.0, 1.0], dtype=float)

                                # NEW: bottom->wall lock (read once)
                                lock = int(getattr(self, "_bottom_wall_lock", 0))

                                for i, deg in enumerate(self.action_space.SURFACE_DIRECTIONS):
                                    a = np.radians(deg)
                                    v_world = np.cos(a) * tb1 + np.sin(a) * tb2

                                    v_norm = float(np.linalg.norm(v_world))
                                    if v_norm < 1e-8:
                                        continue
                                    v_world /= v_norm

                                    new_e = e_t - step * v_world
                                    score = float(
                                        np.dot(e_t, e_t) - np.dot(new_e, new_e)
                                    )

                                    # If lock active: forbid directions that go "down" (toward bottom)
                                    if lock > 0:
                                        vertical = float(np.dot(v_world, up_dir))
                                        if vertical < -0.05:
                                            score -= 1e6  # essentially forbid

                                    scores[i] = score
                                    if score > best_score:
                                        best_score = score
                                        best = i

                                if best is not None:
                                    surface_move[best] = SURFACE_STRENGTH
                                    e_world_direct = self._current_goal[:3] - current_pose[:3]
                                    e_t_direct = e_world_direct - np.dot(e_world_direct, n_hat) * n_hat
                                    self._last_surface_debug = {
                                        "phase": "CRAWL_TO_EDGE",
                                        "e_t": e_t.tolist(),
                                        "e_t_direct": e_t_direct.tolist(),
                                        "goal_dir_world": e_world_direct.tolist(),
                                        "n_hat": n_hat.tolist(),
                                        "best_dir": best,
                                        "best_score": round(best_score, 2),
                                        "scores": [round(s, 2) for s in scores],
                                        "tangential_dist": round(tangential_dist, 2),
                                        "subgoal_dir": subgoal_dir.tolist() if subgoal_dir is not None else None,
                                        "agent_rot": current_pose[3:6].tolist(),
                                        "lock": lock,
                                    }

                                    # decay lock once per decision step (not per direction)
                                    if getattr(self, "_bottom_wall_lock", 0) > 0:
                                        self._bottom_wall_lock -= 1
                        else:
                            self._last_surface_debug = {
                                "phase": "CRAWL_TO_EDGE",
                                "note": "tangential_dist_too_small",
                                "tangential_dist": round(tangential_dist, 4),
                                "e_t": e_t.tolist() if e_t is not None else None,
                                "n_hat": n_hat.tolist(),
                                "goal_dir_world": (self._current_goal[:3] - current_pose[:3]).tolist(),
                                "subgoal_dir": subgoal_dir.tolist() if subgoal_dir is not None else None,
                            }

        if on_object > 0.5 and phase == "CRAWL_TO_GOAL":
            SURFACE_STRENGTH = 4.0

            path_blocked_now = sensor_data.get(
                "path_blocked", False
            )

            n_world = sensor_data.get("point_normal")
            if n_world is not None:
                n_world = np.asarray(
                    n_world, dtype=float
                )
                n_len = float(np.linalg.norm(n_world))
                if n_len > eps:
                    n_hat = n_world / n_len
                    step = float(
                        self.action_space.surface_step
                    )
                    if path_blocked_now:
                        # ═══ Check if on horizontal surface ═══
                        up_dir_raw = sensor_data.get(
                            "up_direction", [0, 0, 1]
                        )
                        up_dir_vec = np.asarray(
                            up_dir_raw, dtype=float
                        )
                        is_horizontal_surface = (
                            abs(float(np.dot(n_hat, up_dir_vec)))
                            > 0.85
                        )

                        if is_horizontal_surface:
                            e_world = (
                                self._current_goal[:3]
                                - current_pose[:3]
                            )
                            e_t_horiz = (
                                e_world
                                - np.dot(e_world, n_hat)
                                * n_hat
                            )
                            e_t_horiz_len = np.linalg.norm(
                                e_t_horiz
                            )

                            vertical_component = abs(
                                float(np.dot(e_world, n_hat))
                            )
                            total_len = np.linalg.norm(e_world)

                            _dbg_horiz_ratio = None
                            _dbg_away_weight = None

                            if (
                                total_len > 1e-8
                                and vertical_component
                                / total_len
                                > 0.3
                                and e_t_horiz_len > 1e-8
                            ):
                                center_raw = sensor_data.get(
                                    "object_center"
                                )
                                if center_raw is not None:
                                    center = np.asarray(
                                        center_raw, dtype=float
                                    )
                                    away_from_center = (
                                        current_pose[:3] - center
                                    )
                                    away_from_center_t = (
                                        away_from_center
                                        - np.dot(
                                            away_from_center,
                                            n_hat,
                                        )
                                        * n_hat
                                    )
                                    away_len = np.linalg.norm(
                                        away_from_center_t
                                    )

                                    if away_len > 1e-8:
                                        away_dir = (
                                            away_from_center_t
                                            / away_len
                                        )

                                        goal_from_center = (
                                            self._current_goal[:3]
                                            - center
                                        )
                                        goal_from_center_t = (
                                            goal_from_center
                                            - np.dot(
                                                goal_from_center,
                                                n_hat,
                                            )
                                            * n_hat
                                        )
                                        goal_radial = float(
                                            np.linalg.norm(
                                                goal_from_center_t
                                            )
                                        )
                                        agent_radial = float(
                                            away_len
                                        )

                                        if (
                                            goal_radial
                                            < agent_radial
                                        ):
                                            away_dir = -away_dir

                                        e_t_horiz_norm = (
                                            e_t_horiz
                                            / e_t_horiz_len
                                        )
                                        horiz_ratio = (
                                            e_t_horiz_len
                                            / (
                                                vertical_component
                                                + 1e-8
                                            )
                                        )
                                        away_weight = float(
                                            np.clip(
                                                0.8
                                                - horiz_ratio
                                                * 0.8,
                                                0.0,
                                                0.8,
                                            )
                                        )
                                        goal_weight = (
                                            1.0 - away_weight
                                        )

                                        _dbg_horiz_ratio = (
                                            horiz_ratio
                                        )
                                        _dbg_away_weight = (
                                            away_weight
                                        )

                                        e_t = (
                                            e_t_horiz_norm
                                            * goal_weight
                                            + away_dir
                                            * away_weight
                                        )
                                        e_t = (
                                            e_t
                                            / (
                                                np.linalg.norm(
                                                    e_t
                                                )
                                                + 1e-12
                                            )
                                            * max(
                                                e_t_horiz_len,
                                                step * 3.0,
                                            )
                                        )
                                    else:
                                        e_t = e_t_horiz
                                else:
                                    e_t = e_t_horiz
                            else:
                                e_t = e_t_horiz

                            self._rim_debug = {
                                "is_horizontal": True,
                                "up_dir": up_dir_vec.tolist(),
                                "e_t_horiz": e_t_horiz.tolist(),
                                "horiz_len": round(
                                    float(e_t_horiz_len), 2
                                ),
                                "vert_comp": round(
                                    float(vertical_component),
                                    2,
                                ),
                                "horiz_ratio": (
                                    round(
                                        float(
                                            _dbg_horiz_ratio
                                        ),
                                        3,
                                    )
                                    if _dbg_horiz_ratio
                                    is not None
                                    else None
                                ),
                                "away_weight": (
                                    round(
                                        float(
                                            _dbg_away_weight
                                        ),
                                        3,
                                    )
                                    if _dbg_away_weight
                                    is not None
                                    else None
                                ),
                            }

                        else:
                            self._rim_debug = {
                                "is_horizontal": False,
                                "n_dot_up": round(
                                    float(
                                        np.dot(
                                            n_hat,
                                            up_dir_vec,
                                        )
                                    ),
                                    3,
                                ),
                            }

                            edge_dir = (
                                self._compute_detach_fly_direction(
                                    current_pose,
                                    sensor_data,
                                )
                            )
                            if edge_dir is not None:
                                e_t = (
                                    edge_dir
                                    - np.dot(
                                        edge_dir,
                                        n_hat,
                                    )
                                    * n_hat
                                )
                                e_t_len = (
                                    np.linalg.norm(e_t)
                                )
                                if e_t_len > 1e-8:
                                    e_t = (
                                        e_t
                                        / e_t_len
                                        * step
                                        * 3.0
                                    )
                                else:
                                    e_t = None
                            else:
                                e_t = None
                    else:
                        # Path clear — crawl toward
                        # goal with geodesic
                        e_world = rot.apply(
                            local_pos_error
                        )

                        goal_normal_raw = (
                            sensor_data.get(
                                "goal_normal"
                            )
                        )
                        use_geodesic = False

                        if (
                            goal_normal_raw
                            is not None
                        ):
                            gn = np.asarray(
                                goal_normal_raw,
                                dtype=float,
                            )
                            gn_len = float(
                                np.linalg.norm(gn)
                            )
                            if gn_len > 1e-8:
                                gn = gn / gn_len
                                gc_axis = np.cross(
                                    n_hat, gn
                                )
                                gc_len = float(
                                    np.linalg.norm(
                                        gc_axis
                                    )
                                )
                                if gc_len > 0.01:
                                    gc_axis /= (
                                        gc_len
                                    )
                                    geodesic_dir = (
                                        np.cross(
                                            gc_axis,
                                            n_hat,
                                        )
                                    )
                                    geo_len = float(
                                        np.linalg.norm(
                                            geodesic_dir
                                        )
                                    )
                                    if (
                                        geo_len
                                        > 1e-8
                                    ):
                                        geodesic_dir /= geo_len
                                        e_t_flat = (
                                            e_world
                                            - np.dot(
                                                e_world,
                                                n_hat,
                                            )
                                            * n_hat
                                        )
                                        if (
                                            np.dot(
                                                geodesic_dir,
                                                e_t_flat,
                                            )
                                            < 0
                                        ):
                                            geodesic_dir = -geodesic_dir
                                        e_t = (
                                            geodesic_dir
                                            * float(
                                                np.linalg.norm(
                                                    e_t_flat
                                                )
                                            )
                                        )
                                        use_geodesic = True
                                        e_t_flat_check = (
                                            e_world
                                            - np.dot(e_world, n_hat) * n_hat
                                        )
                                        e_t_flat_len = float(np.linalg.norm(e_t_flat_check))
                                        e_t_geo_len = float(np.linalg.norm(e_t))
                                        if e_t_flat_len > 1e-8 and e_t_geo_len > 1e-8:
                                            cos_check = float(np.dot(
                                                e_t / e_t_geo_len,
                                                e_t_flat_check / e_t_flat_len,
                                            ))
                                            if cos_check < 0.3:
                                                e_t = e_t_flat_check
                                                use_geodesic = False

                        if not use_geodesic:
                            e_t = (
                                e_world
                                - np.dot(
                                    e_world, n_hat
                                )
                                * n_hat
                            )

                    # Score directions (shared logic)
                    if e_t is not None:
                        tangential_dist = float(
                            np.linalg.norm(e_t)
                        )

                        if tangential_dist > 0.1:
                            tb1, tb2 = self._build_tangent_basis(
                                rot, n_hat
                            )
                            if tb1 is not None:
                                best = None
                                best_score = -1e18
                                scores = np.full(
                                    8,
                                    -1e18,
                                    dtype=float,
                                )
                                for (
                                    i,
                                    deg,
                                ) in enumerate(
                                    self.action_space.SURFACE_DIRECTIONS
                                ):
                                    a = np.radians(deg)
                                    v_world = (
                                        np.cos(a) * tb1
                                        + np.sin(a)
                                        * tb2
                                    )
                                    v_norm = float(
                                        np.linalg.norm(
                                            v_world
                                        )
                                    )
                                    if v_norm < 1e-8:
                                        continue
                                    v_world /= v_norm
                                    new_e = (
                                        e_t
                                        - step * v_world
                                    )
                                    score = float(
                                        np.dot(e_t, e_t)
                                        - np.dot(
                                            new_e,
                                            new_e,
                                        )
                                    )
                                    scores[i] = score
                                    if (
                                        score
                                        > best_score
                                    ):
                                        best_score = (
                                            score
                                        )
                                        best = i

                                if (
                                    not path_blocked_now
                                ):
                                    if (
                                        distance
                                        < 3.0 * step
                                    ):
                                        HYST_ABS = 1.0
                                    else:
                                        HYST_ABS = 0.25
                                    if (
                                        prev_action
                                        is not None
                                        and 0
                                        <= prev_action
                                        < 8
                                        and best
                                        is not None
                                    ):
                                        prev_score = (
                                            scores[
                                                int(
                                                    prev_action
                                                )
                                            ]
                                        )
                                        if (
                                            best_score
                                            - prev_score
                                        ) < HYST_ABS:
                                            best = int(
                                                prev_action
                                            )

                                if best is not None:
                                    surface_move[best] = SURFACE_STRENGTH
                                    e_world_direct = self._current_goal[:3] - current_pose[:3]
                                    e_t_direct = e_world_direct - np.dot(e_world_direct, n_hat) * n_hat
                                    self._last_surface_debug = {
                                        "phase": "CRAWL_TO_GOAL",
                                        "e_t": e_t.tolist(),
                                        "e_t_direct": e_t_direct.tolist(),
                                        "e_world": (rot.apply(local_pos_error)).tolist() if not path_blocked_now else None,
                                        "goal_dir_world": e_world_direct.tolist(),
                                        "n_hat": n_hat.tolist(),
                                        "best_dir": best,
                                        "best_score": round(best_score, 2),
                                        "scores": [round(s, 2) for s in scores],
                                        "tangential_dist": round(tangential_dist, 2),
                                        "use_geodesic": use_geodesic if not path_blocked_now else False,
                                        "path_blocked": path_blocked_now,
                                        "is_horizontal": is_horizontal_surface if path_blocked_now else False,
                                        "agent_rot": current_pose[3:6].tolist(),
                                    }
                        else:
                            self._last_surface_debug = {
                                "phase": "CRAWL_TO_GOAL",
                                "note": "tangential_dist_too_small",
                                "tangential_dist": round(tangential_dist, 4),
                                "e_t": e_t.tolist() if e_t is not None else None,
                                "n_hat": n_hat.tolist(),
                                "goal_dir_world": (self._current_goal[:3] - current_pose[:3]).tolist(),
                            }

        bias += surface_move
        components["surface_move"] = surface_move

        # ────────────────────────────────────────
        # 2) STAGNATION — crawl direction only
        # ────────────────────────────────────────
        stagnation = np.zeros(
            self.num_actions, dtype=float
        )

        if on_object > 0.5 and phase in ("CRAWL_TO_GOAL", "CRAWL_TO_EDGE"):
            if len(self._distance_history) >= 10:
                dist_10_ago = self._distance_history[-10]
                dist_progress_10 = dist_10_ago - distance
                if (
                    dist_progress_10
                    < self.action_space.surface_step
                    * 0.5
                ):
                    if (
                        prev_action is not None
                        and 0 <= prev_action < 8
                    ):
                        stagnation[prev_action] -= 2.0
                        perp1 = (prev_action + 2) % 8
                        perp2 = (prev_action + 6) % 8
                        stagnation[perp1] += 2.0
                        stagnation[perp2] += 2.0
                    if (
                        prev_action is not None
                        and 0 <= prev_action < 8
                    ):
                        opposite = (
                            prev_action + 4
                        ) % 8
                        stagnation[opposite] += 1.0

        bias += stagnation
        components["stagnation"] = stagnation

        # ────────────────────────────────────────
        # 3) STEER IN AIR — phase-driven
        # ────────────────────────────────────────
        steer = np.zeros(
            self.num_actions, dtype=float
        )

        if on_object <= 0.5:
            STEER_STRENGTH = 8.0
            rotation_step = (
                self.action_space.rotation_step
            )
            depth = sensor_data.get("depth", 100.0)
            free_step = self.action_space.free_step

            if depth < free_step:
                steer[self.action_space.IDX_FREE_FORWARD] -= 20.0
                steer[self.action_space.IDX_FREE_FORWARD_SMALL] += 4.0
            elif depth < 2.0 * free_step:
                steer[self.action_space.IDX_FREE_FORWARD] -= 8.0
                steer[self.action_space.IDX_FREE_FORWARD_SMALL] += 3.0

            goal_dir_world = (
                self._current_goal[:3]
                - current_pose[:3]
            )
            goal_dist_world = np.linalg.norm(
                goal_dir_world
            )
            if goal_dist_world > 1e-8:
                goal_dir_world /= goal_dist_world

            if (
                phase == "FLY_TO_EDGE"
                and subgoal_dir is not None
            ):
                effective_goal = subgoal_dir
            else:
                effective_goal = goal_dir_world

            rot_current = R.from_euler(
                "xyz", current_pose[3:6], degrees=True
            )
            forward_current = rot_current.apply(
                [0, 0, -1]
            )
            dot_current = float(
                np.dot(forward_current, effective_goal)
            )
            angle_to_goal = np.degrees(
                np.arccos(np.clip(dot_current, -1, 1))
            )

            pose_angles = current_pose[3:6]

            forward_up = R.from_euler(
                "xyz",
                pose_angles
                + np.array([rotation_step, 0, 0]),
                degrees=True,
            ).apply([0, 0, -1])
            improvement_up = float(
                np.dot(forward_up, effective_goal)
                - dot_current
            )

            forward_down = R.from_euler(
                "xyz",
                pose_angles
                + np.array([-rotation_step, 0, 0]),
                degrees=True,
            ).apply([0, 0, -1])
            improvement_down = float(
                np.dot(forward_down, effective_goal)
                - dot_current
            )

            forward_left = R.from_euler(
                "xyz",
                pose_angles
                + np.array([0, rotation_step, 0]),
                degrees=True,
            ).apply([0, 0, -1])
            improvement_left = float(
                np.dot(forward_left, effective_goal)
                - dot_current
            )

            forward_right = R.from_euler(
                "xyz",
                pose_angles
                + np.array([0, -rotation_step, 0]),
                degrees=True,
            ).apply([0, 0, -1])
            improvement_right = float(
                np.dot(forward_right, effective_goal)
                - dot_current
            )

            if (
                np.linalg.norm(
                    forward_up - forward_current
                )
                < 1e-4
            ):
                improvement_up = 0.0
            if (
                np.linalg.norm(
                    forward_down - forward_current
                )
                < 1e-4
            ):
                improvement_down = 0.0
            if (
                np.linalg.norm(
                    forward_left - forward_current
                )
                < 1e-4
            ):
                improvement_left = 0.0
            if (
                np.linalg.norm(
                    forward_right - forward_current
                )
                < 1e-4
            ):
                improvement_right = 0.0

            TURN_ONLY = (
                3.0
                * self.action_space.rotation_step_big
            )
            FLY_THR = (
                4.0 * self.action_space.rotation_step
            )

            if angle_to_goal > TURN_ONLY:
                steer[
                    self.action_space.IDX_FREE_FORWARD
                ] -= STEER_STRENGTH
                steer[
                    self.action_space.IDX_FREE_FORWARD_SMALL
                ] -= STEER_STRENGTH

                best_pitch = max(
                    improvement_up, improvement_down
                )
                best_yaw = max(
                    improvement_left, improvement_right
                )
                big_multiplier = min(
                    angle_to_goal / 45.0, 2.0
                )

                if (
                    best_pitch >= best_yaw
                    and best_pitch > 0.001
                ):
                    if (
                        improvement_up
                        > improvement_down
                    ):
                        steer[
                            self.action_space.IDX_LOOK_UP
                        ] += STEER_STRENGTH
                        steer[
                            self.action_space.IDX_LOOK_UP_BIG
                        ] += (
                            STEER_STRENGTH
                            * big_multiplier
                        )
                    else:
                        steer[
                            self.action_space.IDX_LOOK_DOWN
                        ] += STEER_STRENGTH
                        steer[
                            self.action_space.IDX_LOOK_DOWN_BIG
                        ] += (
                            STEER_STRENGTH
                            * big_multiplier
                        )

                if (
                    best_yaw >= best_pitch
                    and best_yaw > 0.001
                ):
                    if (
                        improvement_left
                        > improvement_right
                    ):
                        steer[
                            self.action_space.IDX_TURN_LEFT
                        ] += STEER_STRENGTH
                        steer[
                            self.action_space.IDX_TURN_LEFT_BIG
                        ] += (
                            STEER_STRENGTH
                            * big_multiplier
                        )
                    else:
                        steer[
                            self.action_space.IDX_TURN_RIGHT
                        ] += STEER_STRENGTH
                        steer[
                            self.action_space.IDX_TURN_RIGHT_BIG
                        ] += (
                            STEER_STRENGTH
                            * big_multiplier
                        )

            elif angle_to_goal > FLY_THR:
                steer[
                    self.action_space.IDX_FREE_FORWARD_SMALL
                ] += (STEER_STRENGTH * 0.5)
                steer[
                    self.action_space.IDX_FREE_FORWARD
                ] -= (STEER_STRENGTH * 0.5)

                turn_strength = STEER_STRENGTH * 0.7
                best_pitch = max(
                    improvement_up, improvement_down
                )
                best_yaw = max(
                    improvement_left, improvement_right
                )

                if best_pitch > 0.001:
                    if (
                        improvement_up
                        > improvement_down
                    ):
                        steer[
                            self.action_space.IDX_LOOK_UP
                        ] += turn_strength
                    else:
                        steer[
                            self.action_space.IDX_LOOK_DOWN
                        ] += turn_strength
                steer[
                    self.action_space.IDX_LOOK_UP_BIG
                ] -= 3.0
                steer[
                    self.action_space.IDX_LOOK_DOWN_BIG
                ] -= 3.0

                if best_yaw > 0.001:
                    if (
                        improvement_left
                        > improvement_right
                    ):
                        steer[
                            self.action_space.IDX_TURN_LEFT
                        ] += turn_strength
                    else:
                        steer[
                            self.action_space.IDX_TURN_RIGHT
                        ] += turn_strength
                steer[
                    self.action_space.IDX_TURN_LEFT_BIG
                ] -= 3.0
                steer[
                    self.action_space.IDX_TURN_RIGHT_BIG
                ] -= 3.0

            else:
                if (
                    distance
                    > 2.0 * self.action_space.free_step
                ):
                    steer[
                        self.action_space.IDX_FREE_FORWARD
                    ] += STEER_STRENGTH
                    steer[
                        self.action_space.IDX_FREE_FORWARD_SMALL
                    ] += (STEER_STRENGTH * 0.3)
                else:
                    steer[
                        self.action_space.IDX_FREE_FORWARD_SMALL
                    ] += STEER_STRENGTH
                    steer[
                        self.action_space.IDX_FREE_FORWARD
                    ] -= 3.0

                correction = STEER_STRENGTH * 0.3
                best_pitch = max(
                    improvement_up, improvement_down
                )
                best_yaw = max(
                    improvement_left, improvement_right
                )

                if best_pitch > 0.01:
                    if (
                        improvement_up
                        > improvement_down
                    ):
                        steer[
                            self.action_space.IDX_LOOK_UP
                        ] += correction
                    else:
                        steer[
                            self.action_space.IDX_LOOK_DOWN
                        ] += correction

                if best_yaw > 0.01:
                    if (
                        improvement_left
                        > improvement_right
                    ):
                        steer[
                            self.action_space.IDX_TURN_LEFT
                        ] += correction
                    else:
                        steer[
                            self.action_space.IDX_TURN_RIGHT
                        ] += correction

            if (
                phase == "FLY_TO_EDGE"
                and sensor_data.get(
                    "path_blocked", False
                )
                and norm_depth < 0.2
            ):
                TRAPPED_BOOST = 4.0
                steer[
                    self.action_space.IDX_LOOK_UP
                ] += TRAPPED_BOOST
                steer[
                    self.action_space.IDX_LOOK_UP_BIG
                ] += TRAPPED_BOOST
                steer[
                    self.action_space.IDX_TURN_LEFT
                ] -= (TRAPPED_BOOST * 0.5)
                steer[
                    self.action_space.IDX_TURN_RIGHT
                ] -= (TRAPPED_BOOST * 0.5)
                steer[
                    self.action_space.IDX_TURN_LEFT_BIG
                ] -= (TRAPPED_BOOST * 0.5)
                steer[
                    self.action_space.IDX_TURN_RIGHT_BIG
                ] -= (TRAPPED_BOOST * 0.5)

            # Suppress surface/utility actions in air
            steer[
                self.action_space.IDX_FREE_BACKWARD
            ] -= 8.0
            for idx in range(8):
                steer[idx] -= 8.0
            steer[
                self.action_space.IDX_ORIENT_HOR
            ] -= 8.0
            steer[
                self.action_space.IDX_ORIENT_VERT
            ] -= 8.0
            steer[
                self.action_space.IDX_ROTATE_POS
            ] -= 8.0
            steer[
                self.action_space.IDX_ROTATE_NEG
            ] -= 8.0

        bias += steer
        components["steer_in_air"] = steer

        # ────────────────────────────────────────
        # 4) DAMP FREE ON SURFACE
        # ────────────────────────────────────────
        damp_free = np.zeros(
            self.num_actions, dtype=float
        )
        if on_object > 0.5:
            damp_free[
                self.action_space.IDX_FREE_FORWARD
            ] -= 8.0
            damp_free[
                self.action_space.IDX_FREE_FORWARD_SMALL
            ] -= 8.0
            damp_free[
                self.action_space.IDX_FREE_BACKWARD
            ] -= 8.0
            damp_free[
                self.action_space.IDX_LOOK_UP_BIG
            ] -= 4.0
            damp_free[
                self.action_space.IDX_LOOK_DOWN_BIG
            ] -= 4.0
            damp_free[
                self.action_space.IDX_TURN_LEFT_BIG
            ] -= 4.0
            damp_free[
                self.action_space.IDX_TURN_RIGHT_BIG
            ] -= 4.0
            damp_free[
                self.action_space.IDX_ORIENT_HOR
            ] -= 4.0
            damp_free[
                self.action_space.IDX_ORIENT_VERT
            ] -= 4.0
            damp_free[
                self.action_space.IDX_ROTATE_POS
            ] -= 4.0
            damp_free[
                self.action_space.IDX_ROTATE_NEG
            ] -= 4.0
        bias += damp_free
        components["damp_free_on_surface"] = damp_free

        # ────────────────────────────────────────
        # 5) FLYBY CORRECTION
        # ────────────────────────────────────────
        flyby_bias = np.zeros(
            self.num_actions, dtype=float
        )

        if len(self._distance_history) >= 3:
            dist_trend_2 = (
                (
                    self._distance_history[-1]
                    - self._distance_history[-2]
                )
                if len(self._distance_history) >= 2
                else 0.0
            )
            dist_trend_3 = (
                self._distance_history[-1]
                - self._distance_history[-3]
            )

            if (
                on_object < 0.5
                and phase != "FLY_TO_EDGE"
            ):
                forward_current = rot.apply([0, 0, -1])
                goal_dir_world_fb = (
                    self._current_goal[:3]
                    - current_pose[:3]
                )
                goal_dist_world_fb = float(
                    np.linalg.norm(goal_dir_world_fb)
                )
                if goal_dist_world_fb > 1e-8:
                    goal_dir_norm = (
                        goal_dir_world_fb
                        / goal_dist_world_fb
                    )
                    approach_cos = float(
                        np.dot(
                            forward_current,
                            goal_dir_norm,
                        )
                    )
                else:
                    approach_cos = 1.0

                flyby_count = getattr(
                    self, "_flyby_count", 0
                )
                flyby_triggered = False
                FLYBY_STRENGTH = 4.0

                if dist_trend_2 > 2.0:
                    flyby_triggered = True
                    FLYBY_STRENGTH = (
                        5.0 + flyby_count * 2.0
                    )
                elif (
                    dist_trend_3 > 3.0
                    and approach_cos < 0.5
                ):
                    flyby_triggered = True
                    FLYBY_STRENGTH = (
                        4.0 + flyby_count * 2.0
                    )

                if len(self._distance_history) >= 5:
                    min_recent_5 = min(
                        self._distance_history[-5:]
                    )
                    if (
                        distance
                        > min_recent_5
                        + 2.0
                        * self.action_space.free_step
                    ):
                        if not flyby_triggered:
                            flyby_triggered = True
                            FLYBY_STRENGTH = max(
                                5.0
                                + flyby_count * 2.0,
                                FLYBY_STRENGTH,
                            )

                if flyby_triggered:
                    self._flyby_count = (
                        flyby_count + 1
                    )

                    flyby_bias[
                        self.action_space.IDX_FREE_FORWARD
                    ] -= FLYBY_STRENGTH
                    flyby_bias[
                        self.action_space.IDX_FREE_FORWARD_SMALL
                    ] -= (FLYBY_STRENGTH * 0.8)

                    if self._flyby_count >= 2:
                        flyby_bias[
                            self.action_space.IDX_FREE_FORWARD
                        ] -= FLYBY_STRENGTH

                    pose_angles_fb = current_pose[3:6]
                    rotation_step_fb = (
                        self.action_space.rotation_step
                    )

                    fwd_up = R.from_euler(
                        "xyz",
                        pose_angles_fb
                        + np.array(
                            [rotation_step_fb, 0, 0]
                        ),
                        degrees=True,
                    ).apply([0, 0, -1])
                    fwd_down = R.from_euler(
                        "xyz",
                        pose_angles_fb
                        + np.array(
                            [-rotation_step_fb, 0, 0]
                        ),
                        degrees=True,
                    ).apply([0, 0, -1])
                    fwd_left = R.from_euler(
                        "xyz",
                        pose_angles_fb
                        + np.array(
                            [0, rotation_step_fb, 0]
                        ),
                        degrees=True,
                    ).apply([0, 0, -1])
                    fwd_right = R.from_euler(
                        "xyz",
                        pose_angles_fb
                        + np.array(
                            [0, -rotation_step_fb, 0]
                        ),
                        degrees=True,
                    ).apply([0, 0, -1])

                    imp_up = float(
                        np.dot(fwd_up, goal_dir_norm)
                        - approach_cos
                    )
                    imp_down = float(
                        np.dot(
                            fwd_down, goal_dir_norm
                        )
                        - approach_cos
                    )
                    imp_left = float(
                        np.dot(
                            fwd_left, goal_dir_norm
                        )
                        - approach_cos
                    )
                    imp_right = float(
                        np.dot(
                            fwd_right, goal_dir_norm
                        )
                        - approach_cos
                    )

                    best_pitch = max(
                        imp_up, imp_down
                    )
                    best_yaw = max(
                        imp_left, imp_right
                    )

                    if best_pitch > 0.001:
                        if imp_up > imp_down:
                            flyby_bias[
                                self.action_space.IDX_LOOK_UP
                            ] += FLYBY_STRENGTH
                        else:
                            flyby_bias[
                                self.action_space.IDX_LOOK_DOWN
                            ] += FLYBY_STRENGTH

                    if best_yaw > 0.001:
                        if imp_left > imp_right:
                            flyby_bias[
                                self.action_space.IDX_TURN_LEFT
                            ] += FLYBY_STRENGTH
                        else:
                            flyby_bias[
                                self.action_space.IDX_TURN_RIGHT
                            ] += FLYBY_STRENGTH

        bias += flyby_bias
        components["flyby_correction"] = flyby_bias

        # ────────────────────────────────────────
        # 6) ORIENTATION COOLDOWN
        # ────────────────────────────────────────
        cooldown_bias = np.zeros(
            self.num_actions, dtype=float
        )

        if on_object > 0.5:
            for (
                action_idx,
                count,
            ) in self._action_no_effect_count.items():
                if count >= 3:
                    penalty = min(count * 3.0, 12.0)
                    cooldown_bias[action_idx] -= penalty

        bias += cooldown_bias
        components["orientation_cooldown"] = (
            cooldown_bias
        )

        # ────────────────────────────────────────
        # 7) LANDING
        # ────────────────────────────────────────
        landing_bias = np.zeros(
            self.num_actions, dtype=float
        )

        if on_object < 0.5 and phase in (
            "LAND",
            "FLY_TO_GOAL",
            "FLY_TO_EDGE",
        ):
            LANDING_THRESHOLD = (
                8.0 * self.action_space.free_step
            )
            CLOSE_LANDING = (
                3.0 * self.action_space.free_step
            )

            goal_dir_land = (
                self._current_goal[:3]
                - current_pose[:3]
            )
            goal_dist_land = np.linalg.norm(
                goal_dir_land
            )
            if goal_dist_land > 1e-8:
                goal_dir_land /= goal_dist_land
            forward_land = rot.apply([0, 0, -1])
            dot_land = float(
                np.dot(forward_land, goal_dir_land)
            )
            angle_to_goal_land = np.degrees(
                np.arccos(np.clip(dot_land, -1, 1))
            )

            depth = sensor_data.get("depth", 100.0)

            if depth < 5.0:
                landing_bias[
                    self.action_space.IDX_FREE_FORWARD
                ] -= 15.0
                landing_bias[
                    self.action_space.IDX_FREE_FORWARD_SMALL
                ] += 8.0
                for idx in [
                    self.action_space.IDX_LOOK_UP,
                    self.action_space.IDX_LOOK_DOWN,
                    self.action_space.IDX_TURN_LEFT,
                    self.action_space.IDX_TURN_RIGHT,
                    self.action_space.IDX_LOOK_UP_BIG,
                    self.action_space.IDX_LOOK_DOWN_BIG,
                    self.action_space.IDX_TURN_LEFT_BIG,
                    self.action_space.IDX_TURN_RIGHT_BIG,
                ]:
                    landing_bias[idx] -= 8.0

            elif phase == "LAND":
                if distance < CLOSE_LANDING:
                    if angle_to_goal_land < 30.0:
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD_SMALL
                        ] += 10.0
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD
                        ] -= 5.0
                        for idx in [
                            self.action_space.IDX_LOOK_UP,
                            self.action_space.IDX_LOOK_DOWN,
                            self.action_space.IDX_TURN_LEFT,
                            self.action_space.IDX_TURN_RIGHT,
                            self.action_space.IDX_LOOK_UP_BIG,
                            self.action_space.IDX_LOOK_DOWN_BIG,
                            self.action_space.IDX_TURN_LEFT_BIG,
                            self.action_space.IDX_TURN_RIGHT_BIG,
                        ]:
                            landing_bias[idx] -= 5.0
                    else:
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD
                        ] -= 15.0
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD_SMALL
                        ] -= 10.0
                else:
                    landing_urgency = max(
                        0.0,
                        1.0
                        - (
                            distance
                            / LANDING_THRESHOLD
                        ),
                    )
                    landing_bias[
                        self.action_space.IDX_FREE_FORWARD
                    ] -= (4.0 * landing_urgency)
                    landing_bias[
                        self.action_space.IDX_FREE_FORWARD_SMALL
                    ] += (3.0 * landing_urgency)

                    if depth < 10.0:
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD_SMALL
                        ] += 4.0
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD
                        ] -= 4.0

                    if (
                        distance
                        < 4.0
                        * self.action_space.free_step
                    ):
                        for idx in [
                            self.action_space.IDX_LOOK_UP_BIG,
                            self.action_space.IDX_LOOK_DOWN_BIG,
                            self.action_space.IDX_TURN_LEFT_BIG,
                            self.action_space.IDX_TURN_RIGHT_BIG,
                        ]:
                            landing_bias[idx] -= 3.0

            if not sensor_data.get(
                "path_blocked", False
            ):
                if len(self._distance_history) >= 10:
                    min_recent_10 = min(
                        self._distance_history[-10:]
                    )
                    overshoot = (
                        distance - min_recent_10
                    )
                    if (
                        overshoot
                        > 1.0
                        * self.action_space.free_step
                        and min_recent_10
                        < LANDING_THRESHOLD
                    ):
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD
                        ] -= 20.0
                        landing_bias[
                            self.action_space.IDX_FREE_FORWARD_SMALL
                        ] -= 15.0

        if phase == "LAND" and on_object < 0.5:
            depth = sensor_data.get("depth", 100.0)
            if (
                depth
                < 3.0 * self.action_space.free_step
            ):
                landing_bias[
                    self.action_space.IDX_FREE_FORWARD
                ] -= 20.0
                landing_bias[
                    self.action_space.IDX_FREE_FORWARD_SMALL
                ] += 5.0
            elif (
                depth
                < 6.0 * self.action_space.free_step
            ):
                landing_bias[
                    self.action_space.IDX_FREE_FORWARD
                ] -= 10.0
                landing_bias[
                    self.action_space.IDX_FREE_FORWARD_SMALL
                ] += 3.0

        bias += landing_bias
        components["landing"] = landing_bias

        return bias, components
            
    # ══════════════════════════════════════════════════════════
    # SUBGOAL HELPERS
    # ══════════════════════════════════════════════════════════
    def _compute_fly_to_edge_direction(self, current_pose, sensor_data):
        goal_pos = self._current_goal[:3]
        depth = sensor_data.get("depth", 100.0)
        normal = sensor_data.get("point_normal")
        same_side = sensor_data.get("same_side", True)

        center_raw = sensor_data.get("object_center")
        if center_raw is None:
            return None
        center = np.array(center_raw, dtype=float)

        up_raw = sensor_data.get("up_direction", [0, 0, 1])
        up = np.array(up_raw, dtype=float)
        height_axis = int(np.argmax(np.abs(up)))
        up_sign = float(np.sign(up[height_axis]))

        # ═══ Гистерезис cross → orbit ═══
        prev_was_cross = (
            hasattr(self, '_fly_edge_debug')
            and self._fly_edge_debug
            and 'strat=cross' in str(self._fly_edge_debug)
        )

        path_blocked = sensor_data.get("path_blocked", False)
        agent_height = current_pose[height_axis]
        rim_height = sensor_data.get("open_edge_height", 40.0)
        above_rim = (agent_height - rim_height) * up_sign > 0

        use_cross = False
        if not same_side:
            use_cross = True
        elif same_side and prev_was_cross and above_rim and path_blocked:
            use_cross = True
            logger.debug(
                f"FLY_EDGE_HYSTERESIS: continuing cross despite ss=1, "
                f"agent_h={agent_height:.1f}, rim_h={rim_height:.1f}, "
                f"pb={path_blocked}"
            )

        if use_cross:
            fly_dir = self._fly_to_edge_cross_side(
                current_pose, goal_pos, center, up,
                height_axis, up_sign, depth, normal, sensor_data,
            )
        else:
            fly_dir = self._fly_to_edge_same_side(
                current_pose, goal_pos, center, up,
                height_axis, depth, normal, sensor_data,
            )

        if fly_dir is None:
            return None

        base_dir = fly_dir.copy()
        strategy = "cross" if use_cross else "orbit"

        # ═══ Repulsion с защитой от разворота ═══
        repulsion_vec = np.zeros(3)
        if normal is not None and depth < 30.0:
            n = np.array(normal, dtype=float)
            n_len = np.linalg.norm(n)
            if n_len > 1e-8:
                n = n / n_len
                free_step = self.action_space.free_step
                strength = min(free_step / max(depth, 1.0), 2.0)
                repulsion_vec = n * strength
                fly_dir_with_rep = fly_dir + repulsion_vec

                # Защита: если repulsion развернул направление,
                # оставляем только перпендикулярную компоненту
                if np.dot(fly_dir_with_rep, fly_dir) < 0.1:
                    fly_norm = fly_dir / (np.linalg.norm(fly_dir) + 1e-12)
                    rep_parallel = np.dot(repulsion_vec, fly_norm) * fly_norm
                    rep_perp = repulsion_vec - rep_parallel
                    fly_dir = fly_dir + rep_perp
                else:
                    fly_dir = fly_dir_with_rep

        # ═══ Stuck escape ═══
        stuck_active = False
        escape_vec = np.zeros(3)
        if len(self._distance_history) >= 20:
            recent = self._distance_history[-20:]
            net_progress = recent[0] - recent[-1]
            if net_progress < 1.0:
                stuck_active = True
                goal_dir = goal_pos - current_pose[:3]
                goal_dist = np.linalg.norm(goal_dir)
                if goal_dist > 1e-8:
                    goal_dir = goal_dir / goal_dist
                escape = np.cross(goal_dir, up)
                escape_len = np.linalg.norm(escape)
                if escape_len > 1e-8:
                    escape = escape / escape_len
                else:
                    escape = up
                escape_vec = escape * 0.7
                fly_dir = fly_dir + escape_vec

        self._fly_edge_debug = (
            f"strat={strategy}"
            f"|base=[{base_dir[0]:.2f},{base_dir[1]:.2f},{base_dir[2]:.2f}]"
            f"|rep=[{repulsion_vec[0]:.2f},{repulsion_vec[1]:.2f},{repulsion_vec[2]:.2f}]"
            f"|stuck={int(stuck_active)}"
            f"|esc=[{escape_vec[0]:.2f},{escape_vec[1]:.2f},{escape_vec[2]:.2f}]"
            f"|hyst={1 if (prev_was_cross and same_side) else 0}"
        )

        fly_len = np.linalg.norm(fly_dir)
        if fly_len < 1e-8:
            goal_dir = goal_pos - current_pose[:3]
            goal_dist = np.linalg.norm(goal_dir)
            if goal_dist > 1e-8:
                return goal_dir / goal_dist
            return None

        result = fly_dir / fly_len
        return result

    def _fly_to_edge_cross_side(self, current_pose, goal_pos, center, up,
                         height_axis, up_sign, depth, normal, sensor_data):
        agent_pos = current_pose[:3]
        rim_dir = up.copy()

        goal_dir = goal_pos - agent_pos
        goal_dir_horiz = goal_dir.copy()
        goal_dir_horiz[height_axis] = 0.0
        gh_len = np.linalg.norm(goal_dir_horiz)
        if gh_len > 1e-8:
            goal_dir_horiz = goal_dir_horiz / gh_len
        else:
            goal_dir_horiz = np.zeros(3)

        extents = sensor_data.get("object_extents", [84, 84, 84])
        max_extent = float(max(extents))
        agent_height = agent_pos[height_axis]
        center_height = center[height_axis]
        rim_height = sensor_data.get(
            "open_edge_height",
            center_height + up_sign * max_extent * 0.5
        )

        margin = 3.0
        above_rim = (agent_height - rim_height) * up_sign > margin

        if above_rim:
            # ═══ Fix 7: Проверяем — агент внутри горлышка? ═══
            # Если да — лететь ОТ центра наружу (чтобы выбраться).
            # Если нет — лететь горизонтально к цели.
            agent_to_center = center - agent_pos
            agent_to_center[height_axis] = 0.0
            dist_from_center = float(np.linalg.norm(agent_to_center))

            # Радиус горлышка (приблизительно — минимальный
            # горизонтальный extent / 2)
            extents_horiz = [
                extents[i] for i in range(3) if i != height_axis
            ]
            rim_radius = min(extents_horiz) * 0.5

            agent_inside_rim = dist_from_center < rim_radius * 0.9

            if agent_inside_rim:
                # Внутри горлышка — лететь ОТ центра наружу.
                # goal_dir_horiz может указывать через стенку,
                # поэтому используем радиальное направление.
                if dist_from_center > 1e-8:
                    away_from_center = -agent_to_center / dist_from_center
                    fly_dir = away_from_center
                else:
                    # В самом центре — любое горизонтальное направление
                    fly_dir = np.zeros(3)
                    fly_dir[(height_axis + 1) % 3] = 1.0
                inside_str = "inside"
            else:
                # ═══ Fix 3: За пределами горлышка — горизонтально к цели ═══
                # Снижение не нужно — FLY_TO_GOAL возьмёт на себя
                # когда path_blocked станет false.
                if gh_len > 1e-8:
                    fly_dir = goal_dir_horiz.copy()
                else:
                    fly_dir = -up.copy()
                inside_str = "outside"
            vw_str = "N/A"
        else:
            # Ниже rim — лететь вверх к горлышку
            height_to_rim = abs(rim_height - agent_height)
            vertical_weight = min(
                height_to_rim / max(max_extent * 0.3, 1.0), 1.0
            )
            fly_dir = (
                rim_dir * (0.5 + vertical_weight * 0.5)
                + goal_dir_horiz * 0.3
            )
            vw_str = f"{vertical_weight:.2f}"
            inside_str = ""

        self._cross_side_debug = (
            f"rim_h={rim_height:.1f}|agent_h={agent_height:.1f}"
            f"|above={int(above_rim)}|vw={vw_str}"
            f"|margin={margin:.1f}"
            + (f"|pos={inside_str}" if inside_str else "")
        )

        return fly_dir

    def _fly_to_edge_same_side(
        self,
        current_pose: np.ndarray,
        goal_pos: np.ndarray,
        center: np.ndarray,
        up: np.ndarray,
        height_axis: int,
        depth: float,
        normal: Optional[List[float]],
        sensor_data: Dict[str, Any],
    ) -> np.ndarray:
        """Same-side strategy: orbit around obstacle.

        Agent and goal are on the same side but path is blocked
        (e.g. handle, protrusion, or curved surface between them).
        Fly around the obstacle using orbit trajectory.

        Direction: tangent (along surface toward goal) + radial
        (away from center) + vertical (toward goal height).
        """
        agent_pos = current_pose[:3]

        # ═══ Radial: away from center ═══
        center_to_agent = agent_pos - center
        ca_len = np.linalg.norm(center_to_agent)
        if ca_len < 1e-8:
            return up.copy()
        radial = center_to_agent / ca_len

        # ═══ Tangent: perpendicular, toward goal ═══
        tangent1 = np.cross(up, center_to_agent)
        t1_len = np.linalg.norm(tangent1)
        if t1_len < 1e-8:
            return radial
        tangent1 = tangent1 / t1_len
        tangent2 = -tangent1

        center_to_goal = goal_pos - center
        cg_len = np.linalg.norm(center_to_goal)
        if cg_len > 1e-8:
            dot1 = float(np.dot(tangent1, center_to_goal))
            dot2 = float(np.dot(tangent2, center_to_goal))
            tangent = tangent1 if dot1 >= dot2 else tangent2
        else:
            tangent = tangent1

        # ═══ Vertical: toward goal height ═══
        goal_height = goal_pos[height_axis]
        agent_height = agent_pos[height_axis]
        height_diff = goal_height - agent_height
        vertical = np.zeros(3)
        if abs(height_diff) > 5.0:
            vertical_strength = min(abs(height_diff) / 50.0, 0.8)
            vertical[height_axis] = np.sign(height_diff) * vertical_strength

        # ═══ Goal pull: weak direct attraction ═══
        # Prevents pure orbit when goal is reachable with slight detour
        goal_dir = goal_pos - agent_pos
        goal_dist = np.linalg.norm(goal_dir)
        goal_pull = np.zeros(3)
        if goal_dist > 1e-8:
            goal_pull = (goal_dir / goal_dist) * 0.3

        # ═══ Combine ═══
        fly_dir = tangent * 0.5 + radial * 0.3 + vertical + goal_pull

        return fly_dir

    def _compute_orbit_direction(
        self,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Compute direction to orbit/bypass around object toward goal.

        Strategy depends on relative positions:
        - Goal farther from center: orbit around with outward radial
        - Goal closer to center: orbit around with inward radial
        (to fly over edge and descend inside)

        Args:
            current_pose: Agent pose [x, y, z, rx, ry, rz].
            sensor_data: Current sensor readings.

        Returns:
            Unit vector in world space, or None if cannot compute.
        """
        center_raw = sensor_data.get("object_center")
        if center_raw is None:
            return None

        center = np.asarray(center_raw, dtype=float)
        goal_pos = self._current_goal[:3]

        up_dir_raw = sensor_data.get("up_direction", [0, 0, 1])
        up_dir = np.asarray(up_dir_raw, dtype=float)
        height_axis = int(np.argmax(np.abs(up_dir)))

        # Horizontal vectors
        center_to_agent = current_pose[:3] - center
        center_to_agent[height_axis] = 0.0
        ca_len = np.linalg.norm(center_to_agent)
        if ca_len < 1e-8:
            return None
        radial_outward = center_to_agent / ca_len

        center_to_goal = goal_pos - center
        center_to_goal[height_axis] = 0.0
        cg_len = np.linalg.norm(center_to_goal)

        # Determine if goal is inside or outside relative to agent
        goal_is_inside = cg_len < ca_len * 0.8

        # Radial direction: outward or inward depending on goal
        if goal_is_inside:
            radial = -radial_outward
        else:
            radial = radial_outward

        # Two tangent directions
        tangent1 = np.cross(up_dir, center_to_agent)
        t1_len = np.linalg.norm(tangent1)
        if t1_len < 1e-8:
            return radial
        tangent1 /= t1_len
        tangent2 = -tangent1

        # Pick tangent closer to goal direction
        if cg_len > 1e-8:
            dot1 = float(np.dot(tangent1, center_to_goal))
            dot2 = float(np.dot(tangent2, center_to_goal))
            tangent = tangent1 if dot1 >= dot2 else tangent2
        else:
            tangent = tangent1

        # Blend: tangent + radial
        radial_dot_goal = float(np.dot(radial_outward, center_to_goal))
        goal_alignment = abs(radial_dot_goal) / (cg_len + 1e-8)

        if goal_is_inside:
            # Flying inward — more radial to cross over edge
            orbit_dir = tangent * 0.5 + radial * 0.7
        elif goal_alignment > 0.7:
            # Goal directly behind — need strong orbit
            orbit_dir = tangent * 0.8 + radial * 0.3
        else:
            # Goal to the side — balanced
            orbit_dir = tangent * 0.7 + radial * 0.5

        orbit_len = np.linalg.norm(orbit_dir)
        if orbit_len < 1e-8:
            return radial
        orbit_dir /= orbit_len

        logger.debug(
            f"ORBIT_DIR: "
            f"goal_is_inside={goal_is_inside}, "
            f"ca_len={ca_len:.1f}, cg_len={cg_len:.1f}, "
            f"radial={[round(x, 3) for x in radial.tolist()]}, "
            f"tangent={[round(x, 3) for x in tangent.tolist()]}, "
            f"orbit_dir={[round(x, 3) for x in orbit_dir.tolist()]}"
        )

        # ═══ Vertical escape when orbit stalls ═══
        orbit_age = getattr(self, "_orbit_direction_age", 0)
        if orbit_age > 15:
            # Orbit has been going too long — add vertical
            # component to escape over/under obstacle
            up = np.asarray(up_dir_raw, dtype=float)
            
            # Check if goal is above or below agent
            goal_height = goal_pos[height_axis]
            agent_height = current_pose[height_axis]
            
            if goal_height > agent_height:
                vertical = up * 0.5
            else:
                vertical = -up * 0.5
            
            orbit_dir = orbit_dir + vertical
            orbit_len = np.linalg.norm(orbit_dir)
            if orbit_len > 1e-8:
                orbit_dir /= orbit_len
            
            logger.debug(
                f"ORBIT_VERTICAL_ESCAPE: age={orbit_age}, "
                f"added vertical component"
            )

        return orbit_dir

    def _compute_crawl_to_edge_direction(
        self,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Compute surface-tangent direction toward edge when path is blocked."""
        normal = sensor_data.get("point_normal")
        if normal is None:
            return None
        n = np.asarray(normal, dtype=float)
        n_len = np.linalg.norm(n)
        if n_len < 1e-8:
            return None
        n /= n_len

        self._crawl_edge_debug = ""

        same_side = sensor_data.get("same_side", True)

        # ═══ Different sides ═══
        if not same_side:
            up_dir = np.asarray(
                sensor_data.get("up_direction", [0, 1, 0]),
                dtype=float,
            )
            height_axis = int(np.argmax(np.abs(up_dir)))

            is_on_horizontal = (
                abs(float(np.dot(n, up_dir))) > 0.85
            )

            # Detect transition off bottom: if we are NOT horizontal now,
            # arm a short lock to prevent falling back to bottom.
            if not is_on_horizontal:
                self._bottom_wall_lock = max(getattr(self, "_bottom_wall_lock", 0), 4)
                
            if is_on_horizontal:
                extents = np.asarray(
                    sensor_data.get(
                        "object_extents", [84, 84, 84]
                    ),
                    dtype=float,
                )
                center = np.asarray(
                    sensor_data.get(
                        "object_center", [0, 0, 0]
                    ),
                    dtype=float,
                )
                open_edge_height = sensor_data.get(
                    "open_edge_height", None
                )
                up_sign = float(
                    np.sign(up_dir[height_axis])
                )
                bbox_min_h = (
                    center[height_axis]
                    - extents[height_axis] / 2.0
                )
                bbox_max_h = (
                    center[height_axis]
                    + extents[height_axis] / 2.0
                )

                # ═══ Thin object detection ═══
                height_extent = extents[height_axis]
                horiz_extents = [
                    extents[i] for i in range(3)
                    if i != height_axis
                ]
                max_horiz = max(horiz_extents)
                is_thin_object = (
                    height_extent < max_horiz * 0.15
                )

                if is_thin_object:
                    bbox_min = center - extents / 2.0
                    bbox_max = center + extents / 2.0

                    best_edge_dir = None
                    best_edge_dist = float('inf')

                    for axis in range(3):
                        if axis == height_axis:
                            continue

                        dist_to_max = abs(
                            current_pose[axis]
                            - bbox_max[axis]
                        )
                        dist_to_min = abs(
                            current_pose[axis]
                            - bbox_min[axis]
                        )

                        if dist_to_max < best_edge_dist:
                            best_edge_dist = dist_to_max
                            d = np.zeros(3)
                            d[axis] = 1.0
                            best_edge_dir = d

                        if dist_to_min < best_edge_dist:
                            best_edge_dist = dist_to_min
                            d = np.zeros(3)
                            d[axis] = -1.0
                            best_edge_dir = d

                    if best_edge_dir is not None:
                        crawl_dir = (
                            best_edge_dir
                            - np.dot(best_edge_dir, n) * n
                        )
                        crawl_len = np.linalg.norm(
                            crawl_dir
                        )
                        if crawl_len > 1e-8:
                            self._crawl_edge_debug = (
                                f"THIN|bd={best_edge_dist:.1f}"
                            )
                            return crawl_dir / crawl_len

                    away = current_pose[:3] - center
                    crawl_dir = (
                        away - np.dot(away, n) * n
                    )
                    crawl_len = np.linalg.norm(
                        crawl_dir
                    )
                    if crawl_len > 1e-8:
                        self._crawl_edge_debug = (
                            "THIN|away"
                        )
                        return crawl_dir / crawl_len
                    return None

                # ═══ Normal hollow object: on_edge check ═══
                agent_h = current_pose[height_axis]
                near_top = (
                    open_edge_height is not None
                    and abs(agent_h - open_edge_height)
                    < 5.0
                )
                near_bottom = (
                    abs(agent_h - bbox_min_h) < 5.0
                )
                if up_sign < 0:
                    near_bottom = (
                        abs(agent_h - bbox_max_h) < 5.0
                    )

                on_edge = near_top or near_bottom

                if on_edge:
                    if near_top:
                        goal_dir = (
                            self._current_goal[:3]
                            - current_pose[:3]
                        )
                        goal_dist = float(
                            np.linalg.norm(goal_dir)
                        )
                        al = (
                            float(
                                np.dot(
                                    goal_dir
                                    / max(
                                        goal_dist,
                                        1e-8,
                                    ),
                                    n,
                                )
                            )
                            if goal_dist > 1e-8
                            else 0.0
                        )

                        if al > -0.85:
                            crawl_dir = (
                                goal_dir
                                - np.dot(goal_dir, n)
                                * n
                            )
                            crawl_len = (
                                np.linalg.norm(
                                    crawl_dir
                                )
                            )
                            if crawl_len > 1e-8:
                                self._crawl_edge_debug = (
                                    f"HT|al={al:.2f}|proj"
                                )
                                return (
                                    crawl_dir
                                    / crawl_len
                                )

                        away = (
                            current_pose[:3] - center
                        )
                        crawl_dir = (
                            away
                            - np.dot(away, n) * n
                        )
                        crawl_len = np.linalg.norm(
                            crawl_dir
                        )
                        if crawl_len > 1e-8:
                            self._crawl_edge_debug = (
                                f"HT|al={al:.2f}|away"
                            )
                            return (
                                crawl_dir / crawl_len
                            )
                        return None
                    else:
                        # near_bottom (HB): avoid radial bounce by adding stable orbit component
                        away = current_pose[:3] - center
                        away_t = away - np.dot(away, n) * n
                        away_len = float(np.linalg.norm(away_t))

                        if away_len < 1e-8:
                            self._crawl_edge_debug = "HB|degen"
                            return None

                        away_t /= away_len

                        # Orbit direction along bottom plane (perpendicular to away, around up_dir)
                        orbit = np.cross(up_dir, away_t)
                        orbit_len = float(np.linalg.norm(orbit))
                        if orbit_len > 1e-8:
                            orbit /= orbit_len
                        else:
                            orbit = np.zeros(3)

                        # Choose a stable orbit sign for the whole episode to prevent oscillations
                        if getattr(self, "_bottom_orbit_sign", None) is None:
                            goal_dir = self._current_goal[:3] - current_pose[:3]
                            goal_dir[height_axis] = 0.0  # horizontal component only
                            g_len = float(np.linalg.norm(goal_dir))
                            if g_len > 1e-8 and orbit_len > 1e-8:
                                goal_dir /= g_len
                                s = float(np.sign(np.dot(orbit, goal_dir)))
                                self._bottom_orbit_sign = 1.0 if s >= 0 else -1.0
                            else:
                                self._bottom_orbit_sign = 1.0

                        orbit *= float(self._bottom_orbit_sign)

                        # Blend: mostly outward to reach wall, with orbit to slide along it
                        crawl_dir = 0.85 * away_t + 0.35 * orbit
                        crawl_dir = crawl_dir - np.dot(crawl_dir, n) * n  # keep tangential
                        crawl_len = float(np.linalg.norm(crawl_dir))
                        if crawl_len < 1e-8:
                            self._crawl_edge_debug = "HB|blend_degen"
                            return away_t  # fallback

                        crawl_dir /= crawl_len
                        self._crawl_edge_debug = f"HB|orb={int(self._bottom_orbit_sign)}"
                        return crawl_dir
                else:
                    # ═══ NOT on edge ═══
                    bbox_min = center - extents / 2.0
                    bbox_max = center + extents / 2.0

                    best_edge_dir = None
                    best_edge_dist = float('inf')

                    for axis in range(3):
                        if axis == height_axis:
                            continue

                        dist_to_max = abs(
                            current_pose[axis]
                            - bbox_max[axis]
                        )
                        dist_to_min = abs(
                            current_pose[axis]
                            - bbox_min[axis]
                        )

                        if dist_to_max < best_edge_dist:
                            best_edge_dist = dist_to_max
                            d = np.zeros(3)
                            d[axis] = 1.0
                            best_edge_dir = d

                        if dist_to_min < best_edge_dist:
                            best_edge_dist = dist_to_min
                            d = np.zeros(3)
                            d[axis] = -1.0
                            best_edge_dir = d

                    if best_edge_dir is not None:
                        crawl_dir = (
                            best_edge_dir
                            - np.dot(best_edge_dir, n) * n
                        )
                        crawl_len = np.linalg.norm(
                            crawl_dir
                        )
                        if crawl_len > 1e-8:
                            self._crawl_edge_debug = (
                                f"HOE|bd={best_edge_dist:.1f}"
                            )
                            return crawl_dir / crawl_len

                    away = current_pose[:3] - center
                    crawl_dir = (
                        away - np.dot(away, n) * n
                    )
                    crawl_len = np.linalg.norm(
                        crawl_dir
                    )
                    if crawl_len > 1e-8:
                        self._crawl_edge_debug = "HOE|away"
                        return crawl_dir / crawl_len
                    return None

            # ═══ FIX 6 REVISED (vertical wall, not same_side) ═══
            # For different sides on vertical wall,
            # always crawl toward rim (top opening).
            # The only surface path between inside and
            # outside is through the rim.
            edge_dir = up_dir

            crawl_dir = (
                edge_dir
                - np.dot(edge_dir, n) * n
            )
            crawl_len = np.linalg.norm(crawl_dir)

            if crawl_len < 1e-8:
                center = np.asarray(
                    sensor_data.get(
                        "object_center", [0, 0, 0]
                    ),
                    dtype=float,
                )
                away = current_pose[:3] - center
                crawl_dir = (
                    away - np.dot(away, n) * n
                )
                crawl_len = np.linalg.norm(crawl_dir)
                if crawl_len < 1e-8:
                    self._crawl_edge_debug = "F6|degen"
                    return None

            _result = crawl_dir / crawl_len
            self._crawl_edge_debug = (
                f"F6"
                f"|ed=[{edge_dir[0]:.2f},{edge_dir[1]:.2f},{edge_dir[2]:.2f}]"
                f"|cr=[{_result[0]:.2f},{_result[1]:.2f},{_result[2]:.2f}]"
                f"|den={float(np.dot(edge_dir, n)):.3f}"
                f"|n=[{n[0]:.2f},{n[1]:.2f},{n[2]:.2f}]"
            )
            return _result

        # ═══ Same side ═══
        # BOX-EDGE FIX: for cubes/boxes when goal is on another face.
        # If surface is flat and direct path to goal is blocked, crawling
        # by projected goal direction can oscillate. Instead, crawl to the
        # nearest bbox edge in the face plane.
        BOX_EDGE_FIX = False
        path_blocked = bool(sensor_data.get("path_blocked", False))
        if path_blocked and BOX_EDGE_FIX:
            k1 = float(sensor_data.get("k1", 0.0))
            k2 = float(sensor_data.get("k2", 0.0))

            # Flatness gate: only activate on (almost) planar faces
            k_flat = float(self.config.get("boxedge_k_flat", 0.01))
            is_flat_face = (abs(k1) < k_flat and abs(k2) < k_flat)

            center_raw = sensor_data.get("object_center", None)
            extents_raw = sensor_data.get("object_extents", None)

            if is_flat_face and center_raw is not None and extents_raw is not None:
                center = np.asarray(center_raw, dtype=float)
                extents = np.asarray(extents_raw, dtype=float)

                max_e = float(np.max(extents))
                min_e = float(np.min(extents))

                # Do NOT activate for very thin sheets (flat_square):
                # prevents breaking thin-object logic.
                thin_ratio_thr = float(
                    self.config.get("boxedge_min_thickness_ratio", 0.10)
                )
                not_too_thin = (max_e > 1e-6) and ((min_e / max_e) >= thin_ratio_thr)

                if not_too_thin:
                    bbox_min = center - extents / 2.0
                    bbox_max = center + extents / 2.0

                    pos = np.asarray(current_pose[:3], dtype=float)
                    goal = np.asarray(self._current_goal[:3], dtype=float)

                    # Determine face normal axis from current normal n
                    n_axis = int(np.argmax(np.abs(n)))
                    plane_axes = [ax for ax in range(3) if ax != n_axis]

                    # Choose plane axis where goal differs more (more decisive)
                    ax = max(plane_axes, key=lambda a: abs(goal[a] - pos[a]))

                    # Move toward bbox boundary along that axis in goal direction
                    target = bbox_max[ax] if goal[ax] > pos[ax] else bbox_min[ax]
                    step_dir = np.zeros(3, dtype=float)
                    delta = float(target - pos[ax])
                    if abs(delta) > 1e-6:
                        step_dir[ax] = float(np.sign(delta))

                    # Fallback: if chosen axis degenerate, use the other plane axis
                    if abs(step_dir[ax]) < 0.5:
                        ax2 = plane_axes[0] if plane_axes[1] == ax else plane_axes[1]
                        target2 = bbox_max[ax2] if goal[ax2] > pos[ax2] else bbox_min[ax2]
                        delta2 = float(target2 - pos[ax2])
                        if abs(delta2) > 1e-6:
                            step_dir = np.zeros(3, dtype=float)
                            step_dir[ax2] = float(np.sign(delta2))

                    crawl_dir_box = step_dir - np.dot(step_dir, n) * n
                    crawl_len_box = float(np.linalg.norm(crawl_dir_box))
                    if crawl_len_box > 1e-8:
                        self._crawl_edge_debug = (
                            f"BOXEDGE|ax={ax}|tr={thin_ratio_thr:.2f}"
                        )
                        return crawl_dir_box / crawl_len_box

        goal_dir = (
            self._current_goal[:3] - current_pose[:3]
        )
        crawl_dir = (
            goal_dir - np.dot(goal_dir, n) * n
        )

        crawl_len = np.linalg.norm(crawl_dir)
        distance = float(np.linalg.norm(goal_dir))

        alignment = float(
            np.dot(
                goal_dir / max(distance, 1e-8), n
            )
        )
        k1 = float(sensor_data.get("k1", 0.0))
        k2 = float(sensor_data.get("k2", 0.0))
        is_on_horizontal = (
            abs(
                float(
                    np.dot(
                        n,
                        np.asarray(
                            sensor_data.get(
                                "up_direction",
                                [0, 1, 0],
                            ),
                            dtype=float,
                        ),
                    )
                )
            )
            > 0.85
            # and abs(k1) < 0.1
        )
        is_flat = (
            (abs(k1) < 0.01 and abs(k2) < 0.01)
            or is_on_horizontal
        )

        if is_flat:
            degenerate_threshold = 0.15
            degenerate_alignment = -0.85
        else:
            degenerate_threshold = 0.02
            degenerate_alignment = -0.998

        degenerate = (
            crawl_len < 1.0
            or (
                distance > 10.0
                and crawl_len / max(distance, 1e-8)
                < degenerate_threshold
            )
            or (
                is_flat
                and alignment < degenerate_alignment
            )
        )

        if degenerate:
            center = np.asarray(
                sensor_data.get(
                    "object_center", [0, 0, 0]
                ),
                dtype=float,
            )
            extents = np.asarray(
                sensor_data.get(
                    "object_extents", [84, 84, 84]
                ),
                dtype=float,
            )
            bbox_min = center - extents / 2.0
            bbox_max = center + extents / 2.0
            goal_pos = self._current_goal[:3]

            best_edge_dir = None
            best_edge_dist = float('inf')

            for axis in range(3):
                if abs(n[axis]) > 0.7:
                    continue

                goal_dist_to_max = abs(
                    goal_pos[axis] - bbox_max[axis]
                )
                goal_dist_to_min = abs(
                    goal_pos[axis] - bbox_min[axis]
                )

                if (
                    goal_dist_to_max
                    < goal_dist_to_min
                ):
                    target_boundary = bbox_max[axis]
                    sign = 1.0
                else:
                    target_boundary = bbox_min[axis]
                    sign = -1.0

                agent_dist = abs(
                    current_pose[axis]
                    - target_boundary
                )

                if agent_dist < best_edge_dist:
                    best_edge_dist = agent_dist
                    edge_dir_candidate = np.zeros(3)
                    edge_dir_candidate[axis] = sign
                    best_edge_dir = edge_dir_candidate

            if best_edge_dir is not None:
                edge_dir = best_edge_dir
            else:
                up_dir = np.asarray(
                    sensor_data.get(
                        "up_direction", [0, 1, 0]
                    ),
                    dtype=float,
                )
                goal_height = float(
                    np.dot(goal_pos - center, up_dir)
                )
                agent_height = float(
                    np.dot(
                        current_pose[:3] - center,
                        up_dir,
                    )
                )
                edge_dir = (
                    up_dir
                    if goal_height >= agent_height
                    else -up_dir
                )

            crawl_dir = (
                edge_dir
                - np.dot(edge_dir, n) * n
            )
            crawl_len = np.linalg.norm(crawl_dir)

            if crawl_len < 1e-8:
                away = current_pose[:3] - center
                crawl_dir = (
                    away - np.dot(away, n) * n
                )
                crawl_len = np.linalg.norm(crawl_dir)
                if crawl_len < 1e-8:
                    self._crawl_edge_debug = "DEG|degen"
                    return None

            _result = crawl_dir / crawl_len
            self._crawl_edge_debug = (
                f"DEG|al={alignment:.2f}"
                f"|flat={int(is_flat)}"
                f"|cr=[{_result[0]:.2f},{_result[1]:.2f},{_result[2]:.2f}]"
            )
            return _result

        self._crawl_edge_debug = (
            f"PROJ|cl={crawl_len:.1f}"
            f"|al={alignment:.2f}"
        )
        return crawl_dir / crawl_len

    def _compute_detach_fly_direction(
        self,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Compute fly direction for obstacle avoidance after detach.

        When same_side=False (agent and goal on opposite sides of wall):
        fly toward open edge (rim) using up_direction projected onto
        tangent plane. For horizontal surfaces, fly away from center
        with vertical component toward rim.

        When same_side=True: original tangent projection toward goal.
        Works for all solid objects and same-side hollow cases.

        Returns:
            Unit vector in world space, or None if no normal available.
        """
        goal_pos = self._current_goal[:3]
        goal_dir = goal_pos - current_pose[:3]
        goal_dist = np.linalg.norm(goal_dir)
        if goal_dist < 1e-8:
            return None
        goal_dir /= goal_dist

        normal = sensor_data.get("point_normal")
        if normal is None:
            logger.debug(
                "DETACH_FLY_DIR: point_normal is None, "
                f"agent_pos={current_pose[:3].tolist()}"
            )
            return None
        n = np.asarray(normal, dtype=float)
        n_len = np.linalg.norm(n)
        if n_len < 1e-8:
            return None
        n /= n_len

        same_side = sensor_data.get("same_side", True)

        logger.debug(
            f"DETACH_FLY_DIR: "
            f"same_side={same_side}, "
            f"normal={[round(x, 3) for x in n.tolist()]}, "
            f"goal_dir={[round(x, 3) for x in goal_dir.tolist()]}, "
            f"agent_pos="
            f"{[round(x, 1) for x in current_pose[:3].tolist()]}, "
            f"goal_pos={[round(x, 1) for x in goal_pos.tolist()]}, "
            f"distance={goal_dist:.1f}"
        )

        if not same_side:
            # Different sides of wall — fly toward open edge (rim)
            up_raw = sensor_data.get("up_direction")
            up = (
                np.asarray(up_raw, dtype=float)
                if up_raw is not None
                else np.array([0.0, 0.0, 1.0])
            )

            # Project up onto tangent plane
            up_tangent = up - np.dot(up, n) * n
            up_tangent_len = np.linalg.norm(up_tangent)

            if up_tangent_len > 0.3:
                # Wall: fly along surface toward rim (straight up)
                up_tangent /= up_tangent_len
                fly_dir = up_tangent
                logger.debug(
                    f"DETACH_FLY_DIR: opposite sides, wall, "
                    f"up_tangent="
                    f"{[round(x, 3) for x in up_tangent.tolist()]}, "
                    f"fly_dir="
                    f"{[round(x, 3) for x in fly_dir.tolist()]}"
                )
                return fly_dir
            else:
                # Horizontal surface (bottom/top):
                # fly away from center + toward open edge (rim)
                center_raw = sensor_data.get("object_center")
                if center_raw is not None:
                    center = np.asarray(center_raw, dtype=float)
                    away = current_pose[:3] - center
                    away_t = away - np.dot(away, n) * n
                    away_len = np.linalg.norm(away_t)
                    if away_len > 1e-8:
                        away_t /= away_len
                        # Add vertical component toward open edge
                        fly_dir = away_t * 0.5 + up * 0.8
                        fly_dir /= (
                            np.linalg.norm(fly_dir) + 1e-12
                        )
                        logger.debug(
                            f"DETACH_FLY_DIR: opposite sides, "
                            f"horizontal, "
                            f"away={[round(x, 3) for x in away_t.tolist()]}, "
                            f"up={[round(x, 3) for x in up.tolist()]}, "
                            f"fly_dir="
                            f"{[round(x, 3) for x in fly_dir.tolist()]}"
                        )
                        return fly_dir

                # Fallback: fly toward rim (up direction)
                logger.debug(
                    "DETACH_FLY_DIR: opposite sides, "
                    "horizontal fallback to up"
                )
                return up.copy()

        # Same side — original tangent logic
        tangent = goal_dir - np.dot(goal_dir, n) * n
        tangent_len = np.linalg.norm(tangent)

        up_raw = sensor_data.get("up_direction")
        if up_raw is not None:
            up = np.asarray(up_raw, dtype=float)
            normal_horizontality = 1.0 - abs(
                float(np.dot(n, up))
            )
        else:
            normal_horizontality = 1.0

        if tangent_len < 1e-8:
            fly_dir = n.copy()
            logger.debug(
                f"DETACH_FLY_DIR: same_side, tangent degenerate, "
                f"fly_dir=normal="
                f"{[round(x, 3) for x in fly_dir.tolist()]}"
            )
            return fly_dir

        tangent /= tangent_len
        fly_dir = tangent * 0.9 + n * 0.3 * normal_horizontality
        fly_dir /= (np.linalg.norm(fly_dir) + 1e-12)
        logger.debug(
            f"DETACH_FLY_DIR: same_side, "
            f"tangent={[round(x, 3) for x in tangent.tolist()]}, "
            f"normal_horizontality={normal_horizontality:.2f}, "
            f"fly_dir={[round(x, 3) for x in fly_dir.tolist()]}"
        )
        return fly_dir
                    
    def _compute_subgoal_direction(
        self,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Compute world-space direction toward object edge."""
        normal = sensor_data.get("point_normal")
        if normal is None:
            return None

        n_world = np.asarray(normal, dtype=float)
        n_len = float(np.linalg.norm(n_world))
        if n_len < 1e-8:
            return None
        n_hat = n_world / n_len

        to_goal = self._current_goal[:3] - current_pose[:3]
        tangent_to_goal = to_goal - np.dot(to_goal, n_hat) * n_hat
        tangent_len = float(np.linalg.norm(tangent_to_goal))

        if tangent_len < 1e-8:
            return None

        return tangent_to_goal / tangent_len

    def _estimate_edge_distance(
        self,
        alignment: float,
        distance: float,
    ) -> float:
        """Estimate surface distance to object edge."""
        if alignment >= 0.0:
            return 0.0

        estimated_radius = max(distance / 2.0, 5.0)
        theta = np.arccos(np.clip(alignment, -1.0, 1.0))
        arc = estimated_radius * (theta - np.pi / 2.0)

        return max(arc, 0.0)

    def _best_tangential_toward(
        self,
        target_dir_world: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
    ) -> Optional[int]:
        """Find tangential action index closest to target direction."""
        normal = sensor_data.get("point_normal")
        if normal is None:
            return None

        n_world = np.asarray(normal, dtype=float)
        n_len = float(np.linalg.norm(n_world))
        if n_len < 1e-8:
            return None
        n_hat = n_world / n_len

        rot = R.from_euler("xyz", current_pose[3:6], degrees=True)
        right_world = rot.apply([1.0, 0.0, 0.0])

        tb1 = right_world - np.dot(right_world, n_hat) * n_hat
        tb1_norm = float(np.linalg.norm(tb1))
        if tb1_norm < 1e-8:
            up_world = rot.apply([0.0, 1.0, 0.0])
            tb1 = up_world - np.dot(up_world, n_hat) * n_hat
            tb1_norm = float(np.linalg.norm(tb1))
        if tb1_norm < 1e-8:
            return None
        tb1 = tb1 / tb1_norm
        tb2 = np.cross(n_hat, tb1)
        tb2_len = float(np.linalg.norm(tb2))
        if tb2_len < 1e-8:
            return None
        tb2 = tb2 / tb2_len

        best_idx = None
        best_dot = -1e18

        for i, deg in enumerate(self.action_space.SURFACE_DIRECTIONS):
            a = np.radians(deg)
            v = np.cos(a) * tb1 + np.sin(a) * tb2
            v_len = float(np.linalg.norm(v))
            if v_len < 1e-8:
                continue
            v = v / v_len
            dot = float(np.dot(v, target_dir_world))
            if dot > best_dot:
                best_dot = dot
                best_idx = i

        return best_idx

    def _is_on_horizontal_surface(self, sensor_data: dict) -> bool:
        """Check if agent is on a horizontal surface (bottom/top face).

        Used to suppress detach on horizontal surfaces where the agent
        can crawl to the edge and transition to a vertical wall.

        Returns:
            True if surface normal is within ~30° of up_direction.
        """
        point_normal = sensor_data.get("point_normal")
        if point_normal is None:
            return False
        n = np.asarray(point_normal, dtype=float)
        n_len = np.linalg.norm(n)
        if n_len < 1e-8:
            return False
        up_dir = np.asarray(
            sensor_data.get("up_direction", [0, 0, 1]),
            dtype=float,
        )
        return abs(float(np.dot(n / n_len, up_dir))) > 0.85

    def _is_crawl_to_edge_stuck(self, window: int = 30) -> bool:
        """Check if agent is stuck while crawling to edge.

        Cannot use distance-to-goal because agent may correctly
        move away from goal while approaching edge (e.g. crawling
        up outer wall of mug toward rim).

        Instead checks if agent position is oscillating in place:
        if the range of distances over the window is small,
        agent is not making meaningful movement.

        Args:
            window: Number of recent steps to check.

        Returns:
            True if agent appears stuck (oscillating in place).
        """
        if len(self._distance_history) < window:
            return False

        recent = self._distance_history[-window:]
        dist_range = max(recent) - min(recent)

        # Metric 1: not moving at all
        if dist_range < self.action_space.surface_step * 2.0:
            return True

        return False

    def _compute_movement_efficiency(self, window: int = 20) -> float:
        """Ratio of net displacement to total path length.
        
        Measures whether agent is making directional progress
        vs oscillating in place. Uses POSITIONS, not distance-to-goal.
        
        Returns:
            Value in [0, 1]:
            ~0.0 = oscillating in place (stuck)
            ~1.0 = moving in consistent direction
        """
        if len(self._position_history) < window:
            return 0.5
        
        recent = self._position_history[-window:]
        
        # Net displacement: straight-line distance from start to end
        net_displacement = float(np.linalg.norm(
            recent[-1] - recent[0]
        ))
        
        # Total path length: sum of step-by-step distances
        total_path = 0.0
        for i in range(len(recent) - 1):
            total_path += float(np.linalg.norm(
                recent[i + 1] - recent[i]
            ))
        
        if total_path < 1e-8:
            return 0.0
        
        return float(np.clip(net_displacement / total_path, 0.0, 1.0))
        
    def _compute_movement_efficiency_old(self, window: int = 20) -> float:
        """Ratio of net displacement to total movement.
        
        Measures whether agent is making directional progress
        (toward goal OR toward edge) vs oscillating in place.
        Independent of direction — works for both CRAWL_TO_GOAL
        and CRAWL_TO_EDGE.
        
        Returns:
            Value in [0, 1]:
            ~0.0 = oscillating (stuck)
            ~1.0 = moving in consistent direction
        """
        if len(self._distance_history) < window:
            return 0.5
        
        recent = self._distance_history[-window:]
        
        net_change = abs(recent[-1] - recent[0])
        
        total_variation = sum(
            abs(recent[i+1] - recent[i]) 
            for i in range(len(recent) - 1)
        )
        
        if total_variation < 1e-8:
            return 0.0
        
        return float(np.clip(net_change / total_variation, 0.0, 1.0))

    # ══════════════════════════════════════════════════════════
    # COORDINATE TRANSFORMS
    # ══════════════════════════════════════════════════════════
    def _world_to_local(
        self,
        vector_world: np.ndarray,
        pose: np.ndarray,
    ) -> np.ndarray:
        rotation = R.from_euler("xyz", pose[3:6], degrees=True)
        return rotation.inv().apply(vector_world)

    @staticmethod
    def _normalize_angles(angles: np.ndarray) -> np.ndarray:
        return (angles + np.pi) % (2.0 * np.pi) - np.pi

    @staticmethod
    def _normalize_angles_deg(angles_deg: np.ndarray) -> np.ndarray:
        return (angles_deg + 180.0) % 360.0 - 180.0

    @staticmethod
    def _normalize_values(values: np.ndarray) -> np.ndarray:
        v_min = np.min(values)
        v_max = np.max(values)
        v_range = v_max - v_min
        if v_range < 1e-8:
            return np.zeros_like(values)
        return 2.0 * (values - v_min) / v_range - 1.0

    @staticmethod
    def _softmax_sample(values: np.ndarray, temperature: float) -> int:
        v = values / temperature
        v = v - np.max(v)
        exp_v = np.exp(v)
        probs = exp_v / exp_v.sum()
        return int(np.random.choice(len(values), p=probs))

    # ══════════════════════════════════════════════════════════
    # EPISODE LIFECYCLE
    # ══════════════════════════════════════════════════════════
    def _on_episode_done(self, final_state, termination_reason):
        distance = float(final_state[13])
        goal_reached = termination_reason == "goal_reached"
        start_distance = np.linalg.norm(
            self._current_goal[0:3] - self.start_pos
        )

        if goal_reached:
            self._total_goals_reached += 1

        # ═══ Retrospective strategic detach update ═══
        cfg = self.config
        switch_alpha = (
            self._get_learning_rate()
            * cfg.get("strategic_alpha_switch_multiplier", 1.0)
        )
        had_detach = len(self._pending_strategic_detach) > 0
        stuck_threshold = self.config.get("stuck_threshold", 0.05)

        # ── Episodes WITH detach ──
        if had_detach:
            for pending in self._pending_strategic_detach:
                detach_step = pending["step"]
                t_state = pending["state"]

                # Check: did detach actually execute?
                if detach_step + 1 < len(self._episode_transitions):
                    next_s = self._episode_transitions[
                        detach_step + 1
                    ]["state"]
                    if next_s[11] > 0.5:
                        continue

                self._strategic_stats["detach_total"] += 1

                # ═══ CHANGED: reward based on geometric outcome ═══
                path_blocked_before = pending.get("path_blocked_before", True)

                # Find state after landing
                path_blocked_after = None
                landed = False
                air_steps_after = 0
                for j in range(
                    detach_step + 1, len(self._episode_transitions)
                ):
                    future_state = self._episode_transitions[j]["state"]
                    if future_state[11] > 0.5:  # landed
                        landed = True
                        path_blocked_after = self._episode_transitions[j].get(
                            "path_blocked", False
                        )
                        break
                    air_steps_after += 1

                if goal_reached:
                    if not landed:
                        switch_target = 0.0
                    elif path_blocked_before and not path_blocked_after:
                        # Detach unblocked the path — full reward
                        switch_target = 1.0
                        self._strategic_stats["detach_led_to_success"] += 1
                    elif not path_blocked_before:
                        # Path wasn't blocked, detach was unnecessary
                        switch_target = 0.0
                        self._strategic_stats["detach_led_to_success"] += 1
                    else:
                        # Landed but path still blocked — partial
                        switch_target = 0.3
                        self._strategic_stats["detach_led_to_success"] += 1

                elif termination_reason == "collision_surface_violation":
                    switch_target = -0.5
                    self._strategic_stats["detach_led_to_collision"] += 1

                elif termination_reason == "timeout":
                    # ═══ CHANGED: strong penalty for timeout ═══
                    switch_target = -1.0  # was -0.3
                    self._strategic_stats["detach_led_to_timeout"] += 1

                else:
                    switch_target = 0.0

                if self.is_training and self.learning_enabled:
                    self.strategic_detach.update_q_value(
                        t_state, action=1,
                        td_target=switch_target,
                        alpha=switch_alpha,
                    )

                # ═══ CHANGED: retrospective stuck states ═══
                # Only update if detach was clearly good or bad
                stuck_states = []
                for i in range(detach_step - 1, -1, -1):
                    tr = self._episode_transitions[i]
                    s = tr["state"]
                    if s[11] < 0.5:
                        break
                    stuck_states.append(tr)

                if switch_target > 0.5:
                    # Detach was clearly good — teach stuck states that switch helps
                    for tr in stuck_states:
                        pb = float(tr.get("path_blocked", False))
                        eff = tr.get("movement_efficiency", 0.5)
                        t_retro = self._compute_detach_state_from_full(
                            tr["state"], path_blocked=pb, movement_efficiency=eff,
                        )
                        if self.is_training and self.learning_enabled:
                            self.strategic_detach.update_q_value(
                                t_retro, action=1,
                                td_target=switch_target * 0.5,
                                alpha=switch_alpha * 0.3,
                                count_visit=False,
                            )
                elif switch_target < -0.5:
                    # Detach was clearly bad — teach stuck states that stay is better
                    for tr in stuck_states:
                        pb = float(tr.get("path_blocked", False))
                        eff = tr.get("movement_efficiency", 0.5)
                        t_retro = self._compute_detach_state_from_full(
                            tr["state"], path_blocked=pb, movement_efficiency=eff,
                        )
                        if self.is_training and self.learning_enabled:
                            self.strategic_detach.update_q_value(
                                t_retro, action=0,
                                td_target=0.3,
                                alpha=switch_alpha * 0.2,
                                count_visit=False,
                            )

                # ═══ KEPT: long air penalty ═══
                max_reasonable_air = 50
                if (
                    air_steps_after > max_reasonable_air
                    and not landed
                ):
                    if self.is_training and self.learning_enabled:
                        self.strategic_detach.update_q_value(
                            t_state, action=1,
                            td_target=cfg.get(
                                "strategic_reward_switch_long_air", -0.5
                            ),
                            alpha=switch_alpha * 0.5,
                        )

        # ── Episodes WITHOUT detach ──
        if not had_detach:
            if goal_reached:
                # ═══ CHANGED: stay reward only for "decision zone" states ═══
                for tr in self._episode_transitions:
                    s = tr["state"]
                    if s[11] < 0.5:  # in air — skip
                        continue

                    ss = tr.get("same_side", True)
                    pb = float(tr.get("path_blocked", False))
                    eff = tr.get("movement_efficiency", 1.0)

                    # Only update states where detach could have been considered
                    could_have_detached = (
                        (not ss or pb > 0.5)
                        and eff < stuck_threshold
                    )

                    if could_have_detached:
                        t_state = self._compute_detach_state_from_full(
                            s, path_blocked=pb, movement_efficiency=eff,
                        )
                        self.strategic_detach.update_q_value(
                            t_state, action=0,  # stay
                            td_target=1.0,      # was 0.5
                            alpha=switch_alpha,  # was switch_alpha * 0.3
                        )

            elif termination_reason == "timeout":
                # ═══ CHANGED: only penalize stay, do NOT reward switch ═══
                for tr in self._episode_transitions:
                    s = tr["state"]
                    if s[11] < 0.5:
                        continue

                    ss = tr.get("same_side", True)
                    pb = float(tr.get("path_blocked", False))
                    eff = tr.get("movement_efficiency", 1.0)

                    could_have_detached = (
                        (not ss or pb > 0.5)
                        and eff < stuck_threshold
                    )

                    if could_have_detached:
                        t_state = self._compute_detach_state_from_full(
                            s, path_blocked=pb, movement_efficiency=eff,
                        )
                        if self.is_training and self.learning_enabled:
                            self.strategic_detach.update_q_value(
                                t_state, action=0,  # stay was bad
                                td_target=-0.3,
                                alpha=switch_alpha * 0.5,
                                count_visit=False,
                            )
                        # ═══ REMOVED: no counterfactual switch reward ═══
                        # Was:
                        # self.strategic_detach.update_q_value(
                        #     t_state, action=1, td_target=0.3, ...
                        # )

        # ═══ Retrospective direction update ═══
        air_transitions = []
        for tr in self._episode_transitions:
            s = tr["state"]
            if s[11] > 0.5:  # on_object — skip surface
                continue
            air_transitions.append(tr)

        if air_transitions:
            dir_alpha = switch_alpha * 0.2

            # Sample representative transitions for insert
            # (first, last, every 10th) to populate store
            # without flooding it with redundant nearby points
            insert_indices = set()
            insert_indices.add(0)
            insert_indices.add(len(air_transitions) - 1)
            for i in range(0, len(air_transitions), 10):
                insert_indices.add(i)

            if goal_reached:
                for i, tr in enumerate(air_transitions):
                    d_state = self._compute_direction_state_from_full(
                        tr["state"],
                        path_blocked=float(
                            tr.get("path_blocked", False)
                        ),
                    )
                    pb = d_state[4]
                    allow_insert = i in insert_indices
                    if pb > 0.5:
                        if self.is_training and self.learning_enabled:
                            self.strategic_direction.update_q_value(
                                d_state, action=1, td_target=0.5,
                                alpha=dir_alpha,
                                count_visit=allow_insert,
                            )
                    else:
                        if self.is_training and self.learning_enabled:
                            self.strategic_direction.update_q_value(
                                d_state, action=0, td_target=0.5,
                                alpha=dir_alpha,
                                count_visit=allow_insert,
                            )

            elif termination_reason == "timeout":
                for i, tr in enumerate(air_transitions):
                    d_state = self._compute_direction_state_from_full(
                        tr["state"],
                        path_blocked=float(
                            tr.get("path_blocked", False)
                        ),
                    )
                    pb = d_state[4]
                    allow_insert = i in insert_indices
                    if pb > 0.5:
                        if self.is_training and self.learning_enabled:
                            self.strategic_direction.update_q_value(
                                d_state, action=1, td_target=-0.2,
                                alpha=dir_alpha * 0.5,
                                count_visit=allow_insert,
                            )
                    else:
                        if self.is_training and self.learning_enabled:
                            self.strategic_direction.update_q_value(
                                d_state, action=0, td_target=-0.2,
                                alpha=dir_alpha * 0.5,
                                count_visit=allow_insert,
                            )

            elif termination_reason in (
                "collision_surface_violation",
                "collision_other",
            ):
                for i, tr in enumerate(air_transitions):
                    d_state = self._compute_direction_state_from_full(
                        tr["state"],
                        path_blocked=float(
                            tr.get("path_blocked", False)
                        ),
                    )
                    pb = d_state[4]
                    allow_insert = i in insert_indices
                    if pb > 0.5:
                        if self.is_training and self.learning_enabled:
                            self.strategic_direction.update_q_value(
                                d_state, action=1, td_target=-0.3,
                                alpha=dir_alpha * 0.3,
                                count_visit=allow_insert,
                            )
                    else:
                        if self.is_training and self.learning_enabled:
                            self.strategic_direction.update_q_value(
                                d_state, action=0, td_target=-0.1,
                                alpha=dir_alpha * 0.3,
                                count_visit=allow_insert,
                            )

        # ═══ Update Strategic SAC ═══
        if (
            self.strategic_sac is not None
            and self._strategic_sac_pending
        ):
            for pending in self._strategic_sac_pending:
                s_state = pending["state"]
                action = pending["action"]
                reward = 0.0  # default

                if pending["phase"] == "detach":
                    if action == 1.0:
                        if goal_reached:
                            reward = 1.0
                        elif (
                            termination_reason
                            == "collision_surface_violation"
                        ):
                            reward = -0.5
                        else:
                            reward = -0.2
                    else:
                        if goal_reached:
                            reward = 0.5
                        else:
                            reward = -0.3

                next_s_state = s_state
                self.strategic_sac.add_transition(
                    state=s_state,
                    action=action,
                    reward=reward,
                    next_state=next_s_state,
                    done=True,
                )

            self._strategic_sac_pending = []

        # ═══ Episode done logging ═══
        if goal_reached:
            reason = "GOAL_REACHED!!!"
            reason_key = "goal_reached"
            source_str = f", source={self._current_source}" if self._current_source else ""
            logger.info(
                f"Episode {self._total_episodes} DONE: {reason}, "
                f"start_dist={start_distance:.1f}mm, "
                f"{self._steps} steps, "
                f"reward={self._episode_reward:.1f}, "
                f"final_dist={distance:.1f}mm, "
                f"epsilon={self.epsilon:.3f}, "
                f"strategic_eps={self.strategic_epsilon:.3f}, "
                f"success_rate="
                f"{self._total_goals_reached}/{self._total_episodes}"
                f"{source_str}"
            )
        elif termination_reason == "collision_surface_violation":
            reason = "collision_surface_violation"
            reason_key = "collision_surface_violation"
        elif termination_reason == "collision_lost_object":
            reason = "collision_lost_object"
            reason_key = "collision_lost_object"
        elif termination_reason == "collision_other":
            reason = "collision_other"
            reason_key = "collision_other"
        elif termination_reason == "timeout":
            reason = "timeout"
            reason_key = "timeout"
        else:
            reason = "unknown"
            reason_key = "collision_other"

        self._termination_counts[reason_key] = (
            self._termination_counts.get(reason_key, 0) + 1
        )

        logger.debug(
            f"Episode {self._total_episodes} DONE: {reason}, "
            f"{self._steps} steps, "
            f"reward={self._episode_reward:.1f}, "
            f"final_dist={distance:.1f}mm, "
            f"epsilon={self.epsilon:.3f}, "
            f"success_rate="
            f"{self._total_goals_reached}/{self._total_episodes}"
        )
        
        self._episode_steps_history.append(self._steps)
        if goal_reached:
            self._success_steps_history.append(self._steps)
        # ═══ Reset ═══
        self._current_goal = None
        self._current_max_extent = None
        self._prev_state = None
        self._prev_sensor_data = None
        self._last_action = None
        self._prev_action = None
        self._steps = 0
        self._episode_reward = 0.0
        self._episode_transitions = []
        self._distance_history = []
        self._position_history = []
        self._flyby_count = 0
        self._cached_fly_direction = None
        self._cached_orbit_direction = None
        self._orbit_direction_age = 0
        self._fly_direction_age = 0
        self._current_phase = "CRAWL_TO_GOAL"
        self._prev_phase = None
        self._pending_strategic_detach = []
        self._path_clear_streak = 0
        self._fly_edge_debug = None
        self._cross_side_debug = None
        self._strategic_sac_pending = []
        self._prev_subgoal_alignment = None
        self._prev_goal_alignment = None

    # ══════════════════════════════════════════════════════════
    # DIAGNOSTICS
    # ══════════════════════════════════════════════════════════
    def get_stats(self) -> Dict[str, Any]:
        success_rate = self._total_goals_reached / max(
            self._total_episodes, 1
        )
        episodes = max(self._total_episodes, 1)
        termination_rates = {
            k: float(v) / episodes
            for k, v in self._termination_counts.items()
        }

        collision_rate_per_action = {}
        for action_name, collision_count in self._collision_stats.items():
            total_calls = self._global_action_counts.get(action_name, 0)
            collision_rate_per_action[action_name] = float(
                collision_count
            ) / max(total_calls, 1)

        total_steps_per_goal = round(
            float(self._total_steps) / max(self._total_goals_reached, 1), 1,
        )
        mean_episode_steps = round(
            float(np.mean(self._episode_steps_history))
            if self._episode_steps_history else 0, 1,
        )
        mean_success_steps = round(
            float(np.mean(self._success_steps_history))
            if self._success_steps_history else 0, 1,
        )
        surface_actions = {
            "move_tangentially",
            "orient_horizontal",
            "orient_vertical",
        }
        air_actions = {
            "free_forward",
            "free_forward_small",
            "free_backward",
            "look_up",
            "look_down",
            "turn_left",
            "turn_right",
        }
        surface_steps = sum(
            self._global_action_counts.get(a, 0) for a in surface_actions
        )
        air_steps = sum(
            self._global_action_counts.get(a, 0) for a in air_actions
        )
        total_nav_steps = max(surface_steps + air_steps, 1)
        
        stats = {
            "total_episodes": self._total_episodes,
            "total_steps": self._total_steps,
            "total_goals_reached": self._total_goals_reached,
            "success_rate": success_rate,
            "epsilon": self.epsilon,
            "strategic_epsilon": self.strategic_epsilon,
            "current_episode_steps": self._steps,
            "current_episode_reward": self._episode_reward,
            "termination_counts": dict(self._termination_counts),
            "termination_rates": termination_rates,
            "q_store_free": self.q_store_free.get_stats(),
            "q_store_surface": self.q_store_surface.get_stats(),
            "q_store_surface_bypass": self.q_store_surface_bypass.get_stats(),
            "collision_stats": dict(self._collision_stats),
            "global_action_counts": dict(self._global_action_counts),
            "collision_rate_per_action": collision_rate_per_action,
            "total_steps_per_goal": total_steps_per_goal,
            "mean_episode_steps": mean_episode_steps,
            "mean_success_steps": mean_success_steps,
            "surface_air_ratio": {
                "surface_steps": surface_steps,
                "air_steps": air_steps,
                "surface_ratio": float(surface_steps) / total_nav_steps,
                "air_ratio": float(air_steps) / total_nav_steps,
            },
        }

        stats["strategic_detach"] = self.strategic_detach.get_stats()
        stats["strategic_direction"] = self.strategic_direction.get_stats()

        # Strategic Q-store diagnostic
        if self.strategic_detach.next_id > 0:
            detach_diag = {"zones": {}}
            
            # Analyze Q-values by normal_agreement zones
            zones = [
                ("opposite", -1.0, -0.3),    # same_side=False
                ("perpendicular", -0.3, 0.3), # edge/corner
                ("same", 0.3, 1.0),           # same_side=True
            ]
            
            for zone_name, na_min, na_max in zones:
                zone_points = []
                for pid, point in self.strategic_detach.points.items():
                    na = point.raw_state[0]  # normal_agreement
                    if na_min <= na < na_max:
                        zone_points.append(point)
                
                if zone_points:
                    q_stays = [p.q_values[0] for p in zone_points]
                    q_switches = [p.q_values[1] for p in zone_points]
                    switch_preferred = sum(
                        1 for p in zone_points
                        if p.q_values[1] > p.q_values[0]
                    )
                    
                    detach_diag["zones"][zone_name] = {
                        "count": len(zone_points),
                        "q_stay_mean": round(float(np.mean(q_stays)), 4),
                        "q_switch_mean": round(float(np.mean(q_switches)), 4),
                        "switch_preferred_ratio": round(
                            switch_preferred / len(zone_points), 3
                        ),
                        "na_range": [na_min, na_max],
                    }
            
            stats["strategic_detach_diagnostic"] = detach_diag

        if self.strategic_direction.next_id > 0:
            direction_diag = {"zones": {}}

            # By path_blocked
            for pb_name, pb_val in [("blocked", 1.0), ("clear", 0.0)]:
                zone_points = []
                for pid, point in self.strategic_direction.points.items():
                    # path_blocked is index 4 in direction state (5D)
                    if len(point.raw_state) > 4:
                        pb = point.raw_state[4]
                        if abs(pb - pb_val) < 0.5:
                            zone_points.append(point)

                if zone_points:
                    q_stays = [p.q_values[0] for p in zone_points]
                    q_switches = [p.q_values[1] for p in zone_points]
                    switch_preferred = sum(
                        1 for p in zone_points
                        if p.q_values[1] > p.q_values[0]
                    )

                    direction_diag["zones"][pb_name] = {
                        "count": len(zone_points),
                        "q_stay_mean": round(float(np.mean(q_stays)), 4),
                        "q_switch_mean": round(float(np.mean(q_switches)), 4),
                        "switch_preferred_ratio": round(
                            switch_preferred / len(zone_points), 3
                        ),
                        # ═══ NEW: Q_stay breakdown ═══
                        "q_stay_positive_count": sum(
                            1 for q in q_stays if q > 0.01
                        ),
                        "q_stay_negative_count": sum(
                            1 for q in q_stays if q < -0.01
                        ),
                        "q_stay_zero_count": sum(
                            1 for q in q_stays
                            if abs(q) <= 0.01
                        ),
                    }

            # By angle_to_goal zones
            angle_zones = [
                ("away", -1.0, 0.0),      # flying away from goal
                ("sideways", 0.0, 0.5),    # flying sideways
                ("toward", 0.5, 1.0),      # flying toward goal
            ]

            for zone_name, angle_min, angle_max in angle_zones:
                zone_points = []
                for pid, point in self.strategic_direction.points.items():
                    # angle_to_goal is index 3 in direction state (5D)
                    if len(point.raw_state) > 3:
                        angle = point.raw_state[3]
                        if angle_min <= angle < angle_max:
                            zone_points.append(point)

                if zone_points:
                    q_stays = [p.q_values[0] for p in zone_points]
                    q_switches = [p.q_values[1] for p in zone_points]
                    switch_preferred = sum(
                        1 for p in zone_points
                        if p.q_values[1] > p.q_values[0]
                    )

                    direction_diag["zones"][f"angle_{zone_name}"] = {
                        "count": len(zone_points),
                        "q_stay_mean": round(float(np.mean(q_stays)), 4),
                        "q_switch_mean": round(float(np.mean(q_switches)), 4),
                        "switch_preferred_ratio": round(
                            switch_preferred / len(zone_points), 3
                        ),
                        # ═══ NEW: Q_stay breakdown ═══
                        "q_stay_positive_count": sum(
                            1 for q in q_stays if q > 0.01
                        ),
                        "q_stay_negative_count": sum(
                            1 for q in q_stays if q < -0.01
                        ),
                        "q_stay_zero_count": sum(
                            1 for q in q_stays
                            if abs(q) <= 0.01
                        ),
                    }

            stats["strategic_direction_diagnostic"] = direction_diag

        # Strategic level stats
        total_detach_decisions = max(
            self._strategic_stats["detach_memory_triggered"]
            + self._strategic_stats["detach_memory_suppressed"]
            + self._strategic_stats["detach_heuristic_fallback"],
            1,
        )
        total_direction_decisions = max(
            self._strategic_stats["direction_memory_to_goal"]
            + self._strategic_stats["direction_memory_keep_edge"]
            + self._strategic_stats["direction_heuristic_fallback"],
            1,
        )
        total_detach_outcomes = max(
            self._strategic_stats["detach_total"], 1
        )

        stats["strategic"] = {
            "detach_decisions": {
                "memory_triggered": self._strategic_stats[
                    "detach_memory_triggered"
                ],
                "memory_suppressed": self._strategic_stats[
                    "detach_memory_suppressed"
                ],
                "heuristic_fallback": self._strategic_stats[
                    "detach_heuristic_fallback"
                ],
                "memory_usage_rate": round(
                    (
                        self._strategic_stats["detach_memory_triggered"]
                        + self._strategic_stats["detach_memory_suppressed"]
                    )
                    / total_detach_decisions,
                    3,
                ),
            },
            "detach_outcomes": {
                "total": self._strategic_stats["detach_total"],
                "success": self._strategic_stats[
                    "detach_led_to_success"
                ],
                "collision": self._strategic_stats[
                    "detach_led_to_collision"
                ],
                "timeout": self._strategic_stats[
                    "detach_led_to_timeout"
                ],
                "success_rate": round(
                    self._strategic_stats["detach_led_to_success"]
                    / total_detach_outcomes,
                    3,
                ),
            },
            "direction_decisions": {
                "memory_to_goal": self._strategic_stats[
                    "direction_memory_to_goal"
                ],
                "memory_keep_edge": self._strategic_stats[
                    "direction_memory_keep_edge"
                ],
                "heuristic_fallback": self._strategic_stats[
                    "direction_heuristic_fallback"
                ],
                "memory_usage_rate": round(
                    (
                        self._strategic_stats[
                            "direction_memory_to_goal"
                        ]
                        + self._strategic_stats[
                            "direction_memory_keep_edge"
                        ]
                    )
                    / total_direction_decisions,
                    3,
                ),
            },
            "phase_distribution": self._strategic_stats[
                "phase_counts"
            ],
            "strategic_detach_store": (
                self.strategic_detach.get_stats()
            ),
            "strategic_direction_store": (
                self.strategic_direction.get_stats()
            ),
        }

        if self.strategic_sac is not None:
            stats["strategic_sac"] = self.strategic_sac.get_stats()
            
        # Action source summary: strategic vs tactical
        strategic_actions = (
            self._strategic_stats[
                "detach_memory_triggered"
            ]
            + self._strategic_stats[
                "direction_memory_to_goal"
            ]
            + self._strategic_stats[
                "direction_memory_keep_edge"
            ]
        )
        tactical_actions = max(
            self._total_steps - strategic_actions, 0
        )
        total_decisions = max(
            strategic_actions + tactical_actions, 1
        )
        stats["action_source_summary"] = {
            "strategic_total": strategic_actions,
            "strategic_detach": self._strategic_stats[
                "detach_memory_triggered"
            ],
            "strategic_direction": (
                self._strategic_stats[
                    "direction_memory_to_goal"
                ]
                + self._strategic_stats[
                    "direction_memory_keep_edge"
                ]
            ),
            "tactical_total": tactical_actions,
            "strategic_rate": round(
                strategic_actions / total_decisions,
                4,
            ),
            "heuristic_fallback_total": (
                self._strategic_stats[
                    "detach_heuristic_fallback"
                ]
                + self._strategic_stats[
                    "direction_heuristic_fallback"
                ]
            ),
        }
        # v2 action selection diagnostics
        if (
            self.config.get(
                "action_selection_version", "v1"
            )
            == "v2"
        ):
            stats["action_selection_v2"] = {
                "running_q_free": {
                    "mean": round(
                        self._running_q_stats_free.mean,
                        4,
                    ),
                    "std": round(
                        self._running_q_stats_free.std,
                        4,
                    ),
                    "count": (
                        self._running_q_stats_free.count
                    ),
                    "is_warmed_up": (
                        self._running_q_stats_free.is_warmed_up
                    ),
                },
                "running_q_surface": {
                    "mean": round(
                        self._running_q_stats_surface.mean,
                        4,
                    ),
                    "std": round(
                        self._running_q_stats_surface.std,
                        4,
                    ),
                    "count": (
                        self._running_q_stats_surface.count
                    ),
                    "is_warmed_up": (
                        self._running_q_stats_surface.is_warmed_up
                    ),
                },
            }
        return stats

    def select_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: Dict[str, Any],
        *,
        epsilon: Optional[float] = None,
        strategic_epsilon: Optional[float] = None,
        temperature_override: Optional[float] = None,
        explain: bool = False,
        deterministic: bool = False,
    ):
        """
        Unified policy selection used by both controller.step() and Arbitrator.

        - Includes strategic logic (detach/direction) from _choose_action.
        - Uses the same softmax sampling as _choose_action.
        """

        # Backup mutable knobs
        old_eps = self.epsilon
        old_strat_eps = self.strategic_epsilon
        old_temp = self.temperature_override

        try:
            if epsilon is not None:
                self.epsilon = float(epsilon)
            if strategic_epsilon is not None:
                self.strategic_epsilon = float(strategic_epsilon)
            if temperature_override is not None:
                self.temperature_override = temperature_override

            action_index, explanation = self._choose_action(
                state=state,
                current_pose=current_pose,
                sensor_data=sensor_data,
                explain=explain,
                deterministic=deterministic
            )
            return action_index, explanation

        finally:
            # Restore
            self.epsilon = old_eps
            self.strategic_epsilon = old_strat_eps
            self.temperature_override = old_temp

    def update_only(
        self,
        current_pose,
        sensor_data,
        action_index,
        source: str = None,
        reason_name: str = None,
    ):
        if self._current_goal is None:
            return None, True, None

        self._steps += 1
        self._total_steps += 1
        self._last_detach_sub_steps = sensor_data.get(
            "detach_sub_steps", 1
        )

        state = self._compute_state(current_pose, sensor_data)
        collision = self._detect_collision(sensor_data)

        done = False
        td_debug = None

        if self._prev_state is not None:
            prev_store = self._select_store(self._prev_state, self._prev_sensor_data)
            next_store = self._select_store(state, sensor_data)

            reward, done, termination_reason, rinfo = self._compute_reward(
                state, self._prev_state, self._last_action, collision,
                sensor_data=sensor_data,
                prev_sensor_data=self._prev_sensor_data,
                current_pose=current_pose,
            )
            self._episode_reward += reward
            self._episode_transitions.append(
                {
                    "state": self._prev_state.copy(),
                    "action": int(self._last_action),
                    "reward": float(reward),
                    "path_blocked": sensor_data.get("path_blocked", False),
                    "same_side": sensor_data.get("same_side", True),
                    "movement_efficiency": self._compute_movement_efficiency(window=20),
                    "rinfo": rinfo,
                    "distance_progress": float(rinfo.get("distance_progress", 0.0)),
                    "rim_progress": float(rinfo.get("rim_progress", 0.0)),
                    "used_rim_shaping": bool(rinfo.get("used_rim_shaping", False)),
                    "source": str(source),
                    #"allow_update": bool(allow_update),
                    #"allow_insert": bool(allow_insert),
                }
            )

            if self.is_training and getattr(self, "learning_enabled", True):
                progress = self._progress_for_insertion(rinfo)

                if done:
                    td_target = reward
                    beta = 0
                    max_next_q = 0
                    prox_gate = 0
                    conf_overall = 1
                else:
                    next_q, next_conf = next_store.get_q_values_with_confidence(state)
                    next_q = self.apply_action_mask(next_q, state)
                    max_next_q = float(np.max(next_q))
                    # NEW: cap bootstrap to prevent Q blow-up
                    q_cap = float(self.config.get("bootstrap_q_cap", 0.0) or 0.0)
                    if q_cap > 0.0:
                        max_next_q = float(np.clip(max_next_q, -q_cap, q_cap))

                    prox = float(next_conf.get("proximity", 0.0)) if next_conf else 0.0
                    # proximity gate like in confidence: prox/p0 clipped
                    p0 = float(self.config.get("bootstrap_proximity_p0", 0.3))
                    prox_gate = float(np.clip(prox / max(p0, 1e-8), 0.0, 1.0))

                    prog_gate = 1.0 if progress > float(self.config.get("bootstrap_progress_eps", 0.0)) else 0.0

                    beta = prox_gate * prog_gate
                    beta = float(np.clip(beta, 0.0, 1.0))

                    td_target = reward + self.gamma * beta * max_next_q

                    conf_overall = float(next_conf.get("overall", 0.0))

                # check progress for allow_insert
                eps_prog = float(self.config.get("insert_progress_eps", 0.05))  # мм

                _q_instant_threshold = 0.95
                conf_overall_level = 1.0
                if (source == "heuristic"
                or (source == "q_store" and conf_overall >= conf_overall_level)
                or reason_name == "q_NOT_reliable_sac_proven"
                ):
                    allow_insert = (progress > eps_prog) and (collision is None)
                    allow_update = True
                else:
                    allow_insert = False
                    allow_update = False

                prev_store.update_q_value(
                    self._prev_state,
                    self._last_action,
                    td_target,
                    self._get_learning_rate(),
                    update_q=allow_update,          # computed from source+progress
                    allow_insert=allow_insert,      # computed from source+progress+eff
                    count_visit=allow_insert,       # only count visits when we accept insertion-quality step
                    touch_recency=allow_update,     # refresh recency only if we allow learning update
                )

                # td_debug for runner/visualizer
                td_debug = (
                    f"[allow_insert={bool(allow_insert)}"
                    f"|beta={float(beta):.2f}"
                    f"|reward={float(reward):.2f}"
                    f"|distance_progress={float(rinfo.get('distance_progress', 0.0)) if rinfo else 0.0:.2f}"
                    f"|rim_progress={float(rinfo.get('rim_progress', 0.0)) if rinfo else 0.0}"
                    f"|used_rim_shaping={bool(rinfo.get('used_rim_shaping', False)) if rinfo else False}"
                    f"|progress_used={float(progress):.2f}"
                    f"|eps_prog={float(eps_prog):.2f}"
                    f"|prox_gate={float(prox_gate):.2f}"
                    f"|max_next_q={float(max_next_q):.2f}"
                    f"|td_target={float(td_target):.2f} ]"
                )

            if done:
                if termination_reason == "goal_reached":
                    if self.is_training:
                        self._apply_success_backup_updates()
                    self.success_trails = (
                        self._episode_transitions.copy()
                    )
                self._on_episode_done(state, termination_reason)
                return state, True, td_debug

        self._prev_state = state
        self._prev_sensor_data = sensor_data
        self._prev_action = self._last_action
        self._last_action = action_index

        if not self.is_training:
            self.epsilon = self.eval_epsilon
            self.strategic_epsilon = self.config.get("strategic_eval_epsilon", 0.3)

        return state, False, td_debug

    def _progress_for_insertion(self, rinfo: dict) -> float:
        if not rinfo:
            return 0.0
        if rinfo.get("used_rim_shaping", False):
            return float(rinfo.get("rim_progress", 0.0))
        return float(rinfo.get("distance_progress", 0.0))

    # ══════════════════════════════════════════════════════════
    # PERSISTENCE
    # ══════════════════════════════════════════════════════════
    def save(self, dirpath: str):
        pathlib.Path(dirpath).mkdir(exist_ok=True, parents=True)

        self.q_store_free.save_with_index(
            os.path.join(dirpath, "q_store_free")
        )
        self.q_store_surface.save_with_index(
            os.path.join(dirpath, "q_store_surface")
        )
        self.q_store_surface_bypass.save_with_index(
            os.path.join(dirpath, "q_store_surface_bypass")
        )

        # Save transition memories
        self.strategic_detach.save_with_index(
            os.path.join(dirpath, "strategic_detach")
        )
        self.strategic_direction.save_with_index(
            os.path.join(dirpath, "strategic_direction")
        )

        controller_state = {
            "epsilon": self.epsilon,
            "total_episodes": self._total_episodes,
            "total_steps": self._total_steps,
            "total_goals_reached": self._total_goals_reached,
            "mode": self.mode,
            "config": self.config,
        }

        np.savez(
            os.path.join(dirpath, "controller_state.npz"),
            **{
                k: np.array(v)
                if not isinstance(v, dict)
                else np.array([0])
                for k, v in controller_state.items()
            },
        )

        with pathlib.Path(
            os.path.join(dirpath, "config.json")
        ).open("w") as f:
            json.dump(self.config, f, indent=2)

        if self.strategic_sac is not None:
            self.strategic_sac.save(
                os.path.join(dirpath, "strategic_sac")
            )

        # Save running Q statistics (v2)
        running_q = {
            "free_mean": np.array(
                [self._running_q_stats_free.mean]
            ),
            "free_var": np.array(
                [self._running_q_stats_free.var]
            ),
            "free_count": np.array(
                [self._running_q_stats_free.count]
            ),
            "surface_mean": np.array(
                [self._running_q_stats_surface.mean]
            ),
            "surface_var": np.array(
                [self._running_q_stats_surface.var]
            ),
            "surface_count": np.array(
                [self._running_q_stats_surface.count]
            ),
        }
        np.savez(
            os.path.join(
                dirpath, "running_q_stats.npz"
            ),
            **running_q,
        )

        logger.info("Controller saved to %s", dirpath)

    @classmethod
    def load(
        cls, dirpath: str, agent_id: str, config=None
    ) -> "RLGoalApproachController":
        with pathlib.Path(
            os.path.join(dirpath, "config.json")
        ).open() as f:
            saved_config = json.load(f)
        cfg = {**saved_config, **(config or {})}

        controller = cls(agent_id=agent_id, config=cfg)

        free_cfg = {
            **(config or {}),
            "feature_weights": (config or {}).get(
                "feature_weights_free", None
            ),
        }
        controller.q_store_free = (
            HNSWStateStore.load_with_index(
                os.path.join(
                    dirpath, "q_store_free"
                ),
                extra_cfg=free_cfg,
                name="free",
            )
        )

        surface_cfg = {
            **(config or {}),
            "feature_weights": (config or {}).get(
                "feature_weights_surface", None
            ),
        }
        controller.q_store_surface = (
            HNSWStateStore.load_with_index(
                os.path.join(
                    dirpath, "q_store_surface"
                ),
                extra_cfg=surface_cfg,
                name="surface",
            )
        )

        bypass_base = os.path.join(dirpath, "q_store_surface_bypass")
        if pathlib.Path(bypass_base + ".npz").exists():
            bypass_cfg = {
                **(config or {}),
                "feature_weights": (config or {}).get(
                    "feature_weights_bypass", None
                ),
            }
            controller.q_store_surface_bypass = (
                HNSWStateStore.load_with_index(
                    bypass_base,
                    extra_cfg=bypass_cfg,
                    name="surface_bypass",
                )
            )
        else:
            # New store — no saved data yet
            bypass_weights = (config or {}).get(
                "feature_weights_bypass", None
            )
            controller.q_store_surface_bypass = HNSWStateStore(
                config={
                    **(config or {}),
                    "feature_weights": bypass_weights,
                },
                name="surface_bypass",
            )

        # Load transition memories
        detach_base = os.path.join(dirpath, "strategic_detach")
        if pathlib.Path(detach_base + ".npz").exists():
            s_detach_cfg = {
                **(config or {}),
                "state_dim": 5,  # CHANGED: was 4
                "num_actions": 2,
                "max_points": cfg.get("transition_max_points", 10000),
                "k_neighbors": cfg.get("transition_k_neighbors", 5),
            }
            controller.strategic_detach = HNSWStateStore.load_with_index(
                detach_base, extra_cfg=s_detach_cfg, name="strategic_detach"
            )

        direction_base = os.path.join(dirpath, "strategic_direction")
        if pathlib.Path(direction_base + ".npz").exists():
            s_dir_cfg = {
                **(config or {}),
                "state_dim": 5,
                "num_actions": 2,
                "max_points": cfg.get("transition_max_points", 10000),
                "k_neighbors": cfg.get("transition_k_neighbors", 5),
            }
            controller.strategic_direction = HNSWStateStore.load_with_index(
                direction_base, extra_cfg=s_dir_cfg, name="strategic_direction"
            )

        state_data = np.load(
            os.path.join(dirpath, "controller_state.npz"),
            allow_pickle=False,
        )
        loaded_epsilon = float(state_data["epsilon"])
        loaded_total_episodes = int(state_data["total_episodes"])
        loaded_total_steps = int(state_data["total_steps"])
        loaded_total_goals_reached = int(
            state_data["total_goals_reached"]
        )
        strategic_sac_path = os.path.join(
            dirpath, "strategic_sac"
        )

        if (
            pathlib.Path(strategic_sac_path).exists()
            and (
                pathlib.Path(strategic_sac_path)
                / "strategic_actor.pt"
            ).exists()
        ):
            controller.strategic_sac = StrategicSAC.load(
                strategic_sac_path
            )

        # Load running Q statistics (v2)
        rq_path = os.path.join(
            dirpath, "running_q_stats.npz"
        )
        if pathlib.Path(rq_path).exists():
            try:
                rq = np.load(
                    rq_path, allow_pickle=False
                )
                controller._running_q_stats_free.mean = float(
                    rq["free_mean"][0]
                )
                controller._running_q_stats_free.var = float(
                    rq["free_var"][0]
                )
                controller._running_q_stats_free.count = int(
                    rq["free_count"][0]
                )
                controller._running_q_stats_surface.mean = float(
                    rq["surface_mean"][0]
                )
                controller._running_q_stats_surface.var = float(
                    rq["surface_var"][0]
                )
                controller._running_q_stats_surface.count = int(
                    rq["surface_count"][0]
                )
                logger.info(
                    f"Loaded running Q stats: "
                    f"free(mean="
                    f"{controller._running_q_stats_free.mean:.3f}"
                    f", std="
                    f"{controller._running_q_stats_free.std:.3f}"
                    f", n="
                    f"{controller._running_q_stats_free.count}"
                    f"), surface(mean="
                    f"{controller._running_q_stats_surface.mean:.3f}"
                    f", std="
                    f"{controller._running_q_stats_surface.std:.3f}"
                    f", n="
                    f"{controller._running_q_stats_surface.count}"
                    f")"
                )
            except Exception as exc:
                logger.warning(
                    "Could not load running Q stats: %s",
                    exc,
                )

        logger.info(
            f"Controller loaded from {dirpath}: "
            f"{loaded_total_episodes} episodes, "
            f"{loaded_total_steps} steps, "
            f"{loaded_total_goals_reached} goals, "
            f"epsilon={loaded_epsilon:.3f}, "
            f"strategic_detach="
            f"{controller.strategic_detach.get_stats()}, "
            f"strategic_direction="
            f"{controller.strategic_direction.get_stats()}"
        )

        return controller
