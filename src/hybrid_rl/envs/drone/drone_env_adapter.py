"""Drone environment adapter for BaseArbitrator — with SAC support."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.env_adapter import EnvAdapter, QStoreInfo
from drone.drone_controller_vel import (
    DroneControllerVel,
    RunningQStats,
)

logger = logging.getLogger(__name__)


class DroneEnvAdapter(EnvAdapter):
    """Adapter bridging DroneControllerVel + optional DroneSACTrainer
    to BaseArbitrator.

    Maps:
    - Q-stores: go / avoid (by flight_phase in state[14])
    - Heuristic: _compute_heuristic → argmax
    - SAC: DroneSACTrainer.get_action() → discrete action
    - Actions: 13 discrete (DroneActionSpaceVel)
    """

    def __init__(
        self,
        controller: DroneControllerVel,
        sac_trainer=None,
    ):
        self._controller = controller
        self._sac_trainer = sac_trainer  # DroneSACTrainer or None

        self._q_store_infos = [
            QStoreInfo(
                name="go",
                store=controller.q_store_go,
                running_stats=controller._running_q_stats_go,
                running_best=RunningQStats(warmup=200),
            ),
            QStoreInfo(
                name="avoid",
                store=controller.q_store_avoid,
                running_stats=controller._running_q_stats_avoid,
                running_best=RunningQStats(warmup=200),
            ),
        ]
        self._store_map = {
            info.name: info for info in self._q_store_infos
        }

    def get_q_stores(self) -> List[QStoreInfo]:
        return self._q_store_infos

    def select_store(
        self, state: np.ndarray, sensor_data: dict | None = None,
    ) -> QStoreInfo:
        if state[14] > 0.5:
            return self._store_map["avoid"]
        return self._store_map["go"]

    def get_phase_from_state(self, state: np.ndarray) -> str:
        if state[14] > 0.5:
            return "avoid"
        return "go"

    def get_heuristic_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
    ) -> int:
        bias = self._controller._compute_heuristic(
            state, sensor_data,
        )
        return int(np.argmax(bias))

    def get_q_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
        temperature: float | None = None,
    ) -> Tuple[int, np.ndarray, dict]:
        store_info = self.select_store(state)
        store = store_info.store

        if store.next_id == 0:
            return 0, np.zeros(self._controller.num_actions), {
                "overall": 0.0, "proximity": 0.0,
                "experience": 0.0, "consistency": 0.0,
            }

        q_values, confidence_info = (
            store.get_q_values_with_confidence(state)
        )

        if np.max(np.abs(q_values)) > 1e-8:
            store_info.running_stats.update(q_values)
            best_q = float(np.max(q_values))
            store_info.running_best.update(np.array([best_q]))

        # V-boost/penalty
        q_confidence = confidence_info.get("overall", 0.0)
        running_stats = store_info.running_stats
        cfg = self._controller.config

        if running_stats.is_warmed_up:
            V = float(np.mean(q_values))
            V_norm = running_stats.normalize_value(V)
            if V_norm >= 0:
                boost = float(np.clip(
                    V_norm * cfg.get("v_boost_strength", 0.15),
                    0.0, cfg.get("v_boost_max", 0.3),
                ))
                q_confidence = min(
                    q_confidence * (1.0 + boost), 0.95
                )
            else:
                penalty = float(np.clip(
                    -V_norm * cfg.get("v_penalty_strength", 0.3),
                    0.0, cfg.get("v_penalty_max", 0.5),
                ))
                q_confidence = q_confidence * (1.0 - penalty)

        confidence_info["overall"] = q_confidence

        # Softmax action selection
        temp = temperature if temperature is not None else 0.1
        valid = q_values > -1e8
        v = q_values.copy()
        v[~valid] = -1e9
        v = v / max(temp, 0.01)
        v = v - np.max(v)
        exp_v = np.exp(v)
        probs = exp_v / exp_v.sum()
        q_action = int(np.random.choice(len(probs), p=probs))

        return q_action, q_values, confidence_info

    def get_num_actions(self) -> int:
        return self._controller.num_actions

    def get_action_name(self, action_idx: int) -> str:
        return self._controller.action_space.get_info(
            action_idx
        ).name

    # ══════════════════════════════════════════════════
    # SAC interface
    # ══════════════════════════════════════════════════

    def has_sac(self) -> bool:
        return self._sac_trainer is not None

    def get_sac_action(
        self, state: np.ndarray,
    ) -> Tuple[int, np.ndarray, int]:
        """Get SAC action proposal.

        For discrete SAC: action_type = action_idx,
        action_params = empty, discrete = action_idx.

        Returns:
            (action_type, action_params, discrete_action)
        """
        if self._sac_trainer is None:
            raise RuntimeError("SAC not available")

        action_idx = self._sac_trainer.get_action(state)
        return action_idx, np.zeros(3), action_idx

    def sac_to_discrete(
        self,
        action_type: int,
        action_params: np.ndarray,
    ) -> int:
        """For discrete SAC: identity mapping."""
        return action_type

    def compute_agreement(
        self,
        q_discrete: int,
        sac_type: int,
        sac_params: np.ndarray,
    ) -> Tuple[float, str, int]:
        """Compute agreement between Q and SAC proposals.

        For discrete actions: simple comparison.
        """
        sac_discrete = sac_type  # identity for discrete SAC

        if q_discrete == sac_discrete:
            return 1.0, "same", sac_discrete

        # Check if actions are "neighbors" (similar direction)
        q_info = self._controller.action_space.get_info(
            q_discrete
        )
        sac_info = self._controller.action_space.get_info(
            sac_discrete
        )

        # Dot product of direction vectors
        q_dir = np.array([
            q_info.dir_x, q_info.dir_y, q_info.dir_z,
        ])
        sac_dir = np.array([
            sac_info.dir_x, sac_info.dir_y, sac_info.dir_z,
        ])

        q_norm = np.linalg.norm(q_dir)
        sac_norm = np.linalg.norm(sac_dir)

        # Handle hover (zero direction)
        if q_norm < 1e-6 or sac_norm < 1e-6:
            if q_norm < 1e-6 and sac_norm < 1e-6:
                return 1.0, "same", sac_discrete
            return 0.25, "type_disagree", sac_discrete

        dot = np.dot(q_dir / q_norm, sac_dir / sac_norm)

        if dot > 0.9:
            return 0.75, "neighbor", sac_discrete
        elif dot > 0.3:
            return 0.5, "moderate", sac_discrete
        elif dot > -0.3:
            return 0.25, "orthogonal", sac_discrete
        else:
            return 0.0, "opposite", sac_discrete

    def get_controller(self) -> DroneControllerVel:
        return self._controller

    def get_controller_config(self) -> dict:
        return self._controller.config
