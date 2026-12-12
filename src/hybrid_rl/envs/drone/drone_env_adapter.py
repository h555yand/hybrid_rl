"""Drone environment adapter for BaseArbitrator."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.env_adapter import EnvAdapter, QStoreInfo
from drone.drone_controller_vel import (
    DroneControllerVel,
    FlightPhase,
    RunningQStats,
)

logger = logging.getLogger(__name__)


class DroneEnvAdapter(EnvAdapter):
    """Adapter bridging DroneControllerVel to BaseArbitrator.

    Maps:
    - Q-stores: go / avoid
    - Phase: state[14] (flight_phase)
    - Heuristic: _compute_heuristic → argmax
    - Actions: 18 discrete (DroneActionSpaceVel)
    """

    def __init__(
        self,
        controller: DroneControllerVel,
        sac_actor=None,
        sac_state_mean=None,
        sac_state_std=None,
    ):
        self._controller = controller
        self._sac_actor = sac_actor
        self._sac_state_mean = sac_state_mean
        self._sac_state_std = sac_state_std

        # Build QStoreInfo list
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
        if state[14] > 0.5:  # AVOID phase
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
        """Compute heuristic bias and return argmax."""
        bias = self._controller._compute_heuristic(state, sensor_data)
        return int(np.argmax(bias))

    def get_q_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
        temperature: float | None = None,
    ) -> Tuple[int, np.ndarray, dict]:
        """Get Q-store action via softmax over Q-values."""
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

        # Update running stats
        if np.max(np.abs(q_values)) > 1e-8:
            store_info.running_stats.update(q_values)
            best_q = float(np.max(q_values))
            store_info.running_best.update(np.array([best_q]))

        q_confidence = confidence_info.get("overall", 0.0)

        # V-boost/penalty from running stats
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
                q_confidence = min(q_confidence * (1.0 + boost), 0.95)
            else:
                penalty = float(np.clip(
                    -V_norm * cfg.get("v_penalty_strength", 0.3),
                    0.0, cfg.get("v_penalty_max", 0.5),
                ))
                q_confidence = q_confidence * (1.0 - penalty)

        confidence_info["overall"] = q_confidence

        # Action selection via softmax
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
        return self._controller.action_space.get_info(action_idx).name

    def has_sac(self) -> bool:
        return self._sac_actor is not None

    def get_controller(self) -> DroneControllerVel:
        return self._controller

    def get_controller_config(self) -> dict:
        return self._controller.config
