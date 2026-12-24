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

"""BaseAdaptiveManager: universal adaptive training loop.

Monitors performance, manages mode switching,
delegates environment-specific details to EnvAdapter.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np

from .base_arbitrator import BaseArbitrator
from .env_adapter import EnvAdapter

logger = logging.getLogger(__name__)


class BaseAdaptiveManager:
    """Universal adaptive training manager.

    Handles:
    - Online mode: Q-store learns from experience
    - Mode switching: online → mastered (when SR high enough)
    - Curriculum level tracking
    - Episode completion bookkeeping

    Does NOT handle (delegated to subclass/adapter):
    - Offline retrain (environment-specific)
    - SAC updates (optional, via hooks)
    - Sleep consolidation (optional, via hooks)
    """

    def __init__(
        self,
        adapter: EnvAdapter,
        arbitrator: BaseArbitrator,
        config: Dict[str, Any],
        mastered_threshold: float = 0.95,
        monitor_window: int = 100,
        promote_threshold: float = 0.70,
        promote_window: int = 100,
    ):
        self.adapter = adapter
        self.arbitrator = arbitrator
        self.controller = adapter.get_controller()
        self.config = config

        self.mastered_threshold = mastered_threshold
        self.monitor_window = monitor_window
        self.promote_threshold = promote_threshold
        self.promote_window = promote_window

        # Performance tracking
        self.success_history: deque = deque(maxlen=monitor_window)
        self.total_episodes: int = 0
        self.mode: str = "online"

        # Per-level success history
        self._level_success_history: Dict[int, deque] = {}

        # Mode change log
        self.mode_changes: List[Dict[str, Any]] = []
        self._offline_just_completed: bool = False

    @property
    def success_rate(self) -> float:
        if len(self.success_history) == 0:
            return 0.0
        return sum(self.success_history) / len(self.success_history)

    def get_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
    ) -> tuple:
        """Get action from arbitrator.

        Returns:
            (discrete_action, source_reason, q_values, confidence_info)
        """
        return self.arbitrator.decide(state, current_pose, sensor_data)

    def decide_mode(self) -> str:
        """Decide current mode based on performance."""
        level = self.arbitrator._current_level
        level_history = self._level_success_history.get(level)

        if level_history is None or len(level_history) < self.monitor_window:
            return "online"

        # Check if Q-store has proven itself
        q_track = self.arbitrator._get_track(
            self.arbitrator._level_q_results[level]
        )
        h_track = self.arbitrator._get_track(
            self.arbitrator._level_heuristic_results[level]
        )

        if self.mode == "mastered":
            exit_thr = self.mastered_threshold - 0.05
            if q_track >= exit_thr:
                return "mastered"
        else:
            if q_track >= self.mastered_threshold:
                return "mastered"

        return "online"

    def on_episode_complete(
        self,
        success: bool,
        transitions: List[Dict[str, Any]] | None = None,
    ) -> None:
        """Called after each episode."""
        self.success_history.append(success)
        level = self.arbitrator._current_level

        if level not in self._level_success_history:
            self._level_success_history[level] = deque(
                maxlen=self.monitor_window
            )
        self._level_success_history[level].append(success)
        self.total_episodes += 1

        old_mode = self.mode
        self.mode = self.decide_mode()

        if self.mode != old_mode:
            self.mode_changes.append({
                "episode": self.total_episodes,
                "from_mode": old_mode,
                "to_mode": self.mode,
                "success_rate": round(self.success_rate, 3),
            })
            logger.info(
                "AdaptiveManager: mode %s → %s (rate=%.3f, ep=%d)",
                old_mode, self.mode, self.success_rate,
                self.total_episodes,
            )

        if self.mode == "mastered":
            self.controller.learning_enabled = False
        elif self.mode == "online":
            self.controller.learning_enabled = True

        # Hook for subclass (SAC updates, offline retrain, etc.)
        self._on_episode_hook(success, transitions)

    def _on_episode_hook(
        self,
        success: bool,
        transitions: List[Dict[str, Any]] | None,
    ) -> None:
        """Override in subclass for SAC updates, offline retrain, etc."""
        pass

    def get_stats(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "success_rate": round(self.success_rate, 3),
            "total_episodes": self.total_episodes,
            "history_size": len(self.success_history),
            "arbitrator": self.arbitrator.get_stats(),
        }
