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

"""Environment adapter: abstracts differences between
surface/drone/other environments for Arbitrator and
AdaptiveTrainingManager.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class QStoreInfo:
    """Descriptor for a Q-store used by the controller."""
    name: str           # e.g. "go", "avoid", "free", "surface"
    store: Any          # HNSWStateStore instance
    running_stats: Any  # RunningQStats instance
    running_best: Any   # RunningQStats for best-Q tracking


class EnvAdapter(ABC):
    """Abstract adapter that bridges environment-specific
    details for the universal Arbitrator and AdaptiveManager.

    Subclass for each environment type (drone, surface, etc.).
    """

    @abstractmethod
    def get_q_stores(self) -> List[QStoreInfo]:
        """Return list of Q-store descriptors.

        Used by Arbitrator for warmup and diagnostics.
        """
        ...

    @abstractmethod
    def select_store(
        self, state: np.ndarray, sensor_data: dict | None = None,
    ) -> QStoreInfo:
        """Select which Q-store to use for this state.

        Args:
            state: Current state vector.
            sensor_data: Optional sensor data for extra context.

        Returns:
            QStoreInfo for the appropriate store.
        """
        ...

    @abstractmethod
    def get_phase_from_state(self, state: np.ndarray) -> str:
        """Extract semantic phase name from state vector.

        Returns:
            Phase string, e.g. "go", "avoid", "free", "surface".
        """
        ...

    @abstractmethod
    def get_heuristic_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
    ) -> int:
        """Get heuristic discrete action for this state.

        Returns:
            Discrete action index.
        """
        ...

    @abstractmethod
    def get_q_action(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
        temperature: float | None = None,
    ) -> Tuple[int, np.ndarray, dict]:
        """Get Q-store action proposal.

        Returns:
            (discrete_action, q_values, confidence_info)
        """
        ...

    @abstractmethod
    def get_num_actions(self) -> int:
        """Total number of discrete actions."""
        ...

    @abstractmethod
    def get_action_name(self, action_idx: int) -> str:
        """Human-readable name for discrete action."""
        ...

    # ── SAC interface (optional, default = no SAC) ──

    def has_sac(self) -> bool:
        """Whether SAC actor is available."""
        return self._sac_trainer is not None

    def get_sac_action(
        self, state: np.ndarray,
    ) -> Tuple[int, np.ndarray, int]:
        """Get SAC continuous action proposal.

        Returns:
            (action_type, action_params, discrete_equivalent)
        """
        raise NotImplementedError("SAC not available")

    def sac_to_discrete(
        self, action_type: int, action_params: np.ndarray,
    ) -> int:
        """Convert SAC continuous action to discrete index."""
        raise NotImplementedError("SAC not available")

    def compute_agreement(
        self,
        q_discrete: int,
        sac_type: int,
        sac_params: np.ndarray,
    ) -> Tuple[float, str, int]:
        """Compute agreement between Q and SAC proposals.

        Returns:
            (score, category, sac_discrete)
        """
        raise NotImplementedError("SAC not available")

    # ── Controller interface ──

    @abstractmethod
    def get_controller(self) -> Any:
        """Return the underlying controller."""
        ...

    def get_controller_config(self) -> dict:
        """Return controller config dict."""
        return self.get_controller().config
