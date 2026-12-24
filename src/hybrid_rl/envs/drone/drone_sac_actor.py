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

"""Discrete SAC Actor for drone.

state → logits(num_actions) → Categorical sampling.
No continuous parameters — all actions are discrete directions.
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)


class DroneSACActor(nn.Module):
    """Discrete SAC actor: state → action probabilities.

    Architecture: MLP encoder → action logits → softmax.
    Supports temperature-controlled sampling for eval.
    """

    def __init__(
        self,
        state_dim: int = 28,
        num_actions: int = 13,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(hidden_dim, num_actions)

    def forward(
        self, state: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            state: (batch, state_dim)

        Returns:
            action_logits: (batch, num_actions)
        """
        x = self.encoder(state)
        return self.action_head(x)

    def get_action_probs(
        self,
        state: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get action probabilities and log-probabilities.

        Args:
            state: (batch, state_dim)
            temperature: softmax temperature (lower = more greedy)

        Returns:
            (action_probs, log_action_probs) both (batch, num_actions)
        """
        logits = self.forward(state)
        # Numerical stability
        logits = logits - logits.max(dim=-1, keepdim=True)[0]
        logits = logits / max(temperature, 1e-4)

        action_probs = F.softmax(logits, dim=-1)
        # Clamp for log stability
        action_probs = action_probs.clamp(min=1e-8)
        action_probs = action_probs / action_probs.sum(
            dim=-1, keepdim=True
        )
        log_action_probs = torch.log(action_probs)

        return action_probs, log_action_probs

    def sample(
        self,
        state: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action from policy.

        Args:
            state: (batch, state_dim)
            temperature: softmax temperature

        Returns:
            (action, log_prob, action_probs)
            action: (batch,) int64
            log_prob: (batch,) log probability of sampled action
            action_probs: (batch, num_actions)
        """
        action_probs, log_action_probs = self.get_action_probs(
            state, temperature,
        )
        dist = torch.distributions.Categorical(action_probs)
        action = dist.sample()
        log_prob = log_action_probs.gather(
            1, action.unsqueeze(-1)
        ).squeeze(-1)

        return action, log_prob, action_probs

    def sample_eval(
        self,
        state: torch.Tensor,
        temperature: float = 0.3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Low-noise sampling for evaluation.

        Returns:
            (action, action_probs)
        """
        action_probs, _ = self.get_action_probs(
            state, temperature,
        )
        dist = torch.distributions.Categorical(action_probs)
        action = dist.sample()
        return action, action_probs
    
    def load_bc_weights(self, bc_state_dict: dict):
        """Load weights from BC actor (same architecture).

        Direct copy since BC and SAC use identical
        DroneSACActor architecture.
        """
        own_state = self.state_dict()
        loaded = 0
        skipped = 0

        for name, param in bc_state_dict.items():
            if (
                name in own_state
                and own_state[name].shape == param.shape
            ):
                own_state[name].copy_(param)
                loaded += 1
            else:
                skipped += 1
                logger.warning(
                    "BC weight skipped: %s (shape mismatch or missing)",
                    name,
                )

        self.load_state_dict(own_state)
        logger.info(
            "BC weights loaded: %d transferred, %d skipped",
            loaded, skipped,
        )


class DroneSACCritic(nn.Module):
    """Twin Q-network for discrete actions.

    state → Q(s, a) for all actions simultaneously.
    Much more efficient than per-action forward pass.
    """

    def __init__(
        self,
        state_dim: int = 28,
        num_actions: int = 13,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_actions = num_actions

        self.q1 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(
        self, state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state: (batch, state_dim)

        Returns:
            (q1_all, q2_all) both (batch, num_actions)
        """
        return self.q1(state), self.q2(state)

    def min_q(
        self, state: torch.Tensor,
    ) -> torch.Tensor:
        """Min of twin Q-values for all actions.

        Returns:
            (batch, num_actions)
        """
        q1, q2 = self.forward(state)
        return torch.min(q1, q2)

# ══════════════════════════════════════════════════════════
# CONTINUOUS SAC (Gaussian policy)
# ══════════════════════════════════════════════════════════


class DroneSACActorContinuous(nn.Module):
    """Continuous SAC actor: state → Gaussian(dx, dy, dz, speed).

    Output: 4D action in body frame
      - dx, dy, dz: direction (tanh → [-1, 1])
      - speed: speed fraction (sigmoid → [0, 1])

    Env normalizes direction and applies yaw rotation.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 0.0

    def __init__(
        self,
        state_dim: int = 28,
        action_dim: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(
        self, state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state: (batch, state_dim)

        Returns:
            mu: (batch, action_dim) — pre-squash mean
            log_std: (batch, action_dim) — clamped log std
        """
        x = self.encoder(state)
        mu = self.mu_head(x)
        log_std = self.log_std_head(x).clamp(
            self.LOG_STD_MIN, self.LOG_STD_MAX,
        )
        return mu, log_std

    def sample(
        self, state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action with reparameterization trick.

        Returns:
            action: (batch, 4) — [dx, dy, dz, speed]
                dx, dy, dz ∈ [-1, 1] (tanh squashed)
                speed ∈ [0, 1] (sigmoid squashed)
            log_prob: (batch,) — log probability with
                squashing correction
        """
        mu, log_std = self.forward(state)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        x = dist.rsample()

        # Squash: tanh for direction, sigmoid for speed
        dir_squashed = torch.tanh(x[:, :3])
        dir_norm = dir_squashed.norm(dim=-1, keepdim=True)
        dir_squashed = dir_squashed / (dir_norm + 1e-6)
        speed_squashed = torch.sigmoid(x[:, 3:])
        # IMPORTANT: clamp away from 0/1 for stable log_prob correction
        speed_squashed = speed_squashed.clamp(1e-4, 1.0 - 1e-4)

        action = torch.cat([dir_squashed, speed_squashed], dim=-1)

        log_prob = dist.log_prob(x).sum(dim=-1)

        # tanh correction
        log_prob -= torch.log(1 - dir_squashed.pow(2) + 1e-6).sum(dim=-1)

        # sigmoid correction (stable because we clamped)
        log_prob -= torch.log(speed_squashed * (1 - speed_squashed) + 1e-6).sum(dim=-1)

        return action, log_prob

    def sample_eval(self, state: torch.Tensor, noise_scale: float = 0.05) -> torch.Tensor:
        mu, _ = self.forward(state)

        dir_action = torch.tanh(mu[:, :3])
        speed_action = torch.sigmoid(mu[:, 3:])
        speed_action = speed_action.clamp(1e-4, 1.0 - 1e-4)

        action = torch.cat([dir_action, speed_action], dim=-1)

        if noise_scale > 0:
            noise = torch.randn_like(action) * noise_scale
            action = action + noise
            action[:, :3] = action[:, :3].clamp(-1, 1)
            action[:, 3:] = action[:, 3:].clamp(1e-4, 1.0 - 1e-4)

        # normalize direction AFTER noise/clamp
        d = action[:, :3]
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
        action[:, :3] = d

        return action

    def get_deterministic(self, state: torch.Tensor) -> torch.Tensor:
        """Pure deterministic action (no noise).

        Returns:
            action: (batch, 4)
        """
        mu, _ = self.forward(state)

        dir_action = torch.tanh(mu[:, :3])
        dir_norm = dir_action.norm(dim=-1, keepdim=True)
        dir_action = dir_action / (dir_norm + 1e-6)

        speed_action = torch.sigmoid(mu[:, 3:])
        speed_action = speed_action.clamp(1e-4, 1.0 - 1e-4)

        return torch.cat([dir_action, speed_action], dim=-1)

    def load_bc_weights(self, bc_state_dict: dict):
        """Load weights from BC actor.

        Transfers encoder weights if shapes match.
        Head weights may differ (BC discrete vs SAC continuous).
        """
        own_state = self.state_dict()
        loaded = 0
        skipped = 0

        for name, param in bc_state_dict.items():
            if (
                name in own_state
                and own_state[name].shape == param.shape
            ):
                own_state[name].copy_(param)
                loaded += 1
            else:
                skipped += 1

        self.load_state_dict(own_state)
        logger.info(
            "BC weights loaded: %d transferred, %d skipped "
            "(shape mismatch expected for head layers)",
            loaded, skipped,
        )


class DroneSACCriticContinuous(nn.Module):
    """Twin Q-network for continuous actions.

    Input: concatenated (state, action) → Q scalar.
    Two independent Q-networks for double-Q trick.
    """

    def __init__(
        self,
        state_dim: int = 28,
        action_dim: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        input_dim = state_dim + action_dim

        self.q1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state: (batch, state_dim)
            action: (batch, action_dim)

        Returns:
            (q1, q2) both (batch,)
        """
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)

    def min_q(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Min of twin Q-values.

        Returns:
            (batch,)
        """
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)
