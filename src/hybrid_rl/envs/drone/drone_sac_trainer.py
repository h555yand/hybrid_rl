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

"""Discrete SAC Trainer for drone.

Soft Actor-Critic for discrete action spaces
(Christodoulou 2019).

No continuous parameters, no BC, no per-type heads.
Clean discrete RL with entropy regularization.
"""

from __future__ import annotations

import logging
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .drone_sac_actor import DroneSACActor, DroneSACCritic
from .drone_sac_actor import (
    DroneSACActor,
    DroneSACCritic,
    DroneSACActorContinuous,
    DroneSACCriticContinuous,
)

logger = logging.getLogger(__name__)


class RewardNormalizer:
    """Running reward normalization for stable critic training."""

    def __init__(self, clip: float = 5.0, warmup: int = 100):
        self.clip = clip
        self.warmup = warmup
        self.mean = 0.0
        self.var = 1.0
        self.count = 0

    def normalize(self, reward: float) -> float:
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        delta2 = reward - self.mean
        self.var += (delta * delta2 - self.var) / max(self.count, 2)
        std = max(np.sqrt(max(self.var, 0)), 1.0)

        if self.count < self.warmup:
            return float(np.clip(reward, -self.clip, self.clip))

        return float(np.clip(
            (reward - self.mean) / std,
            -self.clip, self.clip,
        ))

    def get_stats(self) -> dict:
        return {
            "mean": round(self.mean, 4),
            "std": round(np.sqrt(max(self.var, 0)), 4),
            "count": self.count,
        }


class DroneSACBuffer:
    """Partitioned replay buffer: online + BC + elite.

    Three buckets ensure balanced learning:
    - online: current experience (circular)
    - bc: behavioral cloning demonstrations (fixed)
    - elite: successful episode transitions (circular)

    sample_balanced() mixes all three in configurable ratio.
    """
    def __init__(
        self,
        capacity: int = 1_000_000,
        state_dim: int = 28,
        bc_capacity: int = 50_000,
        elite_capacity: int = 100_000,
        action_mode: str = "discrete",
        action_dim: int = 4,
    ):
        self.state_dim = state_dim
        self.action_mode = action_mode
        self.action_dim = action_dim

        # Action arrays depend on mode
        if action_mode == "continuous":
            action_shape_online = (capacity, action_dim)
            action_shape_bc = (bc_capacity, action_dim)
            action_shape_elite = (elite_capacity, action_dim)
            action_dtype = np.float32
        else:
            action_shape_online = (capacity,)
            action_shape_bc = (bc_capacity,)
            action_shape_elite = (elite_capacity,)
            action_dtype = np.int64

        # Online bucket
        self.online_capacity = capacity
        self.online_states = np.zeros(
            (capacity, state_dim), dtype=np.float32,
        )
        self.online_actions = np.zeros(
            action_shape_online, dtype=action_dtype,
        )
        self.online_rewards = np.zeros(
            capacity, dtype=np.float32,
        )
        self.online_next_states = np.zeros(
            (capacity, state_dim), dtype=np.float32,
        )
        self.online_dones = np.zeros(
            capacity, dtype=np.float32,
        )
        self.online_size = 0
        self.online_pos = 0

        # BC bucket
        self.bc_capacity = bc_capacity
        self.bc_states = np.zeros(
            (bc_capacity, state_dim), dtype=np.float32,
        )
        self.bc_actions = np.zeros(
            action_shape_bc, dtype=action_dtype,
        )
        self.bc_rewards = np.zeros(
            bc_capacity, dtype=np.float32,
        )
        self.bc_next_states = np.zeros(
            (bc_capacity, state_dim), dtype=np.float32,
        )
        self.bc_dones = np.zeros(
            bc_capacity, dtype=np.float32,
        )
        self.bc_size = 0

        # Elite bucket
        self.elite_capacity = elite_capacity
        self.elite_states = np.zeros(
            (elite_capacity, state_dim), dtype=np.float32,
        )
        self.elite_actions = np.zeros(
            action_shape_elite, dtype=action_dtype,
        )
        self.elite_rewards = np.zeros(
            elite_capacity, dtype=np.float32,
        )
        self.elite_next_states = np.zeros(
            (elite_capacity, state_dim), dtype=np.float32,
        )
        self.elite_dones = np.zeros(
            elite_capacity, dtype=np.float32,
        )
        self.elite_size = 0
        self.elite_pos = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add to online bucket."""
        idx = self.online_pos % self.online_capacity
        self.online_states[idx] = state
        self.online_actions[idx] = action
        self.online_rewards[idx] = reward
        self.online_next_states[idx] = next_state
        self.online_dones[idx] = float(done)
        self.online_pos += 1
        self.online_size = min(
            self.online_size + 1, self.online_capacity,
        )

    def add_elite(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add to elite bucket (successful transitions)."""
        idx = self.elite_pos % self.elite_capacity
        self.elite_states[idx] = state
        self.elite_actions[idx] = action
        self.elite_rewards[idx] = reward
        self.elite_next_states[idx] = next_state
        self.elite_dones[idx] = float(done)
        self.elite_pos += 1
        self.elite_size = min(
            self.elite_size + 1, self.elite_capacity,
        )

    def load_bc(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
    ):
        """Load BC demonstrations into bc bucket."""
        n = min(len(states), self.bc_capacity)
        self.bc_states[:n] = states[:n]
        self.bc_actions[:n] = actions[:n]
        self.bc_rewards[:n] = rewards[:n]
        self.bc_next_states[:n] = next_states[:n]
        self.bc_dones[:n] = dones[:n]
        self.bc_size = n
        logger.info("BC buffer loaded: %d transitions", n)

    def sample(
        self, batch_size: int,
    ) -> Dict[str, np.ndarray]:
        """Sample from online only."""
        indices = np.random.randint(
            0, self.online_size, size=batch_size,
        )
        return {
            "states": self.online_states[indices],
            "actions": self.online_actions[indices],
            "rewards": self.online_rewards[indices],
            "next_states": self.online_next_states[indices],
            "dones": self.online_dones[indices],
        }
    
    def sample_balanced(
        self,
        batch_size: int,
        online_ratio: float = 0.5,
        bc_ratio: float = 0.25,
        elite_ratio: float = 0.25,
    ) -> Dict[str, np.ndarray]:
        """Sample balanced batch from all buckets.

        Ratios auto-adjusted if a bucket is empty.
        """
        # Compute actual counts
        has_online = self.online_size > 0
        has_bc = self.bc_size > 0
        has_elite = self.elite_size > 0

        # Redistribute ratios if bucket empty
        total_ratio = 0.0
        if has_online:
            total_ratio += online_ratio
        if has_bc:
            total_ratio += bc_ratio
        if has_elite:
            total_ratio += elite_ratio

        if total_ratio < 1e-8:
            # All empty — return zeros
            return {
                "states": np.zeros(
                    (batch_size, self.state_dim), dtype=np.float32,
                ),
                "actions": np.zeros(batch_size, dtype=np.int64),
                "rewards": np.zeros(batch_size, dtype=np.float32),
                "next_states": np.zeros(
                    (batch_size, self.state_dim), dtype=np.float32,
                ),
                "dones": np.zeros(batch_size, dtype=np.float32),
            }

        n_online = int(
            batch_size * online_ratio / total_ratio
        ) if has_online else 0
        n_bc = int(
            batch_size * bc_ratio / total_ratio
        ) if has_bc else 0
        n_elite = batch_size - n_online - n_bc
        if not has_elite:
            n_elite = 0
            n_online = batch_size - n_bc

        all_states = []
        all_actions = []
        all_rewards = []
        all_next_states = []
        all_dones = []

        if n_online > 0 and self.online_size > 0:
            idx = np.random.randint(
                0, self.online_size, size=n_online,
            )
            all_states.append(self.online_states[idx])
            all_actions.append(self.online_actions[idx])
            all_rewards.append(self.online_rewards[idx])
            all_next_states.append(
                self.online_next_states[idx],
            )
            all_dones.append(self.online_dones[idx])

        if n_bc > 0 and self.bc_size > 0:
            idx = np.random.randint(
                0, self.bc_size, size=n_bc,
            )
            all_states.append(self.bc_states[idx])
            all_actions.append(self.bc_actions[idx])
            all_rewards.append(self.bc_rewards[idx])
            all_next_states.append(self.bc_next_states[idx])
            all_dones.append(self.bc_dones[idx])

        if n_elite > 0 and self.elite_size > 0:
            idx = np.random.randint(
                0, self.elite_size, size=n_elite,
            )
            all_states.append(self.elite_states[idx])
            all_actions.append(self.elite_actions[idx])
            all_rewards.append(self.elite_rewards[idx])
            all_next_states.append(
                self.elite_next_states[idx],
            )
            all_dones.append(self.elite_dones[idx])

        return {
            "states": np.concatenate(all_states),
            "actions": np.concatenate(all_actions),
            "rewards": np.concatenate(all_rewards),
            "next_states": np.concatenate(all_next_states),
            "dones": np.concatenate(all_dones),
        }

    def __len__(self) -> int:
        return self.online_size + self.bc_size + self.elite_size

    def get_stats(self) -> dict:
        return {
            "online_size": self.online_size,
            "bc_size": self.bc_size,
            "elite_size": self.elite_size,
            "total": self.online_size + self.bc_size + self.elite_size,
            "online_capacity": self.online_capacity,
            "bc_capacity": self.bc_capacity,
            "elite_capacity": self.elite_capacity,
            "action_mode": self.action_mode,
        }

class DroneSACTrainer:
    MIN_LOG_ALPHA = -2.0
    MAX_LOG_ALPHA = 2.0

    def __init__(
        self,
        state_dim: int = 28,
        num_actions: int = 13,
        action_dim: int = 4,
        action_mode: str = "discrete",
        hidden_dim: int = 256,
        gamma: float = 0.99,
        tau: float = 0.005,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        lr_alpha: float = 3e-4,
        alpha_init: float = 0.2,
        batch_size: int = 256,
        buffer_capacity: int = 1_000_000,
        bc_buffer_capacity: int = 50_000,
        elite_buffer_capacity: int = 100_000,
        target_entropy_ratio: float = 0.5,
        **kwargs
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.action_dim = action_dim
        self.action_mode = action_mode
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.actor_update_every = int(kwargs.get("actor_update_every", 10))

        # Networks — dispatch by mode
        if action_mode == "continuous":
            self.actor = DroneSACActorContinuous(
                state_dim, action_dim, hidden_dim,
            )
            self.critic = DroneSACCriticContinuous(
                state_dim, action_dim, hidden_dim,
            )
            self.critic_target = deepcopy(self.critic)
            self.target_entropy = float(-action_dim)
        else:
            self.actor = DroneSACActor(
                state_dim, num_actions, hidden_dim,
            )
            self.critic = DroneSACCritic(
                state_dim, num_actions, hidden_dim,
            )
            self.critic_target = deepcopy(self.critic)
            self.target_entropy = (
                -np.log(1.0 / num_actions)
                * target_entropy_ratio
            )

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=lr_actor,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=lr_critic,
        )

        # Entropy temperature
        self.log_alpha = torch.tensor(
            np.log(alpha_init), requires_grad=True,
        )
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=lr_alpha,
        )

        # Replay buffer
        self.buffer = DroneSACBuffer(
            capacity=buffer_capacity,
            state_dim=state_dim,
            bc_capacity=bc_buffer_capacity,
            elite_capacity=elite_buffer_capacity,
            action_mode=action_mode,
            action_dim=action_dim,
        )

        # State normalization
        self.state_mean: Optional[np.ndarray] = None
        self.state_std: Optional[np.ndarray] = None

        # Tracking
        self.total_updates: int = 0
        self._critic_losses: deque = deque(maxlen=500)
        self._actor_losses: deque = deque(maxlen=500)

        # BC regularization
        self.bc_lambda: float = 0.0
        self.bc_lambda_init: float = 0.0
        self.bc_lambda_min: float = 0.0
        self.bc_lambda_decay: float = 1.0
        self.bc_data: Optional[list] = None
        self._bc_states_norm: Optional[np.ndarray] = None
        self._bc_actions: Optional[np.ndarray] = None
        self._bc_actions_continuous: Optional[np.ndarray] = None

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    def normalize_state(
        self, state: np.ndarray,
    ) -> np.ndarray:
        if self.state_mean is not None:
            return (
                (state - self.state_mean)
                / (self.state_std + 1e-8)
            )
        return state

    def _pretrain_continuous_head(self, num_steps: int = 5000):
        """Pre-train continuous actor on BC demonstrations.
        
        Trains full actor (encoder + heads) to predict
        continuous actions from BC discrete→continuous mapping.
        """
        if self._bc_actions_continuous is None or len(self._bc_actions_continuous) == 0:
            logger.warning("No BC continuous actions for pre-training")
            return

        logger.info(
            "Pre-training continuous actor on %d BC transitions (%d steps)...",
            len(self._bc_actions_continuous), num_steps,
        )
        
        pretrain_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=1e-3,
        )
        
        bc_states = torch.FloatTensor(self._bc_states_norm)
        bc_actions = torch.FloatTensor(self._bc_actions_continuous)
        
        n = len(bc_states)
        batch_size = min(1024, n)
        
        for step in range(num_steps):
            idx = np.random.randint(0, n, batch_size)
            predicted = self.actor.get_deterministic(bc_states[idx])
            loss = F.mse_loss(predicted, bc_actions[idx])
            
            pretrain_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), 1.0,
            )
            pretrain_optimizer.step()
            
            if (step + 1) % 1000 == 0:
                logger.info(
                    "  BC pre-train step %d/%d: loss=%.4f",
                    step + 1, num_steps, loss.item(),
                )
        
        # Reset SAC optimizer (fresh momentum after pre-train)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=self.actor_optimizer.defaults['lr'],
        )
        
        logger.info(
            "BC pre-train complete: final loss=%.4f",
            loss.item(),
        )

    def load_bc(
        self,
        bc_model_dir: str,
        bc_data_path: str,
        bc_lambda_init: float = 5.0,
        bc_lambda_min: float = 0.5,
        reward_normalizer: RewardNormalizer = None
    ):
        """Load BC actor weights, normalization, and data.

        Args:
            bc_model_dir: Directory with bc_actor.pt and
                bc_normalization.npz.
            bc_data_path: Path to bc_data.pkl file.
            bc_lambda_init: Initial BC loss weight.
            bc_lambda_min: Minimum BC loss weight after decay.
        """
        import pickle

        # Load actor weights
        bc_state_dict = torch.load(
            Path(bc_model_dir) / "bc_actor.pt",
            weights_only=True,
        )
        self.actor.load_bc_weights(bc_state_dict)

        # Load normalization
        norm = np.load(
            Path(bc_model_dir) / "bc_normalization.npz",
        )
        self.state_mean = norm["state_mean"]
        self.state_std = norm["state_std"]

        # Load BC data
        with Path(bc_data_path).open("rb") as f:
            self.bc_data = pickle.load(f)

        # BC lambda schedule
        self.bc_lambda = bc_lambda_init
        self.bc_lambda_init = bc_lambda_init
        self.bc_lambda_min = bc_lambda_min

        # Pre-normalize BC states
        self._bc_states_norm = np.array([
            self.normalize_state(tr.state)
            for tr in self.bc_data
        ], dtype=np.float32)
        self._bc_actions = np.array([
            tr.action for tr in self.bc_data
        ], dtype=np.int64)

        # Pre-compute continuous BC actions (before buffer load)
        if self.action_mode == "continuous":
            from .drone_action_space_vel import DroneActionSpaceVel
            action_space = DroneActionSpaceVel()
            bc_cont = []
            for tr in self.bc_data:
                a = action_space.to_continuous(int(tr.action)).astype(np.float32)
                d = a[:3]
                n = float(np.linalg.norm(d))
                if n > 1e-6:
                    a[:3] = d / n
                bc_cont.append(a)
            self._bc_actions_continuous = np.array(bc_cont, dtype=np.float32)
            bc_actions_for_buffer = self._bc_actions_continuous
            logger.info(
                "BC continuous actions computed: %d",
                len(self._bc_actions_continuous),
            )
        else:
            self._bc_actions_continuous = None
            bc_actions_for_buffer = self._bc_actions

        # Prepare next_states and dones
        bc_next_states = np.zeros_like(self._bc_states_norm)
        bc_dones = np.zeros(
            len(self.bc_data), dtype=np.float32,
        )
        for i in range(len(self.bc_data)):
            tr = self.bc_data[i]
            if tr.next_state is not None:
                bc_next_states[i] = self.normalize_state(
                    tr.next_state,
                )
            else:
                bc_next_states[i] = self._bc_states_norm[i]
                bc_dones[i] = 1.0

        # Normalize BC rewards
        bc_rewards = np.array([tr.reward for tr in self.bc_data], dtype=np.float32)

        if reward_normalizer is not None:
            # Use same normalization as online
            bc_rewards = np.array(
                [reward_normalizer.normalize(float(r)) for r in bc_rewards],
                dtype=np.float32,
            )
        else:
            # Fallback: at least clip
            bc_rewards = np.clip(bc_rewards, -10.0, 10.0).astype(np.float32)
            
        # Load into buffer (single call)
        self.buffer.load_bc(
            states=self._bc_states_norm,
            actions=bc_actions_for_buffer,
            rewards=bc_rewards,
            next_states=bc_next_states,
            dones=bc_dones,
        )

        # Pre-train continuous head on BC data
        if self.action_mode == "continuous" and self._bc_actions_continuous is not None:
            self._pretrain_continuous_head(num_steps=20000)

        logger.info(
            "BC loaded: %d transitions, actor weights, "
            "normalization, lambda=%.1f→%.1f, mode=%s",
            len(self.bc_data), bc_lambda_init,
            bc_lambda_min, self.action_mode,
        )

    # ══════════════════════════════════════════════════
    # CONTINUOUS CRITIC UPDATE
    # ══════════════════════════════════════════════════

    def update_critic_continuous(
        self, batch: Dict[str, np.ndarray],
    ) -> float:
        states = torch.FloatTensor(batch["states"])
        actions = torch.FloatTensor(batch["actions"])
        rewards = torch.FloatTensor(batch["rewards"]).clamp(-10, 10)
        next_states = torch.FloatTensor(batch["next_states"])
        dones = torch.FloatTensor(batch["dones"])

        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_states)
            next_q = self.critic_target.min_q(next_states, next_action)
            target_q = rewards + self.gamma * (1 - dones) * (
                next_q - self.alpha * next_log_prob
            )
            target_q = target_q.clamp(-100.0, 100.0)

        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # ─────────────────────────────
        # Diagnostics (TD only)
        # ─────────────────────────────
        with torch.no_grad():
            self._last_td_loss = float(critic_loss.item())
            self._last_cql_penalty = 0.0
            self._last_critic_loss = float(critic_loss.item())

            self._last_target_q_stats = {
                "mean": float(target_q.mean().item()),
                "std": float(target_q.std().item()),
                "min": float(target_q.min().item()),
                "max": float(target_q.max().item()),
            }
            self._last_q_data_stats = {
                "q1_mean": float(q1.mean().item()),
                "q2_mean": float(q2.mean().item()),
                "q_min": float(torch.min(q1, q2).mean().item()),
            }

            # action manifold check (data)
            self._last_action_norm_data = float(
                actions[:, :3].norm(dim=-1).mean().item()
            )

        self._critic_losses.append(float(critic_loss.item()))
        return float(critic_loss.item())

    def update_critic_cql_continuous(
        self,
        batch: Dict[str, np.ndarray],
        cql_alpha: float = 1.0,
        num_cql_samples: int = 10,
    ) -> float:
        """Continuous CQL: TD loss + conservative penalty."""
        states = torch.FloatTensor(batch["states"])
        actions = torch.FloatTensor(batch["actions"])
        rewards = torch.FloatTensor(batch["rewards"]).clamp(-10, 10)
        next_states = torch.FloatTensor(batch["next_states"])
        dones = torch.FloatTensor(batch["dones"])
        batch_size = int(states.shape[0])

        # ── TD target ──
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_states)
            next_q = self.critic_target.min_q(next_states, next_action)
            target_q = rewards + self.gamma * (1 - dones) * (
                next_q - self.alpha * next_log_prob
            )
            target_q = target_q.clamp(-100.0, 100.0)

        # Q for data actions
        q1_data, q2_data = self.critic(states, actions)
        td_loss = F.mse_loss(q1_data, target_q) + F.mse_loss(q2_data, target_q)

        # ── CQL penalty ──
        # Random actions: match manifold (unit-dir + speed in [0,1])
        random_actions = torch.rand(batch_size, num_cql_samples, self.action_dim)
        random_actions[:, :, :3] = random_actions[:, :, :3] * 2 - 1

        # normalize random direction to unit
        d = random_actions[:, :, :3]
        d_norm = torch.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
        random_actions[:, :, :3] = d / d_norm
        # speed already in [0,1]

        # Policy actions (already unit-dir if actor.sample() normalizes)
        with torch.no_grad():
            policy_actions = torch.stack(
                [self.actor.sample(states)[0] for _ in range(num_cql_samples)],
                dim=1,
            )

        # Flatten for critic eval
        states_rep = states.unsqueeze(1).expand(-1, num_cql_samples, -1).reshape(
            -1, self.state_dim
        )

        random_flat = random_actions.reshape(-1, self.action_dim)
        q1_rand, q2_rand = self.critic(states_rep, random_flat)
        q1_rand = q1_rand.reshape(batch_size, num_cql_samples)
        q2_rand = q2_rand.reshape(batch_size, num_cql_samples)

        policy_flat = policy_actions.reshape(-1, self.action_dim)
        q1_policy, q2_policy = self.critic(states_rep, policy_flat)
        q1_policy = q1_policy.reshape(batch_size, num_cql_samples)
        q2_policy = q2_policy.reshape(batch_size, num_cql_samples)

        q1_cat = torch.cat([q1_rand, q1_policy], dim=1)
        q2_cat = torch.cat([q2_rand, q2_policy], dim=1)

        cql_penalty = (
            torch.logsumexp(q1_cat, dim=1).mean() - q1_data.mean()
            + torch.logsumexp(q2_cat, dim=1).mean() - q2_data.mean()
        )

        critic_loss = td_loss + float(cql_alpha) * cql_penalty

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # ─────────────────────────────
        # Diagnostics (TD + CQL)
        # ─────────────────────────────
        with torch.no_grad():
            self._last_td_loss = float(td_loss.item())
            self._last_cql_penalty = float(cql_penalty.item())
            self._last_critic_loss = float(critic_loss.item())

            self._last_target_q_stats = {
                "mean": float(target_q.mean().item()),
                "std": float(target_q.std().item()),
                "min": float(target_q.min().item()),
                "max": float(target_q.max().item()),
            }
            self._last_q_data_stats = {
                "q1_mean": float(q1_data.mean().item()),
                "q2_mean": float(q2_data.mean().item()),
                "q_min": float(torch.min(q1_data, q2_data).mean().item()),
            }

            # manifold checks
            self._last_action_norm_data = float(
                actions[:, :3].norm(dim=-1).mean().item()
            )
            self._last_action_norm_random = float(
                random_actions[:, :, :3].norm(dim=-1).mean().item()
            )
            self._last_action_norm_policy = float(
                policy_actions[:, :, :3].norm(dim=-1).mean().item()
            )

        self._critic_losses.append(float(critic_loss.item()))
        return float(critic_loss.item())

    # ══════════════════════════════════════════════════
    # CONTINUOUS ACTOR UPDATE
    # ══════════════════════════════════════════════════

    def update_actor_continuous(
        self, batch: Dict[str, np.ndarray],
    ) -> float:
        states = torch.FloatTensor(batch["states"])

        action, log_prob = self.actor.sample(states)
        q_value = self.critic.min_q(states, action)

        # SAC part
        sac_loss = (self.alpha * log_prob - q_value).mean()

        # BC part (continuous MSE)
        bc_loss = torch.tensor(0.0)
        if (
            self.bc_lambda > 0.01
            and self._bc_actions_continuous is not None
            and len(self._bc_actions_continuous) > 0
        ):
            bc_batch_size = min(256, len(self._bc_actions_continuous))
            bc_idx = np.random.randint(0, len(self._bc_actions_continuous), bc_batch_size)

            bc_states = torch.FloatTensor(self._bc_states_norm[bc_idx])
            bc_actions = torch.FloatTensor(self._bc_actions_continuous[bc_idx])

            predicted = self.actor.get_deterministic(bc_states)

            # If later needed, you can downweight speed:
            speed_weight = 1.0
            dir_loss = F.mse_loss(predicted[:, :3], bc_actions[:, :3])
            spd_loss = F.mse_loss(predicted[:, 3:], bc_actions[:, 3:])
            bc_loss = dir_loss + speed_weight * spd_loss

        actor_loss = sac_loss + self.bc_lambda * bc_loss

        # BC lambda decay (only when actor update happens)
        if self.bc_lambda > self.bc_lambda_min:
            self.bc_lambda = max(self.bc_lambda * self.bc_lambda_decay, self.bc_lambda_min)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        # ─────────────────────────────
        # Diagnostics
        # ─────────────────────────────
        with torch.no_grad():
            self._last_actor_sac_loss = float(sac_loss.item())
            self._last_actor_bc_loss = float(bc_loss.item()) if hasattr(bc_loss, "item") else float(bc_loss)
            self._last_actor_loss = float(actor_loss.item())
            self._last_log_prob_mean = float(log_prob.mean().item())
            self._last_q_pi_mean = float(q_value.mean().item())
            self._last_action_norm_pi = float(action[:, :3].norm(dim=-1).mean().item())

        self._actor_losses.append(float(actor_loss.item()))
        return float(actor_loss.item())

    # ══════════════════════════════════════════════════
    # CONTINUOUS ALPHA UPDATE
    # ══════════════════════════════════════════════════

    def update_alpha_continuous(
        self, batch: Dict[str, np.ndarray],
    ) -> float:
        states = torch.FloatTensor(batch["states"])

        with torch.no_grad():
            _, log_prob = self.actor.sample(states)

        alpha_loss = -(
            self.log_alpha
            * (log_prob + self.target_entropy).detach()
        ).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            self.log_alpha.clamp_(
                min=self.MIN_LOG_ALPHA,
                max=self.MAX_LOG_ALPHA,
            )

        return alpha_loss.item()

    # ══════════════════════════════════════════════════
    # CONTINUOUS UPDATE STEP
    # ══════════════════════════════════════════════════

    def _update_step_continuous(
        self,
        use_cql: bool = False,
        cql_alpha: float = 1.0,
        actor_warmup: int = 500,
        online_ratio: float = 0.6,
        bc_ratio: float = 0.2,
        elite_ratio: float = 0.2,
        **kwargs,
    ) -> Dict[str, float]:
        # Need SOME online to exist to avoid empty sampling
        if self.buffer.online_size < self.batch_size:
            return {}

        batch = self.buffer.sample_balanced(
            self.batch_size,
            online_ratio=online_ratio,
            bc_ratio=bc_ratio,
            elite_ratio=elite_ratio,
        )

        if use_cql:
            critic_loss = self.update_critic_cql_continuous(
                batch, cql_alpha,
            )
        else:
            critic_loss = self.update_critic_continuous(batch)

        actor_loss = 0.0
        alpha_loss = 0.0
        actor_active = self.total_updates >= actor_warmup
        if actor_active and (self.total_updates % self.actor_update_every == 0):
            actor_loss = self.update_actor_continuous(batch)
            alpha_loss = self.update_alpha_continuous(batch)

        self.soft_update_target()
        self.total_updates += 1

        return {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha_loss": alpha_loss,
            "alpha": self.alpha,
            "buffer_size": len(self.buffer),
            "actor_active": actor_active,
        }

    # ══════════════════════════════════════════════════
    # CRITIC UPDATE
    # ══════════════════════════════════════════════════

    def update_critic(
        self, batch: Dict[str, np.ndarray],
    ) -> float:
        """Update twin critics.

        target = r + γ * (1-d) * V(s')
        V(s') = Σ_a π(a|s') * (Q_target(s',a) - α * log π(a|s'))
        """
        states = torch.FloatTensor(batch["states"])
        actions = torch.LongTensor(batch["actions"])
        rewards = torch.FloatTensor(batch["rewards"])
        # Clip extreme rewards
        rewards = rewards.clamp(-10.0, 10.0)
        
        next_states = torch.FloatTensor(batch["next_states"])
        dones = torch.FloatTensor(batch["dones"])

        with torch.no_grad():
            # Next state value
            next_action_probs, next_log_probs = (
                self.actor.get_action_probs(next_states)
            )
            next_q = self.critic_target.min_q(next_states)

            # V(s') = Σ_a π(a|s') * (Q(s',a) - α * log π(a|s'))
            next_v = (
                next_action_probs
                * (next_q - self.alpha * next_log_probs)
            ).sum(dim=-1)

            target_q = rewards + self.gamma * (1 - dones) * next_v

        # Current Q-values for taken actions
        q1_all, q2_all = self.critic(states)
        q1 = q1_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        q2 = q2_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)

        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(
            q2, target_q
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 1.0
        )
        self.critic_optimizer.step()

        self._critic_losses.append(critic_loss.item())
        return critic_loss.item()

    def update_critic_cql(
        self,
        batch: Dict[str, np.ndarray],
        cql_alpha: float = 1.0,
    ) -> float:
        """Critic update with CQL conservative penalty.

        Standard TD loss + penalty for overestimating
        Q-values of actions not in the dataset.
        """
        states = torch.FloatTensor(batch["states"])
        actions = torch.LongTensor(batch["actions"])
        rewards = torch.FloatTensor(batch["rewards"])
        # Clip extreme rewards
        rewards = rewards.clamp(-10.0, 10.0)

        next_states = torch.FloatTensor(batch["next_states"])
        dones = torch.FloatTensor(batch["dones"])

        # TD target
        with torch.no_grad():
            next_action_probs, next_log_probs = (
                self.actor.get_action_probs(next_states)
            )
            next_q = self.critic_target.min_q(next_states)
            next_v = (
                next_action_probs
                * (next_q - self.alpha * next_log_probs)
            ).sum(dim=-1)
            target_q = rewards + self.gamma * (1 - dones) * next_v

        # Current Q for taken actions
        q1_all, q2_all = self.critic(states)
        q1 = q1_all.gather(
            1, actions.unsqueeze(-1),
        ).squeeze(-1)
        q2 = q2_all.gather(
            1, actions.unsqueeze(-1),
        ).squeeze(-1)

        td_loss = (
            F.mse_loss(q1, target_q)
            + F.mse_loss(q2, target_q)
        )

        # CQL: push down Q for all actions, push up for data actions
        cql_penalty = (
            torch.logsumexp(q1_all, dim=-1).mean() - q1.mean()
            + torch.logsumexp(q2_all, dim=-1).mean() - q2.mean()
        )

        critic_loss = td_loss + cql_alpha * cql_penalty

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 1.0,
        )
        self.critic_optimizer.step()

        self._critic_losses.append(critic_loss.item())
        return critic_loss.item()

    # ══════════════════════════════════════════════════
    # ACTOR UPDATE
    # ══════════════════════════════════════════════════
    def setup_bc_decay(self, total_actor_updates: int):
        """Compute bc_lambda_decay to reach bc_lambda_min
        over total_actor_updates steps.
        """
        if (
            self.bc_lambda_init > self.bc_lambda_min
            and total_actor_updates > 0
        ):
            self.bc_lambda_decay = (
                (self.bc_lambda_min / self.bc_lambda_init)
                ** (1.0 / total_actor_updates)
            )
        else:
            self.bc_lambda_decay = 1.0

        self.bc_lambda = self.bc_lambda_init

        logger.info(
            "BC decay: %.3f → %.3f over %d updates (decay=%.8f)",
            self.bc_lambda_init, self.bc_lambda_min,
            total_actor_updates, self.bc_lambda_decay,
        )

    def update_actor(
        self, batch: Dict[str, np.ndarray],
    ) -> float:
        """Update actor with SAC loss + optional BC regularization.

        SAC loss: Σ_a π(a|s) * (α * log π(a|s) - Q(s,a))
        BC loss: CrossEntropy(actor_logits(bc_states), bc_actions)
        Total: sac_loss + bc_lambda * bc_loss
        """
        states = torch.FloatTensor(batch["states"])

        action_probs, log_action_probs = (
            self.actor.get_action_probs(states)
        )

        with torch.no_grad():
            q_values = self.critic.min_q(states)

        sac_loss = (
            action_probs
            * (self.alpha * log_action_probs - q_values)
        ).sum(dim=-1).mean()

        # ── BC regularization ──
        bc_loss = torch.tensor(0.0)
        if (
            self.bc_lambda > 0.01
            and self.bc_data is not None
            and len(self.bc_data) > 0
        ):
            bc_batch_size = min(256, len(self.bc_data))
            bc_indices = np.random.randint(
                0, len(self.bc_data), bc_batch_size,
            )
            bc_states = torch.FloatTensor(
                self._bc_states_norm[bc_indices],
            )
            bc_actions = torch.LongTensor(
                self._bc_actions[bc_indices],
            )

            bc_logits = self.actor(bc_states)
            bc_loss = F.cross_entropy(bc_logits, bc_actions)

        actor_loss = sac_loss + self.bc_lambda * bc_loss

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), 0.5,
        )
        self.actor_optimizer.step()

        # BC lambda decay
        if self.bc_lambda > self.bc_lambda_min:
            self.bc_lambda = max(
                self.bc_lambda * self.bc_lambda_decay,
                self.bc_lambda_min,
            )

        self._actor_losses.append(actor_loss.item())
        return actor_loss.item()

    # ══════════════════════════════════════════════════
    # ALPHA UPDATE
    # ══════════════════════════════════════════════════

    def update_alpha(
        self, batch: Dict[str, np.ndarray],
    ) -> float:
        """Update entropy temperature.

        L_α = -α * (H(π) - H_target)
        H(π) = -Σ_a π(a|s) * log π(a|s)
        """
        states = torch.FloatTensor(batch["states"])

        with torch.no_grad():
            action_probs, log_action_probs = (
                self.actor.get_action_probs(states)
            )
            # Entropy: H = -Σ π log π
            entropy = -(
                action_probs * log_action_probs
            ).sum(dim=-1).mean()

        alpha_loss = -(
            self.log_alpha * (entropy - self.target_entropy).detach()
        )

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            self.log_alpha.clamp_(
                min=self.MIN_LOG_ALPHA,
                max=self.MAX_LOG_ALPHA,
            )

        return alpha_loss.item()

    # ══════════════════════════════════════════════════
    # SOFT UPDATE
    # ══════════════════════════════════════════════════

    def soft_update_target(self):
        for param, target_param in zip(
            self.critic.parameters(),
            self.critic_target.parameters(),
        ):
            target_param.data.copy_(
                self.tau * param.data
                + (1 - self.tau) * target_param.data
            )

    # ══════════════════════════════════════════════════
    # SINGLE UPDATE STEP
    # ══════════════════════════════════════════════════

    def update_step(self, **kwargs) -> Dict[str, float]:
        """One full update step. Dispatches by action_mode."""
        if self.action_mode == "continuous":
            return self._update_step_continuous(**kwargs)
        return self._update_step_discrete(**kwargs)

    def _update_step_discrete(
        self,
        use_cql: bool = True,
        cql_alpha: float = 1.0,
        actor_warmup: int = 500,
        online_ratio: float = 0.5,
        bc_ratio: float = 0.25,
        elite_ratio: float = 0.25,
        **kwargs,
    ) -> Dict[str, float]:
        """Original discrete update step (renamed)."""
        if self.buffer.online_size < self.batch_size:
            return {}

        batch = self.buffer.sample_balanced(
            self.batch_size,
            online_ratio=online_ratio,
            bc_ratio=bc_ratio,
            elite_ratio=elite_ratio,
        )

        if use_cql:
            critic_loss = self.update_critic_cql(
                batch, cql_alpha,
            )
        else:
            critic_loss = self.update_critic(batch)

        actor_loss = 0.0
        alpha_loss = 0.0
        actor_active = self.total_updates >= actor_warmup
        if actor_active:
            actor_loss = self.update_actor(batch)
            alpha_loss = self.update_alpha(batch)

        self.soft_update_target()
        self.total_updates += 1

        return {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha_loss": alpha_loss,
            "alpha": self.alpha,
            "buffer_size": len(self.buffer),
            "actor_active": actor_active,
        }
            
    # ══════════════════════════════════════════════════
    # BATCH TRAINING
    # ══════════════════════════════════════════════════

    def train_steps(
        self,
        num_steps: int,
        log_every: int = 500,
    ) -> Dict[str, float]:
        """Run multiple update steps.

        Args:
            num_steps: Number of SGD steps.
            log_every: Logging interval.

        Returns:
            Summary stats.
        """
        if len(self.buffer) < self.batch_size:
            logger.warning(
                "DroneSAC: buffer too small (%d < %d)",
                len(self.buffer), self.batch_size,
            )
            return {"status": "skipped"}

        for step in range(num_steps):
            stats = self.update_step()

            if (step + 1) % log_every == 0:
                logger.info(
                    "DroneSAC step %d/%d: "
                    "critic=%.4f actor=%.4f "
                    "alpha=%.3f buf=%d",
                    step + 1, num_steps,
                    stats.get("critic_loss", 0),
                    stats.get("actor_loss", 0),
                    stats.get("alpha", 0),
                    len(self.buffer),
                )

        return {
            "status": "completed",
            "steps": num_steps,
            "critic_loss_mean": float(
                np.mean(self._critic_losses)
                if self._critic_losses else 0
            ),
            "actor_loss_mean": float(
                np.mean(self._actor_losses)
                if self._actor_losses else 0
            ),
            "alpha": self.alpha,
            "buffer_size": len(self.buffer),
        }

    # ══════════════════════════════════════════════════
    # ACTION SELECTION (for adapter)
    # ══════════════════════════════════════════════════

    def get_action(
        self,
        state: np.ndarray,
        temperature: float = 1.0,
        eval_mode: bool = False,
    ):
        """Get action for a single state.

        Returns:
            continuous mode: np.ndarray [dx, dy, dz, speed]
            discrete mode: int action index
        """
        state_norm = self.normalize_state(state)
        state_t = torch.FloatTensor(
            state_norm.astype(np.float32),
        ).unsqueeze(0)

        self.actor.eval()
        with torch.no_grad():
            if self.action_mode == "continuous":
                if eval_mode:
                    action = self.actor.sample_eval(state_t, noise_scale=0.05)
                else:
                    action, _ = self.actor.sample(state_t)
                result = action[0].cpu().numpy()
            else:
                if eval_mode:
                    action, _ = self.actor.sample_eval(
                        state_t, temperature=temperature,
                    )
                else:
                    action, _, _ = self.actor.sample(
                        state_t, temperature=temperature,
                    )
                result = int(action[0].item())
        self.actor.train()
        return result

    def get_action_probs(
        self,
        state: np.ndarray,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Get action probabilities for a single state.

        Returns:
            (num_actions,) probability array.
        """
        state_norm = self.normalize_state(state)
        state_t = torch.FloatTensor(
            state_norm.astype(np.float32)
        ).unsqueeze(0)

        self.actor.eval()
        with torch.no_grad():
            probs, _ = self.actor.get_action_probs(
                state_t, temperature,
            )
        self.actor.train()

        return probs[0].numpy()

    # ══════════════════════════════════════════════════
    # PERSISTENCE
    # ══════════════════════════════════════════════════

    def save(self, dirpath: str):
        dirpath = Path(dirpath)
        dirpath.mkdir(parents=True, exist_ok=True)

        torch.save(
            self.actor.state_dict(),
            dirpath / "drone_sac_actor.pt",
        )
        torch.save(
            self.critic.state_dict(),
            dirpath / "drone_sac_critic.pt",
        )
        torch.save(
            self.critic_target.state_dict(),
            dirpath / "drone_sac_critic_target.pt",
        )

        np.savez(
            dirpath / "drone_sac_state.npz",
            state_mean=(
                self.state_mean
                if self.state_mean is not None
                else np.zeros(self.state_dim)
            ),
            state_std=(
                self.state_std
                if self.state_std is not None
                else np.ones(self.state_dim)
            ),
            total_updates=np.array([self.total_updates]),
            log_alpha=self.log_alpha.detach().numpy(),
            bc_lambda=np.array([self.bc_lambda]),
            config=np.array([
                self.state_dim,
                self.num_actions,
                self.gamma,
                self.tau,
                self.batch_size,
                self.action_dim,          # NEW
            ]),
            action_mode=np.array(
                [0 if self.action_mode == "discrete" else 1],
            ),                            # NEW
        )

        logger.info(
            "DroneSAC saved to %s (updates=%d, alpha=%.3f, "
            "bc_lambda=%.3f)",
            dirpath, self.total_updates, self.alpha,
            self.bc_lambda,
        )

    @classmethod
    def load(cls, dirpath: str, **kwargs) -> "DroneSACTrainer":
        dirpath = Path(dirpath)
        data = np.load(dirpath / "drone_sac_state.npz")
        config = data["config"]

        action_mode = "discrete"
        if "action_mode" in data:
            action_mode = (
                "continuous" if int(data["action_mode"][0]) == 1
                else "discrete"
            )

        action_dim = 4
        if len(config) > 5:
            action_dim = int(config[5])

        trainer = cls(
            state_dim=int(config[0]),
            num_actions=int(config[1]),
            gamma=float(config[2]),
            tau=float(config[3]),
            batch_size=int(config[4]),
            action_dim=action_dim,
            action_mode=action_mode,
            **kwargs,
        )

        trainer.actor.load_state_dict(
            torch.load(
                dirpath / "drone_sac_actor.pt",
                weights_only=True,
            )
        )
        trainer.critic.load_state_dict(
            torch.load(
                dirpath / "drone_sac_critic.pt",
                weights_only=True,
            )
        )
        trainer.critic_target.load_state_dict(
            torch.load(
                dirpath / "drone_sac_critic_target.pt",
                weights_only=True,
            )
        )

        trainer.state_mean = data["state_mean"]
        trainer.state_std = data["state_std"]
        trainer.total_updates = int(data["total_updates"][0])
        trainer.log_alpha = torch.tensor(
            float(data["log_alpha"]),
            requires_grad=True,
        )
        if "bc_lambda" in data:
            trainer.bc_lambda = float(data["bc_lambda"][0])

        logger.info(
            "DroneSAC loaded from %s (updates=%d, alpha=%.3f, "
            "bc_lambda=%.3f)",
            dirpath, trainer.total_updates, trainer.alpha,
            trainer.bc_lambda,
        )
        return trainer

    def get_stats(self) -> Dict[str, Any]:
        # Helpers
        def _r(x, nd=4):
            try:
                return round(float(x), nd)
            except Exception:
                return x

        diag = {
            # Critic diagnostics (last step)
            "critic_loss_last": _r(getattr(self, "_last_critic_loss", 0.0)),
            "td_loss_last": _r(getattr(self, "_last_td_loss", 0.0)),
            "cql_penalty_last": _r(getattr(self, "_last_cql_penalty", 0.0)),

            # Target Q stats
            "target_q_last": getattr(self, "_last_target_q_stats", None),
            "q_data_last": getattr(self, "_last_q_data_stats", None),

            # Actor diagnostics (last actor update)
            "actor_loss_last": _r(getattr(self, "_last_actor_loss", 0.0)),
            "actor_sac_loss_last": _r(getattr(self, "_last_actor_sac_loss", 0.0)),
            "actor_bc_loss_last": _r(getattr(self, "_last_actor_bc_loss", 0.0)),
            "log_prob_mean_last": _r(getattr(self, "_last_log_prob_mean", 0.0)),
            "q_pi_mean_last": _r(getattr(self, "_last_q_pi_mean", 0.0)),

            # Action manifold checks (direction norms)
            "action_norm_data_last": _r(getattr(self, "_last_action_norm_data", 0.0)),
            "action_norm_pi_last": _r(getattr(self, "_last_action_norm_pi", 0.0)),
            "action_norm_random_last": _r(getattr(self, "_last_action_norm_random", 0.0)),
            "action_norm_policy_last": _r(getattr(self, "_last_action_norm_policy", 0.0)),
        }

        # Clean up target_q stats rounding (optional)
        tq = diag.get("target_q_last")
        if isinstance(tq, dict):
            diag["target_q_last"] = {k: _r(v, 4) for k, v in tq.items()}
        qd = diag.get("q_data_last")
        if isinstance(qd, dict):
            diag["q_data_last"] = {k: _r(v, 4) for k, v in qd.items()}

        return {
            "total_updates": self.total_updates,
            "alpha": round(self.alpha, 4),
            "bc_lambda": round(self.bc_lambda, 4),
            "bc_lambda_init": round(self.bc_lambda_init, 4),
            "bc_lambda_min": round(self.bc_lambda_min, 4),
            "bc_lambda_decay": round(self.bc_lambda_decay, 10),
            "action_mode": self.action_mode,
            "actor_update_every": int(getattr(self, "actor_update_every", 0)),

            "buffer": self.buffer.get_stats(),
            "bc_data_size": (len(self.bc_data) if self.bc_data else 0),

            "critic_loss_mean": round(
                float(np.mean(self._critic_losses)) if self._critic_losses else 0.0, 4
            ),
            "actor_loss_mean": round(
                float(np.mean(self._actor_losses)) if self._actor_losses else 0.0, 4
            ),

            "diag": diag,
        }
        