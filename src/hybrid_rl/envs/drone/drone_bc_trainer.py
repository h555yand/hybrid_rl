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

"""Behavioral Cloning for drone discrete actions.

Supervised learning: state → action (CrossEntropy).
Same actor architecture as SAC for direct weight transfer.
No continuous parameters — pure discrete classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .drone_sac_actor import DroneSACActor

logger = logging.getLogger(__name__)


@dataclass
class DroneBCTransition:
    """Single BC transition for drone."""
    state: np.ndarray       # 28D raw state
    action: int             # 0..12 discrete action
    reward: float
    next_state: Optional[np.ndarray] = None
    done: bool = False
    level: int = 0          # curriculum level
    stage_name: str = ""    # source stage for tracking


class DroneBCTrainer:
    """Behavioral Cloning trainer for discrete drone actions.

    Uses same DroneSACActor architecture as SAC trainer,
    enabling direct weight transfer via load_bc_weights().

    Loss = CrossEntropy(actor_logits, action_label)
    No param heads, no param loss — pure discrete.
    """

    def __init__(
        self,
        state_dim: int = 28,
        num_actions: int = 13,
        hidden_dim: int = 256,
        lr: float = 1e-3,
        batch_size: int = 256,
        val_split: float = 0.1,
        patience: int = 20,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.batch_size = batch_size
        self.val_split = val_split
        self.patience = patience

        self.actor = DroneSACActor(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
        )
        self.optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=lr,
        )

        self.state_mean: Optional[np.ndarray] = None
        self.state_std: Optional[np.ndarray] = None

        # Set after prepare_data
        self.train_states: Optional[torch.Tensor] = None
        self.train_actions: Optional[torch.Tensor] = None
        self.val_states: Optional[torch.Tensor] = None
        self.val_actions: Optional[torch.Tensor] = None

    def prepare_data(
        self, transitions: List[DroneBCTransition],
    ):
        """Prepare and split data for training.

        Computes normalization statistics, splits into
        train/val, logs data distribution.
        """
        states = np.array(
            [tr.state for tr in transitions], dtype=np.float32,
        )
        actions = np.array(
            [tr.action for tr in transitions], dtype=np.int64,
        )

        # Normalization
        self.state_mean = states.mean(axis=0)
        self.state_std = np.maximum(states.std(axis=0), 1e-6)
        states_norm = (states - self.state_mean) / self.state_std

        # Train/val split
        n = len(states_norm)
        n_val = max(1, int(n * self.val_split))
        indices = np.random.permutation(n)
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        self.train_states = torch.FloatTensor(states_norm[train_idx])
        self.train_actions = torch.LongTensor(actions[train_idx])
        self.val_states = torch.FloatTensor(states_norm[val_idx])
        self.val_actions = torch.LongTensor(actions[val_idx])

        # Log distribution
        from collections import Counter
        action_counts = Counter(actions.tolist())
        level_counts = Counter(tr.level for tr in transitions)
        stage_counts = Counter(tr.stage_name for tr in transitions)

        logger.info(
            "BC data: %d train, %d val",
            len(train_idx), len(val_idx),
        )
        logger.info(
            "  Actions: %s",
            dict(sorted(action_counts.items())),
        )
        logger.info("  Levels: %s", dict(sorted(level_counts.items())))
        logger.info("  Stages: %s", dict(stage_counts))

    def _compute_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """Compute CrossEntropy loss and accuracy.

        Returns:
            (loss, accuracy)
        """
        logits = self.actor(states)
        loss = F.cross_entropy(logits, actions)

        with torch.no_grad():
            predicted = torch.argmax(logits, dim=1)
            accuracy = (predicted == actions).float().mean().item()

        return loss, accuracy

    def train(
        self,
        transitions: List[DroneBCTransition],
        num_epochs: int = 200,
    ):
        """Train BC model with early stopping.

        Args:
            transitions: BC transitions to train on.
            num_epochs: Maximum training epochs.
        """
        self.prepare_data(transitions)

        best_val_loss = float("inf")
        best_state_dict = None
        epochs_without_improvement = 0

        n_train = len(self.train_states)

        for epoch in range(num_epochs):
            # ── Train ──
            self.actor.train()
            indices = torch.randperm(n_train)
            epoch_loss = 0.0
            epoch_acc = 0.0
            n_batches = 0

            for start in range(0, n_train, self.batch_size):
                end = min(start + self.batch_size, n_train)
                batch_idx = indices[start:end]

                loss, acc = self._compute_loss(
                    self.train_states[batch_idx],
                    self.train_actions[batch_idx],
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), 1.0,
                )
                self.optimizer.step()

                epoch_loss += loss.item()
                epoch_acc += acc
                n_batches += 1

            epoch_loss /= max(n_batches, 1)
            epoch_acc /= max(n_batches, 1)

            # ── Validate ──
            self.actor.eval()
            with torch.no_grad():
                val_loss, val_acc = self._compute_loss(
                    self.val_states, self.val_actions,
                )
                val_loss_val = val_loss.item()

            # ── Early stopping ──
            if val_loss_val < best_val_loss:
                best_val_loss = val_loss_val
                best_state_dict = {
                    k: v.clone()
                    for k, v in self.actor.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if (epoch + 1) % 10 == 0:
                logger.info(
                    "BC Epoch %d/%d: train_loss=%.4f "
                    "train_acc=%.3f | val_loss=%.4f "
                    "val_acc=%.3f",
                    epoch + 1, num_epochs,
                    epoch_loss, epoch_acc,
                    val_loss_val, val_acc,
                )

            if epochs_without_improvement >= self.patience:
                logger.info(
                    "BC early stopping at epoch %d "
                    "(best_val_loss=%.4f)",
                    epoch + 1, best_val_loss,
                )
                break

        if best_state_dict is not None:
            self.actor.load_state_dict(best_state_dict)

        logger.info(
            "BC training complete: best_val_loss=%.4f",
            best_val_loss,
        )

    def save(self, dirpath: str):
        """Save BC model and normalization."""
        dirpath = Path(dirpath)
        dirpath.mkdir(parents=True, exist_ok=True)

        torch.save(
            self.actor.state_dict(),
            dirpath / "bc_actor.pt",
        )
        np.savez(
            dirpath / "bc_normalization.npz",
            state_mean=self.state_mean,
            state_std=self.state_std,
        )
        logger.info("BC model saved to %s", dirpath)

    def load(self, dirpath: str):
        """Load BC model and normalization."""
        dirpath = Path(dirpath)

        self.actor.load_state_dict(
            torch.load(
                dirpath / "bc_actor.pt",
                weights_only=True,
            )
        )
        norm = np.load(dirpath / "bc_normalization.npz")
        self.state_mean = norm["state_mean"]
        self.state_std = norm["state_std"]
        logger.info("BC model loaded from %s", dirpath)

    def get_training_stats(
        self, transitions: List[DroneBCTransition],
    ) -> Dict[str, Any]:
        """Get BC training statistics."""
        from collections import Counter

        action_counts = Counter(tr.action for tr in transitions)
        level_counts = Counter(tr.level for tr in transitions)
        stage_counts = Counter(tr.stage_name for tr in transitions)

        # Val accuracy per action
        per_action_accuracy = {}
        if self.val_states is not None and len(self.val_states) > 0:
            self.actor.eval()
            with torch.no_grad():
                logits = self.actor(self.val_states)
                predicted = torch.argmax(logits, dim=1)
                for action_id in range(self.num_actions):
                    mask = self.val_actions == action_id
                    if mask.sum() > 0:
                        correct = (
                            (predicted[mask] == action_id)
                            .float().mean().item()
                        )
                        per_action_accuracy[action_id] = round(
                            correct, 4,
                        )

        # Overall val
        val_loss = 0.0
        val_acc = 0.0
        if self.val_states is not None and len(self.val_states) > 0:
            self.actor.eval()
            with torch.no_grad():
                loss, acc = self._compute_loss(
                    self.val_states, self.val_actions,
                )
                val_loss = loss.item()
                val_acc = acc

        return {
            "total_transitions": len(transitions),
            "train_size": (
                len(self.train_states)
                if self.train_states is not None else 0
            ),
            "val_size": (
                len(self.val_states)
                if self.val_states is not None else 0
            ),
            "action_distribution": dict(sorted(action_counts.items())),
            "level_distribution": dict(sorted(level_counts.items())),
            "stage_distribution": dict(stage_counts),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "per_action_accuracy": per_action_accuracy,
            "num_actions": self.num_actions,
            "state_dim": self.state_dim,
        }
