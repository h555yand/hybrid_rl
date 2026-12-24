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

"""BaseArbitrator: universal action-source arbitration.

Decides per step: Q-store vs SAC vs heuristic.
Environment-specific details delegated to EnvAdapter.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict, deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .env_adapter import EnvAdapter, QStoreInfo

logger = logging.getLogger(__name__)


class BaseArbitrator:
    """Universal arbitrator for Q-store / SAC / heuristic selection.

    Decision tree:
      1. Calibration phase: force SAC to get track records
      2. Q not reliable → SAC if proven, else heuristic
      3. Q reliable → Q (with optional SAC blend for continuous params)
    """

    def __init__(
        self,
        adapter: EnvAdapter,
        min_eval_per_source: int = 5,
        force_heuristic: bool = False,
        temperature_override: float | None = None,
        sac_proven_threshold: float = 0.8,
        q_reliable_threshold: float = 0.2,
        q_enter_threshold: float = 0.7,
        q_exit_threshold: float = 0.5,
        q_streak_to_enter: int = 3,
        q_streak_to_exit: int = 2,
        q_instant_threshold: float = 0.95,
        calibration_episodes_per_source: int = 10,
    ):
        self.adapter = adapter
        self.controller = adapter.get_controller()

        self.stats = {
            "q_store_chosen": 0,
            "sac_chosen": 0,
            "blend_chosen": 0,
            "heuristic_chosen": 0,
            "total_decisions": 0,
        }

        # Track records per level
        self._min_eval_per_source = min_eval_per_source
        self._level_q_results: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=50)
        )
        self._level_sac_results: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=50)
        )
        self._level_heuristic_results: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=50)
        )
        self._level_blend_results: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=50)
        )

        # Q confidence history
        self.q_confidence_history: deque = deque(maxlen=100)
        self.q_spread_history: deque = deque(maxlen=100)

        # Episode tracking
        self._current_episode_sources: list[str] = []
        self._current_level: int = 0
        self._episodes_on_level: int = 0

        # Q hysteresis
        self._q_reliable_threshold = q_reliable_threshold
        self._q_mode_active: bool = False
        self._q_reliable_streak: int = 0
        self._q_unreliable_streak: int = 0
        self._q_enter_threshold = q_enter_threshold
        self._q_exit_threshold = q_exit_threshold
        self._q_streak_to_enter = q_streak_to_enter
        self._q_streak_to_exit = q_streak_to_exit
        self._q_instant_threshold = q_instant_threshold

        # Calibration
        self._calibration_episodes_per_source = calibration_episodes_per_source
        self._level_calibration_done: Dict[int, bool] = {}

        # Config
        self._force_heuristic = force_heuristic
        self.temperature_override = temperature_override
        self.sac_proven_threshold = sac_proven_threshold

        # Per-level step counts
        self._level_step_counts: Dict[int, Dict[str, int]] = defaultdict(
            lambda: {
                "q_store": 0, "sac": 0, "blend": 0,
                "heuristic": 0, "total": 0,
            }
        )
        self._level_total_decisions: Dict[int, int] = defaultdict(int)
        self._level_heuristic_decisions: Dict[int, int] = defaultdict(int)

        # Running Q stats — initialized from adapter
        self._store_running_stats: Dict[str, Any] = {}
        self._store_running_best: Dict[str, Any] = {}
        for info in self.adapter.get_q_stores():
            self._store_running_stats[info.name] = info.running_stats
            self._store_running_best[info.name] = info.running_best

        # Q diagnostics
        self._q_diag_per_level: Dict[int, Dict[str, float]] = defaultdict(
            lambda: {
                "confidence_sum": 0.0, "confidence_count": 0,
                "reliable_count": 0, "total_count": 0,
                "comp_count": 0,
            }
        )

    # ══════════════════════════════════════════════════
    # WARMUP
    # ══════════════════════════════════════════════════

    def _warmup_running_stats(self):
        """Warmup running Q stats from loaded Q-store points."""
        MAX_WARMUP = 10000
        for info in self.adapter.get_q_stores():
            store = info.store
            if not store.points:
                continue
            pids = list(store.points.keys())
            if len(pids) > MAX_WARMUP:
                pids = list(np.random.choice(
                    pids, size=MAX_WARMUP, replace=False
                ))
            for pid in pids:
                q = store.points[pid].q_values
                info.running_stats.update(q)
                info.running_best.update(
                    np.array([float(np.max(q))])
                )
            logger.info(
                "Arbitrator warmup %s: mean=%.3f, std=%.3f, n=%d",
                info.name, info.running_stats.mean,
                info.running_stats.std, info.running_stats.count,
            )

    # ══════════════════════════════════════════════════
    # EPISODE LIFECYCLE
    # ══════════════════════════════════════════════════

    def start_episode(self, level: int):
        if level != self._current_level:
            self._current_level = level
            self._episodes_on_level = 0
        self._episodes_on_level += 1
        self._current_episode_sources = []
        self._q_mode_active = False
        self._q_reliable_streak = 0
        self._q_unreliable_streak = 0

    def on_episode_end(self, success: bool):
        level = self._current_level
        counts = Counter(self._current_episode_sources)
        if counts:
            dominant = counts.most_common(1)[0][0]
            results_map = {
                "q_store": self._level_q_results,
                "blend": self._level_blend_results,
                "sac": self._level_sac_results,
                "heuristic": self._level_heuristic_results,
            }
            if dominant in results_map:
                results_map[dominant][level].append(success)
        self._current_episode_sources = []

    # ══════════════════════════════════════════════════
    # CALIBRATION
    # ══════════════════════════════════════════════════

    def _needs_calibration(self, level: int) -> Optional[str]:
        """Check if SAC needs calibration on this level."""
        if not self.adapter.has_sac():
            return None
        if self._level_calibration_done.get(level, False):
            return None
        sac_evals = len(self._level_sac_results[level])
        if sac_evals >= self._calibration_episodes_per_source:
            self._level_calibration_done[level] = True
            return None
        return "sac"

    # ══════════════════════════════════════════════════
    # Q RELIABILITY (hysteresis)
    # ══════════════════════════════════════════════════

    def _evaluate_q_reliability(
        self, q_confidence: float,
    ) -> bool:
        """Hysteresis gate for trusting Q-store."""
        if q_confidence < self._q_reliable_threshold:
            self._q_mode_active = False
            self._q_reliable_streak = 0
            self._q_unreliable_streak = 0
            return False

        if q_confidence >= self._q_instant_threshold:
            self._q_mode_active = True
            self._q_reliable_streak = self._q_streak_to_enter
            self._q_unreliable_streak = 0
            return True

        # Normal hysteresis
        if q_confidence >= self._q_enter_threshold:
            self._q_reliable_streak += 1
            self._q_unreliable_streak = 0
        elif q_confidence <= self._q_exit_threshold:
            self._q_unreliable_streak += 1
            self._q_reliable_streak = 0
        else:
            self._q_reliable_streak = max(
                self._q_reliable_streak - 1, 0
            )
            self._q_unreliable_streak = max(
                self._q_unreliable_streak - 1, 0
            )

        if (
            not self._q_mode_active
            and self._q_reliable_streak >= self._q_streak_to_enter
        ):
            self._q_mode_active = True
        elif (
            self._q_mode_active
            and self._q_unreliable_streak >= self._q_streak_to_exit
        ):
            self._q_mode_active = False

        return self._q_mode_active

    # ══════════════════════════════════════════════════
    # SAC PROVEN CHECK
    # ══════════════════════════════════════════════════

    def _is_sac_proven(self, level: int) -> bool:
        """Check if SAC has proven track record on this level."""
        if not self.adapter.has_sac():
            return False
        sac_results = self._level_sac_results[level]
        blend_results = self._level_blend_results[level]
        combined_count = len(sac_results) + len(blend_results)
        if combined_count < self._min_eval_per_source:
            return False
        combined_successes = sum(sac_results) + sum(blend_results)
        combined_track = combined_successes / combined_count
        return combined_track >= self.sac_proven_threshold

    # ══════════════════════════════════════════════════
    # TRACK RECORDS
    # ══════════════════════════════════════════════════

    def _get_track(self, results: deque) -> float:
        if len(results) < self._min_eval_per_source:
            return 0.5
        return sum(results) / len(results)

    # ══════════════════════════════════════════════════
    # BOOKKEEPING
    # ══════════════════════════════════════════════════

    def _record_decision(self, source: str):
        self.stats[f"{source}_chosen"] += 1
        lvl = self._current_level
        self._level_step_counts[lvl][source] += 1
        self._level_step_counts[lvl]["total"] += 1
        self._level_total_decisions[lvl] += 1

    # ══════════════════════════════════════════════════
    # MAIN DECISION
    # ══════════════════════════════════════════════════

    def decide(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
    ) -> Tuple[int, str, Optional[np.ndarray], Optional[dict]]:
        """Main decision: which action source to use.

        Returns:
            (discrete_action, source_reason, q_values, confidence_info)
        """
        self.stats["total_decisions"] += 1
        level = self._current_level
        has_sac = self.adapter.has_sac()
        self._level_total_decisions[level] += 1

        # ═══ Get Q proposal ═══
        q_action, q_values, confidence_info = self.adapter.get_q_action(
            state, current_pose, sensor_data,
            temperature=self.temperature_override,
        )
        q_confidence = confidence_info.get("overall", 0.0)

        # Track Q confidence
        self.q_confidence_history.append(q_confidence)

        # ═══ Q diagnostics ═══
        d = self._q_diag_per_level[level]
        d["confidence_sum"] += q_confidence
        d["confidence_count"] += 1
        d["total_count"] += 1

        # ═══ Force heuristic ═══
        if self._force_heuristic:
            return self._decide_heuristic(
                state, current_pose, sensor_data,
                f"forced_heuristic(mode=force_all)",
                q_values, confidence_info,
            )

        # ═══ SAC proposal (if available) ═══
        sac_type = None
        sac_params = None
        sac_discrete = None
        if has_sac:
            sac_type, sac_params, sac_discrete = (
                self.adapter.get_sac_action(state)
            )

        # ═══ Calibration ═══
        cal_source = self._needs_calibration(level)
        if cal_source == "sac" and has_sac:
            self._record_decision("sac")
            self._current_episode_sources.append("sac")
            return (
                sac_discrete,
                f"calibration_sac(level={level},"
                f"q_conf={q_confidence:.2f})",
                q_values,
                confidence_info,
            )

        # ═══ Q reliability ═══
        q_is_reliable = self._evaluate_q_reliability(q_confidence)
        sac_proven = self._is_sac_proven(level)

        # ═══ DECISION TREE ═══

        # 1. Q NOT reliable
        if not q_is_reliable:
            if sac_proven and has_sac:
                self._record_decision("sac")
                self._current_episode_sources.append("sac")
                return (
                    sac_discrete,
                    f"q_NOT_reliable_sac_proven("
                    f"q_conf={q_confidence:.2f},"
                    f"level={level})",
                    q_values,
                    confidence_info,
                )
            return self._decide_heuristic(
                state, current_pose, sensor_data,
                f"q_NOT_reliable_heuristic_default("
                f"q_conf={q_confidence:.2f},"
                f"level={level})",
                q_values, confidence_info,
            )

        # 2. Q reliable — use Q action
        # If SAC proven and agrees, could blend (future)
        # For now: Q wins when reliable
        q_action_name = self.adapter.get_action_name(q_action)

        if sac_proven and has_sac:
            # Check agreement
            agreement_score, agreement_cat, _ = (
                self.adapter.compute_agreement(
                    q_action, sac_type, sac_params,
                )
            )
            if agreement_cat in ("same", "neighbor"):
                # Blend: use SAC discrete (could be better params)
                self._record_decision("blend")
                self._current_episode_sources.append("blend")
                return (
                    sac_discrete,
                    f"blend_agree("
                    f"q_conf={q_confidence:.2f},"
                    f"agree={agreement_cat})",
                    q_values,
                    confidence_info,
                )
            else:
                # Disagree: trust Q
                self._record_decision("q_store")
                self._current_episode_sources.append("q_store")
                return (
                    q_action,
                    f"q_reliable_disagree("
                    f"q_conf={q_confidence:.2f},"
                    f"agree={agreement_cat})",
                    q_values,
                    confidence_info,
                )

        # No SAC → pure Q
        self._record_decision("q_store")
        self._current_episode_sources.append("q_store")
        return (
            q_action,
            f"q_reliable(q_conf={q_confidence:.2f})",
            q_values,
            confidence_info,
        )

    def _decide_heuristic(
        self,
        state: np.ndarray,
        current_pose: np.ndarray,
        sensor_data: dict,
        reason: str,
        q_values: Optional[np.ndarray],
        confidence_info: Optional[dict],
    ) -> Tuple[int, str, Optional[np.ndarray], Optional[dict]]:
        """Execute heuristic decision."""
        h_action = self.adapter.get_heuristic_action(
            state, current_pose, sensor_data,
        )
        self._record_decision("heuristic")
        self._level_heuristic_decisions[self._current_level] += 1
        self._current_episode_sources.append("heuristic")
        return h_action, reason, q_values, confidence_info

    # ══════════════════════════════════════════════════
    # PROPERTIES
    # ══════════════════════════════════════════════════

    @property
    def q_success_rate(self) -> float:
        all_r = []
        for r in self._level_q_results.values():
            all_r.extend(r)
        return sum(all_r) / len(all_r) if all_r else 0.0

    @property
    def sac_success_rate(self) -> float:
        all_r = []
        for r in self._level_sac_results.values():
            all_r.extend(r)
        return sum(all_r) / len(all_r) if all_r else 0.0

    @property
    def heuristic_success_rate(self) -> float:
        all_r = []
        for r in self._level_heuristic_results.values():
            all_r.extend(r)
        return sum(all_r) / len(all_r) if all_r else 0.0

    @property
    def blend_success_rate(self) -> float:
        all_r = []
        for r in self._level_blend_results.values():
            all_r.extend(r)
        return sum(all_r) / len(all_r) if all_r else 0.0

    # ══════════════════════════════════════════════════
    # STATS
    # ══════════════════════════════════════════════════

    def get_stats(self) -> Dict[str, Any]:
        total = max(self.stats["total_decisions"], 1)
        q_conf_mean = (
            float(np.mean(self.q_confidence_history))
            if self.q_confidence_history else 0.0
        )

        level_stats = {}
        for level in sorted(set(
            list(self._level_q_results.keys())
            + list(self._level_heuristic_results.keys())
        )):
            q_r = self._get_track(self._level_q_results[level])
            s_r = self._get_track(self._level_sac_results[level])
            b_r = self._get_track(self._level_blend_results[level])
            h_r = self._get_track(self._level_heuristic_results[level])

            step_counts = self._level_step_counts[level]
            step_total = max(step_counts["total"], 1)

            level_stats[f"level_{level}"] = {
                "q_rate": round(q_r, 3),
                "sac_rate": round(s_r, 3),
                "blend_rate": round(b_r, 3),
                "heuristic_rate": round(h_r, 3),
                "q_evals": len(self._level_q_results[level]),
                "sac_evals": len(self._level_sac_results[level]),
                "heuristic_evals": len(self._level_heuristic_results[level]),
                "per_step": {
                    src: round(step_counts[src] / step_total, 3)
                    for src in ("q_store", "sac", "blend", "heuristic")
                },
            }

        return {
            "total_decisions": self.stats["total_decisions"],
            "q_store_rate": round(self.stats["q_store_chosen"] / total, 3),
            "sac_rate": round(self.stats["sac_chosen"] / total, 3),
            "blend_rate": round(self.stats["blend_chosen"] / total, 3),
            "heuristic_rate": round(self.stats["heuristic_chosen"] / total, 3),
            "q_success_rate": round(self.q_success_rate, 3),
            "sac_success_rate": round(self.sac_success_rate, 3),
            "heuristic_success_rate": round(self.heuristic_success_rate, 3),
            "blend_success_rate": round(self.blend_success_rate, 3),
            "q_confidence_mean": round(q_conf_mean, 3),
            "current_level": self._current_level,
            "per_level_track_record": level_stats,
        }
