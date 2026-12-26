"""Run drone RL experiment from YAML config.

Usage:
    python run_experiment.py configs/drone_vel_experiment.yaml
    python run_experiment.py configs/drone_vel_experiment.yaml --override seed=123
    python run_experiment.py configs/drone_vel_experiment.yaml --override do_train=false do_eval=true
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml
import os
import torch

from drone.pybullet_drone_env import PyBulletDroneEnv
from drone.drone_controller_vel import DroneControllerVel
from drone.curriculum import CurriculumManager, TRAP_SCENARIOS
from drone.step_logger import StepLogger

from core.base_arbitrator import BaseArbitrator
from core.base_adaptive_manager import BaseAdaptiveManager
from drone.drone_env_adapter import DroneEnvAdapter

import pickle
from drone.drone_bc_trainer import DroneBCTransition, DroneBCTrainer
from drone.drone_sac_trainer import DroneSACTrainer, RewardNormalizer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_experiment")


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def _continuous_to_discrete(
    action: np.ndarray,
    action_space,
) -> int:
    """Find nearest discrete action to continuous action.

    Args:
        action: [dx, dy, dz, speed] in body frame
        action_space: DroneActionSpaceVel instance

    Returns:
        Nearest discrete action index
    """
    speed = float(action[3]) if len(action) > 3 else 1.0
    if speed < 0.1:
        return action_space.IDX_HOVER

    dx, dy, dz = float(action[0]), float(action[1]), float(action[2])
    dir_norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    if dir_norm < 1e-6:
        return action_space.IDX_HOVER

    dx /= dir_norm
    dy /= dir_norm
    dz /= dir_norm

    best_idx = 0
    best_sim = -999.0
    for idx in range(action_space.NUM_ACTIONS):
        info = action_space.get_info(idx)
        if info.speed < 1e-6:
            continue  # skip hover
        sim = (
            dx * info.dir_x
            + dy * info.dir_y
            + dz * info.dir_z
        )
        if sim > best_sim:
            best_sim = sim
            best_idx = idx

    return best_idx

# ═══════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════

def load_config(yaml_path: str) -> dict:
    current_file = Path(__file__).resolve()
    
    library_root = current_file.parent.parent
    
    yaml_path = library_root / yaml_path
    
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    return raw["experiment"]["config"]


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    for override in overrides:
        if "=" not in override:
            continue
        key, value = override.split("=", 1)

        if value.lower() == "true":
            value = True
        elif value.lower() == "false":
            value = False
        elif value.lower() in ("null", "none"):
            value = None
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass

        keys = key.split(".")
        target = config
        for k in keys[:-1]:
            target = target[k]
        target[keys[-1]] = value
        logger.info("Override: %s = %s", key, value)

    return config


def build_controller_config(config: dict, stage: dict) -> dict:
    """Build flat controller config from rl_config + stage."""
    ctrl_cfg = {}
    ctrl_cfg.update(config.get("rl_config", {}))

    # Stage overrides
    for key in ("epsilon_start", "epsilon_min", "warmup_episodes",
                "epsilon_decay"):
        if key in stage:
            ctrl_cfg[key] = stage[key]

    # Demo config
    demo_cfg = config.get("demo_config", {})
    for key in ("demo_path", "demo_learning_rate", "demo_reward_bonus"):
        if key in demo_cfg:
            ctrl_cfg[key] = demo_cfg[key]

    # Environment params
    for key in ("flight_dome_size", "ctrl_freq", "pyb_freq",
                "initial_altitude"):
        if key in config:
            ctrl_cfg[key] = config[key]

    return ctrl_cfg

# ═══════════════════════════════════════════════════════
# Goal & obstacle generation (from stage config)
# ═══════════════════════════════════════════════════════

def generate_goal(
    stage: dict,
    episode_idx: int,
    reference_pos: np.ndarray,
    dome_size: float,
    base_seed: int,
) -> np.ndarray:
    """Generate goal from stage params."""
    ep_seed = base_seed + episode_idx
    rng = np.random.RandomState(ep_seed)

    min_dist = stage["min_dist"]
    max_dist = stage["max_dist"]
    min_alt = stage["min_altitude"]
    max_alt = stage["max_altitude"]
    dome_margin = dome_size * 0.8

    for _ in range(100):
        direction = rng.randn(3)
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            continue
        direction /= norm

        dist = rng.uniform(min_dist, max_dist)
        point = reference_pos + direction * dist
        point[2] = np.clip(point[2], min_alt, max_alt)

        if np.linalg.norm(point) < dome_margin:
            return np.concatenate([point, np.zeros(3)])

    point = reference_pos + np.array([min_dist, 0.0, 0.5])
    point[2] = max(point[2], min_alt)
    return np.concatenate([point, np.zeros(3)])


def generate_obstacles(
    stage: dict,
    episode_idx: int,
    start_pos: np.ndarray,
    goal_pos: np.ndarray,
    base_seed: int,
) -> list[dict]:
    """Generate obstacles from stage params.

    All obstacles start from ground level (z=0) with height
    guaranteed to cover drone flight altitude.
    """
    if not stage.get("obstacles", False):
        return []

    num_obs = stage.get("num_obstacles", 3)
    ep_seed = base_seed + episode_idx + 999
    rng = np.random.RandomState(ep_seed)

    obstacles = []
    direction = goal_pos - start_pos
    dist = np.linalg.norm(direction)
    if dist < 1e-6:
        return []

    dir_norm = direction / dist

    if abs(dir_norm[2]) < 0.9:
        perp1 = np.cross(dir_norm, np.array([0, 0, 1]))
    else:
        perp1 = np.cross(dir_norm, np.array([1, 0, 0]))
    perp1 /= np.linalg.norm(perp1) + 1e-12
    perp2 = np.cross(dir_norm, perp1)

    for i in range(num_obs):
        t = rng.uniform(0.2, 0.8)
        center = start_pos + dir_norm * dist * t

        offset1 = rng.uniform(-1.0, 1.0)
        offset2 = rng.uniform(-0.5, 0.5)
        pos = center + perp1 * offset1 + perp2 * offset2
        pos[2] = 0.0  # always from ground

        radius = rng.uniform(0.3, 0.8)
        height = rng.uniform(2.0, 4.0)

        obstacles.append({
            "position": pos.tolist(),
            "radius": round(float(radius), 3),
            "height": round(float(height), 3),
        })

    return obstacles


def is_trap_episode(
    stage: dict, episode_idx: int, base_seed: int
) -> bool:
    """Decide if this episode should be a trap."""
    trap_ratio = stage.get("trap_ratio", 0.0)
    if trap_ratio <= 0:
        return False
    rng = np.random.RandomState(base_seed + episode_idx + 777)
    return rng.random() < trap_ratio


def generate_trap(
    episode_idx: int,
    start_pos: np.ndarray,
    base_seed: int,
) -> tuple[np.ndarray, list[dict], str]:
    """Generate trap scenario.

    Obstacles placed from ground level, offset only in XY
    from drone start position.
    """
    rng = np.random.RandomState(base_seed + episode_idx + 888)
    trap = TRAP_SCENARIOS[rng.randint(len(TRAP_SCENARIOS))]

    goal_offset = np.array(trap["goal_offset"], dtype=float)
    goal_pos = start_pos + goal_offset
    goal_pos[2] = max(goal_pos[2], 0.3)
    goal_pose = np.concatenate([goal_pos, np.zeros(3)])

    obstacles = []
    for obs in trap["obstacles"]:
        pos = np.array(obs["position"], dtype=float)
        pos[0] += start_pos[0]
        pos[1] += start_pos[1]
        pos[2] = 0.0  # always from ground

        obstacles.append({
            "position": pos.tolist(),
            "radius": obs["radius"],
            "height": obs.get("height", 3.0),
        })

    return goal_pose, obstacles, trap["name"]


# ═══════════════════════════════════════════════════════
# Episode runner
# ═══════════════════════════════════════════════════════

def run_episode(
    env: PyBulletDroneEnv,
    controller: DroneControllerVel,
    stage: dict,
    episode_idx: int,
    base_seed: int,
    max_steps: int = 6000,
) -> dict:
    """Run single episode using stage config for generation."""
    sensor_data = env.reset()
    pos = np.array(sensor_data["position"])

    # Check if trap episode
    trap = is_trap_episode(stage, episode_idx, base_seed)
    trap_name = ""

    if trap:
        goal_pose, obstacles, trap_name = generate_trap(
            episode_idx, pos, base_seed,
        )
    else:
        goal_pose = generate_goal(
            stage, episode_idx, pos,
            env._dome_size, base_seed,
        )
        obstacles = generate_obstacles(
            stage, episode_idx, pos,
            goal_pose[:3], base_seed,
        )

    env.set_goal(goal_pose)
    env.spawn_obstacles(obstacles)

    sensor_data = env.get_sensor_data()
    start_pos = pos.copy()
    start_dist = float(sensor_data["distance_to_goal"])

    controller.set_new_goal(goal_pose, start_pos)

    # Snapshot termination counts before episode
    prev_counts = dict(controller._termination_counts)

    episode_log = {
        "episode": episode_idx,
        "stage": stage["name"],
        "start_distance": round(start_dist, 4),
        "num_obstacles": len(obstacles),
        "is_trap": trap,
        "trap_name": trap_name,
        "result": None,
        "total_steps": 0,
        "reward": 0.0,
    }

    for step in range(max_steps):
        action_idx, explanation = controller.step(sensor_data)

        if action_idx is None:
            episode_log["total_steps"] = step
            break

        sensor_data = env.step_discrete(
            action_idx, controller.action_space
        )

    # Determine result by comparing counts
    current_counts = dict(controller._termination_counts)
    for term_type in ("goal_reached", "collision",
                      "out_of_bounds", "timeout"):
        if current_counts.get(term_type, 0) > prev_counts.get(
            term_type, 0
        ):
            episode_log["result"] = term_type
            break

    if episode_log["result"] is None:
        episode_log["result"] = "timeout"
        episode_log["total_steps"] = max_steps

    final_dist = float(sensor_data["distance_to_goal"])
    episode_log["final_distance"] = round(final_dist, 4)
    episode_log["reward"] = round(controller._episode_reward, 2)
    episode_log["epsilon"] = round(controller.epsilon, 4)

    return episode_log


# ═══════════════════════════════════════════════════════
# Demonstrations
# ═══════════════════════════════════════════════════════

def generate_demonstrations(config: dict):
    demo_cfg = config.get("demo_config", {})
    demo_path = demo_cfg.get("demo_path", "demos/trap_demonstrations.npz")

    if Path(demo_path).exists():
        logger.info("Demonstrations already exist: %s", demo_path)
        return

    logger.info("Generating demonstrations...")
    from drone.generate_demonstrations import main as gen_main

    import sys
    old_argv = sys.argv
    sys.argv = [
        "generate_demonstrations",
        "--output", demo_cfg.get("output_dir", "demos"),
        "--repeats", str(demo_cfg.get("repeats", 5)),
    ]
    try:
        gen_main()
    finally:
        sys.argv = old_argv

    logger.info("Demonstrations generated: %s", demo_path)


# ═══════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════

def run_training_stage(
    config: dict,
    stage: dict,
    stage_idx: int,
    controller: DroneControllerVel | None,
    output_dir: Path,
    log_dir: Path,
) -> DroneControllerVel:
    """Run one training stage."""
    stage_name = stage["name"]
    # Resolve level reference
    level_ref = stage.get("level")
    if level_ref:
        level_cfg = resolve_level(config, level_ref)
        for key in (
            "min_dist", "max_dist", "min_altitude",
            "max_altitude", "obstacles", "num_obstacles",
            "trap_ratio",
        ):
            if key not in stage and key in level_cfg:
                stage[key] = level_cfg[key]
    episodes = stage["episodes"]
    max_steps = config["rl_config"]["max_steps_per_goal"]
    seed = config.get("train_seed", config["seed"]) + stage_idx * 10000

    logger.info(
        "\n%s\nSTAGE %d: %s (%d episodes)\n%s",
        "=" * 60, stage_idx, stage_name, episodes, "=" * 60,
    )

    np.random.seed(seed)

    ctrl_cfg = build_controller_config(config, stage)
    ctrl_cfg["mode"] = "train"

    # ── Auto-calculate epsilon_decay ──
    eps_start = ctrl_cfg.get("epsilon_start", 1.0)
    eps_min = ctrl_cfg.get("epsilon_min", 0.05)
    warmup = ctrl_cfg.get("warmup_episodes", 30)
    decay_episodes = max(episodes - warmup, 1)

    if eps_start > eps_min and decay_episodes > 0:
        auto_decay = (eps_min / eps_start) ** (1.0 / decay_episodes)
    else:
        auto_decay = 1.0

    # Stage can override with explicit decay
    ctrl_cfg["epsilon_decay"] = stage.get(
        "epsilon_decay", auto_decay
    )

    logger.info(
        "Epsilon: %.3f → %.3f over %d episodes "
        "(warmup=%d, decay=%.6f)",
        eps_start, eps_min, episodes,
        warmup, ctrl_cfg["epsilon_decay"],
    )

    # Create or continue controller
    if stage.get("load_mode") == "auto" and controller is not None:
        controller.epsilon = stage.get(
            "epsilon_start", controller.epsilon
        )
        controller.epsilon_min = stage.get(
            "epsilon_min", controller.epsilon_min
        )
        controller.config.update(ctrl_cfg)
        logger.info(
            "Continuing from previous stage (ε=%.3f)",
            controller.epsilon,
        )
    elif stage.get("load_mode") == "auto":
        ckpt = output_dir / "latest"
        if ckpt.exists():
            controller = DroneControllerVel.load(
                str(ckpt), agent_id="drone_0", config=ctrl_cfg,
            )
            controller.epsilon = stage.get(
                "epsilon_start", controller.epsilon
            )
            logger.info("Loaded checkpoint from %s", ckpt)
        else:
            controller = DroneControllerVel(
                agent_id="drone_0", config=ctrl_cfg,
            )
    else:
        controller = DroneControllerVel(
            agent_id="drone_0", config=ctrl_cfg,
        )

    # Load demonstrations (first stage only)
    if stage_idx == 0:
        demo_path = config.get("demo_config", {}).get(
            "demo_path", "demos/trap_demonstrations.npz"
        )
        if Path(demo_path).exists():
            controller.load_demonstrations(demo_path)

    # ══════════════════════════════════════════════════
    # Normalization: unfreeze for stage
    # ══════════════════════════════════════════════════
    if stage.get("unfreeze_normalization", True):
        for store in [
            controller.q_store_go,
            controller.q_store_avoid,
        ]:
            store._norm_frozen = False
            store._freeze_done = False
            store._state_buffer.clear()
            logger.info(
                "Unfroze normalization for %s "
                "(buffer=%d, warmup=%d)",
                store.name,
                len(store._state_buffer),
                store.norm_warmup_steps,
            )

    # Environment
    env = PyBulletDroneEnv(
        render=config.get("render", False),
        flight_dome_size=config["flight_dome_size"],
        max_steps=max_steps,
        goal_reach_distance=ctrl_cfg["goal_reach_distance"],
        initial_altitude=config["initial_altitude"],
        ctrl_freq=config["ctrl_freq"],
        pyb_freq=config["pyb_freq"],
    )

    # Debug logger
    log_cfg = config.get("logging", {})
    if log_cfg.get("debug", False):
        step_logger = StepLogger(
            output_dir=str(log_dir / "debug" / stage_name),
            console_every=log_cfg.get("log_every", 1),
            enabled=True,
        )
        controller.set_step_logger(step_logger)

    # Tracking
    save_every = log_cfg.get("save_every", 100)
    recent_results = deque(maxlen=50)
    total_goals = 0
    t_start = time.time()
    stage_logs = []

    for ep in range(1, episodes + 1):
        episode_log = run_episode(
            env, controller, stage, ep, seed, max_steps,
        )

        result = episode_log["result"]
        is_success = result == "goal_reached"
        if is_success:
            total_goals += 1
        recent_results.append(1 if is_success else 0)

        success_rate = (
            sum(recent_results) / len(recent_results)
        )

        stage_logs.append(episode_log)

        # Print every episode
        elapsed = time.time() - t_start
        status = "✅" if is_success else "❌"
        trap_str = (
            f" 🪤{episode_log['trap_name']}"
            if episode_log.get("is_trap") else ""
        )
        print(
            f"[{stage_name}] "
            f"Ep {ep:4d}/{episodes} {status} "
            f"{result:15s}{trap_str} | "
            f"dist: {episode_log['start_distance']:.1f}"
            f"→{episode_log['final_distance']:.2f}m | "
            f"steps: {episode_log['total_steps']:5d} | "
            f"reward: {episode_log['reward']:+7.1f} | "
            f"ε={episode_log['epsilon']:.3f} | "
            f"SR50={success_rate:.0%} | "
            f"goals={total_goals}/{ep} | "
            f"Q={controller.q_store_go.next_id}+{controller.q_store_avoid.next_id}"
            f"{elapsed:.0f}s"
        )

        # Save checkpoint
        if ep % save_every == 0:
            controller.save(str(output_dir / "latest"))

    # Save stage checkpoint
    stage_dir = output_dir / stage_name
    controller.save(str(stage_dir))
    with (stage_dir / "stage_log.json").open("w") as f:
        json.dump(stage_logs, f, indent=2, cls=NumpyEncoder)

    # Save stage summary
    sr = total_goals / max(episodes, 1)
    collisions = sum(
        1 for l in stage_logs if l["result"] == "collision"
    )
    timeouts = sum(
        1 for l in stage_logs if l["result"] == "timeout"
    )
    oob = sum(
        1 for l in stage_logs if l["result"] == "out_of_bounds"
    )
    trap_episodes = sum(
        1 for l in stage_logs if l.get("is_trap")
    )
    trap_successes = sum(
        1 for l in stage_logs
        if l.get("is_trap") and l["result"] == "goal_reached"
    )
    avg_reward = (
        sum(l["reward"] for l in stage_logs) / max(episodes, 1)
    )
    avg_steps = (
        sum(l["total_steps"] for l in stage_logs) / max(episodes, 1)
    )

    stage_summary = {
        "stage_name": stage_name,
        "stage_index": stage_idx,
        "episodes": episodes,
        "total_goals": total_goals,
        "success_rate": round(sr, 3),
        "collisions": collisions,
        "timeouts": timeouts,
        "out_of_bounds": oob,
        "trap_episodes": trap_episodes,
        "trap_successes": trap_successes,
        "trap_success_rate": round(
            trap_successes / max(trap_episodes, 1), 3
        ),
        "avg_reward": round(avg_reward, 1),
        "avg_steps": round(avg_steps, 1),
        "final_epsilon": round(controller.epsilon, 4),
        "q_store_go_points": controller.q_store_go.next_id,
        "q_store_avoid_points": controller.q_store_avoid.next_id,
        "time_seconds": round(time.time() - t_start, 1),
        "sr_last_50": round(
            sum(recent_results) / max(len(recent_results), 1), 3
        ),
        "config": {
            "epsilon_start": stage.get("epsilon_start"),
            "epsilon_min": stage.get("epsilon_min"),
            "min_dist": stage.get("min_dist"),
            "max_dist": stage.get("max_dist"),
            "obstacles": stage.get("obstacles"),
            "num_obstacles": stage.get("num_obstacles"),
            "trap_ratio": stage.get("trap_ratio"),
        },
    }

    with (stage_dir / "stage_summary.json").open("w") as f:
        json.dump(stage_summary, f, indent=2)

    env.close()

    print(
        f"\n{'─'*60}\n"
        f"Stage '{stage_name}' complete: "
        f"{total_goals}/{episodes} goals ({sr:.0%}) | "
        f"col={collisions} tout={timeouts} oob={oob} | "
        f"traps={trap_successes}/{trap_episodes} | "
        f"avg_r={avg_reward:.0f} avg_s={avg_steps:.0f} | "
        f"Q={controller.q_store_go.next_id}+{controller.q_store_avoid.next_id}"
        f"{time.time() - t_start:.0f}s\n"
        f"{'─'*60}\n"
    )

    return controller

# ═══════════════════════════════════════════════════════
# Q Train
# ═══════════════════════════════════════════════════════
def train(config: dict):
    """Run all training stages sequentially."""
    log_cfg = config.get("logging", {})
    output_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    )
    log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    stages = config.get("training_stages", [])
    controller = None
    t_total = time.time()

    all_stage_summaries = []

    for idx, stage in enumerate(stages):
        controller = run_training_stage(
            config, stage, idx, controller, output_dir, log_dir,
        )
        # Load stage summary
        stage_dir = output_dir / stage["name"]
        summary_path = stage_dir / "stage_summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                all_stage_summaries.append(json.load(f))

    # Final save
    if controller:
        controller.save(str(output_dir / "final"))

    total_time = time.time() - t_total
    stats = controller.get_stats() if controller else {}

    # Print summary table
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(
        f"{'Stage':<25s} {'SR':>6s} {'Goals':>8s} "
        f"{'Col':>5s} {'Tout':>5s} {'Traps':>8s} "
        f"{'AvgR':>7s} {'Time':>6s}"
    )
    print("─" * 75)
    for ss in all_stage_summaries:
        print(
            f"{ss['stage_name']:<25s} "
            f"{ss['success_rate']:>5.0%} "
            f"{ss['total_goals']:>4d}/{ss['episodes']:<4d}"
            f"{ss['collisions']:>5d} "
            f"{ss['timeouts']:>5d} "
            f"{ss['trap_successes']:>3d}/{ss['trap_episodes']:<4d} "
            f"{ss['avg_reward']:>+7.0f} "
            f"{ss['time_seconds']:>5.0f}s"
        )
    print("─" * 75)
    print(f"Total time: {total_time:.0f}s")
    q_go = stats.get('q_store_go', {}).get('num_points', 0)
    q_avoid = stats.get('q_store_avoid', {}).get('num_points', 0)
    print(f"Q-store: GO={q_go}, AVOID={q_avoid} points")
    print(f"Checkpoints: {output_dir}/")

    # Save overall summary
    training_summary = {
        "config": config,
        "total_time": round(total_time, 1),
        "stages": all_stage_summaries,
        "final_stats": stats,
    }
    with (log_dir / "training_summary.json").open("w") as f:
        json.dump(training_summary, f, indent=2, cls=NumpyEncoder)

    return controller

# ═══════════════════════════════════════════════════════
# BC Collection helpers
# ═══════════════════════════════════════════════════════

def _collect_bc_from_episode(
    controller: DroneControllerVel,
    episode_log: dict,
    stage_name: str,
    level: int = 0,
    level_name: str = "",
    min_steps: int = 10,
    max_steps: int = 3000,
) -> list:
    """Extract BC transitions from a successful episode."""
    if episode_log["result"] != "goal_reached":
        return []

    transitions = controller._episode_transitions
    if not transitions:
        return []

    n = len(transitions)
    if n < min_steps or n > max_steps:
        return []

    bc_transitions = []
    for i, tr in enumerate(transitions):
        next_state = (
            transitions[i + 1]["state"]
            if i + 1 < n else None
        )
        bc_transitions.append(DroneBCTransition(
            state=np.array(tr["state"], dtype=np.float32),
            action=int(tr["action"]),
            reward=float(tr["reward"]),
            next_state=(
                np.array(next_state, dtype=np.float32)
                if next_state is not None else None
            ),
            done=(i == n - 1),
            level=level,
            stage_name=f"{stage_name}_{level_name}",
        ))

    return bc_transitions

# ═══════════════════════════════════════════════════════
# Evaluate with BC collection
# ═══════════════════════════════════════════════════════

def evaluate(config: dict, collect_bc: bool = False):
    """Evaluate Q-store controller, optionally collect BC data."""
    log_cfg = config.get("logging", {})
    checkpoint_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    ) / "final"

    eval_stages = config.get("eval_stages", [])
    eval_seeds = config.get("eval_seeds", [44])
    max_steps = config["rl_config"]["max_steps_per_goal"]

    bc_cfg = config.get("bc_collection", {})
    bc_min_steps = bc_cfg.get("min_success_steps", 10)
    bc_max_steps = bc_cfg.get("max_success_steps", 3000)

    ctrl_cfg = build_controller_config(
        config, eval_stages[0] if eval_stages else {},
    )
    ctrl_cfg["mode"] = "eval"
    ctrl_cfg["eval_epsilon"] = config.get("eval_epsilon", 0.02)

    controller = DroneControllerVel.load(
        str(checkpoint_dir), agent_id="drone_0",
        config=ctrl_cfg,
    )
    controller.mode = "eval"
    controller._total_episodes = 0
    controller._total_steps = 0
    controller._total_goals_reached = 0
    controller._termination_counts = {
        "goal_reached": 0, "collision": 0,
        "out_of_bounds": 0, "timeout": 0,
    }

    if log_cfg.get("debug", False):
        log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))
        step_logger = StepLogger(
            output_dir=str(log_dir / "debug" / "eval"),
            console_every=log_cfg.get("log_every", 50),
            enabled=True,
        )
        controller.set_step_logger(step_logger)

    env = PyBulletDroneEnv(
        render=config.get("render", False),
        flight_dome_size=config["flight_dome_size"],
        max_steps=max_steps,
        goal_reach_distance=ctrl_cfg["goal_reach_distance"],
        initial_altitude=config["initial_altitude"],
        ctrl_freq=config["ctrl_freq"],
        pyb_freq=config["pyb_freq"],
    )

    all_results = {}
    all_bc_transitions: dict[str, list[DroneBCTransition]] = {}

    np.random.seed(eval_seeds[0] if eval_seeds else 44)

    for stage_idx, stage in enumerate(eval_stages):
        # Resolve level reference
        level_ref = stage.get("level")
        if level_ref:
            level_cfg = resolve_level(config, level_ref)
            stage = {**level_cfg, **stage}

        stage_name = stage["name"]
        episodes = stage.get("episodes", 100)

        logger.info(
            "Evaluating: %s (%d episodes, collect_bc=%s)",
            stage_name, episodes, collect_bc,
        )

        results = []
        stage_bc: list[DroneBCTransition] = []

        for seed in eval_seeds:
            for ep in range(1, episodes + 1):
                prev_counts = dict(controller._termination_counts)

                episode_log = run_episode(
                    env, controller, stage, ep, seed, max_steps,
                )

                result = episode_log["result"]
                results.append(result)

                # Collect BC from successful episodes
                if collect_bc and result == "goal_reached":
                    bc_trans = _collect_bc_from_episode(
                        controller, episode_log, stage_name,
                        level=stage_idx,
                        level_name=stage.get("level", stage_name),
                        min_steps=bc_min_steps,
                        max_steps=bc_max_steps,
                    )
                    stage_bc.extend(bc_trans)
                    
                status = "✅" if result == "goal_reached" else "❌"
                sr_so_far = sum(
                    1 for r in results if r == "goal_reached"
                ) / len(results)

                print(
                    f"  [{stage_name}] seed={seed} "
                    f"Ep {ep:3d}/{episodes} {status} "
                    f"{result:15s} | "
                    f"dist: {episode_log['start_distance']:.1f}"
                    f"→{episode_log['final_distance']:.2f}m | "
                    f"steps: {episode_log['total_steps']:5d} | "
                    f"reward: {episode_log['reward']:+7.1f} | "
                    f"SR={sr_so_far:.0%}"
                    + (f" | bc={len(stage_bc)}" if collect_bc else "")
                )

        successes = sum(1 for r in results if r == "goal_reached")
        total = len(results)
        sr = successes / max(total, 1)
        all_results[stage_name] = {
            "success_rate": round(sr, 3),
            "successes": successes,
            "total": total,
            "collisions": sum(1 for r in results if r == "collision"),
            "timeouts": sum(1 for r in results if r == "timeout"),
        }

        if collect_bc:
            all_bc_transitions[stage_name] = stage_bc
            logger.info(
                "%s: %d BC transitions from %d successes",
                stage_name, len(stage_bc), successes,
            )

        print(
            f"\n{'─'*40}\n"
            f"{stage_name}: {successes}/{total} ({sr:.0%})"
            + (f" | bc_transitions={len(stage_bc)}" if collect_bc else "")
            + f"\n{'─'*40}"
        )

    # Summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    for name, res in all_results.items():
        print(
            f"  {name:30s}: SR={res['success_rate']:.0%} "
            f"({res['successes']}/{res['total']}) "
            f"col={res['collisions']} tout={res['timeouts']}"
        )

    log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "eval_results.json").open("w") as f:
        json.dump(all_results, f, indent=2)

    # Save BC data per stage
    if collect_bc:
        bc_dir = log_dir / "bc_per_stage"
        bc_dir.mkdir(parents=True, exist_ok=True)
        for stage_name, bc_trans in all_bc_transitions.items():
            if bc_trans:
                bc_path = bc_dir / f"bc_qstore_{stage_name}.pkl"
                with bc_path.open("wb") as f:
                    pickle.dump(bc_trans, f)
                logger.info(
                    "Saved %d BC transitions to %s",
                    len(bc_trans), bc_path,
                )

    env.close()
    return all_results


# ═══════════════════════════════════════════════════════
# Heuristic Evaluate with BC collection
# ═══════════════════════════════════════════════════════

def heur_evaluate(config: dict):
    """Evaluate with pure heuristic (epsilon=1.0), collect BC data."""
    log_cfg = config.get("logging", {})
    checkpoint_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    ) / "final"

    eval_stages = config.get("eval_stages", [])
    eval_seeds = config.get("eval_seeds", [44])
    max_steps = config["rl_config"]["max_steps_per_goal"]

    bc_cfg = config.get("bc_collection", {})
    bc_min_steps = bc_cfg.get("min_success_steps", 10)
    bc_max_steps = bc_cfg.get("max_success_steps", 3000)

    # Force heuristic: epsilon=1.0 means 100% heuristic blend
    ctrl_cfg = build_controller_config(
        config, eval_stages[0] if eval_stages else {},
    )
    ctrl_cfg["mode"] = "eval"
    ctrl_cfg["eval_epsilon"] = 1.0  # pure heuristic

    # Load Q-store if available, otherwise create fresh
    if (checkpoint_dir / "config.json").exists():
        controller = DroneControllerVel.load(
            str(checkpoint_dir), agent_id="drone_0",
            config=ctrl_cfg,
        )
        logger.info(
            "Loaded controller from %s", checkpoint_dir,
        )
    else:
        controller = DroneControllerVel(
            agent_id="drone_0", config=ctrl_cfg,
        )
        logger.info(
            "No checkpoint found at %s — "
            "using fresh controller (pure heuristic)",
            checkpoint_dir,
        )

    controller.mode = "eval"
    controller._total_episodes = 0
    controller._total_steps = 0
    controller._total_goals_reached = 0
    controller._termination_counts = {
        "goal_reached": 0, "collision": 0,
        "out_of_bounds": 0, "timeout": 0,
    }

    # ── Step logger for debugging ──
    if log_cfg.get("debug", False):
        log_dir_path = Path(
            log_cfg.get("output_dir", "results/drone_vel")
        )
        step_logger = StepLogger(
            output_dir=str(log_dir_path / "debug" / "heur_eval"),
            console_every=log_cfg.get("log_every", 50),
            enabled=True,
        )
        controller.set_step_logger(step_logger)
        logger.info("Debug step logging ENABLED for heur_eval")

    logger.info(
        "Heuristic eval: eval_epsilon=%.2f (pure heuristic)",
        ctrl_cfg["eval_epsilon"],
    )

    env = PyBulletDroneEnv(
        render=config.get("render", False),
        flight_dome_size=config["flight_dome_size"],
        max_steps=max_steps,
        goal_reach_distance=ctrl_cfg["goal_reach_distance"],
        initial_altitude=config["initial_altitude"],
        ctrl_freq=config["ctrl_freq"],
        pyb_freq=config["pyb_freq"],
    )

    all_results = {}
    all_bc_transitions: dict[str, list[DroneBCTransition]] = {}

    np.random.seed(eval_seeds[0] if eval_seeds else 44)

    for stage_idx, stage in enumerate(eval_stages):
        # Resolve level reference
        level_ref = stage.get("level")
        if level_ref:
            level_cfg = resolve_level(config, level_ref)
            stage = {**level_cfg, **stage}

        stage_name = stage["name"]
        episodes = stage.get("episodes", 100)

        logger.info(
            "Heuristic eval: %s (%d episodes)",
            stage_name, episodes,
        )

        results = []
        stage_bc: list[DroneBCTransition] = []

        for seed in eval_seeds:
            for ep in range(1, episodes + 1):
                episode_log = run_episode(
                    env, controller, stage, ep, seed, max_steps,
                )

                result = episode_log["result"]
                results.append(result)

                if result == "goal_reached":
                    bc_trans = _collect_bc_from_episode(
                        controller, episode_log, stage_name,
                        level=stage_idx,
                        level_name=stage.get("level", stage_name),
                        min_steps=bc_min_steps,
                        max_steps=bc_max_steps,
                    )
                    stage_bc.extend(bc_trans)

                status = "✅" if result == "goal_reached" else "❌"
                sr_so_far = sum(
                    1 for r in results if r == "goal_reached"
                ) / len(results)

                print(
                    f"  [HEUR {stage_name}] seed={seed} "
                    f"Ep {ep:3d}/{episodes} {status} "
                    f"{result:15s} | "
                    f"dist: {episode_log['start_distance']:.1f}"
                    f"→{episode_log['final_distance']:.2f}m | "
                    f"steps: {episode_log['total_steps']:5d} | "
                    f"SR={sr_so_far:.0%} | bc={len(stage_bc)}"
                )

        successes = sum(1 for r in results if r == "goal_reached")
        total = len(results)
        sr = successes / max(total, 1)
        all_results[stage_name] = {
            "success_rate": round(sr, 3),
            "successes": successes,
            "total": total,
            "collisions": sum(1 for r in results if r == "collision"),
            "timeouts": sum(1 for r in results if r == "timeout"),
            "bc_transitions": len(stage_bc),
        }

        all_bc_transitions[stage_name] = stage_bc

        print(
            f"\n{'─'*40}\n"
            f"HEUR {stage_name}: {successes}/{total} ({sr:.0%}) "
            f"| bc={len(stage_bc)}\n"
            f"{'─'*40}"
        )

    # Save results
    log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "heur_eval_results.json").open("w") as f:
        json.dump(all_results, f, indent=2)

    # Save BC data
    bc_dir = log_dir / "bc_per_stage"
    bc_dir.mkdir(parents=True, exist_ok=True)
    for stage_name, bc_trans in all_bc_transitions.items():
        if bc_trans:
            bc_path = bc_dir / f"bc_heuristic_{stage_name}.pkl"
            with bc_path.open("wb") as f:
                pickle.dump(bc_trans, f)
            logger.info(
                "Saved %d heuristic BC transitions to %s",
                len(bc_trans), bc_path,
            )

    # Summary
    print(f"\n{'='*60}")
    print("HEURISTIC EVALUATION SUMMARY")
    print(f"{'='*60}")
    total_bc = 0
    for name, res in all_results.items():
        total_bc += res.get("bc_transitions", 0)
        print(
            f"  {name:30s}: SR={res['success_rate']:.0%} "
            f"({res['successes']}/{res['total']}) "
            f"bc={res.get('bc_transitions', 0)}"
        )
    print(f"  Total BC transitions: {total_bc}")

    env.close()
    return all_results


# ═══════════════════════════════════════════════════════
# BC Training
# ═══════════════════════════════════════════════════════
def _balance_bc_by_level(
    transitions: list,
    level_weights: dict,
    total_target: int = 0,
) -> list:
    """Balance BC transitions by level with weights."""
    from collections import Counter

    by_level: dict[int, list] = {}
    for tr in transitions:
        by_level.setdefault(tr.level, []).append(tr)

    if total_target <= 0:
        total_target = len(transitions)

    weights = {}
    for level_idx in by_level:
        level_name = f"L{level_idx}"
        weights[level_idx] = level_weights.get(level_name, 1.0)

    total_weight = sum(weights.values())
    if total_weight < 1e-8:
        return transitions

    balanced = []
    for level_idx in sorted(by_level.keys()):
        trs = by_level[level_idx]
        w = weights.get(level_idx, 1.0)
        target = int(total_target * w / total_weight)
        target = max(target, min(len(trs), 50))

        if len(trs) >= target:
            indices = np.random.permutation(len(trs))[:target]
            sampled = [trs[i] for i in indices]
        else:
            indices = np.random.choice(
                len(trs), target, replace=True,
            )
            sampled = [trs[i] for i in indices]

        balanced.extend(sampled)
        logger.info(
            "BC balance L%d: %d → %d (weight=%.1f)",
            level_idx, len(trs), len(sampled), w,
        )

    np.random.shuffle(balanced)
    logger.info(
        "BC balanced: %d → %d transitions",
        len(transitions), len(balanced),
    )
    return balanced

def train_bc(config: dict):
    """Train BC model from collected eval transitions."""
    log_cfg = config.get("logging", {})
    log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))
    checkpoint_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    )

    bc_cfg = config.get("bc_training", {})
    bc_dir = log_dir / "bc_per_stage"

    if not bc_dir.exists():
        logger.error(
            "bc_per_stage/ not found at %s. "
            "Run do_eval and do_heur_eval first.",
            bc_dir,
        )
        return None

    # ── Load transitions ──
    heuristic_transitions: list[DroneBCTransition] = []
    qstore_transitions: list[DroneBCTransition] = []

    for pkl_path in sorted(bc_dir.glob("bc_heuristic_*.pkl")):
        with pkl_path.open("rb") as f:
            trans = pickle.load(f)
        heuristic_transitions.extend(trans)
        logger.info(
            "Loaded heuristic BC: %s (%d transitions)",
            pkl_path.stem, len(trans),
        )

    for pkl_path in sorted(bc_dir.glob("bc_qstore_*.pkl")):
        with pkl_path.open("rb") as f:
            trans = pickle.load(f)
        qstore_transitions.extend(trans)
        logger.info(
            "Loaded Q-store BC: %s (%d transitions)",
            pkl_path.stem, len(trans),
        )

    # ── Mix ──
    q_store_fraction = bc_cfg.get("bc_q_store_fraction", 0.3)
    max_q = int(len(heuristic_transitions) * q_store_fraction)

    if len(qstore_transitions) > max_q:
        indices = np.random.permutation(
            len(qstore_transitions)
        )[:max_q]
        qstore_used = [qstore_transitions[i] for i in indices]
    else:
        qstore_used = qstore_transitions

    all_transitions = heuristic_transitions + qstore_used
    np.random.shuffle(all_transitions)
    # Balance by level weights
    level_weights = bc_cfg.get("level_weights", {})
    if level_weights and all_transitions:
        all_transitions = _balance_bc_by_level(
            all_transitions, level_weights,
        )

    logger.info(
        "BC data: %d heuristic + %d Q-store (%.0f%%) = %d total",
        len(heuristic_transitions),
        len(qstore_used),
        q_store_fraction * 100,
        len(all_transitions),
    )

    if not all_transitions:
        logger.error("No BC transitions available")
        return None

    # ── Train ──
    trainer = DroneBCTrainer(
        state_dim=28,
        num_actions=config["rl_config"].get("num_actions", 13),
        hidden_dim=bc_cfg.get("hidden_dim", 256),
        lr=bc_cfg.get("lr", 1e-3),
        batch_size=bc_cfg.get("batch_size", 256),
        patience=bc_cfg.get("patience", 20),
    )

    trainer.train(
        all_transitions,
        num_epochs=bc_cfg.get("num_epochs", 200),
    )

    # ── Save ──
    bc_model_dir = str(checkpoint_dir / "bc_model")
    trainer.save(bc_model_dir)

    # Save BC data for SAC
    bc_data_path = checkpoint_dir / "bc_model" / "bc_data.pkl"
    with bc_data_path.open("wb") as f:
        pickle.dump(all_transitions, f)
    logger.info(
        "BC data saved: %d transitions to %s",
        len(all_transitions), bc_data_path,
    )

    # Stats
    stats = trainer.get_training_stats(all_transitions)
    stats_path = log_dir / "bc_train_results.json"
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2, cls=NumpyEncoder)

    logger.info(
        "BC training complete: val_acc=%.3f, "
        "%d transitions, saved to %s",
        stats["val_accuracy"],
        stats["total_transitions"],
        bc_model_dir,
    )

    return trainer


# ═══════════════════════════════════════════════════════
# SAC Training (online with BC warm-start)
# ═══════════════════════════════════════════════════════

def train_sac(config: dict):
    """Train SAC online in PyBulletDroneEnv with BC warm-start.

    Uses curriculum levels from config with promotion.
    BC lambda resets on promotion, actor warmup per level.
    """

    log_cfg = config.get("logging", {})
    checkpoint_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    )
    log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))

    sac_cfg = config.get("sac_training", {})
    sac_save_dir = checkpoint_dir / "sac_trained"
    sac_save_dir.mkdir(parents=True, exist_ok=True)

    sac_log_dir = log_dir / "sac_training"
    sac_log_dir.mkdir(parents=True, exist_ok=True)

    rl_cfg = config["rl_config"]

    # ══════════════════════════════════════════════════
    # Config
    # ══════════════════════════════════════════════════
    curriculum_levels = get_curriculum_levels(config)
    if not curriculum_levels:
        logger.error("No curriculum_levels defined in config")
        return None

    total_episodes = sac_cfg.get("total_episodes", 5000)
    promote_threshold = sac_cfg.get("promote_threshold", 0.7)
    promote_window = sac_cfg.get("promote_window", 50)
    actor_update_every = sac_cfg.get("actor_update_every", 10)
    use_cql = sac_cfg.get("use_cql", True)
    cql_alpha = sac_cfg.get("cql_alpha", 0.5)
    eval_every = sac_cfg.get("eval_every", 100)
    eval_episodes = sac_cfg.get("eval_episodes", 50)
    update_every = sac_cfg.get("update_every", 4)
    save_every = sac_cfg.get("save_every", 500)
    print_every = sac_cfg.get("print_every", 50)
    sac_max_steps = sac_cfg.get("max_steps_per_episode", 2000)
    sac_seed = config.get("sac_seed", config["seed"] + 100)

    actor_warmup_episodes = sac_cfg.get(
        "actor_warmup_episodes", 100,
    )
    actor_warmup_per_level = sac_cfg.get(
        "actor_warmup_per_level", 50,
    )
    bc_lambda_on_promote = sac_cfg.get(
        "bc_lambda_on_promote", 1.5,
    )

    # ══════════════════════════════════════════════════
    # Helper: flush logs to disk
    # ══════════════════════════════════════════════════
    def _flush_logs():
        """Save intermediate training logs to disk."""
        with (sac_log_dir / "episode_log.json").open("w") as f:
            json.dump(stage_logs, f, indent=2, cls=NumpyEncoder)

        with (sac_log_dir / "all_eval_log.json").open("w") as f:
            json.dump(all_eval_log, f, indent=2, cls=NumpyEncoder)

        interim_summary = {
            "status": "in_progress",
            "episodes_done": ep,
            "total_episodes": total_episodes,
            "total_goals": total_goals,
            "elapsed_time": round(time.time() - t_start, 1),
            "current_level": current_level,
            "best_eval_sr": round(best_eval_sr, 4),
            "best_eval_episode": (
                best_extra["episode"] if best_extra else None
            ),
            "best_eval_level": (
                best_extra["level"] if best_extra else None
            ),
            "rolling_sr": round(
                sum(rolling) / max(len(rolling), 1), 4,
            ),
            "reward_normalizer": reward_normalizer.get_stats(),
            "final_stats": trainer.get_stats(),
            "per_level": {
                f"L{idx}": {
                    "name": curriculum_levels[idx].get(
                        "name", "",
                    ),
                    "episodes": level_episodes.get(idx, 0),
                    "goals": level_goals.get(idx, 0),
                    "success_rate": round(
                        level_goals.get(idx, 0)
                        / max(level_episodes.get(idx, 1), 1),
                        3,
                    ),
                }
                for idx in sorted(level_episodes.keys())
            },
        }
        with (sac_log_dir / "training_summary.json").open("w") as f:
            json.dump(
                interim_summary, f, indent=2, cls=NumpyEncoder,
            )

    # ══════════════════════════════════════════════════
    # Create SAC trainer
    # ══════════════════════════════════════════════════
    action_mode = sac_cfg.get("action_mode", "discrete")
    action_dim = sac_cfg.get("action_dim", 4)

    trainer = DroneSACTrainer(
        state_dim=28,
        num_actions=rl_cfg.get("num_actions", 13),
        action_dim=action_dim,
        action_mode=action_mode,
        hidden_dim=sac_cfg.get("hidden_dim", 256),
        gamma=sac_cfg.get("gamma", 0.95),
        batch_size=sac_cfg.get("batch_size", 256),
        buffer_capacity=sac_cfg.get("buffer_capacity", 1_000_000),
        bc_buffer_capacity=sac_cfg.get("bc_buffer_capacity", 50_000),
        elite_buffer_capacity=sac_cfg.get(
            "elite_buffer_capacity", 100_000,
        ),
        lr_actor=sac_cfg.get("lr_actor", 3e-4),
        lr_critic=sac_cfg.get("lr_critic", 3e-4),
        lr_alpha=sac_cfg.get("lr_alpha", 3e-4),
        tau=sac_cfg.get("tau", 0.001),
        actor_update_every=sac_cfg.get("actor_update_every", 10),
    )

    logger.info(
        "SAC trainer created: action_mode=%s, action_dim=%d",
        action_mode, action_dim,
    )

    # ══════════════════════════════════════════════════
    # BC warm-start
    # ══════════════════════════════════════════════════
    reward_normalizer = RewardNormalizer(clip=5.0)

    bc_model_dir = str(checkpoint_dir / "bc_model")
    bc_data_path = str(checkpoint_dir / "bc_model" / "bc_data.pkl")

    if Path(bc_model_dir).exists() and Path(bc_data_path).exists():
        trainer.load_bc(
            bc_model_dir=bc_model_dir,
            bc_data_path=bc_data_path,
            bc_lambda_init=sac_cfg.get("bc_lambda_init", 2.0),
            bc_lambda_min=sac_cfg.get("bc_lambda_min", 0.1),
            reward_normalizer=reward_normalizer,
        )
    else:
        logger.warning(
            "BC model not found at %s, training SAC from scratch",
            bc_model_dir,
        )

    # ══════════════════════════════════════════════════
    # BC decay for initial phase
    # ══════════════════════════════════════════════════
    # initial, L0 easy so less est_steps_per_ep
    est_steps_per_ep = int(sac_max_steps * 0.5)
    # est_steps_per_ep = sac_max_steps
    est_updates_per_ep = est_steps_per_ep // update_every
    initial_active = max(total_episodes - actor_warmup_episodes, 1)
    est_actor_updates = max(
        initial_active * est_updates_per_ep // 10, 1,
    )
    trainer.setup_bc_decay(est_actor_updates)

    # ══════════════════════════════════════════════════
    # Environment
    # ══════════════════════════════════════════════════
    initial_stage = curriculum_levels[0]
    ctrl_cfg = build_controller_config(config, initial_stage)

    env = PyBulletDroneEnv(
        render=config.get("render", False),
        flight_dome_size=config["flight_dome_size"],
        max_steps=sac_max_steps,
        goal_reach_distance=ctrl_cfg["goal_reach_distance"],
        initial_altitude=config["initial_altitude"],
        ctrl_freq=config["ctrl_freq"],
        pyb_freq=config["pyb_freq"],
    )

    controller = DroneControllerVel(
        agent_id="sac_train",
        config={**rl_cfg, "mode": "eval"},
    )

    # ══════════════════════════════════════════════════
    # Tracking
    # ══════════════════════════════════════════════════
    np.random.seed(sac_seed)

    current_level = 0
    promote_window_buf: list[bool] = []
    actor_warmup_until = actor_warmup_episodes

    best_eval_sr = 0.0
    best_state_dict = None
    best_critic_dict = None
    best_critic_target_dict = None
    best_extra = None

    stage_logs: list[dict] = []
    all_eval_log: list[dict] = []
    rolling = deque(maxlen=50)
    total_goals = 0
    steps_since_update = 0
    t_start = time.time()

    # Per-level tracking
    level_goals: dict[int, int] = {}
    level_episodes: dict[int, int] = {}

    logger.info(
        f"SAC training: {len(curriculum_levels)} levels, {total_episodes} episodes, "
        f"action={action_mode}, promote={promote_threshold * 100:.0f}%/{promote_window}, "
        f"bc={trainer.bc_lambda_init:.1f}→{trainer.bc_lambda_min:.1f}, "
        f"actor_warmup={actor_warmup_episodes} (+{actor_warmup_per_level}/level), "
        f"gamma={sac_cfg.get('gamma', 0.95):.2f}, CQL={use_cql}({cql_alpha:.1f}), seed={sac_seed}"
    )

    for i, lvl in enumerate(curriculum_levels):
        logger.info(
            "  L%d: %s (dist=%.0f-%.0f, obs=%s/%d, trap=%.0f%%)",
            i, lvl.get("name", ""),
            lvl.get("min_dist", 0), lvl.get("max_dist", 0),
            lvl.get("obstacles", False),
            lvl.get("num_obstacles", 0),
            lvl.get("trap_ratio", 0) * 100,
        )

    # ══════════════════════════════════════════════════
    # Main episode loop
    # ══════════════════════════════════════════════════
    for ep in range(1, total_episodes + 1):
        current_stage = curriculum_levels[current_level]
        level_name = current_stage.get("name", f"L{current_level}")
        ep_seed = sac_seed + ep

        # ── Generate episode ──
        sensor_data = env.reset()
        pos = np.array(sensor_data["position"])

        goal_pose = generate_goal(
            current_stage, ep, pos,
            env._dome_size, ep_seed,
        )
        obstacles = generate_obstacles(
            current_stage, ep, pos,
            goal_pose[:3], ep_seed,
        )
        env.set_goal(goal_pose)
        env.spawn_obstacles(obstacles)

        sensor_data = env.get_sensor_data()
        start_dist = float(sensor_data["distance_to_goal"])
        controller.set_new_goal(goal_pose, pos)

        prev_state_norm = None
        prev_action = None
        ep_steps = 0
        termination = "timeout"
        success = False

        prev_state_norm = None
        prev_action = None
        prev_continuous_action = None  # NEW
        ep_steps = 0

        # ── Step loop ──
        for step in range(sac_max_steps):
            state = controller._compute_state(sensor_data)
            state_norm = trainer.normalize_state(state)

            # ── Store previous transition ──
            if prev_state_norm is not None:
                prev_reward = float(
                    controller._episode_transitions[-1]["reward"]
                    if controller._episode_transitions
                    else 0.0
                )
                norm_reward = reward_normalizer.normalize(
                    prev_reward,
                )
                if action_mode == "continuous":
                    store_action = prev_continuous_action
                else:
                    store_action = prev_action
                trainer.buffer.add(
                    state=prev_state_norm,
                    action=store_action,
                    reward=norm_reward,
                    next_state=state_norm,
                    done=False,
                )

            # SAC action
            if action_mode == "continuous":
                actor_active = (ep >= actor_warmup_until)
                use_low_noise_rollout = ((not actor_active) and (current_level > 0))
                use_low_noise_rollout = False

                raw_action = trainer.get_action(
                    state,
                    eval_mode=use_low_noise_rollout,
                )

                # Actor already outputs unit direction now.
                executed_action_body = np.array(raw_action, dtype=np.float32).copy()
                executed_action_body[:3] = np.clip(executed_action_body[:3], -1.0, 1.0)
                executed_action_body[3] = float(np.clip(executed_action_body[3], 0.0, 1.0))

                # Execute in env (world frame)
                world_action = env._body_to_world_action(executed_action_body)
                sensor_data = env._step_action(world_action)

                # For controller tracking, map EXECUTED action to nearest discrete
                action_idx = _continuous_to_discrete(
                    executed_action_body, controller.action_space,
                )
            else:
                state_t = torch.FloatTensor(
                    state_norm.astype(np.float32),
                ).unsqueeze(0)
                with torch.no_grad():
                    action, _, _ = trainer.actor.sample(state_t)
                action_idx = int(action[0].item())

                # Execute discrete action
                sensor_data = env.step_discrete(
                    action_idx, controller.action_space,
                )

            # Controller tracks for reward/termination
            controller.update_only(
                np.array(sensor_data["position"]),
                sensor_data, action_idx,
                "sac", "sac_training",
            )

            prev_state_norm = state_norm.copy()
            prev_action = action_idx
            if action_mode == "continuous":
                prev_continuous_action = executed_action_body.copy()
            ep_steps = step + 1

            # SAC update
            steps_since_update += 1
            if (
                steps_since_update >= update_every
                and trainer.buffer.online_size >= trainer.batch_size
            ):
                actor_active = (ep >= actor_warmup_until)
                trainer.update_step(
                    use_cql=use_cql,
                    cql_alpha=cql_alpha,
                    actor_warmup=(
                        0 if actor_active else 999999
                    ),
                    online_ratio=0.5,
                    bc_ratio=0.2,
                    elite_ratio=0.3,
                )
                steps_since_update = 0

            # Termination
            done, termination = (
                controller._check_termination(sensor_data)
            )
            if done:
                break

        # ── Force timeout if step loop exhausted without done ──
        if not done:
            termination = "timeout"
            
        # ── Terminal transition ──
        if prev_state_norm is not None:
            terminal_state = controller._compute_state(
                sensor_data,
            )
            terminal_norm = trainer.normalize_state(
                terminal_state,
            )
            terminal_reward = float(
                controller._episode_transitions[-1]["reward"]
                if controller._episode_transitions
                else 0.0
            )
            norm_terminal_reward = reward_normalizer.normalize(
                terminal_reward,
            )
            if action_mode == "continuous":
                store_action = prev_continuous_action
            else:
                store_action = prev_action
            trainer.buffer.add(
                state=prev_state_norm,
                action=store_action,
                reward=norm_terminal_reward,
                next_state=terminal_norm,
                done=True,
            )

        # ── Result ──
        success = (termination == "goal_reached")
        if success:
            total_goals += 1
            level_goals[current_level] = (
                level_goals.get(current_level, 0) + 1
            )
        level_episodes[current_level] = (
            level_episodes.get(current_level, 0) + 1
        )

        # ── Elite from successful episodes ──
        if success and controller._episode_transitions:
            transitions = controller._episode_transitions
            n_tr = len(transitions)
            for i, tr in enumerate(transitions):
                tr_state = trainer.normalize_state(
                    np.array(tr["state"], dtype=np.float32),
                )
                tr_reward = reward_normalizer.normalize(
                    float(tr["reward"]),
                )
                if i + 1 < n_tr:
                    tr_next = trainer.normalize_state(
                        np.array(
                            transitions[i + 1]["state"],
                            dtype=np.float32,
                        ),
                    )
                    tr_done = False
                else:
                    tr_next = terminal_norm
                    tr_done = True

                if action_mode == "continuous":
                    elite_action = controller.action_space.to_continuous(
                        int(tr["action"]),
                    ).astype(np.float32)
                    d = elite_action[:3]
                    n = np.linalg.norm(d)
                    if n > 1e-6:
                        elite_action[:3] = d / n
                else:
                    elite_action = int(tr["action"])

                trainer.buffer.add_elite(
                    state=tr_state,
                    action=elite_action,
                    reward=tr_reward,
                    next_state=tr_next,
                    done=tr_done,
                )

        rolling.append(1 if success else 0)
        sr = sum(rolling) / len(rolling)
        ep_reward = controller._episode_reward
        final_dist = float(sensor_data["distance_to_goal"])

        # ── Episode log ──
        buf_stats = trainer.buffer.get_stats()
        ep_log = {
            "episode": ep,
            "level": current_level,
            "level_name": level_name,
            "success": success,
            "termination": termination,
            "steps": ep_steps,
            "reward": round(ep_reward, 2),
            "start_distance": round(start_dist, 4),
            "final_distance": round(final_dist, 4),
            "alpha": round(trainer.alpha, 4),
            "bc_lambda": round(trainer.bc_lambda, 4),
            "buffer_online": buf_stats["online_size"],
            "buffer_bc": buf_stats["bc_size"],
            "buffer_elite": buf_stats["elite_size"],
            "total_updates": trainer.total_updates,
            "actor_active": ep >= actor_warmup_until,
            "reward_norm_mean": round(
                reward_normalizer.mean, 2,
            ),
            "reward_norm_std": round(
                np.sqrt(max(reward_normalizer.var, 0)), 2,
            ),
        }
        stage_logs.append(ep_log)

        # ── Print ──
        if ep % print_every == 0:
            elapsed = time.time() - t_start
            lvl_ep = level_episodes.get(current_level, 0)
            lvl_goals = level_goals.get(current_level, 0)
            warmup_tag = (
                " [WARMUP]" if ep < actor_warmup_until else ""
            )
            print(
                f"[SAC L{current_level}:{level_name}] "
                f"Ep {ep:4d}/{total_episodes} "
                f"{'✅' if success else '❌'} "
                f"{termination:15s} | "
                f"dist: {start_dist:.1f}"
                f"→{final_dist:.2f}m | "
                f"steps={ep_steps:5d} "
                f"reward={ep_reward:+7.1f} | "
                f"SR50={sr:.0%} "
                f"lvl={lvl_goals}/{lvl_ep} | "
                f"α={trainer.alpha:.3f} "
                f"bc={trainer.bc_lambda:.3f} "
                f"buf={buf_stats['online_size']}"
                f"+{buf_stats['bc_size']}bc"
                f"+{buf_stats['elite_size']}el | "
                f"r_norm="
                f"{reward_normalizer.get_stats()['mean']:+.1f}"
                f"±{reward_normalizer.get_stats()['std']:.1f}"
                f"{warmup_tag} | "
                f"{elapsed:.0f}s"
            )

        # ── Periodic eval ──
        if (
            ep % eval_every == 0
            and ep >= actor_warmup_until
        ):
            eval_sr = _eval_sac_quick(
                config, trainer,
                num_episodes=eval_episodes,
                eval_stage=current_stage,
            )
            eval_entry = {
                "episode": ep,
                "level": current_level,
                "level_name": level_name,
                "eval_sr": round(eval_sr, 4),
                "best_sr": round(best_eval_sr, 4),
                "alpha": round(trainer.alpha, 4),
                "bc_lambda": round(trainer.bc_lambda, 4),
            }
            all_eval_log.append(eval_entry)

            logger.info(
                "SAC eval at ep %d (L%d:%s): SR=%.1f%% "
                "(best=%.1f%%)",
                ep, current_level, level_name,
                eval_sr * 100, best_eval_sr * 100,
            )

            if eval_sr > best_eval_sr:
                best_eval_sr = eval_sr
                best_state_dict = {
                    k: v.clone()
                    for k, v
                    in trainer.actor.state_dict().items()
                }
                best_critic_dict = {
                    k: v.clone()
                    for k, v
                    in trainer.critic.state_dict().items()
                }
                best_critic_target_dict = {
                    k: v.clone()
                    for k, v
                    in trainer.critic_target.state_dict().items()
                }
                best_extra = {
                    "total_updates": trainer.total_updates,
                    "bc_lambda": trainer.bc_lambda,
                    "log_alpha": (
                        trainer.log_alpha.detach().clone()
                    ),
                    "eval_sr": eval_sr,
                    "episode": ep,
                    "level": current_level,
                }
                trainer.save(str(sac_save_dir / "best"))
                logger.info(
                    "New best SAC: SR=%.1f%% at L%d:%s",
                    eval_sr * 100, current_level, level_name,
                )
                # Flush logs after eval
                _flush_logs()

        # ── Periodic save ──
        if ep % save_every == 0:
            trainer.save(str(sac_save_dir / "latest"))
            # Flush logs
            _flush_logs()

        # ══════════════════════════════════════════════
        # Curriculum promotion
        # ══════════════════════════════════════════════
        promote_window_buf.append(success)
        if len(promote_window_buf) > promote_window:
            promote_window_buf.pop(0)

        if (
            len(promote_window_buf) == promote_window
            and current_level < len(curriculum_levels) - 1
        ):
            rate = (
                sum(promote_window_buf) / promote_window
            )
            if rate >= promote_threshold:
                current_level += 1
                promote_window_buf = []

                # ─────────────────────────────────────────────
                # Surface-like promote reset:
                #  - hard reset bc_lambda to bc_lambda_on_promote
                #  - recompute bc decay for remaining actor-updates
                # ─────────────────────────────────────────────

                # Fix 1: BC lambda HARD reset (not max)
                trainer.bc_lambda_init = bc_lambda_on_promote
                trainer.bc_lambda = trainer.bc_lambda_init

                # Fix 2: Actor warmup for new level (episodes)
                actor_warmup_until = ep + actor_warmup_per_level

                # Fix 3: BC decay recalculate (in actor-updates, not episodes)
                remaining_eps = total_episodes - ep
                active_eps = max(remaining_eps - actor_warmup_per_level, 1)

                # estimate env-steps and update-steps per episode
                est_steps_per_ep = int(sac_max_steps * 0.8)
                est_updates_per_ep = max(est_steps_per_ep // update_every, 1)

                # actor updates happen every actor_update_every updates
                est_actor_updates_remaining = max(
                    (active_eps * est_updates_per_ep) // max(actor_update_every, 1),
                    1,
                )

                trainer.setup_bc_decay(est_actor_updates_remaining)

                # Save per-level best for diagnostics
                if best_state_dict is not None:
                    prev_level = current_level - 1
                    trainer.save(
                        str(sac_save_dir / f"best_L{prev_level}")
                    )
                    logger.info(
                        "Saved best L%d model (SR=%.1f%%)",
                        prev_level, best_eval_sr * 100,
                    )

                # FIX: Reset best tracking for new level
                # so that best model is always from highest level
                best_eval_sr = 0.0
                best_state_dict = None
                best_critic_dict = None
                best_critic_target_dict = None
                best_extra = None

                new_level = curriculum_levels[current_level]
                logger.info(
                    f"🎓 SAC promoted to L{current_level}:{new_level.get('name', '')} at ep {ep} "
                    f"(rate={rate:.3f}, bc→{trainer.bc_lambda:.3f}, "
                    f"actor_warmup_until={actor_warmup_until}, "
                    f"bc_decay for {remaining_eps} remaining eps, "
                    f"best_reset=0.0%)"
                )
                # Flush logs
                _flush_logs()

    # ══════════════════════════════════════════════════
    # Restore best model
    # ══════════════════════════════════════════════════
    if best_state_dict is not None:
        trainer.actor.load_state_dict(best_state_dict)
        trainer.critic.load_state_dict(best_critic_dict)
        trainer.critic_target.load_state_dict(
            best_critic_target_dict,
        )
        trainer.total_updates = best_extra["total_updates"]
        trainer.bc_lambda = best_extra["bc_lambda"]
        trainer.log_alpha = torch.tensor(
            best_extra["log_alpha"].item(),
            requires_grad=True,
        )
        logger.info(
            "Restored best SAC (SR=%.1f%% at L%d ep %d)",
            best_extra["eval_sr"] * 100,
            best_extra["level"],
            best_extra["episode"],
        )
    else:
        # No eval on final level — use latest model as-is
        logger.info(
            "No best checkpoint on final level L%d — "
            "keeping last model",
            current_level,
        )

    # ══════════════════════════════════════════════════
    # Final save
    # ══════════════════════════════════════════════════
    trainer.save(str(sac_save_dir / "final"))
    trainer.save(str(sac_save_dir / "latest"))

    env.close()

    total_time = time.time() - t_start

    # ══════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("SAC TRAINING COMPLETE")
    print(f"{'='*70}")
    print(
        f"{'Level':<15s} {'Episodes':>10s} {'Goals':>8s} "
        f"{'SR':>6s}"
    )
    print("─" * 45)
    for lvl_idx in sorted(level_episodes.keys()):
        lvl_ep = level_episodes[lvl_idx]
        lvl_g = level_goals.get(lvl_idx, 0)
        lvl_sr = lvl_g / max(lvl_ep, 1)
        lvl_name = curriculum_levels[lvl_idx].get(
            "name", f"L{lvl_idx}",
        )
        print(
            f"L{lvl_idx}:{lvl_name:<12s} "
            f"{lvl_ep:>10d} "
            f"{lvl_g:>8d} "
            f"{lvl_sr:>5.0%}"
        )
    print("─" * 45)
    print(
        f"Total: {total_episodes} episodes, "
        f"{total_goals} goals, "
        f"final level L{current_level}, "
        f"{total_time:.0f}s"
    )
    print(f"Best eval SR: {best_eval_sr:.1%}")
    if best_extra:
        print(
            f"Best model: ep {best_extra['episode']} "
            f"at L{best_extra['level']}"
        )
    print(f"Model: {sac_save_dir}/")

    # ══════════════════════════════════════════════════
    # Save logs
    # ══════════════════════════════════════════════════
    with (sac_log_dir / "episode_log.json").open("w") as f:
        json.dump(stage_logs, f, indent=2, cls=NumpyEncoder)

    with (sac_log_dir / "all_eval_log.json").open("w") as f:
        json.dump(all_eval_log, f, indent=2, cls=NumpyEncoder)

    training_summary = {
        "total_episodes": total_episodes,
        "total_goals": total_goals,
        "total_time": round(total_time, 1),
        "final_level": current_level,
        "best_eval_sr": round(best_eval_sr, 4),
        "best_eval_episode": (
            best_extra["episode"] if best_extra else None
        ),
        "best_eval_level": (
            best_extra["level"] if best_extra else None
        ),
        "final_stats": trainer.get_stats(),
        "reward_normalizer": reward_normalizer.get_stats(),
        "per_level": {
            f"L{idx}": {
                "name": curriculum_levels[idx].get("name", ""),
                "episodes": level_episodes.get(idx, 0),
                "goals": level_goals.get(idx, 0),
                "success_rate": round(
                    level_goals.get(idx, 0)
                    / max(level_episodes.get(idx, 1), 1),
                    3,
                ),
            }
            for idx in sorted(level_episodes.keys())
        },
    }
    with (sac_log_dir / "training_summary.json").open("w") as f:
        json.dump(
            training_summary, f, indent=2, cls=NumpyEncoder,
        )

    logger.info(
        "SAC complete: %d episodes, L%d, "
        "best_eval=%.1f%%, %.0fs",
        total_episodes, current_level,
        best_eval_sr * 100, total_time,
    )

    return trainer


def _eval_sac_quick(
    config: dict,
    sac_trainer,
    num_episodes: int = 50,
    seed: int = 9999,
    eval_stage: dict = None,
) -> float:
    """Quick SAC evaluation. Returns success rate."""
    from drone.drone_controller_vel import DroneControllerVel

    rl_cfg = config["rl_config"]
    max_steps = rl_cfg["max_steps_per_goal"]
    sac_max_steps = config.get("sac_training", {}).get(
        "max_steps_per_episode", 4000,
    )

    env = PyBulletDroneEnv(
        render=False,
        flight_dome_size=config["flight_dome_size"],
        max_steps=max_steps,
        goal_reach_distance=rl_cfg["goal_reach_distance"],
        initial_altitude=config["initial_altitude"],
        ctrl_freq=config["ctrl_freq"],
        pyb_freq=config["pyb_freq"],
    )

    controller = DroneControllerVel(
        agent_id="sac_eval",
        config={**rl_cfg, "mode": "eval"},
    )

    if eval_stage is None:
        eval_stage = {
            "name": "sac_eval",
            "min_dist": 4.0,
            "max_dist": 8.0,
            "min_altitude": 0.3,
            "max_altitude": 4.0,
            "obstacles": True,
            "num_obstacles": 3,
            "trap_ratio": 0.1,
        }

    np.random.seed(seed)
    successes = 0

    for ep in range(num_episodes):
        sensor_data = env.reset()
        pos = np.array(sensor_data["position"])

        goal_pose = generate_goal(
            eval_stage, ep, pos, env._dome_size, seed,
        )
        obstacles = generate_obstacles(
            eval_stage, ep, pos, goal_pose[:3], seed,
        )
        env.set_goal(goal_pose)
        env.spawn_obstacles(obstacles)

        sensor_data = env.get_sensor_data()
        controller.set_new_goal(goal_pose, pos)

        for step in range(sac_max_steps):
            # 1. Compute state
            state = controller._compute_state(sensor_data)

            # 2. Get action & execute
            if sac_trainer.action_mode == "continuous":
                raw_action = sac_trainer.get_action(
                    state, eval_mode=True,
                )
                continuous_action = np.array(raw_action, dtype=np.float32).copy()
                continuous_action[:3] = np.clip(continuous_action[:3], -1.0, 1.0)
                continuous_action[3] = float(np.clip(continuous_action[3], 0.0, 1.0))

                world_action = env._body_to_world_action(continuous_action)
                sensor_data = env._step_action(world_action)

                action_idx = _continuous_to_discrete(
                    continuous_action, controller.action_space
                )
            else:
                action_idx = sac_trainer.get_action(
                    state, eval_mode=True,
                )
                sensor_data = env.step_discrete(
                    action_idx, controller.action_space,
                )

            # 3. Update controller state
            controller.update_only(
                np.array(sensor_data["position"]),
                sensor_data, action_idx,
                "sac", "sac_eval",
            )

            # 4. Check termination
            done, termination = (
                controller._check_termination(sensor_data)
            )
            if done:
                if termination == "goal_reached":
                    successes += 1
                break

    env.close()
    return successes / max(num_episodes, 1)


def eval_sac(config: dict):
    """Standalone SAC evaluation."""
    from drone.drone_sac_trainer import DroneSACTrainer

    log_cfg = config.get("logging", {})
    checkpoint_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    )
    sac_cfg = config.get("sac_training", {})

    # Find SAC model
    sac_dir = None
    for subdir in ["best", "final", "latest"]:
        candidate = checkpoint_dir / "sac_trained" / subdir
        if (candidate / "drone_sac_actor.pt").exists():
            sac_dir = str(candidate)
            break

    if sac_dir is None:
        logger.error("No SAC model found")
        return

    trainer = DroneSACTrainer.load(sac_dir)
    logger.info("Loaded SAC from %s", sac_dir)

    all_results = {}

    eval_stages = config.get("eval_stages", [])
    eval_seeds = config.get("eval_seeds", [44])

    for stage_idx, stage in enumerate(eval_stages):
        # Resolve level reference
        level_ref = stage.get("level")
        if level_ref:
            level_cfg = resolve_level(config, level_ref)
            stage = {**level_cfg, **stage}

        stage_name = stage["name"]
        episodes = stage.get("episodes", 100)

        sr = _eval_sac_quick(
            config, trainer, num_episodes=episodes, seed=eval_seeds[0], eval_stage=stage
        )

        all_results[stage_name] = {
            "stage_name": stage_name,
            "success_rate": round(sr, 2),
            "episodes": episodes,
            "model_dir": sac_dir,
        }

        logger.info(f"\n{'='*50}")
        logger.info("SAC EVALUATION")
        logger.info(all_results[stage_name])
        logger.info(f"\n{'='*50}")

    log_dir = Path(log_cfg.get("output_dir", "results/drone_vel"))
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "sac_eval_results.json").open("w") as f:
        json.dump(all_results, f, indent=2, cls=NumpyEncoder)

# ═══════════════════════════════════════════════════════
# Adaptive for Drones
# ═══════════════════════════════════════════════════════
# ── Helpers ──
def resolve_level(config: dict, level_ref) -> dict:
    """Resolve level reference to full level config.

    Args:
        config: Full experiment config.
        level_ref: Either a level name string ("L0")
            or a full dict with parameters.

    Returns:
        Dict with all level parameters.
    """
    if isinstance(level_ref, dict):
        # Already a full config — check if has 'level' reference
        if "level" in level_ref:
            base = _find_level_by_name(
                config, level_ref["level"],
            )
            # Merge: explicit params override level defaults
            return {**base, **level_ref}
        return level_ref

    # String reference
    return _find_level_by_name(config, level_ref)


def _find_level_by_name(config: dict, name: str) -> dict:
    """Find curriculum level by name."""
    levels = config.get("curriculum_levels", [])
    for level in levels:
        if level.get("name") == name:
            return dict(level)
    raise ValueError(
        f"Curriculum level '{name}' not found. "
        f"Available: {[l.get('name') for l in levels]}"
    )


def get_curriculum_levels(config: dict) -> list[dict]:
    """Get all curriculum levels resolved."""
    return [
        dict(level)
        for level in config.get("curriculum_levels", [])
    ]

def _init_sac_normalization(sac_trainer, controller):
    """Initialize SAC state normalization from Q-store points."""
    all_states = []
    for store in [controller.q_store_go, controller.q_store_avoid]:
        for point in store.points.values():
            all_states.append(point.raw_state)

    if len(all_states) < 100:
        logger.warning(
            "Not enough Q-store points for SAC normalization "
            "(%d), using identity",
            len(all_states),
        )
        return

    states = np.array(all_states, dtype=np.float32)
    sac_trainer.state_mean = states.mean(axis=0)
    sac_trainer.state_std = np.maximum(
        states.std(axis=0), 1e-4,
    )
    logger.info(
        "SAC normalization from %d Q-store points",
        len(all_states),
    )

def _count_sources(logs: list[dict]) -> dict:
    """Count dominant sources in recent episodes."""
    from collections import Counter
    counts = Counter(
        l.get("dominant_source", "unknown") for l in logs
    )
    total = max(sum(counts.values()), 1)
    return {
        k: {"count": v, "rate": round(v / total, 3)}
        for k, v in counts.most_common()
    }


def _count_results(logs: list[dict]) -> dict:
    """Count results in recent episodes."""
    from collections import Counter
    counts = Counter(
        l.get("result", "unknown") for l in logs
    )
    total = max(sum(counts.values()), 1)
    return {
        k: {"count": v, "rate": round(v / total, 3)}
        for k, v in counts.most_common()
    }


# ── Episode runner ──

SOURCE_MAP = {
    "forced_heuristic": "heuristic",
    "calibration_sac": "sac",
    "q_NOT_reliable_sac_proven": "sac",
    "q_NOT_reliable_heuristic_default": "heuristic",
    "blend_agree": "blend",
    "q_reliable_disagree": "q_store",
    "q_reliable": "q_store",
}


def run_adaptive_episode(
    env: PyBulletDroneEnv,
    controller: DroneControllerVel,
    manager: BaseAdaptiveManager,
    adapter: DroneEnvAdapter,
    stage: dict,
    episode_idx: int,
    base_seed: int,
    adaptive_level: int = 0,
    max_steps: int = 6000,
) -> dict:
    """Run single adaptive episode.

    Arbitrator decides action source (Q-store / SAC / heuristic).
    """

    sensor_data = env.reset()
    pos = np.array(sensor_data["position"])

    # Goal & obstacles
    trap = is_trap_episode(stage, episode_idx, base_seed)
    trap_name = ""

    if trap:
        goal_pose, obstacles, trap_name = generate_trap(
            episode_idx, pos, base_seed,
        )
    else:
        goal_pose = generate_goal(
            stage, episode_idx, pos,
            env._dome_size, base_seed,
        )
        obstacles = generate_obstacles(
            stage, episode_idx, pos,
            goal_pose[:3], base_seed,
        )

    env.set_goal(goal_pose)
    env.spawn_obstacles(obstacles)

    sensor_data = env.get_sensor_data()
    start_pos = pos.copy()
    start_dist = float(sensor_data["distance_to_goal"])

    controller.set_new_goal(goal_pose, start_pos)
    manager.arbitrator.start_episode(level=adaptive_level)

    prev_counts = dict(controller._termination_counts)

    # Per-step tracking
    ep_sources: list[str] = []
    ep_q_confidences: list[float] = []
    ep_actions: list[int] = []

    episode_log = {
        "episode": episode_idx,
        "stage": stage["name"],
        "level": adaptive_level,
        "start_distance": round(start_dist, 4),
        "num_obstacles": len(obstacles),
        "is_trap": trap,
        "trap_name": trap_name,
        "result": None,
        "total_steps": 0,
        "reward": 0.0,
    }

    # Step loop
    for step in range(max_steps):
        state = controller._compute_state(sensor_data)
        pose = np.array(sensor_data["position"])

        # ── Action selection ──
        action_idx, source_reason, q_values, confidence_info = (
            manager.get_action(state, pose, sensor_data)
        )
        reason_name = (
            source_reason.split("(")[0]
            if "(" in source_reason
            else source_reason
        )
        source_key = SOURCE_MAP.get(reason_name, "heuristic")

        ep_sources.append(source_key)
        ep_actions.append(int(action_idx))

        if confidence_info is not None:
            ep_q_confidences.append(
                float(confidence_info.get("overall", 0.0))
            )

        # ── Execute action ──
        sensor_data = env.step_discrete(
            action_idx, controller.action_space,
        )

        # ── Q-store learns ──
        reward, done, debug = controller.update_only(
            np.array(sensor_data["position"]),
            sensor_data, action_idx,
            source_key, source_reason,
        )

        episode_log["total_steps"] = step + 1

        if done:
            break

    # ── Determine result ──
    current_counts = dict(controller._termination_counts)
    for term_type in (
        "goal_reached", "collision",
        "out_of_bounds", "timeout",
    ):
        if current_counts.get(term_type, 0) > prev_counts.get(
            term_type, 0
        ):
            episode_log["result"] = term_type
            break

    if episode_log["result"] is None:
        episode_log["result"] = "timeout"
        episode_log["total_steps"] = max_steps

    # ── Episode stats ──
    final_dist = float(sensor_data["distance_to_goal"])
    episode_log["final_distance"] = round(final_dist, 4)
    episode_log["reward"] = round(controller._episode_reward, 2)
    episode_log["epsilon"] = round(controller.epsilon, 4)
    episode_log["mode"] = manager.mode

    from collections import Counter
    source_counter = Counter(ep_sources)
    total_steps_src = max(sum(source_counter.values()), 1)
    episode_log["dominant_source"] = (
        source_counter.most_common(1)[0][0]
        if ep_sources else "heuristic"
    )
    episode_log["source_distribution"] = {
        k: round(v / total_steps_src, 3)
        for k, v in source_counter.most_common()
    }
    episode_log["q_confidence_mean"] = round(
        float(np.mean(ep_q_confidences))
        if ep_q_confidences else 0.0, 4,
    )
    episode_log["q_confidence_min"] = round(
        float(np.min(ep_q_confidences))
        if ep_q_confidences else 0.0, 4,
    )
    episode_log["q_confidence_max"] = round(
        float(np.max(ep_q_confidences))
        if ep_q_confidences else 0.0, 4,
    )

    action_counter = Counter(ep_actions)
    total_actions = max(sum(action_counter.values()), 1)
    episode_log["action_distribution"] = {
        adapter.get_action_name(k): {
            "count": v,
            "rate": round(v / total_actions, 3),
        }
        for k, v in action_counter.most_common(5)
    }

    # Notify manager & arbitrator
    transitions = controller._episode_transitions.copy()
    success = episode_log["result"] == "goal_reached"
    manager.on_episode_complete(
        success=success, transitions=transitions,
    )
    manager.arbitrator.on_episode_end(success)

    return episode_log

# ── Stage runner ──

def run_adaptive_stage(
    config: dict,
    stage: dict,
    stage_idx: int,
    controller: DroneControllerVel | None,
    output_dir: Path,
    log_dir: Path,
) -> DroneControllerVel:
    """Run one adaptive stage for drone.

    Key differences from training:
    - Loads pre-trained model
    - Arbitrator decides Q-store vs heuristic per step
    - Q-store continues learning online
    - Curriculum with level promotion
    - Periodic snapshots with full arbitrator stats
    """
    stage_name = stage["name"]
    episodes = stage["episodes"]
    max_steps = config["rl_config"]["max_steps_per_goal"]
    seed = config.get("adapt_seed", config["seed"] + 200) + stage_idx * 10000

    logger.info(
        "\n%s\nADAPTIVE STAGE %d: %s (%d episodes)\n%s",
        "=" * 60, stage_idx, stage_name, episodes, "=" * 60,
    )

    np.random.seed(seed)

    # ══════════════════════════════════════════════════
    # Controller config
    # ══════════════════════════════════════════════════
    ctrl_cfg = build_controller_config(config, stage)
    ctrl_cfg["mode"] = "adaptive"
    ctrl_cfg["warmup_episodes"] = 0

    # ══════════════════════════════════════════════════
    # Load controller
    # ══════════════════════════════════════════════════
    if stage.get("load_mode") == "auto" and controller is not None:
        controller.config.update(ctrl_cfg)
        controller.mode = "adaptive"
        logger.info("Continuing from previous adaptive stage")
    else:
        candidates = []
        load_from = stage.get("load_from")
        if load_from:
            candidates.append(Path(load_from))

        train_ckpt_dir = Path(config.get("logging", {}).get(
            "checkpoint_dir", "checkpoints/drone_vel"
        ))
        candidates.extend([
            output_dir / "latest",
            train_ckpt_dir / "final",
            train_ckpt_dir / "latest",
        ])

        loaded = False
        for ckpt in candidates:
            if ckpt.exists() and (ckpt / "config.json").exists():
                controller = DroneControllerVel.load(
                    str(ckpt), agent_id="drone_0",
                    config=ctrl_cfg,
                )
                controller.mode = "adaptive"
                logger.info("Loaded checkpoint from %s", ckpt)
                loaded = True
                break

        if not loaded:
            logger.warning(
                "No pre-trained model found! "
                "Creating fresh controller (not recommended)."
            )
            controller = DroneControllerVel(
                agent_id="drone_0", config=ctrl_cfg,
            )

    # ══════════════════════════════════════════════════
    # Normalization: unfreeze for adaptive
    # ══════════════════════════════════════════════════
    if stage.get("unfreeze_normalization", True):
        for store in [
            controller.q_store_go,
            controller.q_store_avoid,
        ]:
            store._norm_frozen = False
            store._freeze_done = False
            store._state_buffer.clear()
            logger.info(
                "Unfroze normalization for %s "
                "(buffer=%d, warmup=%d)",
                store.name,
                len(store._state_buffer),
                store.norm_warmup_steps,
            )

    # ══════════════════════════════════════════════════
    # Environment
    # ══════════════════════════════════════════════════
    env = PyBulletDroneEnv(
        render=config.get("render", False),
        flight_dome_size=config["flight_dome_size"],
        max_steps=max_steps,
        goal_reach_distance=ctrl_cfg["goal_reach_distance"],
        initial_altitude=config["initial_altitude"],
        ctrl_freq=config["ctrl_freq"],
        pyb_freq=config["pyb_freq"],
    )

    # ══════════════════════════════════════════════════
    # SAC (auto-load for arbitrator, no online update)
    # ══════════════════════════════════════════════════
    sac_trainer = None

    sac_load_from = stage.get("sac_load_from", None)
    sac_candidates = []
    if sac_load_from:
        sac_candidates.append(Path(sac_load_from))

    # Auto-search for SAC model
    train_ckpt_dir = Path(config.get("logging", {}).get(
        "checkpoint_dir", "checkpoints/drone_vel",
    ))
    sac_candidates.extend([
        train_ckpt_dir / "sac_trained" / "best",
        train_ckpt_dir / "sac_trained" / "final",
        train_ckpt_dir / "sac_trained" / "latest",
        train_ckpt_dir / "sac_trained_sleep" / "final",
        train_ckpt_dir / "sac_trained_sleep" / "latest",
        output_dir / "latest" / "sac",
    ])

    # Check previous adaptive stage SAC
    if stage_idx > 0:
        prev_stages = config.get("adaptive_stages", [])
        if stage_idx <= len(prev_stages):
            prev_name = prev_stages[stage_idx - 1]["name"]
            sac_candidates.append(
                output_dir / prev_name / "sac",
            )

    for candidate in sac_candidates:
        if (candidate / "drone_sac_actor.pt").exists():
            from drone.drone_sac_trainer import DroneSACTrainer
            sac_trainer = DroneSACTrainer.load(str(candidate))
            logger.info("Loaded DroneSAC from %s", candidate)
            break

    if sac_trainer is not None:
        logger.info(
            "SAC available for arbitrator: "
            "updates=%d, alpha=%.3f",
            sac_trainer.total_updates,
            sac_trainer.alpha,
        )
    else:
        logger.info(
            "No SAC model found — "
            "arbitrator uses Q-store + heuristic only",
        )

    # Adapter with SAC (if loaded)
    adapter = DroneEnvAdapter(
        controller=controller,
        sac_trainer=sac_trainer,
    )

    # Recreate arbitrator and manager with updated adapter
    arbitrator = BaseArbitrator(
        adapter=adapter,
        force_heuristic=False,
        temperature_override=config["rl_config"].get(
            "temperature_override", None,
        ),
    )
    arbitrator._warmup_running_stats()

    manager = BaseAdaptiveManager(
        adapter=adapter,
        arbitrator=arbitrator,
        config=ctrl_cfg,
        promote_threshold=stage.get("promote_threshold", 0.7),
        promote_window=stage.get("promote_window", 50),
    )

    # ══════════════════════════════════════════════════
    # Curriculum levels
    # ══════════════════════════════════════════════════
    # Resolve curriculum levels
    stage_levels = stage.get("curriculum_levels")
    if stage_levels:
        curriculum_levels = [
            resolve_level(config, l) for l in stage_levels
        ]
    else:
        curriculum_levels = get_curriculum_levels(config)

    # ══════════════════════════════════════════════════
    # Tracking state
    # ══════════════════════════════════════════════════
    log_cfg = config.get("logging", {})
    save_every = log_cfg.get("save_every", 100)
    snapshot_every = log_cfg.get("adaptive_snapshot_every", 50)

    recent_results = deque(maxlen=50)
    total_goals = 0
    t_start = time.time()
    stage_logs: list[dict] = []
    snapshot_log: list[dict] = []

    adaptive_level = 0
    promote_window_buf: list[bool] = []
    promote_threshold = stage.get("promote_threshold", 0.7)
    promote_window_size = stage.get("promote_window", 50)

    q_go_initial = controller.q_store_go.next_id
    q_avoid_initial = controller.q_store_avoid.next_id

    # Per-level episode tracking
    level_episode_counts: dict[int, int] = {}
    level_goal_counts: dict[int, int] = {}
    level_collision_counts: dict[int, int] = {}
    level_timeout_counts: dict[int, int] = {}

    stage_log_dir = log_dir / stage_name
    stage_log_dir.mkdir(parents=True, exist_ok=True)

    # ══════════════════════════════════════════════════
    # Sleep trails collection
    # ══════════════════════════════════════════════════
    collect_sleep = stage.get("collect_sleep_trails", True)
    sleep_success_trails: list[list[dict]] = []
    sleep_failure_trails: list[list[dict]] = []
    sleep_max_trail_len = max_steps // 2  # skip very long episodes
    sleep_failure_sample_rate = 0.1       # keep 10% of failures

    logger.info(
        "Adaptive stage '%s': %d episodes, %d curriculum levels, "
        "Q-store GO=%d AVOID=%d points, "
        "snapshot_every=%d, save_every=%d",
        stage_name, episodes, len(curriculum_levels),
        q_go_initial, q_avoid_initial,
        snapshot_every, save_every,
    )

    # ══════════════════════════════════════════════════
    # Main loop
    # ══════════════════════════════════════════════════
    for ep in range(1, episodes + 1):
        current_level_cfg = curriculum_levels[
            min(adaptive_level, len(curriculum_levels) - 1)
        ]
        merged_stage = {**stage, **current_level_cfg}

        episode_log = run_adaptive_episode(
            env=env,
            controller=controller,
            manager=manager,
            adapter=adapter,
            stage=merged_stage,
            episode_idx=ep,
            base_seed=seed,
            adaptive_level=adaptive_level,
            max_steps=max_steps,
        )

        # ── Collect sleep trails ──
        if collect_sleep:
            transitions = controller._episode_transitions
            if transitions and len(transitions) < sleep_max_trail_len:
                if is_success:
                    sleep_success_trails.append(
                        [dict(t) for t in transitions]
                    )
                elif np.random.random() < sleep_failure_sample_rate:
                    sleep_failure_trails.append(
                        [dict(t) for t in transitions]
                    )

        result = episode_log["result"]
        is_success = result == "goal_reached"
        if is_success:
            total_goals += 1
        recent_results.append(1 if is_success else 0)
        success_rate = sum(recent_results) / len(recent_results)

        stage_logs.append(episode_log)

        # ── Per-level tracking ──
        level_episode_counts[adaptive_level] = (
            level_episode_counts.get(adaptive_level, 0) + 1
        )
        if is_success:
            level_goal_counts[adaptive_level] = (
                level_goal_counts.get(adaptive_level, 0) + 1
            )
        elif result == "collision":
            level_collision_counts[adaptive_level] = (
                level_collision_counts.get(adaptive_level, 0) + 1
            )
        elif result in ("timeout", "out_of_bounds"):
            level_timeout_counts[adaptive_level] = (
                level_timeout_counts.get(adaptive_level, 0) + 1
            )

        # ── Console output ──
        elapsed = time.time() - t_start
        status = "✅" if is_success else "❌"
        trap_str = (
            f" 🪤{episode_log['trap_name']}"
            if episode_log.get("is_trap") else ""
        )
        src = episode_log.get("dominant_source", "?")
        q_conf = episode_log.get("q_confidence_mean", 0.0)

        print(
            f"[{stage_name}] "
            f"Ep {ep:4d}/{episodes} {status} "
            f"{result:15s}{trap_str} L{adaptive_level} | "
            f"dist: {episode_log['start_distance']:.1f}"
            f"→{episode_log['final_distance']:.2f}m | "
            f"steps: {episode_log['total_steps']:5d} | "
            f"reward: {episode_log['reward']:+7.1f} | "
            f"SR50={success_rate:.0%} | "
            f"src={src:10s} qconf={q_conf:.2f} "
            f"mode={manager.mode} | "
            f"Q={controller.q_store_go.next_id}+"
            f"{controller.q_store_avoid.next_id} | "
            f"{elapsed:.0f}s"
        )

        # ── Save checkpoint ──
        if ep % save_every == 0:
            controller.save(str(output_dir / "latest"))

        # ══════════════════════════════════════════════
        # Periodic snapshot
        # ══════════════════════════════════════════════
        if ep % snapshot_every == 0:
            arb_stats = manager.arbitrator.get_stats()
            mgr_stats = manager.get_stats()

            # Per-level summary
            per_level_summary = {}
            for lvl in sorted(level_episode_counts.keys()):
                lvl_ep = level_episode_counts.get(lvl, 0)
                lvl_goals = level_goal_counts.get(lvl, 0)
                lvl_col = level_collision_counts.get(lvl, 0)
                lvl_tout = level_timeout_counts.get(lvl, 0)
                per_level_summary[f"level_{lvl}"] = {
                    "episodes": lvl_ep,
                    "goals": lvl_goals,
                    "success_rate": round(
                        lvl_goals / max(lvl_ep, 1), 3
                    ),
                    "collisions": lvl_col,
                    "timeouts": lvl_tout,
                }

            snapshot = {
                "episode": ep,
                "stage": stage_name,
                "timestamp": round(time.time() - t_start, 1),

                # Overall progress
                "current_level": adaptive_level,
                "mode": manager.mode,
                "total_goals": total_goals,
                "total_episodes": ep,
                "overall_success_rate": round(
                    total_goals / max(ep, 1), 3
                ),
                "rolling_success_rate_50": round(success_rate, 3),

                # Q-store growth
                "q_store": {
                    "go_size": controller.q_store_go.next_id,
                    "avoid_size": controller.q_store_avoid.next_id,
                    "go_growth": (
                        controller.q_store_go.next_id - q_go_initial
                    ),
                    "avoid_growth": (
                        controller.q_store_avoid.next_id
                        - q_avoid_initial
                    ),
                },

                # Arbitrator: source selection stats
                "arbitrator": {
                    "q_store_rate": arb_stats["q_store_rate"],
                    "sac_rate": arb_stats["sac_rate"],
                    "blend_rate": arb_stats["blend_rate"],
                    "heuristic_rate": arb_stats["heuristic_rate"],
                    "q_confidence_mean": arb_stats["q_confidence_mean"],
                    "total_decisions": arb_stats["total_decisions"],
                },

                # Arbitrator: track records (success rates by source)
                "track_records": {
                    "q_success_rate": arb_stats["q_success_rate"],
                    "sac_success_rate": arb_stats["sac_success_rate"],
                    "heuristic_success_rate": arb_stats[
                        "heuristic_success_rate"
                    ],
                    "blend_success_rate": arb_stats[
                        "blend_success_rate"
                    ],
                },

                # Per-level from arbitrator
                "per_level_arbitrator": arb_stats.get(
                    "per_level_track_record", {}
                ),

                # Per-level from episode tracking
                "per_level_results": per_level_summary,

                # Recent episodes source distribution
                "recent_source_distribution": _count_sources(
                    stage_logs[-snapshot_every:]
                ),
                "recent_results": _count_results(
                    stage_logs[-snapshot_every:]
                ),

                # Recent Q confidence trend
                "recent_q_confidence": {
                    "mean": round(float(np.mean([
                        l.get("q_confidence_mean", 0)
                        for l in stage_logs[-snapshot_every:]
                    ])), 4),
                    "min": round(float(np.min([
                        l.get("q_confidence_min", 0)
                        for l in stage_logs[-snapshot_every:]
                    ])), 4),
                    "max": round(float(np.max([
                        l.get("q_confidence_max", 0)
                        for l in stage_logs[-snapshot_every:]
                    ])), 4),
                },

                # Manager state
                "manager": {
                    "mode": mgr_stats["mode"],
                    "success_rate": mgr_stats["success_rate"],
                    "total_episodes": mgr_stats["total_episodes"],
                },
            }

            # SAC stats in snapshot
            if sac_trainer is not None:
                snapshot["sac"] = sac_trainer.get_stats()

            snapshot_log.append(snapshot)

            # Save to file
            snap_path = (
                stage_log_dir
                / f"snapshot_ep_{ep:05d}.json"
            )
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            with snap_path.open("w") as f:
                json.dump(snapshot, f, indent=2, cls=NumpyEncoder)

            logger.info(
                "Snapshot ep %d: SR=%.1f%% mode=%s "
                "q_rate=%.1f%% h_rate=%.1f%% "
                "q_sr=%.1f%% h_sr=%.1f%% "
                "Q=+%d+%d qconf=%.2f",
                ep,
                success_rate * 100,
                manager.mode,
                arb_stats["q_store_rate"] * 100,
                arb_stats["heuristic_rate"] * 100,
                arb_stats["q_success_rate"] * 100,
                arb_stats["heuristic_success_rate"] * 100,
                controller.q_store_go.next_id - q_go_initial,
                controller.q_store_avoid.next_id - q_avoid_initial,
                arb_stats["q_confidence_mean"],
            )

        # ══════════════════════════════════════════════
        # Curriculum promotion
        # ══════════════════════════════════════════════
        promote_window_buf.append(is_success)
        if len(promote_window_buf) > promote_window_size:
            promote_window_buf.pop(0)

        if (
            len(promote_window_buf) == promote_window_size
            and adaptive_level < len(curriculum_levels) - 1
        ):
            rate = sum(promote_window_buf) / promote_window_size
            if rate >= promote_threshold:
                adaptive_level += 1
                promote_window_buf = []
                logger.info(
                    "🎓 Promoted to level %d at ep %d "
                    "(rate=%.3f)",
                    adaptive_level, ep, rate,
                )

    # ══════════════════════════════════════════════════
    # Save stage results
    # ══════════════════════════════════════════════════
    stage_dir = output_dir / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    controller.save(str(stage_dir))

    # Full episode log
    with (stage_dir / "stage_log.json").open("w") as f:
        json.dump(stage_logs, f, indent=2, cls=NumpyEncoder)

    # Stage summary
    sr = total_goals / max(episodes, 1)
    collisions = sum(
        1 for l in stage_logs if l["result"] == "collision"
    )
    timeouts = sum(
        1 for l in stage_logs if l["result"] == "timeout"
    )
    oob = sum(
        1 for l in stage_logs if l["result"] == "out_of_bounds"
    )
    trap_episodes = sum(
        1 for l in stage_logs if l.get("is_trap")
    )
    trap_successes = sum(
        1 for l in stage_logs
        if l.get("is_trap") and l["result"] == "goal_reached"
    )
    avg_reward = (
        sum(l["reward"] for l in stage_logs) / max(episodes, 1)
    )
    avg_steps = (
        sum(l["total_steps"] for l in stage_logs)
        / max(episodes, 1)
    )

    # Source summary across entire stage
    all_source_dist = _count_sources(stage_logs)

    # Q confidence across entire stage
    all_q_conf = [
        l.get("q_confidence_mean", 0) for l in stage_logs
    ]

    arb_final = manager.arbitrator.get_stats()

    stage_summary = {
        "stage_name": stage_name,
        "stage_index": stage_idx,
        "episodes": episodes,
        "total_goals": total_goals,
        "success_rate": round(sr, 3),
        "collisions": collisions,
        "timeouts": timeouts,
        "out_of_bounds": oob,
        "trap_episodes": trap_episodes,
        "trap_successes": trap_successes,
        "trap_success_rate": round(
            trap_successes / max(trap_episodes, 1), 3
        ),
        "avg_reward": round(avg_reward, 1),
        "avg_steps": round(avg_steps, 1),
        "final_level": adaptive_level,
        "final_mode": manager.mode,
        "time_seconds": round(time.time() - t_start, 1),
        "sr_last_50": round(
            sum(recent_results) / max(len(recent_results), 1), 3
        ),

        # Q-store
        "q_store_go_points": controller.q_store_go.next_id,
        "q_store_avoid_points": controller.q_store_avoid.next_id,
        "q_store_go_growth": (
            controller.q_store_go.next_id - q_go_initial
        ),
        "q_store_avoid_growth": (
            controller.q_store_avoid.next_id - q_avoid_initial
        ),

        # Source selection
        "source_distribution": all_source_dist,
        "q_confidence_mean": round(
            float(np.mean(all_q_conf)) if all_q_conf else 0.0, 4
        ),
        "q_confidence_std": round(
            float(np.std(all_q_conf)) if all_q_conf else 0.0, 4
        ),

        # Arbitrator final state
        "arbitrator_final": arb_final,

        # Per-level results
        "per_level": {
            f"level_{lvl}": {
                "episodes": level_episode_counts.get(lvl, 0),
                "goals": level_goal_counts.get(lvl, 0),
                "success_rate": round(
                    level_goal_counts.get(lvl, 0)
                    / max(level_episode_counts.get(lvl, 1), 1),
                    3,
                ),
                "collisions": level_collision_counts.get(lvl, 0),
                "timeouts": level_timeout_counts.get(lvl, 0),
            }
            for lvl in sorted(level_episode_counts.keys())
        },

        # Snapshots summary
        "num_snapshots": len(snapshot_log),
    }

    with (stage_dir / "stage_summary.json").open("w") as f:
        json.dump(stage_summary, f, indent=2, cls=NumpyEncoder)

    # Save all snapshots in one file too
    with (stage_dir / "snapshots.json").open("w") as f:
        json.dump(snapshot_log, f, indent=2, cls=NumpyEncoder)

    # ── SAC save ──
    if sac_trainer is not None:
        Path(sac_save_dir).mkdir(parents=True, exist_ok=True)
        sac_trainer.save(sac_save_dir)
        logger.info(
            "DroneSAC saved: updates=%d alpha=%.3f buf=%d",
            sac_trainer.total_updates,
            sac_trainer.alpha,
            len(sac_trainer.buffer),
        )

    # В stage_summary добавить:
    if sac_trainer is not None:
        stage_summary["sac_stats"] = sac_trainer.get_stats()

    env.close()

    # ── Save sleep trails ──
    if collect_sleep and (sleep_success_trails or sleep_failure_trails):
        arb_stats = manager.arbitrator.get_stats()
        _save_sleep_trails(
            output_dir=output_dir,
            stage_name=stage_name,
            success_trails=sleep_success_trails,
            failure_trails=sleep_failure_trails,
            stage_logs=stage_logs,
            arbitrator_stats=arb_stats,
        )

    # ── Final print ──
    print(
        f"\n{'─'*70}\n"
        f"Adaptive stage '{stage_name}' complete:\n"
        f"  Goals: {total_goals}/{episodes} ({sr:.0%})\n"
        f"  Results: col={collisions} tout={timeouts} oob={oob}\n"
        f"  Traps: {trap_successes}/{trap_episodes}\n"
        f"  Level: {adaptive_level} | Mode: {manager.mode}\n"
        f"  Q-store: GO={controller.q_store_go.next_id} "
        f"(+{controller.q_store_go.next_id - q_go_initial}) "
        f"AVOID={controller.q_store_avoid.next_id} "
        f"(+{controller.q_store_avoid.next_id - q_avoid_initial})\n"
        f"  Sources: {all_source_dist}\n"
        f"  Q confidence: mean={stage_summary['q_confidence_mean']:.3f} "
        f"std={stage_summary['q_confidence_std']:.3f}\n"
        f"  Track records: "
        f"Q={arb_final['q_success_rate']:.0%} "
        f"H={arb_final['heuristic_success_rate']:.0%} "
        f"SAC={arb_final['sac_success_rate']:.0%} "
        f"Blend={arb_final['blend_success_rate']:.0%}\n"
        f"  Time: {time.time() - t_start:.0f}s\n"
        f"{'─'*70}\n"
    )

    return controller


# ── Top-level adaptive ──

def adaptive(config: dict):
    """Run all adaptive stages sequentially for drone."""
    log_cfg = config.get("logging", {})
    output_dir = Path(
        log_cfg.get(
            "adaptive_checkpoint_dir",
            log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
            + "_adaptive",
        )
    )
    log_dir = Path(
        log_cfg.get(
            "adaptive_output_dir",
            log_cfg.get("output_dir", "results/drone_vel")
            + "_adaptive",
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    stages = config.get("adaptive_stages", [])
    if not stages:
        logger.warning("No adaptive_stages in config, skipping.")
        return None

    controller = None
    t_total = time.time()
    all_stage_summaries = []

    for idx, stage in enumerate(stages):
        controller = run_adaptive_stage(
            config, stage, idx, controller, output_dir, log_dir,
        )

        # Load stage summary
        stage_dir = output_dir / stage["name"]
        summary_path = stage_dir / "stage_summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                all_stage_summaries.append(json.load(f))

    # Final save
    if controller:
        controller.save(str(output_dir / "final"))

    total_time = time.time() - t_total

    # ── Summary table ──
    print(f"\n{'='*70}")
    print("ADAPTIVE COMPLETE")
    print(f"{'='*70}")
    print(
        f"{'Stage':<20s} {'SR':>6s} {'Goals':>8s} "
        f"{'Col':>5s} {'Tout':>5s} {'Traps':>8s} "
        f"{'Lvl':>4s} {'Mode':<10s} {'Q_rate':>7s} "
        f"{'H_rate':>7s} {'Time':>6s}"
    )
    print("─" * 90)
    for ss in all_stage_summaries:
        arb = ss.get("arbitrator_final", {})
        print(
            f"{ss['stage_name']:<20s} "
            f"{ss['success_rate']:>5.0%} "
            f"{ss['total_goals']:>4d}/{ss['episodes']:<4d}"
            f"{ss['collisions']:>5d} "
            f"{ss['timeouts']:>5d} "
            f"{ss.get('trap_successes', 0):>3d}/"
            f"{ss.get('trap_episodes', 0):<4d} "
            f"L{ss['final_level']:>2d} "
            f"{ss.get('final_mode', '?'):<10s} "
            f"{arb.get('q_store_rate', 0):>6.0%} "
            f"{arb.get('heuristic_rate', 0):>6.0%} "
            f"{ss['time_seconds']:>5.0f}s"
        )
    print("─" * 90)
    print(f"Total time: {total_time:.0f}s")
    if controller:
        print(
            f"Q-store final: GO={controller.q_store_go.next_id}, "
            f"AVOID={controller.q_store_avoid.next_id} points"
        )
    print(f"Checkpoints: {output_dir}/")

    # Save overall summary
    adaptive_summary = {
        "total_time": round(total_time, 1),
        "stages": all_stage_summaries,
    }
    with (log_dir / "adaptive_summary.json").open("w") as f:
        json.dump(adaptive_summary, f, indent=2, cls=NumpyEncoder)

    return controller

# ═══════════════════════════════════════════════════════
# Sleep SAC consolidation
# ═══════════════════════════════════════════════════════

def sleep_sac(config: dict):
    """Sleep consolidation: offline SAC fine-tune or retrain
    from adaptive trails.

    Pipeline:
    1. Load sleep trails from adaptive stages
    2. Check conditions (SR, min trails)
    3. Decide mode: full_retrain or fine_tune
    4. Execute offline training
    5. Save updated SAC

    Modes:
    - full_retrain: export trails → BC train → SAC train
    - fine_tune: load existing SAC → offline SGD from trails
    """
    log_cfg = config.get("logging", {})
    checkpoint_dir = Path(
        log_cfg.get("checkpoint_dir", "checkpoints/drone_vel")
    )
    adaptive_ckpt_dir = Path(
        log_cfg.get(
            "adaptive_checkpoint_dir",
            str(checkpoint_dir) + "_adaptive",
        )
    )
    log_dir = Path(
        log_cfg.get(
            "adaptive_output_dir",
            log_cfg.get("output_dir", "results/drone_vel")
            + "_adaptive",
        )
    )

    sleep_cfg = config.get("sleep_config", {})
    success_threshold = sleep_cfg.get("success_threshold", 0.7)
    min_success_trails = sleep_cfg.get("min_success_trails", 50)
    mode = sleep_cfg.get("mode", "auto")

    logger.info("=" * 60)
    logger.info("Sleep SAC Consolidation")
    logger.info("=" * 60)

    # ══════════════════════════════════════════════════
    # 1. Load sleep trails
    # ══════════════════════════════════════════════════
    trails_data = _load_sleep_trails(adaptive_ckpt_dir, log_dir)

    if trails_data is None:
        logger.warning("Sleep skipped: no trails found")
        return None

    success_trails = trails_data["success_trails"]
    failure_trails = trails_data["failure_trails"]
    stats = trails_data["stats"]

    total_success = len(success_trails)
    total_failure = len(failure_trails)

    logger.info(
        "Sleep trails loaded: %d success, %d failure",
        total_success, total_failure,
    )

    # ══════════════════════════════════════════════════
    # 2. Check conditions
    # ══════════════════════════════════════════════════
    if total_success < min_success_trails:
        logger.info(
            "Sleep skipped: not enough success trails "
            "(%d < %d)",
            total_success, min_success_trails,
        )
        return None

    current_sr = stats.get("overall_success_rate", 0.0)
    sac_sr = stats.get("sac_success_rate", 0.0)

    logger.info(
        "Sleep conditions: overall_sr=%.3f, sac_sr=%.3f, "
        "threshold=%.3f, success_trails=%d",
        current_sr, sac_sr, success_threshold, total_success,
    )

    # ══════════════════════════════════════════════════
    # 3. Decide mode
    # ══════════════════════════════════════════════════
    sac_exists = _find_sac_model(
        checkpoint_dir, adaptive_ckpt_dir,
    ) is not None

    if mode == "auto":
        if not sac_exists:
            mode = "full_retrain"
            logger.info("Sleep mode=auto → full_retrain (no SAC found)")
        elif sac_sr < success_threshold:
            mode = "fine_tune"
            logger.info(
                "Sleep mode=auto → fine_tune "
                "(SAC SR=%.3f < %.3f)",
                sac_sr, success_threshold,
            )
        else:
            logger.info(
                "Sleep skipped: SAC SR=%.3f >= %.3f (good enough)",
                sac_sr, success_threshold,
            )
            return None

    logger.info("Sleep mode: %s", mode)

    # ══════════════════════════════════════════════════
    # 4. Execute
    # ══════════════════════════════════════════════════
    if mode == "full_retrain":
        result = _sleep_full_retrain(
            config, success_trails, failure_trails,
            checkpoint_dir, log_dir, sleep_cfg,
        )
    elif mode == "fine_tune":
        result = _sleep_fine_tune(
            config, success_trails, failure_trails,
            checkpoint_dir, adaptive_ckpt_dir,
            log_dir, sleep_cfg,
        )
    else:
        logger.error("Unknown sleep mode: %s", mode)
        return None

    # ══════════════════════════════════════════════════
    # 5. Save report
    # ══════════════════════════════════════════════════
    report = {
        "mode": mode,
        "success_trails": total_success,
        "failure_trails": total_failure,
        "current_sr": round(current_sr, 4),
        "sac_sr": round(sac_sr, 4),
        "threshold": success_threshold,
        "result": result,
    }
    report_path = log_dir / "sleep_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)

    logger.info("Sleep complete. Report: %s", report_path)
    return result


# ── Sleep helpers ──

def _load_sleep_trails(
    adaptive_ckpt_dir: Path,
    log_dir: Path,
) -> dict | None:
    """Load sleep trails from adaptive stages.

    Searches for sleep_trails.pkl in stage directories,
    or falls back to collected transitions.
    """
    # Try sleep_trails.pkl first
    for trails_path in sorted(
        adaptive_ckpt_dir.rglob("sleep_trails.pkl"),
        reverse=True,
    ):
        try:
            with trails_path.open("rb") as f:
                data = pickle.load(f)
            logger.info("Loaded sleep trails from %s", trails_path)
            return data
        except Exception as exc:
            logger.warning(
                "Failed to load %s: %s", trails_path, exc,
            )

    # Try log_dir
    for trails_path in sorted(
        log_dir.rglob("sleep_trails.pkl"),
        reverse=True,
    ):
        try:
            with trails_path.open("rb") as f:
                data = pickle.load(f)
            logger.info("Loaded sleep trails from %s", trails_path)
            return data
        except Exception as exc:
            logger.warning(
                "Failed to load %s: %s", trails_path, exc,
            )

    return None


def _find_sac_model(
    checkpoint_dir: Path,
    adaptive_ckpt_dir: Path,
) -> str | None:
    """Find best available SAC model."""
    candidates = [
        adaptive_ckpt_dir / "sac_trained" / "best",
        adaptive_ckpt_dir / "sac_trained" / "final",
        adaptive_ckpt_dir / "sac_trained" / "latest",
        checkpoint_dir / "sac_trained" / "best",
        checkpoint_dir / "sac_trained" / "final",
        checkpoint_dir / "sac_trained" / "latest",
    ]

    # Also check inside adaptive stage dirs
    for stage_dir in sorted(adaptive_ckpt_dir.iterdir()):
        if stage_dir.is_dir():
            candidates.append(stage_dir / "sac")

    for candidate in candidates:
        if (candidate / "drone_sac_actor.pt").exists():
            return str(candidate)

    return None


def _trails_to_bc_transitions(
    trails: list[list[dict]],
    stage_name: str = "sleep",
    min_steps: int = 5,
    max_steps: int = 3000,
) -> list:
    """Convert trail dicts to DroneBCTransition list."""
    bc_transitions = []

    for trail in trails:
        if not trail:
            continue
        n = len(trail)
        if n < min_steps or n > max_steps:
            continue

        for i, tr in enumerate(trail):
            state = tr.get("state")
            action = tr.get("action")
            if state is None or action is None:
                continue

            next_state = (
                trail[i + 1]["state"]
                if i + 1 < n and "state" in trail[i + 1]
                else None
            )

            bc_transitions.append(DroneBCTransition(
                state=np.array(state, dtype=np.float32),
                action=int(action),
                reward=float(tr.get("reward", 0.0)),
                next_state=(
                    np.array(next_state, dtype=np.float32)
                    if next_state is not None else None
                ),
                done=(i == n - 1),
                level=0,
                stage_name=stage_name,
            ))

    return bc_transitions


def _sleep_full_retrain(
    config: dict,
    success_trails: list,
    failure_trails: list,
    checkpoint_dir: Path,
    log_dir: Path,
    sleep_cfg: dict,
) -> dict:
    """Full retrain: export trails → BC → SAC.

    Uses existing train_bc() and train_sac() pipeline
    with trails as BC data source.
    """
    logger.info("Sleep FULL RETRAIN: %d success trails", len(success_trails))

    # ── Convert trails to BC transitions ──
    bc_transitions = _trails_to_bc_transitions(
        success_trails, stage_name="sleep_success",
    )

    if not bc_transitions:
        logger.error("Sleep full retrain: no BC transitions from trails")
        return {"status": "failed", "reason": "no_transitions"}

    logger.info(
        "Sleep: converted %d trails → %d BC transitions",
        len(success_trails), len(bc_transitions),
    )

    # ── Save as BC data ──
    bc_dir = checkpoint_dir / "bc_model_sleep"
    bc_dir.mkdir(parents=True, exist_ok=True)

    bc_data_path = bc_dir / "bc_data.pkl"
    with bc_data_path.open("wb") as f:
        pickle.dump(bc_transitions, f)

    # ── Train BC ──
    bc_cfg = config.get("bc_training", {})
    trainer = DroneBCTrainer(
        state_dim=28,
        num_actions=config["rl_config"].get("num_actions", 13),
        hidden_dim=bc_cfg.get("hidden_dim", 256),
        lr=bc_cfg.get("lr", 1e-3),
        batch_size=bc_cfg.get("batch_size", 256),
        patience=bc_cfg.get("patience", 20),
    )

    trainer.train(
        bc_transitions,
        num_epochs=bc_cfg.get("num_epochs", 200),
    )
    trainer.save(str(bc_dir))

    bc_stats = trainer.get_training_stats(bc_transitions)
    logger.info(
        "Sleep BC: val_acc=%.3f, %d transitions",
        bc_stats["val_accuracy"], bc_stats["total_transitions"],
    )

    # ── Train SAC with BC warm-start ──
    # Temporarily override config to use sleep BC
    original_bc_dir = config.get("_original_bc_dir")
    config["_sleep_bc_dir"] = str(bc_dir)
    config["_sleep_bc_data"] = str(bc_data_path)

    # Use existing train_sac with sleep BC
    from drone.drone_sac_trainer import DroneSACTrainer

    sac_cfg = config.get("sac_training", {})
    sac_save_dir = checkpoint_dir / "sac_trained_sleep"

    sac_trainer = DroneSACTrainer(
        state_dim=28,
        num_actions=config["rl_config"].get("num_actions", 13),
        hidden_dim=sac_cfg.get("hidden_dim", 256),
        gamma=config["rl_config"]["gamma"],
        batch_size=sac_cfg.get("batch_size", 256),
        buffer_capacity=sac_cfg.get("buffer_capacity", 200_000),
        lr_actor=sac_cfg.get("lr_actor", 3e-4),
        lr_critic=sac_cfg.get("lr_critic", 3e-4),
    )

    sac_trainer.load_bc(
        bc_model_dir=str(bc_dir),
        bc_data_path=str(bc_data_path),
        bc_lambda_init=sleep_cfg.get("retrain_bc_lambda_init", 5.0),
        bc_lambda_min=sleep_cfg.get("retrain_bc_lambda_min", 0.5),
    )

    # ── Offline SGD from buffer (no env interaction) ──
    # Fill buffer from trails (success + failure)
    all_bc = _trails_to_bc_transitions(
        success_trails + failure_trails,
        stage_name="sleep_all",
    )

    for tr in all_bc:
        if tr.next_state is None:
            continue
        state_norm = sac_trainer.normalize_state(tr.state)
        next_norm = sac_trainer.normalize_state(tr.next_state)
        sac_trainer.buffer.add(
            state=state_norm,
            action=tr.action,
            reward=tr.reward,
            next_state=next_norm,
            done=tr.done,
        )

    logger.info(
        "Sleep buffer filled: %d transitions",
        len(sac_trainer.buffer),
    )

    # ── SGD training ──
    retrain_steps = sleep_cfg.get("retrain_steps", 30_000)
    actor_warmup = sleep_cfg.get("retrain_actor_warmup", 2000)
    use_cql = sleep_cfg.get("retrain_use_cql", True)
    cql_alpha = sleep_cfg.get("retrain_cql_alpha", 1.0)
    log_every = sleep_cfg.get("retrain_log_every", 1000)

    # BC decay
    est_actor_updates = max(retrain_steps - actor_warmup, 1) // 10
    sac_trainer.setup_bc_decay(max(est_actor_updates, 1))

    logger.info(
        "Sleep SGD: %d steps, actor_warmup=%d, "
        "CQL=%s (alpha=%.1f), bc=%.1f→%.1f",
        retrain_steps, actor_warmup,
        use_cql, cql_alpha,
        sac_trainer.bc_lambda_init,
        sac_trainer.bc_lambda_min,
    )

    t_start = time.time()

    for step in range(1, retrain_steps + 1):
        stats = sac_trainer.update_step(
            use_cql=use_cql,
            cql_alpha=cql_alpha,
            actor_warmup=actor_warmup,
        )

        if step % log_every == 0:
            logger.info(
                "Sleep SGD %d/%d: critic=%.4f actor=%.4f "
                "alpha=%.3f bc_lam=%.3f [%.0fs]",
                step, retrain_steps,
                stats.get("critic_loss", 0),
                stats.get("actor_loss", 0),
                stats.get("alpha", 0),
                sac_trainer.bc_lambda,
                time.time() - t_start,
            )

    # ── Save ──
    sac_save_dir.mkdir(parents=True, exist_ok=True)
    sac_trainer.save(str(sac_save_dir / "final"))
    sac_trainer.save(str(sac_save_dir / "latest"))

    # Also copy to main sac_trained for adaptive to find
    main_sac_dir = checkpoint_dir / "sac_trained"
    main_sac_dir.mkdir(parents=True, exist_ok=True)
    sac_trainer.save(str(main_sac_dir / "final"))
    sac_trainer.save(str(main_sac_dir / "latest"))

    elapsed = time.time() - t_start
    logger.info(
        "Sleep full retrain complete: %d steps in %.0fs",
        retrain_steps, elapsed,
    )

    return {
        "status": "completed",
        "mode": "full_retrain",
        "bc_transitions": len(bc_transitions),
        "buffer_size": len(sac_trainer.buffer),
        "sgd_steps": retrain_steps,
        "bc_val_accuracy": bc_stats["val_accuracy"],
        "final_stats": sac_trainer.get_stats(),
        "time_seconds": round(elapsed, 1),
    }


def _sleep_fine_tune(
    config: dict,
    success_trails: list,
    failure_trails: list,
    checkpoint_dir: Path,
    adaptive_ckpt_dir: Path,
    log_dir: Path,
    sleep_cfg: dict,
) -> dict:
    """Fine-tune existing SAC from collected trails.

    Lighter than full retrain:
    - Load existing SAC
    - Fill buffer from trails
    - Run SGD with conservative settings
    - Save updated SAC
    """
    from drone.drone_sac_trainer import DroneSACTrainer

    logger.info(
        "Sleep FINE-TUNE: %d success + %d failure trails",
        len(success_trails), len(failure_trails),
    )

    # ── Find and load SAC ──
    sac_dir = _find_sac_model(checkpoint_dir, adaptive_ckpt_dir)
    if sac_dir is None:
        logger.error("Sleep fine-tune: no SAC model found")
        return {"status": "failed", "reason": "no_sac_model"}

    sac_trainer = DroneSACTrainer.load(sac_dir)
    logger.info("Sleep: loaded SAC from %s", sac_dir)

    # ── Convert trails to transitions ──
    success_bc = _trails_to_bc_transitions(
        success_trails, stage_name="sleep_success",
    )
    failure_bc = _trails_to_bc_transitions(
        failure_trails, stage_name="sleep_failure",
    )

    logger.info(
        "Sleep transitions: %d success, %d failure",
        len(success_bc), len(failure_bc),
    )

    # ── Update normalization from new data ──
    all_states = [tr.state for tr in success_bc]
    if all_states:
        new_states = np.array(all_states, dtype=np.float32)

        if sac_trainer.state_mean is not None:
            # Blend old and new normalization
            old_weight = 0.7
            new_mean = new_states.mean(axis=0)
            new_std = np.maximum(new_states.std(axis=0), 1e-4)

            sac_trainer.state_mean = (
                old_weight * sac_trainer.state_mean
                + (1 - old_weight) * new_mean
            )
            sac_trainer.state_std = (
                old_weight * sac_trainer.state_std
                + (1 - old_weight) * new_std
            )
            logger.info(
                "Sleep: blended normalization (old=%.1f, new=%.1f)",
                old_weight, 1 - old_weight,
            )
        else:
            sac_trainer.state_mean = new_states.mean(axis=0)
            sac_trainer.state_std = np.maximum(
                new_states.std(axis=0), 1e-4,
            )

    # ── Fill buffer ──
    added = 0
    for tr in success_bc + failure_bc:
        if tr.next_state is None:
            continue
        state_norm = sac_trainer.normalize_state(tr.state)
        next_norm = sac_trainer.normalize_state(tr.next_state)
        sac_trainer.buffer.add(
            state=state_norm,
            action=tr.action,
            reward=tr.reward,
            next_state=next_norm,
            done=tr.done,
        )
        added += 1

    logger.info(
        "Sleep buffer: added %d, total %d",
        added, len(sac_trainer.buffer),
    )

    if len(sac_trainer.buffer) < sac_trainer.batch_size:
        logger.warning(
            "Sleep fine-tune: buffer too small (%d < %d)",
            len(sac_trainer.buffer), sac_trainer.batch_size,
        )
        return {"status": "skipped", "reason": "buffer_too_small"}

    # ── Update BC data from success trails ──
    if success_bc:
        sac_trainer.bc_data = success_bc  # type: ignore
        sac_trainer._bc_states_norm = np.array([
            sac_trainer.normalize_state(tr.state)
            for tr in success_bc
        ], dtype=np.float32)
        sac_trainer._bc_actions = np.array([
            tr.action for tr in success_bc
        ], dtype=np.int64)

        sac_trainer.bc_lambda = sleep_cfg.get(
            "fine_tune_bc_lambda", 1.0,
        )
        sac_trainer.bc_lambda_init = sac_trainer.bc_lambda
        sac_trainer.bc_lambda_min = sleep_cfg.get(
            "fine_tune_bc_lambda_min", 0.3,
        )

    # ── SGD ──
    fine_tune_steps = sleep_cfg.get("fine_tune_steps", 10_000)
    actor_warmup = sleep_cfg.get("fine_tune_actor_warmup", 500)
    use_cql = sleep_cfg.get("fine_tune_use_cql", True)
    cql_alpha = sleep_cfg.get("fine_tune_cql_alpha", 0.5)
    log_every = sleep_cfg.get("fine_tune_log_every", 500)

    # BC decay
    est_actor_updates = max(fine_tune_steps - actor_warmup, 1) // 10
    sac_trainer.setup_bc_decay(max(est_actor_updates, 1))

    logger.info(
        "Sleep fine-tune SGD: %d steps, actor_warmup=%d, "
        "CQL=%s (alpha=%.1f), bc=%.3f→%.3f",
        fine_tune_steps, actor_warmup,
        use_cql, cql_alpha,
        sac_trainer.bc_lambda_init,
        sac_trainer.bc_lambda_min,
    )

    t_start = time.time()

    for step in range(1, fine_tune_steps + 1):
        stats = sac_trainer.update_step(
            use_cql=use_cql,
            cql_alpha=cql_alpha,
            actor_warmup=actor_warmup,
        )

        if step % log_every == 0:
            logger.info(
                "Sleep FT %d/%d: critic=%.4f actor=%.4f "
                "alpha=%.3f bc_lam=%.3f [%.0fs]",
                step, fine_tune_steps,
                stats.get("critic_loss", 0),
                stats.get("actor_loss", 0),
                stats.get("alpha", 0),
                sac_trainer.bc_lambda,
                time.time() - t_start,
            )

    # ── Save ──
    sac_save_dir = checkpoint_dir / "sac_trained_sleep"
    sac_save_dir.mkdir(parents=True, exist_ok=True)
    sac_trainer.save(str(sac_save_dir / "final"))
    sac_trainer.save(str(sac_save_dir / "latest"))

    # Copy to main sac_trained
    main_sac_dir = checkpoint_dir / "sac_trained"
    main_sac_dir.mkdir(parents=True, exist_ok=True)
    sac_trainer.save(str(main_sac_dir / "final"))
    sac_trainer.save(str(main_sac_dir / "latest"))

    elapsed = time.time() - t_start
    logger.info(
        "Sleep fine-tune complete: %d steps in %.0fs",
        fine_tune_steps, elapsed,
    )

    return {
        "status": "completed",
        "mode": "fine_tune",
        "success_transitions": len(success_bc),
        "failure_transitions": len(failure_bc),
        "buffer_size": len(sac_trainer.buffer),
        "sgd_steps": fine_tune_steps,
        "final_stats": sac_trainer.get_stats(),
        "time_seconds": round(elapsed, 1),
    }


# ═══════════════════════════════════════════════════════
# Sleep trails collection in adaptive
# ═══════════════════════════════════════════════════════

def _save_sleep_trails(
    output_dir: Path,
    stage_name: str,
    success_trails: list,
    failure_trails: list,
    stage_logs: list,
    arbitrator_stats: dict | None = None,
):
    """Save sleep trails to disk for offline consolidation."""
    total_ep = len(stage_logs)
    total_success = sum(
        1 for l in stage_logs if l["result"] == "goal_reached"
    )

    # Compute per-source success rates
    from collections import Counter
    source_results: dict[str, list[bool]] = {}
    for log in stage_logs:
        src = log.get("dominant_source", "unknown")
        success = log["result"] == "goal_reached"
        source_results.setdefault(src, []).append(success)

    source_sr = {
        src: round(sum(results) / max(len(results), 1), 3)
        for src, results in source_results.items()
    }

    sleep_data = {
        "stage_name": stage_name,
        "success_trails": success_trails,
        "failure_trails": failure_trails,
        "stats": {
            "total_episodes": total_ep,
            "overall_success_rate": round(
                total_success / max(total_ep, 1), 3,
            ),
            "sac_success_rate": source_sr.get("sac", 0.0),
            "q_store_success_rate": source_sr.get("q_store", 0.0),
            "heuristic_success_rate": source_sr.get("heuristic", 0.0),
            "blend_success_rate": source_sr.get("blend", 0.0),
            "source_sr": source_sr,
            "success_trails_count": len(success_trails),
            "failure_trails_count": len(failure_trails),
        },
    }

    if arbitrator_stats:
        sleep_data["stats"]["arbitrator"] = {
            "q_success_rate": arbitrator_stats.get(
                "q_success_rate", 0,
            ),
            "sac_success_rate": arbitrator_stats.get(
                "sac_success_rate", 0,
            ),
            "heuristic_success_rate": arbitrator_stats.get(
                "heuristic_success_rate", 0,
            ),
        }

    trails_path = output_dir / stage_name / "sleep_trails.pkl"
    trails_path.parent.mkdir(parents=True, exist_ok=True)
    with trails_path.open("wb") as f:
        pickle.dump(sleep_data, f)

    logger.info(
        "Sleep trails saved: %d success, %d failure → %s",
        len(success_trails), len(failure_trails), trails_path,
    )

# ═══════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Run drone RL experiment from YAML config",
    )
    parser.add_argument(
        "config", type=str,
        nargs="?",
        default="configs/drone_vel_experiment.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--override", nargs="*", default=[],
        help="Override config values: key=value",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    config = apply_overrides(config, args.override)

    run_name = config.get("logging", {}).get(
        "run_name", "experiment",
    )
    logger.info("Experiment: %s", run_name)
    logger.info("Config: %s", args.config)

    if config.get("do_generate_demos", False):
        generate_demonstrations(config)

    if config.get("do_train", False):
        train(config)

    if config.get("do_eval", False):
        collect_bc = config.get("bc_collection", {}).get(
            "collect_bc", False,
        )
        evaluate(config, collect_bc=collect_bc)

    if config.get("do_heur_eval", False):
        heur_evaluate(config)

    if config.get("do_train_bc", False):
        train_bc(config)

    if config.get("do_train_sac", False):
        train_sac(config)

    if config.get("do_eval_sac", False):
        eval_sac(config)

    if config.get("do_adaptive", False):
        adaptive(config)

    if config.get("do_sleep", False):
        sleep_sac(config)

    logger.info("Experiment complete: %s", run_name)


if __name__ == "__main__":
    main()
