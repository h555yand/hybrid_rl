# Bio-Inspired Hybrid RL for 3D Object Navigation
This repository contains **Hybrid RL**, an adaptive hybrid reinforcement learning system for **goal-directed navigation on 3D object surfaces**.

Hybrid RL is designed for **fast adaptation on new objects** with a safe fallback. It combines:
1) **Episodic memory (Q-store)**: kernel-based Q-learning with an **HNSW** nearest-neighbor index (few-shot online learning).
2) **Parametric policy (SAC)**: **Soft Actor-Critic** for smooth continuous control (trained offline).
3) **Geometric heuristics**: a strong baseline and teacher signal.

An **arbitrator** selects (or blends) action sources at each step based on Q-store confidence and per-level track records.

[Project page / paper:](./paper.pdf) 


## Key ideas

- **Adaptive mode**: deploy on a new object, learn online with the Q-store, and stay reliable via heuristics when confidence is low.
- **Two-timescale learning**:
  - **Online**: Q-store improves during deployment.
  - **Offline ("sleep")**: retrain SAC on collected transitions for consolidation and better efficiency.
- **Portable 28D geometric state**: relative, local-frame features (goal direction, normals, curvature, ray-test flags), designed for sim-to-sim transfer.
- **Phase-driven navigation**: crawl–detach–fly–land behaviors with simple geometry-based phase selection.
- **Modular environment interface**: new environments only need a thin adapter that provides the required geometric sensor signals.


## What you get in this repo

- `hybrid_rl/` Python package:
  - Hybrid RL controller (Q-store + SAC + heuristics)
  - arbitrator / blending logic
  - state computation (28D)
  - offline SAC retraining ("sleep") utilities
- Lightweight reference simulator (trimesh-based) for fast iteration:
  - mesh ray casts, nearest-surface projection
  - surface-following / snap logic
  - curvature estimates and geometry-derived flags


## Installation

```bash
git clone https://github.com/h555yand/hybrid-rl
cd hybrid-rl
pip install -e .
```

## Quick start (high level)

Hybrid RL is environment-agnostic as long as your environment provides the required protocol.

Typical workflow:
1) **Bootstrap** on simple meshes with heuristic-guided exploration.
2) **Adaptive deployment** on a new object (Q-store updates online + safe fallback to heuristics).
3) **Sleep**: retrain SAC offline on collected transitions.
4) Redeploy adaptive mode.

(Exact scripts/entrypoints depend on your current repo layout; see `examples/` or `scripts/` if present.)


## Environment interface (minimal protocol)

Your environment should provide:

- `reset() -> sensor_data`
- `get_pose() -> np.ndarray` (6D pose: position + Euler angles)
- `get_sensor_data() -> dict`
- `step_discrete(action_idx) -> sensor_data` (for Q-store / heuristics; 24 discrete actions in the reference env)
- `step_continuous(type, params) -> sensor_data` (for SAC)

The `sensor_data` dict is used by `compute_state()` to build the **28D state**.

### Sensor fields expected (reference implementation)
The reference trimesh environment provides (names may vary in your adapter):
- `point_normal`, `goal_normal`
- curvature estimates (`k1`, `k2`)
- `depth`, `on_object`
- `path_blocked`
- `direct_surface_route` (a heuristic proxy that gates rim/cavity transitions on hollow objects)

All distances in the reference env are in **millimeters**.


## 28D state (summary)

Hybrid RL uses a fixed-length **28D** geometric state:
- goal direction in agent frame
- rotation error
- local surface normal
- principal curvatures `k1`, `k2`
- depth and `on_object`
- goal surface normal in agent frame
- `path_blocked` ray-test flag
- `normal_agreement`
- normalized height + up direction in agent frame
- `direct_surface_route` (1-bit proxy for whether direct surface-following should work)

Some legacy fields are kept for backward compatibility and are disabled (set to zero).


## Adaptive arbitrator (how actions are chosen)

At each step the controller selects an action source:
- If **Q confidence is low**: use **SAC** if it is proven on the current level, otherwise use **heuristics**.
- If **Q is reliable**:
  - for surface crawling, **blend** when SAC and Q agree on direction (Q picks direction, SAC provides continuous parameters)
  - otherwise select between Q / SAC depending on action type and SAC track record

This keeps behavior safe early and shifts control to learned policies after adaptation.


## Reproducing paper results (notes)

The paper focuses on:
- training on primitives (cube/sphere/cylinder)
- adaptive deployment on a new hollow **vase**
- online Q-store improvement and offline SAC "sleep" consolidation
- Monty (Thousand Brains Project) integration is in a separate fork:
  https://github.com/h555yand/tbp.monty/tree/hybrid_rl


## License

Apache-2.0 (see `LICENSE`).


## Citation

If you use this code, please cite the paper (add arXiv bibtex when available).

```
@misc{isaev2026hybridrl,
  title        = {Bio-Inspired Hybrid Reinforcement Learning for Goal-Directed 3D Surface Navigation},
  author       = {Aleksey Isaev},
  year         = {2026},
  eprint       = {TODO},
  archivePrefix= {arXiv},
  primaryClass = {cs.RO}
}
```