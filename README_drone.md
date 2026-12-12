# Bio-Inspired Hybrid RL for Drone Air Navigation

## Abstract

We extend the hybrid reinforcement learning architecture originally developed for [goal-directed 3D surface navigation](./paper.pdf) to autonomous drone flight with obstacle avoidance. 

The parent project demonstrated the promising results of combination: **episodic memory** (HNSW Q-store), **parametric skills** (SAC), **geometric heuristics**, and **adaptive arbitration**.
In a trimesh simulator, we first train the system on three primitive meshes (cube, sphere, cylinder). 
### Cross-method evaluation results after training
| Object | Q-Learning | SAC | Heuristic |
|--------|:----------:|:---:|:---------:|
| **cube** | 93% | 94% | 99% |
| **sphere** | 100% | 100% | 100% |
| **cylinder** | 90% | 98% | 93% |

We then evaluate adaptive deployment on a new hollow vase object. On vase, the adaptive controller reaches 92% success after 350 episodes with heuristics as fallback for unknown cases: (L0) the goal and the agent are on the inner wall with negative curvature, (L2) the goal is on the opposite side of the wall, so the agent must reach a rim/edge first and then crawl to the goal.
Q-store learns online during adaptation and improves vase success rate from 58% to 99% on L0 and from 33% to 57% on L2. SAC needs online retraining on collected trails in sleep mode and improves vase success rate from 78% to 100% on L0 and from 41% to 98% on L2.
After Q-store online adaptation and SAC sleep consolidation, we evaluate adaptive mode again on 350 episodes. The heuristics are no longer selected on vase, while the total success rate reaches 98% and Q-store L2 improves to 68%.

This project investigates whether the same bio-inspired hybrid architecture applies to a fundamentally different domain: 3D free flight with dynamic obstacle avoidance. We adapt the state representation, action space, and behavioral phases to drone navigation in PyBullet (VelocityAviary), and present initial Phase 1 results (Q-learning with heuristic guidance) as a foundation for the full pipeline.

---

## 1. Introduction

### The Problem

Autonomous drone navigation in obstacle-rich environments requires solving several interrelated challenges:

- **Reactive obstacle avoidance.** The drone must detect and avoid obstacles in real time, including configurations that create local minima for reactive controllers (U-traps, corridors, L-corners).

- **Goal-directed flight.** Avoidance alone is insufficient — the drone must make progress toward a goal while navigating around obstacles, balancing safety with efficiency.

- **Adaptation to new environments.** A drone deployed in a new building, forest, or industrial site encounters obstacle configurations never seen during training. The system must adapt online without catastrophic forgetting of previously learned skills.

- **Graceful degradation.** When the learned policy encounters an unfamiliar situation, the system should recognize its uncertainty and fall back to safe behavior rather than confidently executing a wrong action.

### Landscape: How Drones Navigate Today

Recent years have seen rapid progress in autonomous drone navigation, with several distinct approaches.

**End-to-end deep RL** has achieved remarkable results. Kaufmann et al. (2023) trained a drone via PPO in simulation that defeated world-champion pilots in FPV racing — a landmark demonstration of sim-to-real transfer for agile flight. Loquercio et al. (2022) demonstrated autonomous flight through forests at 10 m/s using depth images and a learned policy. These systems use neural network policies trained over millions of simulation steps, producing high-performance but opaque controllers that lack confidence estimation and can degrade unpredictably in novel environments.

**Reactive obstacle avoidance** remains the practical standard. The PX4 Avoidance stack and similar systems use depth sensors to build local obstacle maps and apply classical planning (e.g., VFH+, local planners). These are reliable and interpretable but cannot learn from experience — the same failure mode repeats indefinitely.

**Model-based approaches** — including NeRF-based navigation, 3D Gaussian Splatting for path planning, and learned world models such as Dreamer v3 (Hafner et al., 2023) — first reconstruct or learn a scene model, then plan collision-free trajectories within it. These achieve high accuracy on known scenes but require either prior reconstruction or substantial training to build accurate world models.

**Imitation learning from human pilots** records expert demonstrations and trains policies via behavioral cloning, sometimes refined with RL. This pipeline — human demonstrations → BC → RL fine-tuning — is structurally parallel to our approach, with episodic memory replacing the human demonstrator as the source of initial knowledge.

**Episodic and memory-augmented RL** is directly relevant. Neural Episodic Control (NEC, Pritzel et al., 2017) and Model-Free Episodic Control (MFEC, Blundell et al., 2016) demonstrated that storing and retrieving past experiences can match or exceed deep RL sample efficiency. Our HNSW Q-store extends this line of work with scalable approximate nearest-neighbor search (O(log n) vs O(n) for flat kNN), per-store feature weights for context separation, and confidence estimation for arbitration — though we have not yet benchmarked directly against NEC on drone tasks.

### Our Approach

We propose a hybrid RL system that mirrors how biological agents learn motor skills. The architecture was developed and validated in the parent project for 3D surface navigation; here we adapt it to drone flight and test whether its core properties transfer to a new domain.

1. **Episodic memory first.** Like a child learning to navigate, the system starts by remembering specific experiences: "In *this* situation, *this* action worked." A kernel-based Q-learning algorithm with HNSW nearest-neighbor storage provides fast retrieval and incremental learning. This is analogous to hippocampal episodic encoding. In the parent project, this mechanism enabled one-shot learning on object surfaces; we investigate whether it provides similar benefits for obstacle avoidance in free flight.

2. **Skills through repetition.** Successful episodic experiences are distilled into a parametric policy (SAC) via behavioral cloning, then refined through reinforcement learning. This is analogous to the transition from declarative to procedural memory — from "I remember turning left here" to "I automatically turn left in situations like this." This phase is planned but not yet implemented for the drone domain.

3. **Adaptive arbitration.** A metacognitive layer decides per step whether to trust episodic memory, learned skills, or geometric heuristics, based on confidence estimates and rolling track records. This is analogous to the brain's ability to switch between habitual and deliberate behavior depending on familiarity and stakes. The parent project demonstrated that this arbitration (blend mode: 85.3% success) outperforms any single source alone.

4. **Environment-agnostic design.** The state representation uses only relative geometric features in the agent's body frame — direction to goal, obstacle distances, velocity — rather than absolute positions or simulator-specific signals. This enables policies trained in one environment to transfer to another. The parent project demonstrated 74% zero-shot sim-to-sim transfer using this principle; we apply the same design to the drone's 28D state vector.

### Key Observations: Where Our Approach Differs

**1. Online adaptation is rare in drone navigation.**
Most systems freeze the policy after training. End-to-end deep RL (Swift, Agile Autonomy) deploys a fixed neural network. PX4 runs fixed rules. Imitation learning produces a static BC/RL policy. Our HNSW Q-store is append-only — it learns on every step during deployment, adding new experiences without modifying existing ones. Dreamer v3 is the closest comparison: it updates its world model online, but this requires gradient-based optimization of a large neural network. Our Q-store update is a single write operation — O(log n) insert with no backpropagation. The parent project demonstrated this during 350 adaptive episodes on an unseen object, where online Q-learning improved performance from initial deployment without degrading previously learned skills. Whether this lightweight online adaptation provides meaningful improvement for drone obstacle avoidance is a hypothesis we are testing.

**2. Confidence estimation is architecturally absent from mainstream approaches.**
Neural network policies (PPO, SAC, BC) always produce an output with no reliable uncertainty signal — a policy trained in open spaces will confidently command "fly forward" into an unseen obstacle configuration. Bayesian and ensemble methods can estimate uncertainty but add significant computational cost. Our HNSW Q-store provides confidence as a byproduct of its retrieval mechanism: the distance to the nearest neighbor in state space directly indicates familiarity. Close neighbors with many visits and consistent Q-values → high confidence → trust Q. Distant neighbors or few visits → low confidence → fall back to heuristic. This is not a separate uncertainty module — it emerges from the data structure itself. The parent project showed that confidence-gated arbitration (blend mode: 85.3%) outperformed both Q-store alone and heuristic alone. Current drone results show a consistent pattern: the system performs better with heuristic support (ε=0.3) than with Q-store dominant (ε=0.1), confirming that confidence-aware blending adds value even before the full adaptive arbitrator is implemented.

**3. Our pipeline parallels imitation learning, with episodic memory replacing the human demonstrator.**
The standard imitation learning pipeline is: human demonstrations → behavioral cloning → RL fine-tuning. Our pipeline is: Q-store experiences → behavioral cloning → SAC refinement → adaptive arbitration. The structural parallel is exact — the difference is the source of initial knowledge. In IL, a human pilot provides demonstrations that encode implicit obstacle avoidance strategies. In our system, the Q-store accumulates successful experiences automatically through heuristic-guided exploration. This removes the human bottleneck (no pilot needed, no joystick, no recording sessions) while preserving the pipeline's strength: BC bridges discrete experiences to continuous policy, RL refines beyond the demonstration quality. The parent project validated this full pipeline for surface navigation; the drone project will test whether the same progression works for flight.

**4. We target a different niche than peak-performance deep RL.**
Swift trained for ~1 billion simulation steps on GPU clusters to achieve superhuman drone racing. Agile Autonomy required millions of steps with a privileged expert. These systems optimize for maximum performance in a known task distribution. Our system trains in hundreds of episodes on a single CPU and targets a different use case: environments that change, where the drone encounters novel obstacle configurations and must adapt without retraining. The trade-off is explicit — we sacrifice peak performance for adaptability, interpretability, and the ability to improve online. These are complementary niches, not competing ones: Swift wins races; our approach is designed for inspection, exploration, and deployment in unfamiliar environments where graceful degradation matters more than lap time.

**5. Reactive systems (PX4) are our closest competitor — and our natural complement.**
PX4 Avoidance and our heuristic component occupy the same niche: interpretable, reliable, no training required. The critical difference is learning. PX4's VFH+ planner will get stuck in the same U-trap every time — it has no mechanism to remember that "last time I escaped by going left." Our system starts with a comparable heuristic (potential field with tangential avoidance) and layers Q-learning on top. If we demonstrate that Q-store consistently improves over the heuristic baseline across obstacle configurations — particularly in trap scenarios where reactive methods fail — this is a direct argument for the hybrid approach. Current trap SR of 95% (with Q-store + heuristic) vs the heuristic's inherent inability to learn from trap failures provides initial evidence, though a controlled ablation (heuristic-only trap SR) is needed to quantify the improvement.

**6. The two-store architecture with context-dependent feature weights is, to our knowledge, novel.**
NEC and MFEC use a single memory store with uniform distance metrics. Our system maintains separate HNSW stores for different behavioral contexts (GO vs AVOID), each with different feature weights that emphasize the dimensions most relevant to that context — goal direction for navigation, obstacle rays for avoidance. This is a direct application of the parent project's four-store design (surface/free tactical + detach/direction strategic), validated by the improvement from single-store (v1) to two-store (v2) architecture. The principle — that the same state space requires different similarity metrics depending on behavioral context — may generalize beyond our specific application.

### Hypotheses Under Investigation

The parent project validated the hybrid architecture for surface navigation. This drone project tests whether the same principles apply to free flight — a domain with faster dynamics, continuous 3D movement, and fundamentally different obstacle interactions. We formulate four specific hypotheses:

**Hypothesis 1: Non-parametric memory resists catastrophic forgetting.**
Neural network policies can degrade when fine-tuned on new environments. The HNSW Q-store is append-only: new experiences are added without modifying existing entries. The parent project demonstrated this during 2,000 adaptive episodes on an unseen object, where online Q-learning improved performance without degrading previously learned skills. Whether this holds for drone navigation with higher-dimensional state (28D vs 22D) and faster dynamics is an open question.

**Hypothesis 2: Confidence estimation enables graceful degradation.**
Neural network policies have no reliable "I don't know" signal. The HNSW Q-store provides this naturally: distant nearest neighbors → low confidence → fall back to heuristic. The parent project showed that confidence-gated arbitration outperformed both Q-store alone and heuristic alone. Initial drone results show a related pattern — the system performs better with heuristic support than with Q-store alone — suggesting the same mechanism applies, though the planned adaptive arbitrator is needed to automate this balance.

**Hypothesis 3: Frame-invariant state representation enables transfer.**
Domain randomization varies visual and physical parameters to make policies robust to sim-real gaps. Our body-frame state representation is an orthogonal, architectural approach: the policy operates on relative geometric features that are simulator-agnostic by construction. The parent project demonstrated this with 74% zero-shot transfer from trimesh to MuJoCo. The drone's 28D body-frame state follows the same principle. Whether this transfers to real drone sensors (IMU, depth camera) remains to be tested — we expect the two approaches to be complementary rather than competing.

**Hypothesis 4: The hybrid pipeline generalizes across domains.**
The parent project validated the full four-phase pipeline (Q-store → BC → SAC → arbitration) on surface navigation, achieving 91% average success. This drone project currently implements Phase 1 (Q-store + heuristic). If the remaining phases yield improvements consistent with the parent project, the full pipeline should significantly exceed Phase 1 baseline performance. This will be validated as each phase is implemented.

**What we do NOT claim:**
- We do not claim to outperform end-to-end deep RL on raw performance. Systems like Swift achieve superhuman agile flight; our approach prioritizes adaptability, interpretability, and graceful degradation over peak throughput.
- We do not claim that episodic memory is sufficient alone. Initial results confirm that the hybrid approach is necessary, not optional — Q-store benefits from heuristic support in unfamiliar states.
- We do not claim sim-to-real transfer works for drones yet. The parent project demonstrated sim-to-sim transfer; real drone transfer is a future goal that will likely require additional engineering.

### Current Scope

This project implements the **first stage** of the hybrid RL pipeline, adapted for drone navigation:

```
✅ Phase 1: Episodic Memory (HNSW Q-store + heuristic blending)  ← current
◻ Phase 2: Behavioral Cloning (distill successful Q-trajectories into SAC actor)
◻ Phase 3: SAC Training (continuous actions with BC warm-start)
◻ Phase 4: Adaptive Arbitration (confidence × track record → best source per step)
```

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      Training Loop                           │
│  ┌───────────────┐  ┌────────────────┐  ┌────────────────┐  │
│  │  Curriculum    │  │  PyBullet Env  │  │  Step Logger   │  │
│  │  Manager       │  │  VelocityAviary│  │                │  │
│  └───────┬───────┘  └───────┬────────┘  └────────────────┘  │
│          │                  │                                 │
│          │ goals / traps    │ sensor_data / actions           │
│          ▼                  ▼                                 │
│  ┌───────────────────────────────────────────────────────┐   │
│  │              DroneControllerVel                        │   │
│  │                                                        │   │
│  │  ┌──────────┐  ┌──────────────┐  ┌─────────────────┐  │   │
│  │  │ State    │  │ Action       │  │ Reward Shaping  │  │   │
│  │  │ 28D      │  │ Selection    │  │ Phase-aware     │  │   │
│  │  └────┬─────┘  └──────┬───────┘  └────────┬────────┘  │   │
│  │       │               │                    │           │   │
│  │       ▼               ▼                    ▼           │   │
│  │  ┌─────────────────────────────────────────────────┐   │   │
│  │  │  HNSW Q-Store (GO)  │  HNSW Q-Store (AVOID)    │   │   │
│  │  │  goal_dir=2.0       │  goal_dir=0.3             │   │   │
│  │  │  rays=0.5           │  rays=3.0                 │   │   │
│  │  └─────────────────────────────────────────────────┘   │   │
│  │                                                        │   │
│  │  ┌──────────┐  ┌──────────────┐  ┌─────────────────┐  │   │
│  │  │ Flight   │  │ Potential    │  │ Stuck           │  │   │
│  │  │ Phase FSM│  │ Field        │  │ Detector        │  │   │
│  │  └──────────┘  └──────────────┘  └─────────────────┘  │   │
│  └───────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

### Two Q-Stores: Separated Knowledge

The parent project uses four separate HNSW stores — two tactical (surface/free) and two strategic (detach/direction). The drone system applies the same principle with two stores separated by flight phase:

| Store | State Dim | Feature Weights | Purpose |
|-------|:---------:|-----------------|---------|
| **GO** | 28D | goal_dir=2.0, rays=0.5 | Navigation: "how to reach the goal" |
| **AVOID** | 28D | goal_dir=0.3, rays=3.0 | Obstacle avoidance: "how to escape" |

Store selection is determined by the current flight phase:

```python
store = q_store_avoid if state[14] > 0.5 else q_store_go  # state[14] = flight_phase
```

> **Why separate stores?** The same position in space requires opposite strategies depending on context. In GO phase, "forward" toward the goal is correct. In AVOID phase with an obstacle ahead, "forward" is catastrophic. Mixing both in one store — as in the parent project's early experiments with surface/free Q-stores — confused the learning. Each store is more compact and its nearest-neighbor queries return contextually relevant experiences.

---

## 3. State Representation (28D)

The state vector follows the same design principles as the parent project's 22D representation: all spatial features are computed in the **agent's body frame**, making the policy invariant to world orientation and enabling future sim-to-real transfer.

### Base Features (14D)

| Index | Dim | Feature | Description |
|:-----:|:---:|---------|-------------|
| 0–2 | 3D | goal_direction_body | Unit vector toward goal in body frame |
| 3 | 1D | distance_to_goal | Euclidean distance to goal (meters) |
| 4–6 | 3D | velocity_body | Linear velocity in body frame |
| 7–9 | 3D | angular_velocity | Rotation rates (roll, pitch, yaw) |
| 10 | 1D | altitude | Height above ground |
| 11 | 1D | speed | Scalar speed |
| 12 | 1D | vel_alignment | Phase-dependent: dot(velocity, goal_dir) in GO, dot(velocity, avoid_dir) in AVOID |
| 13 | 1D | altitude_error | Goal altitude − drone altitude |

### Obstacle Features (14D)

| Index | Dim | Feature | Description |
|:-----:|:---:|---------|-------------|
| 14 | 1D | flight_phase | 0 = GO_TO_GOAL, 1 = AVOID_OBSTACLE |
| 15 | 1D | path_blocked | Direct line to goal intersects obstacle |
| 16 | 1D | nearest_obs_dist | Distance to nearest obstacle (normalized) |
| 17–19 | 3D | nearest_obs_dir_body | Direction to nearest obstacle in body frame |
| 20–27 | 8D | obstacle_rays | 360° horizontal rays at 45° intervals (0=touching, 1=clear) |

### Ray Layout

```
            ray_0 (forward)
               ↑
    ray_7  ╱       ╲  ray_1
          ╱           ╲
ray_6 ←      DRONE      → ray_2
          ╲           ╱
    ray_5  ╲       ╱  ray_3
               ↓
            ray_4 (backward)
```

### Comparison with Parent Project

| Aspect | Surface Navigation (22D) | Drone Navigation (28D) |
|--------|--------------------------|------------------------|
| Goal info | position_error, rotation_error, distance | goal_direction_body, distance, altitude_error |
| Surface context | normal, curvatures, on_object, depth | — (no surface) |
| Obstacle context | path_blocked, alignment | path_blocked, nearest_obs, 8 rays, flight_phase |
| Dynamics | — (quasi-static) | velocity, angular_velocity, speed |
| Frame | Agent local frame | Body frame |
| Transfer mechanism | Relative geometry | Relative geometry + body-frame dynamics |

The drone state trades surface geometry features (normals, curvatures) for obstacle awareness (rays, nearest obstacle) and flight dynamics (velocity, angular rates) — reflecting the shift from surface crawling to free flight.

---

## 4. Action Space (13 Discrete Actions)

Each action sets a desired velocity direction and speed. The low-level PID controller in VelocityAviary handles motor mixing and stabilization.

| Index | Action | Direction | Speed |
|:-----:|--------|-----------|-------|
| 0 | forward | [1, 0, 0] | cruise |
| 1 | backward | [−1, 0, 0] | cruise |
| 2 | left | [0, −1, 0] | cruise |
| 3 | right | [0, 1, 0] | cruise |
| 4 | up | [0, 0, 1] | cruise |
| 5 | down | [0, 0, −1] | cruise |
| 6 | forward_left | [1, −1, 0] | cruise |
| 7 | forward_right | [1, 1, 0] | cruise |
| 8 | forward_up | [1, 0, 1] | cruise |
| 9 | forward_down | [1, 0, −1] | cruise |
| 10 | hover | [0, 0, 0] | 0 |
| 11 | slow_forward | [1, 0, 0] | slow |

All directions are in **body frame** — "forward" always means the drone's nose direction regardless of world yaw.

| Speed Mode | Value | Use Case |
|------------|-------|----------|
| cruise | 0.8 m/s | Normal flight and avoidance |
| slow | 0.3 m/s | Final approach, tight spaces |

### Future: Continuous Actions (SAC)

Following the parent project's progression, the discrete action space will be collapsed into continuous parameters for SAC training. The 8 directional actions become a single action with continuous angle and speed, mirroring the surface navigation's 8 tangential directions → continuous angle transformation.

---

## 5. Flight Phase FSM

The drone operates in one of two behavioral phases, analogous to the parent project's six-phase navigation system but simplified for the current obstacle geometry:

```
                    path_blocked AND nearest < enter_dist
                    OR nearest < proximity_threshold
    ┌──────────┐ ─────────────────────────────────► ┌──────────────┐
    │ GO_TO_   │                                    │ AVOID_       │
    │ GOAL     │ ◄──────────────────────────────── │ OBSTACLE     │
    └──────────┘   NOT path_blocked AND             └──────────────┘
                   min_ray > exit_dist
                   AND cooldown expired
```

| Mechanism | Description | Parent Project Analog |
|-----------|-------------|----------------------|
| **Hysteresis** | Different enter/exit thresholds prevent oscillation | Phase transition hysteresis (Section 7) |
| **Cooldown** | Minimum steps in AVOID before exit allowed | Phase persistence counter |
| **Sticky side** | Choose CW or CCW once on AVOID entry | — |
| **Proximity entry** | Triggers AVOID for nearby lateral obstacles even when path is clear | — |

### Proximity-Based AVOID Entry

Standard AVOID triggers on `path_blocked AND nearest < threshold`. This misses lateral obstacles — an obstacle 0.15m to the side with a clear forward path. The proximity trigger catches these:

```python
enter_proximity = nearest_dist < avoid_enter_dist * 0.35
```

---

## 6. Action Selection: Heuristic-Q Blending

The action selection pipeline blends Q-values with heuristic scores, following the parent project's approach of combining learned behavior with domain knowledge:

```
┌─────────────┐
│  Q-values   │──► normalize ──┐
│  (13 vals)  │                │
└─────────────┘                │
                          ┌────▼──────┐
┌─────────────┐           │  Blend    │
│  Heuristic  │──► norm ──►│ (1−ε)·Q  │──► softmax ──► action
│  (13 vals)  │           │  + ε·H   │
└─────────────┘           └──────────┘
                               ▲
┌─────────────┐                │
│  Random     │── P(random) ──┘
│  uniform    │   base: 5%·ε
└─────────────┘   stuck: 15–50%
```

- **Early training (ε ≈ 1.0):** Mostly heuristic → safe exploration from step 1
- **Late training (ε → min):** Mostly Q-values → learned behavior dominates
- **Warmup episodes:** Pure heuristic to bootstrap Q-store with meaningful data

Epsilon decay begins **after warmup** completes, with auto-calculated decay rate to reach `epsilon_min` by the end of each training stage.

### Confidence-Gated Q Influence

Raw Q-values are scaled by a confidence estimate before blending. Confidence combines three signals (following the parent project's Q-store confidence mechanism):

- **Proximity**: How close is the nearest neighbor in HNSW? Distant neighbors → low confidence
- **Experience**: How many visits does the nearest point have? Few visits → low confidence
- **V-value normalization**: If the state's mean Q is below the running historical average, confidence is reduced

When confidence is low, the heuristic naturally dominates — the system falls back to safe behavior in unfamiliar situations without explicit switching logic.

### Heuristic: Potential Field

The heuristic provides a baseline policy that works without learning:

| Phase | Heuristic Behavior |
|-------|-------------------|
| **GO_TO_GOAL** | Bias actions toward goal direction |
| **AVOID_OBSTACLE** | Potential field: goal attraction + obstacle repulsion + tangential sliding |

The tangential component is critical — it enables the drone to **slide along walls** rather than getting stuck in potential field local minima (U-traps). This is analogous to the parent project's geodesic-toward-edge heuristic that guides surface crawling when the direct path is blocked.

---

## 7. Reward Function

The reward signal is **phase-aware** — the same physical event receives different rewards depending on the flight phase, following the parent project's phase-dependent reward design.

### GO_TO_GOAL Phase

| Component | Description |
|-----------|-------------|
| Progress | Distance reduction toward goal |
| Velocity alignment | Reward for flying toward goal |
| Step penalty | Encourages efficiency |
| Hover bonus | Stabilization near goal |
| Proximity warning | Penalty for getting close to obstacles |

### AVOID_OBSTACLE Phase

| Component | Description |
|-----------|-------------|
| Obstacle progress | Reward for increasing distance from nearest obstacle |
| Obstacle cleared | Bonus when path becomes clear after avoidance maneuver |
| Avoidance alignment | Reward for moving in the escape direction |
| Progress suppression | Goal progress reward set to 0 — moving away from goal during avoidance is expected, not penalized |

> **Key design decision:** Setting `progress_in_avoid = 0.0` was critical. Earlier versions penalized the drone for moving away from the goal during obstacle avoidance, teaching Q-store that avoidance = bad. This mirrors the parent project's phase-aware progress scaling (Section 8): FLY_TO_EDGE scales progress to 20% because moving away from the goal while bypassing is expected behavior.

### Terminal Rewards

| Event | Reward |
|-------|-------:|
| Goal reached | +100 |
| Collision | −100 |
| Out of bounds | −50 |
| Timeout | −20 |

### Anti-Stuck Signals

| Signal | Trigger | Purpose |
|--------|---------|---------|
| Oscillation penalty | >5 direction reversals in 10 steps | Stop ping-ponging |
| Stuck penalty | Path efficiency < 15% over 200 steps | Penalize wasted movement |

---

## 8. Learning Mechanisms

### 8.1 Q-Learning with HNSW

Standard Q-learning update, but the Q-table is an HNSW approximate nearest-neighbor index — the same non-parametric approach used in the parent project:

```
Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') − Q(s, a)]
```

- **State lookup:** Find nearest stored state via HNSW → return its Q-values
- **State insert:** New states added automatically when sufficiently novel
- **Feature weights:** Per-store configurable weights that boost relevant features in the HNSW distance computation (goal_dir for GO, rays for AVOID)
- **Normalization:** Running statistics computed during warmup, then frozen. HNSW index rebuilt with final normalization to prevent drift

### 8.2 Collision Backup

When a collision occurs, the penalty is propagated backward through the last 50 transitions (~1 second of flight) with elevated learning rate. This teaches Q-store to recognize dangerous approach trajectories, not just the final impact state.

This is analogous to the parent project's success backup (Section 8) applied in reverse — propagating negative returns backward from terminal failure states.

```python
G = collision_penalty
for depth in range(backup_steps):
    tr = transitions[-(depth + 1)]
    G = tr.reward + gamma * G
    Q_store.update(tr.state, tr.action, G, alpha=boosted_lr)
```

### 8.3 Success Backup

When the goal is reached, discounted returns are propagated backward through the last K transitions with elevated learning rate — identical to the parent project's mechanism. This accelerates learning from rare successes.

### 8.4 Hindsight Experience Replay (HER)

When an episode fails (timeout or collision), HER extracts useful learning signal from partial progress:

1. **Find virtual goals:** Divide the trajectory into segments, find points of maximum **goal progress** (distance reduction toward the real goal) in each segment
2. **Quality scaling:** Scale the virtual reward proportionally to actual progress — more progress → higher reward
3. **Backward propagation:** Backup discounted returns from each virtual goal through the preceding 15 steps

```
Episode: 800 steps, timeout
  step 0:   dist = 6.0m (start)
  step 200: dist = 4.5m (progress = 1.5m) ← virtual goal, quality = 0.25
  step 400: dist = 5.0m (regressed)
  step 800: dist = 5.5m (timeout)

HER rewards steps 185–199 for the actions that led to 1.5m of progress,
even though the episode ultimately failed.
```

> **Design choice:** Virtual goals are selected by goal progress, not raw displacement. A drone that flies 3m sideways away from the goal gets no HER reward. A drone that flies 1.5m toward the goal through a gap gets rewarded proportionally. This prevents HER from reinforcing aimless wandering.

### 8.5 Scripted Demonstrations

Pre-generated expert trajectories through trap scenarios are loaded into Q-store before training, providing initial knowledge for obstacle avoidance:

1. **Generation:** For each trap type, waypoints are defined for the escape path. The drone flies the waypoints in simulation, recording (state, action, reward) at each step
2. **Conversion:** Transitions are converted to discounted returns and loaded into Q-store with elevated learning rate
3. **Effect:** Q-store starts training with ~500–1500 points containing high Q-values for correct escape actions

This is analogous to the parent project's heuristic-guided exploration in Phase 1 — providing a knowledge bootstrap that Q-learning refines through experience. The demonstrations are not a runtime dependency; they are a one-time Q-store initialization.

---

## 9. Curriculum Learning

### Training Stages

Training uses a three-stage curriculum with progressive difficulty:

| Stage | Distance | Obstacles | Traps | Purpose |
|-------|:--------:|:---------:|:-----:|---------|
| medium_with_obs | 2–6m | 3–5 | 15% | Basic navigation + avoidance |
| far_dense_obs | 4–10m | 5–8 | 15% | Long-range through dense fields |
| hardening_traps | 2–8m | 3–5 | 20% | Trap escape under pressure |

Each stage runs for 300 episodes (900 total). Epsilon decays independently per stage from `epsilon_start` to `epsilon_min`.

### Trap Injection

Predefined trap scenarios are injected into normal training at the configured `trap_ratio`:

| Trap | Geometry | Required Strategy |
|------|----------|-------------------|
| U_wall_open_back | U-shaped wall of cylinders, open behind | Reverse out → go around |
| corridor_dead_end | Narrow corridor with dead end | Reverse → exit sideways |
| L_corner | L-shaped obstacle | Perpendicular escape → around corner |

Traps are built from cylinder primitives placed to form walls. Trap results are tracked separately and do not affect stage progression — they are purely for learning difficult scenarios.

### Stuck Detection

Efficiency-based detection identifies oscillation and stagnation:

```
efficiency = |net_displacement| / total_path_length
```

| Behavior | Efficiency | Verdict |
|----------|:----------:|---------|
| Flying to goal | 0.96 | OK |
| Circling obstacle | 0.87 | OK |
| Oscillating | 0.03 | **STUCK** |

When stuck: random action probability increases progressively (15% → 50%), and a growing penalty teaches Q-store that oscillating is bad.

---

## 10. Results

### Training (900 episodes, 3 stages)

| Stage | SR | Collisions | Timeouts | Trap SR | SR (last 50) |
|-------|:--:|:----------:|:--------:|:-------:|:------------:|
| medium_with_obs | 74% | 28 | 50 | 91% | 64% |
| far_dense_obs | 62% | 88 | 26 | 79% | 80% |
| hardening_traps | 64% | 52 | 55 | 95% | 66% |
| **Total** | **67%** | **168** | **131** | **95%** | — |

### Evaluation (unseen scenarios)
Старое
| Scenario | ε = 0.3 | ε = 0.1 |
|----------|:-------:|:-------:|
| eval_medium_with_obs | SR = 70%, col = 12% | SR = 43%, col = 9% |
| eval_far_dense | SR = 61%, col = 14% | SR = 33%, col = 10% |


С новым HNSW stroe 
============================================================
EVALUATION SUMMARY
============================================================
  eval_medium_with_obs          : SR=68% (68/100) col=13 tout=19
  eval_far_dense                : SR=58% (58/100) col=11 tout=31
  

> **Epsilon sensitivity:** At ε = 0.3 (70% Q + 30% heuristic), the system performs best. At ε = 0.1 (90% Q), performance drops significantly — Q-store alone is not yet reliable enough. This mirrors the parent project's finding that the blend of Q-store and heuristic outperforms either alone, and motivates the planned adaptive arbitrator.

### Q-Store Statistics

| Metric | GO Store | AVOID Store |
|--------|:--------:|:-----------:|
| Points | 111K | 154K |
| Update hit rate | 92% | 91% |
| Visits (median) | 17 | 17 |
| Q magnitude | 52 | 57 |
| Q spread | 49 | 53 |
| NN distance (median) | 0.32 | 0.33 |

---

## 11. Known Limitations

### Q-Store Density

With 900 training episodes, the stores contain ~265K points total. The median nearest-neighbor distance of 0.32 indicates sparse coverage of the 28D state space. The parent project's surface Q-stores achieved denser coverage through longer training — the same is expected here with 3000+ episodes.

### Epsilon Sensitivity

The large gap between ε = 0.3 (70% SR) and ε = 0.1 (43% SR) shows Q-store cannot yet operate independently. The adaptive arbitrator from the parent project — which dynamically adjusts source weights based on per-level track records — would address this by automatically increasing heuristic influence when Q underperforms.

### Trap Geometry

Traps are built from discrete cylinders, not solid walls. The drone can sometimes slip between pillars. More realistic obstacle primitives (boxes, meshes) would improve trap fidelity.

### HER Limitation in Traps

HER rewards progress toward the goal, but trap escape often requires initially moving **away** from the goal. The current HER does not reward this retreat phase — it relies on scripted demonstrations for trap knowledge. A two-level HER (reward escape progress, then goal progress) would close this gap.

---

## 12. Planned Development

Following the validated pipeline from the parent project:

### Phase 2: Behavioral Cloning
Extract successful Q-learning trajectories → train SAC actor via supervised learning. The 13 discrete actions collapse into continuous velocity commands (direction angle + speed), mirroring the surface project's 8 tangential directions → continuous angle transformation.

### Phase 3: SAC Training
Warm-start SAC from BC weights → refine with RL. Continuous actions should improve obstacle avoidance smoothness and goal approach precision.

### Phase 4: Adaptive Arbitration
Per-step source selection: Q-store confidence × track record → choose Q, SAC, or heuristic. The parent project demonstrated 85.3% success with blend vs 72.2% with heuristic alone — the same complementarity is expected here.

### Automatic Demonstration Generation
Replace hand-crafted waypoints with RRT path planning through procedurally generated traps. Combined with auto-harvesting of successful escape trajectories from training, this enables unlimited demonstration diversity without manual effort.

### Sim-to-Real Transfer
The body-frame state representation is designed for transfer. A real drone needs only to provide the same 28D state vector from its sensors (IMU for velocity/angular rates, depth camera for obstacle rays, GPS/SLAM for goal direction). The parent project demonstrated 74% success on YCB objects in MuJoCo without retraining — the same transfer mechanism applies.

## 13. Getting Started
- modify src/hybrid_rl/configs/drone_vel_experiment.yaml
- run src/hybrid_rl/envs/run_experiment_drone.py

---
## Citation

If you use this code in your research, please cite:

```bibtex
@software{AlekseyIsaev2026hybridrl,
  author = {Aleksey Isaev},
  title = {Bio-Inspired Hybrid RL for 3D Navigation},
  year = {2026},
  url = {https://github.com/h555yand/hybrid-rl},
  license = {Apache-2.0}
}
```

## License

Copyright 2026 [Aleksey Isaev]

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
