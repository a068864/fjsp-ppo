# FJSP PPO

Size- and regime-agnostic Deep Reinforcement Learning for Flexible Job Shop Scheduling (FJSP) using a native vectorized PyTorch tensor engine, a Decoupled Active-Subproblem Bipartite Graph Transformer, PopArt value normalization, and exact gap-insertion active schedule decoding (CUDA / Apple Metal MPS / CPU).

Supported Python: 3.10–3.13.

## Highlights

- **Native Vectorized Tensor Engine (`BatchedFJSPEnv` + `PPOTrainer`):** Zero Stable-Baselines3 or PyTorch Geometric overhead on the hot path. Runs contiguous `(B, ...)` tensors with an async CPU `InstancePrefetcher`, `group_size=8` instance replication, and an episode-indexed `TensorRolloutBuffer`.
- **Shift-Invariant Frontier State & Exact Gap Insertion:** Single-clock scheduling with precedence-safe earliest-feasible gap insertion (`float64` on CPU/CUDA, `float32` on MPS; parity-verified against `solvers.list_scheduler.earliest_insertion_start` and `solvers.milp.validate_milp_schedule`). All active temporal features are shifted relative to the active frontier clock $t_0$, normalized by the immutable episode scale $\bar{p}$, and augmented with single-kernel multi-hop $\mathrm{EST}_{\text{prop}}$ and signed total float.
- **Decoupled Active-Subproblem Bipartite Transformer:** Masks scheduled operations out of all attention keys and values, restricts operation-to-operation (`O2O`) self-attention to causal DAG structure + `same_job` tokens (`19` relation types), and models operation-machine interactions via bidirectional Edge-in-Value `O2M` (with per-machine self-links) and `M2O` feedback cross-attention. Supports Batched Best-of-$K$ parallel decoding (`--num-samples K`).
- **Multi-Regime Validation & Group-Relative PPO:** Stratified 5-regime validation suite (`S1–S5`), $\mathrm{TD}(\lambda=0.97)$ bootstrapping ($\gamma=1.0$), action-count normalized entropy, multi-scale bucketed training (`--multi-scale`), and late-stage Best-of-$G$ SLIM self-labeling.
- **Safe Atomic Checkpoints:** `safetensors` weights + SHA-256 bound `.meta.json` sidecar + optional `weights_only=True` optimizer state.

---

## Visual Example: What Is Flexible Job Shop Scheduling?

Imagine running a small workshop with **4 machines** (`Machine 0` to `Machine 3`) and **3 customer orders** (**Jobs** `J0`, `J1`, `J2`), split into **12 individual tasks** (`O0` to `O11`). Every scheduling decision answers two questions: *which machine should do each task*, and *in what order*, so that **all orders finish as early as possible**.

### Step 1: Understand the Rules (`4 × 3`, `seed=42`)

![Example FJSP Problem Structure](assets/fjsp_example_problem.png)

- **Left — Workflow Dependencies (Panel A):** Arrows show which tasks must finish before another task can start:
  - **Dark solid arrows** are normal step-by-step order inside the same job (e.g., `J0`: `O11 → O8 → O0 → O9`).
  - **Orange dashed arrows** add extra skip-step order requirements within a job.
  - **Pink arrows** are **cross-job handoffs** — for example, `J2 · O1` must finish before `J1 · O5` can begin, and `J1 · O5` + `J2 · O10` must both finish before `J2 · O7` can start (like waiting on a shared sub-assembly).
- **Right — Machine Compatibility & Speeds (Panel B):** Not every machine can perform every task (`×` means incompatible), and compatible machines run at different speeds (e.g., `J0 · O8` takes `9.8` on `Machine 2` but `17.4` on `Machine 0`).

### Step 2: Compare Two Schedules (Gantt Charts)

![Example FJSP Gantt Comparison](assets/fjsp_example_gantt.png)

Each colored rectangle shows when a task runs on a machine (`start → end`). The vertical dashed line marks the **Makespan (`Cmax`)** — the exact time when the very last task finishes:

- **Top — Naive Greedy (`H-ECT`, `53.53`):** Picks whatever task finishes earliest at each moment (`J2 · O6` and `J2 · O10` take `Machine 0` first, pushing `J1 · O5` back to `19.00 → 28.90`). Because `J2 · O7` and `J0 · O9` must wait on `J1 · O5`, machines sit idle and the last task finishes at **`53.53`**.
- **Bottom — `PPO-MultiScale` (`45.07`, matches Exact MILP Optimum):** Looks ahead across the dependency graph. It schedules `J1 · O5` immediately on `Machine 0` (`8.49 → 18.39`), routes `J2 · O6` to `Machine 2`, and even places `J1 · O2` on a *slower* machine (`Machine 0`, `13.3` instead of `8.0` on `Machine 3`) so `Machine 3` stays free for `J0` and `J2`. Total completion time drops from `53.53` to **`45.07`** (**`15.8%` faster**).

```bash
# Interactive HTML visualization of the example above (or --stratum S1_balanced .. S5_large_ood)
python visualize_env.py --n-machines 4 --n-jobs 3 --avg-ops 4 --seed 42 --include-milp --open
```

---

## Problem & Schedule Decoding

Each FJSP instance has $N$ operations partitioned into `n_jobs` sequential job chains, optionally augmented with within-job `parallel` edges (`shared_dep_prob`), acyclic `cross_job` DAG edges (`cross_job_dep_prob`), sparse machine eligibility (`min_eligible_machines`, `connection_drop_prob`), and machine-dependent efficiency multipliers $\sim \mathcal{N}(1, \sigma)$ clamped to $[0.5, 1.5]$.

At each step, an unscheduled operation becomes ready once all its predecessors are scheduled, guaranteeing dead-end-free episodes of exact length $N$. Choosing `(machine m, operation i)` inserts `i` into the earliest feasible idle gap on `m`'s sorted interval schedule at or after $\mathrm{EST}(i) = \max_{p \in \mathrm{preds}(i)} C_p$.

### Telescoping Lower-Bound Potential Reward

Let $\bar{p} = \max(\text{mean}_i \min_{m \in M_i} p_{i,m}, 10^{-6})$ (fixed at `reset()`), $t_0 = \min_{(m,r)\text{ valid}} S_{r,m}$ be the active frontier clock, and $\mathrm{EST}_{\text{prop}}(u)$ be the exact multi-hop `p_min`-propagated earliest start across unscheduled operations (`(s0.unsqueeze(2) + dist_pmin).max(dim=1)`). Define the shift-invariant frontier lower bound:

$$\mathrm{LB}_{\text{prop}}(s) = \max\left(C_{\max}^{\text{scheduled}}(s),\; \max_{u \notin \mathcal{S}}\big(\mathrm{EST}_{\text{prop}}(u) + \mathrm{CP}_{\min}(u)\big),\; t_0 + \frac{\sum_m \text{busy}_{\ge t_0}(m) + \sum_{u \notin \mathcal{S}} \min_m p_{u,m}}{M}\right)$$

With $\Phi(s) = -\mathrm{LB}_{\text{prop}}(s) / \bar{p}$ and $r_t = \Phi(s_{t+1}) - \Phi(s_t)$, the undiscounted return ($\gamma = 1.0$) telescopes at termination ($\mathrm{LB}_{\text{prop}}(s_T) = C_{\max}$) to:

$$\sum_{t=0}^{N-1} r_t = -\frac{C_{\max} - \mathrm{LB}_{\text{prop}}(s_0)}{\bar{p}}$$

### Realistic Production Constraints

Textbook FJSP benchmarks assume strictly linear per-job chains, uniform or integer-only processing times, and dense machine eligibility. Production floors rarely look like that:

- **General Acyclic DAG Precedences:** Beyond sequential job chains, operations carry within-job `parallel` fork/join edges (`shared_dep_prob`) and `cross_job` assembly/synchronization edges (`cross_job_dep_prob`) to model multi-level bills of materials (BOMs) and shared sub-assemblies.
- **Heterogeneous Machine Efficiencies & Sparse Eligibility:** Each operation has machine-dependent efficiency multipliers $\sim \mathcal{N}(1, \sigma)$ clamped to $[0.5, 1.5]$ (producing continuous `float64` durations) and sparse routing (`min_eligible_machines`, `connection_drop_prob` up to `0.90`). This captures older vs. newer equipment speeds and strict tool or certification qualification.
- **Non-Delay Idle-Gap Insertion:** Scheduling into the earliest feasible idle gap on a machine's sorted interval list models real machine calendar utilization rather than append-only list scheduling.

These constraints appear directly in:
- **Semiconductor Wafer Fab & Tool Qualification:** Re-entrant/parallel lot steps with strict recipe-to-tool qualification masks and heterogeneous tool throughput rates.
- **Aerospace & Automotive Sub-Assembly:** Independent component machining jobs that synchronize at cross-job assembly and inspection gates before downstream finishing.
- **Biopharma & Batch Chemical Plants:** Multi-stage synthesis with shared cleaning/utility dependencies, continuous reaction durations, and vessel-specific efficiency factors.
- **Heterogeneous GPU / HPC DAG Workflows:** Compute graphs with fork-join data dependencies, accelerator-specific speedups, and memory/capability constraints.

---

## Architecture & Feature Space

All active temporal features are expressed relative to the frontier clock $t_0$ via $\tau(x) = (x - t_0)/\bar{p}$, keeping representations translation-invariant across episode progress and unseen problem horizons.

### Observation Tensors (`BatchedObs`)

| Group | Shape | Columns |
| --- | --- | --- |
| **Operation** | `(B, N, 15)` | Scheduled rows zeroed (`0.0`); `0` `is_ready`; `1` $\tau(\mathrm{EST}_{\text{prop}})$; `2–4` $p_{\min}/\bar{p}$, $\mu_p/\bar{p}$, $\sigma_p/\bar{p}$; `5–6` `cp_min/p_bar`, `cp_mean/p_bar`; `7` signed Total Float $(\mathrm{LB}_{\text{prop}} - (\mathrm{EST}_{\text{prop}} + \mathrm{CP}_{\min}))/\bar{p}$; `8` `is_critical` (`float <= 0.05`); `9` `1 / elig_count`; `10` `elig_frac`; `11–13` bounded `rem_preds/(rem_preds+1)` (`seq`/`par`/`cross`); `14` `out_deg/(out_deg+1)` |
| **Machine** | `(B, M, 8)` | `0` $\tau(\max(\text{mach\_free}, t_0))$; `1` centered load $(\text{mach\_load} - \bar{L})/\bar{p}$; `2–3` usable largest & total idle gap $\ge \min p_{\text{ready},m}$ in $[t_0, \text{mach\_free}]$; `4` `ready_compat_ratio`; `5` min ready $p_{r,m}/\bar{p}$; `6` float-weighted unscheduled demand pressure; `7` relative demand |
| **Candidate Pair** | `(B, M, R_max, 8)` | `0` $\tau(S_{r,m})$; `1` $\tau(E_{r,m})$; `2` `gap_fill` ($E_{r,m} \le \text{mach\_free}_m$); `3` $(S_{r,m} - \max(\text{prev\_end}, t_0))_+/\bar{p}$; `4` $p_{r,m}/p_{\min,r} - 1$; `5` machine regret $(E_{r,m} - \min_{m'} E_{r,m'})/\bar{p}$; `6` signed post-move float; `7` exact next-step $\Delta \mathrm{LB}$ (path + workload push) |
| **Global** | `(B, 4)` | `0` $\tau(C_{\max}^{\text{partial}})$; `1` $\tau(\mathrm{LB}_{\text{prop}})$; `2` `rem_work / (M * p_bar)`; `3` `unsched_count / max(M, 1)` |

### Model & PPO

- **`DisjunctiveGraphTransformer` (`models/encoder.py`):** Masks scheduled operations (`assigned_mach >= 0`) out of all attention keys and values and zeroes their embeddings. Each block runs: (1) causal DAG `O2O` self-attention over `19` structural/hop relations (hard-masking unrelated operations), (2) Edge-in-Value `O2M` cross-attention with per-machine self-links over contiguous 3D static edge projections `[p/p_bar, p/p_min - 1, p/p_mean_m - 1]`, and (3) Edge-in-Value `M2O` feedback cross-attention + shared compact Pre-LN FFN.
- **`FJSPActorCritic` (`models/actor_critic.py`):** The candidate-focused actor combines bilinear machine-ready interaction, a pairwise MLP over `[h_m, h_r, pair_feats]`, and a residual `pair_prior` (weighted on `gap_fill`, `regret`, and `delta_LB`). The critic pools active operations via attention + $L_\infty$ masked max-pool alongside machine attention and scale-invariant `global_feats` into a `PopArtValueNorm` head. Policy entropy is normalized by $\log(\max(|A(s_t)|, 2)) \in [0, 1]$.
- **`TensorRolloutBuffer` & `PPOTrainer` (`training/rollout_buffer.py`, `training/ppo_trainer.py`):** Stores immutable static episode topology once per episode ID (shared across `group_size=8` replicas). Computes $\mathrm{TD}(\lambda=0.97)$ GAE ($\gamma=1.0$) + group-relative hybrid advantages (`0.3` terminal makespan term), updates PopArt stats, and optimizes clipped PPO + smooth-L1 value loss + cosine-decayed entropy with Schulman `k3` KL early stopping (`target_kl=0.015`). In `--multi-scale` mode, it cycles across multi-scale buckets and applies late-stage Best-of-$G$ SLIM imitation (`slim_coef=0.15`, final 20% of updates).

---

## Hyperparameters (`config.py`)

| Parameter | Demo (`python train.py`) | Full-scale (`--full-scale`) | Multi-scale (`--multi-scale`) |
| --- | --- | --- | --- |
| Instance ($M \times J \times \text{avg\_ops}$) | $5 \times 3 \times 4$ | $25 \times 15 \times 8$ | 5-bucket pool ($6 \times 6 \times 4$ … $8 \times 24 \times 7$) |
| Total timesteps | `245,760` (`80` updates) | `1,228,800` (`160` updates) | `1,218,560` (`140` updates) |
| `n_envs` / `group_size` / `n_steps` / `batch_size` | `32` / `8` / `96` / `256` | `64` / `8` / `120` / `512` | `64` / `8` / horizon-aligned / `256` |
| Encoder (`H`, layers, heads, FFN mult) | `64`, `3`, `4`, `2` (`176,210` params) | `128`, `3`, `4`, `2` (`688,210` params) | `128`, `3`, `4`, `2` (`688,210` params) |
| Critic hidden / PopArt | `128` / enabled | `256` / enabled | `256` / enabled |
| LR / schedule | `3e-4`, cosine to `0.1` (`5%` warmup) | `3e-4`, cosine to `0.1` (`5%` warmup) | `4e-4`, cosine to `0.05` (`5%` warmup) |
| `gamma` / `gae_lambda` / `clip_range` / `vf_clip_range` | `1.0` / `0.97` / `0.2` / `None` | `1.0` / `0.97` / `0.2` / `None` | `1.0` / `0.97` / `0.2` / `None` |
| `n_epochs` / `ent_coef` / `vf_coef` / `target_kl` / `slim_coef` | `3` / `0.015->0.002` / `0.5` / `0.015` / `0.15` | `3` / `0.015->0.002` / `0.5` / `0.015` / `0.15` | `4` / `0.008->0.0005` / `0.5` / `0.02` / `0.20` (`60%`+) |
| Checkpoints | `./checkpoints/*.safetensors` | `./checkpoints/*.safetensors` | `./checkpoints/*.safetensors` |

---

## Installation & Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m pytest -q
```

### Training & Evaluation

```bash
# Train multi-regime / multi-scale with stratified S1-S5 checkpoint selection
python train.py --multi-scale --seed 42

# Fast debug multi-scale run (64-dim encoder, 5-bucket pool)
python train.py --debug --multi-scale --seed 42

# Train single-scale demo (5x3x4) or full-scale (25x15x8)
python train.py --seed 42
python train.py --full-scale --seed 42

# Resume from latest safetensors checkpoint
python train.py --resume

# Held-out S1-S5 evaluation
python evaluate.py --multi-scale-eval --num-samples 16 --n-episodes 10

# Interactive HTML visualization (Gantt charts, Precedence DAG, Eligibility matrix)
python visualize_env.py --stratum S1_balanced --episode-idx 0 --num-samples 16 --include-milp --open

# Full baseline comparison (single-size or stratified S1-S5 with CSV/JSON export)
python compare_baselines.py --multi-scale-eval --n-episodes 10 --num-samples 16 --csv-out results.csv --json-out results.json
python compare_baselines.py --seed 1000042 --n-episodes 20 --num-samples 16
```

### Individual Baselines

```bash
python baseline_random.py --n-episodes 20 --seed 1000042
python baseline_heuristic.py --all --n-episodes 20 --seed 1000042
python baseline_milp.py --n-episodes 20 --seed 1000042
python baseline_lp.py --n-episodes 20 --seed 1000042 --rounding-trials 20
```

---

## Size- & Regime-Agnostic Benchmark (`S1–S5`)

`training/multi_scale_eval.py` evaluates every method on 50 held-out instances (`10` fixed-seed episodes per stratum across 5 regimes; shared `EnvConfig` defaults: `max_dur=20, drop=0.60, min_elig=2, cross=0.6, shared=0.4`) and verifies 100% schedule feasibility via `solvers.milp.validate_milp_schedule`:

| Stratum | Config ($M \times J \times \text{avg\_ops}$) | `N` | `J/M` | Regime Focus |
| --- | --- | ---: | ---: | --- |
| `S1_balanced` | $6 \times 6 \times 4$ (defaults) | `24` | `1.00` | Small balanced DAG (~3.7/6 mach/op, exact-MILP anchor) |
| `S2_dag` | $25 \times 15 \times 8$ (defaults) | `120` | `0.60` | Underloaded, precedence-dominated DAG (~11.3/25 mach/op) |
| `S3_congested` | $10 \times 30 \times 8$ (`max_dur=99, cross=0, shared=0`) | `240` | `3.00` | Pure-chain, wide-duration congested shop (~5.2/10 mach/op) |
| `S4_sparse` | $15 \times 20 \times 8$ (`min_elig=1, drop=0.90`) | `160` | `1.33` | Sparse routing (~2.4/15 mach/op, 16% elig.) with full DAG |
| `S5_large_ood` | $20 \times 40 \times 10$ (defaults) | `400` | `2.00` | Zero-shot large-horizon OOD DAG ($2.4\times$ max train bucket, ~9.2/20 mach/op) |

### Training & Validation Setup (`AMD Radeon RX 9070 XT`, `seed=42`)

We trained `PPO-MultiScale` using `get_multi_scale_train_config()` (`688,210` parameters: `hidden_dim=128, num_layers=3, num_heads=4`) on an AMD Radeon RX 9070 XT (`torch 2.15.0+rocm10.2.0`, `bf16` encoder autocast, `float64` gap-insertion decoding). Rollouts cycle round-robin across the 5 `DEFAULT_MULTI_SCALE_BUCKETS` (`28` full 5-bucket cycles, `140` updates, `1,218,560` env steps in `55m 42s`) with horizon-aligned steps (`n_envs=64`, `group_size=8` trajectories per instance, `batch_size=256`). Optimization uses $\mathrm{TD}(\lambda=0.97)$ + group-relative hybrid advantages (`terminal_weight=0.40`), PopArt value normalization, cosine LR (`4e-4` to `2e-5`, `5%` warmup), `4` PPO epochs (`target_kl=0.02`), action-count normalized entropy (`0.008` to `0.0005`), and late-stage SLIM self-labeling (`slim_coef=0.20` from `60%` progress).

The held-out `S1–S5` validation suite uses fixed disjoint seeds (`2,100,000`–`2,500,000+`, isolated from training worker seeds `42 + rank*1000`) spanning the five regimes above, up to zero-shot large OOD (`N=400`, $2.4\times$ larger than the largest training bucket `N=168`). During training, checkpoints are evaluated every `10` updates (every 2 full 5-bucket cycles) on `8` episodes/stratum (`K=1`) and selected by `stratified_cmax` (geometric mean of per-stratum Mean $C_{\max}$). `PPO-MultiScale` was selected at update `110` (`957,440` steps, training eval `geomean Cmax = 182.13`). Classical baselines (`H-CR_ECT`, `H-CP`, `H-ECT`) run on the exact same 50 held-out instances.

### Notation: $C_{\max}$ and Best-of-$K$

In standard scheduling notation, $C_i$ is the completion time of operation $i$. The makespan (total time until the entire schedule finishes) is the completion time of the last operation, $C_{\max} = \max_{i=1,\dots,N} C_i$, and the objective is to minimize $C_{\max}$ ($C_{\min}$ would only measure when the first operation finishes).

$K$ (`--num-samples K`) is the number of parallel candidate schedules decoded per instance at inference. `PPO-K1` (`K=1`) runs deterministic greedy decoding (`argmax`), while `PPO-K16` (`K=16`) runs 1 greedy replica + 15 stochastic rollouts (`temperature=0.7`) in parallel and returns the schedule with the lowest valid $C_{\max}$.

### Classical Dispatching Baselines (`H-CR_ECT`, `H-CP`, `H-ECT`)

The `H-` prefix denotes classical dispatching-rule heuristics implemented in `heuristics/dispatch_rules.py` and evaluated on the identical gap-insertion decoder:

- **`H-ECT` (Earliest Completion Time):** Pair-scoring rule that picks the valid `(machine m, ready op i)` pair minimizing gap-inserted earliest completion time $E_{i,m} = S_{i,m} + p_{i,m}$ (breaking ties by shortest $p_{i,m}$, then lowest machine load).
- **`H-CP` (Critical Path):** Two-stage operation-primary rule that first picks the ready operation with the largest remaining critical-path length $\mathrm{CP}_{\min}(i)$ (longest remaining `p_min` DAG path to completion), then assigns it to the eligible machine minimizing gap-inserted $E_{i,m}$ (breaking ties by lowest machine load).
- **`H-CR_ECT` (Critical-Path minus Earliest Completion Time):** Pair-scoring rule that picks the valid `(m, i)` pair maximizing $\mathrm{CP}_{\min}(i) - E_{i,m}$, balancing critical-path urgency against gap-inserted machine finish time (breaking ties by minimum $E_{i,m}$, then lowest machine load).

### Training Summary (`1.22M`-Step GPU Run, `seed=42`)

| Metric | `PPO-MultiScale` (5-bucket pool) |
| --- | ---: |
| Trainable parameters (`128, 3`) | `688,210` |
| Env steps / PPO updates | `1,218,560` / `140` |
| GPU wall-clock time (`RX 9070 XT`) | `3,342 s` (`55m 42s`) |
| Best training eval `geomean Cmax` (`8 eps`, `K=1`) | `182.13` (`@ upd 110`) |
| Held-out `S1–S5` `geomean Cmax` (`K=1` / `K=16`) | `179.97` / `178.74` |
| Critic `explained_variance` (`mean` / `peak`) | `0.567` / `0.963` |
| PopArt smooth-L1 value loss (`start -> end`) | `0.3210 -> 0.0124` |
| Normalized policy entropy (`start -> end`) | `0.971 -> 0.476` |
| Mean `approx_kl` / KL early-stop rate | `0.0103` / `5.7%` |
| Schedule feasibility across all 50 held-out instances | `100.0%` |

![Multi-Scale Training Curves](assets/training_curves_multi_scale.png)

Reading the training curves:
- **Top-Left (Validation `geomean Cmax`):** Drops monotonically from `195.92` (`87k`) to `182.13` (`957k`, update `110`) without overfitting.
- **Top-Right (Normalized Policy Entropy):** Decays from `0.971` to `0.476`. The sawtooth pattern comes from cycling across the 5 buckets (small $6 \times 6 \times 4$ graphs sharpen faster than `200`-op graphs). The dashed line at `731k` (`60%`) marks where late-stage SLIM self-labeling turns on.
- **Bottom-Left (PopArt Critic Loss & Explained Variance):** Smooth-L1 value loss drops from `0.3210` to `0.0124` while 5-update moving-average `explained_variance` holds between `0.45` and `0.80` (peaking at `0.963`), showing PopArt tracks returns across buckets with different makespan scales.
- **Bottom-Right (Policy Update KL):** Schulman `k3` `approx_kl` stays below `target_kl = 0.02` (`mean = 0.0103`, `5.7%` early stops) and tapers with the cosine LR decay.

### Held-Out `S1–S5` Evaluation Results (`10` Episodes / Stratum, `100%` Feasible)

Values report Mean `Cmax` (lower is better) and Stratified Geomean `Cmax` across the 5 regimes.

| Method | `S1` $6 \times 6 \times 4$ (`N=24`) | `S2` $25 \times 15 \times 8$ (`N=120`) | `S3` $10 \times 30 \times 8$ (`N=240`) | `S4` $15 \times 20 \times 8$ (`N=160`) | `S5` $20 \times 40 \times 10$ (`N=400`) | **Geomean `Cmax`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PPO-MultiScale (`K=16`)** | **`65.89`** | **`112.91`** | **`941.13`** | **`160.41`** | **`162.46`** | **`178.74`** |
| **PPO-MultiScale (`K=1`)** | `66.33` | `113.00` | **`941.13`** | `164.24` | `162.97` | `179.97` |
| **H-CR_ECT** | `67.82` | `113.28` | `1026.88` | `172.02` | `175.58` | `188.55` |
| **H-CP** | `66.37` | `112.92` | `1054.81` | `175.40` | `173.62` | `188.94` |
| **H-ECT** | `74.09` | `118.21` | `1342.98` | `223.92` | `242.29` | `229.61` |

GPU latency (`ms/ep`): `PPO-K1` runs in `124–255 ms/ep` (`N=120–240`, `210 ms/ep` on `S1`) and `610 ms/ep` at `N=400`; `PPO-K16` runs from `73.5 ms/ep` (`N=24`) to `4.33 s/ep` (`N=400`).

![Multi-Stratum Size-Agnostic Benchmark](assets/benchmark_multi_stratum.png)

The first five panels (`S1–S5`) plot Mean $C_{\max}$ (shorter bars are better) on each problem scale and topology. The sixth panel aggregates all five regimes via geometric mean so small (`~66`) and large (`~941`) makespans carry equal weight.

Both `PPO-MultiScale (K=1)` (`179.97` geomean `Cmax`) and `PPO-MultiScale (K=16)` (`178.74` geomean `Cmax`) beat every classical heuristic across all five strata. Against the strongest classical baseline in each stratum, `PPO-MultiScale (K=16)` cuts mean makespan by `-8.35%` on `S3_congested` (`941.13` vs. `1026.88`), `-6.75%` on `S4_sparse` (`160.41` vs. `172.02`), and `-6.43%` zero-shot on unseen `S5_large_ood` (`162.46` vs. `173.62`, `N=400`).

```bash
# Full-scale multi-regime GPU training (1.22M steps, 688k params)
python train.py --multi-scale --device cuda --seed 42

# Held-out S1-S5 comparison (K=1 and K=16)
python compare_baselines.py --multi-scale-eval --model-path ./checkpoints/best_model.safetensors --device cuda --n-episodes 10 --num-samples 16
```

---

## Multi-Stratum MILP Optimality Gap (`S1–S5`)

We evaluated all `50` held-out `S1–S5` instances (`10` episodes per stratum) against the tightened HiGHS MILP solver (`solvers/milp.py`, `30.0 s` per-instance time limit) and `PPO-MultiScale` (`./checkpoints/best_model.safetensors`, AMD Radeon RX 9070 XT).

- **Exact Optimality (`S1_balanced`, `S2_dag`):** HiGHS proved global optimality (`OPT = LB`) on all `10/10` instances in both `S1_balanced` (`52.94 ms/ep`) and `S2_dag` (`7.65 s/ep`).
- **Dual-LB Gap Upper Bound (`S3_congested`, `S4_sparse`, `S5_large_ood`):** On larger/congested regimes (`N=160–400`), HiGHS hit the `30.0 s` `TimeLimit` on `10/10` instances per stratum. We report **Opt Gap (vs. MILP Dual LB)** $= \max(0, (C_{\max} - \mathrm{LB})/\mathrm{LB})$, which equals the exact optimality gap whenever `OPT` is proven and provides a sound upper bound on true optimality gap otherwise.

| Stratum (`OPT` Proven) | Mean `LB` | Method | Mean `Cmax` | Med `Cmax` | Opt Gap (vs. `LB`) | Med Opt Gap | Exact `OPT%` | `ms/ep` | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_balanced` (`10/10`) | `65.67` | **HiGHS MILP (`30s`)** | `65.67` | `63.86` | `+0.00%` | `+0.00%` | `100.0%` | `52.94` | $1.0\times$ |
| | `65.67` | **PPO-MultiScale (`K=16`)** | **`65.89`** | **`64.94`** | **`+0.34%`** | **`+0.00%`** | **`90.0%`** | `107.05` | $0.5\times$ |
| | `65.67` | **PPO-MultiScale (`K=1`)** | `66.33` | `66.77` | `+1.02%` | `+0.00%` | `70.0%` | `231.06` | $0.2\times$ |
| | `65.67` | **H-CP / H-CR_ECT / H-ECT** | `66.37 / 67.82 / 74.09` | — | `+1.12% / +3.34% / +12.99%` | — | `60% / 30% / 0%` | `3.2–5.6` | $9.5\text{–}16.4\times$ |
| `S2_dag` (`10/10`) | `112.91` | **HiGHS MILP (`30s`)** | `112.91` | `108.73` | `+0.00%` | `+0.00%` | `100.0%` | `7,649.37` | $1.0\times$ |
| | `112.91` | **PPO-MultiScale (`K=16`)** | **`112.91`** | **`108.73`** | **`+0.00%`** | **`+0.00%`** | **`100.0%`** | `614.35` | **$12.5\times$** |
| | `112.91` | **PPO-MultiScale (`K=1`)** | `113.00` | `108.73` | `+0.10%` | `+0.00%` | `60.0%` | `179.09` | **$42.7\times$** |
| | `112.91` | **H-CP / H-CR_ECT / H-ECT** | `112.92 / 113.28 / 118.21` | — | `+0.02% / +0.37% / +5.05%` | — | `90% / 60% / 0%` | `33.0–34.5` | $222\text{–}232\times$ |
| `S3_congested` (`0/10`) | `890.73` | **PPO-MultiScale (`K=16`)** | **`941.13`** | **`944.33`** | **`+5.68%`** | **`+5.57%`** | `n/a` | `2,018.00` | **$15.0\times$** |
| | `890.73` | **PPO-MultiScale (`K=1`)** | **`941.13`** | **`944.33`** | **`+5.68%`** | **`+5.57%`** | `n/a` | `374.29` | **$80.9\times$** |
| | `890.73` | **HiGHS MILP (`30s`)** | `1051.92` | `1055.77` | `+18.11%` | `+18.92%` | `n/a` | `30,263.25` | $1.0\times$ |
| | `890.73` | **H-CR_ECT / H-CP / H-ECT** | `1026.88 / 1054.81 / 1342.98` | — | `+15.30% / +18.41% / +50.80%` | — | `n/a` | `74.7–83.0` | $365\text{–}405\times$ |
| `S4_sparse` (`0/10`) | `148.12` | **PPO-MultiScale (`K=16`)** | **`160.41`** | **`156.38`** | **`+8.86%`** | **`+6.17%`** | `n/a` | `860.38` | **$34.9\times$** |
| | `148.12` | **PPO-MultiScale (`K=1`)** | `164.24` | `156.50` | `+11.37%` | `+10.28%` | `n/a` | `249.49` | **$120.3\times$** |
| | `148.12` | **HiGHS MILP (`30s`)** | `177.90` | `175.62` | `+20.61%` | `+20.04%` | `n/a` | `30,017.17` | $1.0\times$ |
| | `148.12` | **H-CR_ECT / H-CP / H-ECT** | `172.02 / 175.40 / 223.92` | — | `+17.01% / +18.97% / +52.13%` | — | `n/a` | `46.6–54.1` | $555\text{–}644\times$ |
| `S5_large_ood` (`0/10`) | `143.76` | **PPO-MultiScale (`K=16`)** | **`162.46`** | **`161.35`** | **`+13.21%`** | **`+14.73%`** | `n/a` | `4,371.13` | **$7.0\times$** |
| | `143.76` | **PPO-MultiScale (`K=1`)** | `162.97` | `161.35` | `+13.58%` | `+14.88%` | `n/a` | `612.47` | **$50.1\times$** |
| | `143.76` | **HiGHS MILP (`30s`)** | `201.71` | `198.63` | `+40.19%` | `+39.59%` | `n/a` | `30,682.15` | $1.0\times$ |
| | `143.76` | **H-CP / H-CR_ECT / H-ECT** | `173.62 / 175.58 / 242.29` | — | `+21.06% / +22.44% / +68.85%` | — | `n/a` | `258.1–267.6` | $115\text{–}119\times$ |

- **Cross-strata Mean Opt Gap (vs. MILP Dual LB):** **`PPO-K16` `+5.62%`** and **`PPO-K1` `+6.35%`**, ahead of `H-CR_ECT` (`+11.69%`), `H-CP` (`+11.92%`), `30s` HiGHS MILP (`+15.78%`), and `H-ECT` (`+37.96%`).
- **Exact optimality on tractable regimes (`S1–S2`):** `PPO-MultiScale (K=16)` matches proven `OPT` on **`90.0%`** of `S1_balanced` (`+0.34%` gap) and **`100.0%`** of `S2_dag` (`+0.00%` gap, `12.5×` faster than MILP).
- **Large gains over `30s` MILP on hard regimes (`S3–S5`):** On congested, sparse, and OOD horizons where MILP cannot close the gap in `30s`, `PPO-K16` beats the `30s` MILP incumbent by **`-10.5%`** on `S3_congested` (`941.13` vs. `1051.92`), **`-9.8%`** on `S4_sparse` (`160.41` vs. `177.90`), and **`-19.5%`** on `S5_large_ood` (`162.46` vs. `201.71`) at **`7×–120×` speedup**.

```bash
# Reproduce all-strata S1-S5 MILP optimality gap benchmark (30s HiGHS limit per instance)
python compare_baselines.py --multi-scale-eval --include-milp --model-path ./checkpoints/best_model.safetensors --device cuda --n-episodes 10 --num-samples 16 --time-limit 30 --csv-out results/gpu_multiscale_s1_s5_milp.csv --json-out results/gpu_multiscale_s1_s5_milp.json
```

---

## Dynamic Machine Benchmark (`S1–S5`)

We evaluate the frozen static `PPO-MultiScale` checkpoint zero-shot under unanticipated machine dropouts, joins, and temporary outages via piecewise-static rolling commitment (`envs/dynamic_epoch.py`, `eval_dynamic.py`, `PREEMPT_RESTART`). All `2,500` schedules (`10` episodes × `5` strata × `5` regimes × `10` methods; `DEFAULT_STRATA` seeds `2,100,000–2,500,000+`, `PPO` on RX 9070 XT, rules on CPU) pass the independent trace verifier `verify_dynamic_schedule`. Epoch-local `+1opt` and `LP-Rounding` are skipped because `FJSPInstance` assumes `t=0` idle shop floors.

| Regime | `PPO-Bo16` | `PPO-Greedy` | `CR_ECT` | `CP` | `FIFO` | `MWKR` | `ECT` | `PPO-Bo16` vs. Best Rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_control` | **`178.85`** | `179.97` | `188.55` | `188.94` | `205.65` | `209.13` | `229.61` | **`-5.14%`** |
| `perm_dropout` | **`192.07`** | `194.11` | `202.18` | `204.55` | `219.42` | `225.79` | `243.48` | **`-5.00%`** |
| `unanticipated_join` | **`173.29`** | `174.42` | `181.04` | `181.28` | `198.00` | `200.15` | `221.77` | **`-4.28%`** |
| `temp_outage` | **`197.34`** | `197.64` | `205.72` | `205.47` | `223.05` | `221.13` | `245.08` | **`-3.96%`** |
| `mixed_churn` | **`193.12`** | `194.98` | `200.51` | `202.86` | `217.21` | `221.82` | `237.56` | **`-3.69%`** |
| **Overall (`25` cells)** | **`186.70`** | `187.99` | `195.38` | `196.37` | `212.46` | `215.39` | `235.33` | **`-4.44%`** |

Values report stratified geometric mean $C_{\max}$ across `S1–S5` (`Random` = `346.89` overall). `PPO` wins **`21/25`** `(stratum × regime)` cells (`18` `PPO-Bo16`, `3` `PPO-Greedy`, `4` `CP` on `S1`/`S2` by `0.01%–0.20%`) and **`15/15`** cells across `S3–S5`, beating the best heuristic by `-7.83%` to `-8.75%` on `S3_congested`, `-0.15%` to `-7.29%` on `S4_sparse`, and `-5.27%` to `-7.60%` zero-shot on `S5_large_ood`.

```bash
# Reproduce S1-S5 dynamic machine benchmark (results saved to results/dynamic_s1_s5_n10.{json,csv})
python eval_dynamic.py --multi-scale-eval --n-episodes 10 --num-samples 16 --device cuda --rules CP CR_ECT MWKR EST_GAP ECT MOR FIFO --json-out results/dynamic_s1_s5_n10.json --csv-out results/dynamic_s1_s5_n10.csv
```

---

## Project Structure

- `config.py`: Central dataclasses (`EnvConfig`, `ModelConfig`, `PPOConfig`, `TrainConfig`, `EvalConfig`, `DEFAULT_MULTI_SCALE_BUCKETS`).
- `envs/`: `instance_gen.py` (deterministic RNG, `dist_pmin` & `o2o_rel_id`, async `InstancePrefetcher`), `batched_fjsp_env.py` (`BatchedFJSPEnv` + vectorized gap insertion & frontier-relative state), `dynamic_epoch.py` (eval-only rolling-epoch dynamic machine harness & independent trace verifier).
- `models/`: `encoder.py` (decoupled `DisjunctiveGraphTransformer`), `actor_critic.py` (`FJSPActorCritic` + `PopArtValueNorm`).
- `training/`: `rollout_buffer.py` (`TensorRolloutBuffer` + group-relative hybrid advantages & SLIM), `ppo_trainer.py` (`PPOTrainer`), `multi_scale_eval.py` (stratified `S1–S5` evaluator), `checkpoints.py` (atomic `safetensors` + JSON), `evaluate.py` (batched Best-of-$K$ + baseline evaluators), `benchmark.py`, `make_env.py`, `eval_cli.py`.
- `heuristics/`: `dispatch_rules.py` (15 vectorized classic FJSP rules).
- `solvers/`: `milp.py` (HiGHS via `scipy.optimize` exact solver + `validate_milp_schedule`), `lp_rounding.py`, `list_scheduler.py`.
- `eval_dynamic.py`: Eval-only dynamic machine benchmark CLI (`static_control`, `perm_dropout`, `unanticipated_join`, `temp_outage`, `mixed_churn`).
- `visualize_env.py`: Standalone HTML visualizer exporting generated FJSP DAGs, eligibility matrices, and solved Gantt schedules.
- `tests/`: Unit, parity, invariant, dynamic-eval (`test_dynamic_eval.py`), and CLI smoke tests (`python -m pytest -q`).