"""Legacy-exact FJSP instance generator, static graph builder, and async prefetcher."""

from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from config import EnvConfig

# Dependency codes on adjacency matrix (0 = none)
DEP_SEQ = 1
DEP_PAR = 2
DEP_CROSS = 3

# Causal Operation-to-Operation relation IDs for Stage 2 decoupled encoder
O2O_MASKED = 0
O2O_SELF = 1
O2O_SEQ_PRED = 2
O2O_SEQ_SUCC = 3
O2O_PAR_PRED = 4
O2O_PAR_SUCC = 5
O2O_CROSS_PRED = 6
O2O_CROSS_SUCC = 7
O2O_ANCESTOR_2 = 8
O2O_ANCESTOR_3 = 9
O2O_ANCESTOR_4 = 10
O2O_ANCESTOR_5_7 = 11
O2O_ANCESTOR_8P = 12
O2O_DESCENDANT_2 = 13
O2O_DESCENDANT_3 = 14
O2O_DESCENDANT_4 = 15
O2O_DESCENDANT_5_7 = 16
O2O_DESCENDANT_8P = 17
O2O_SAME_JOB_OTHER = 18
NUM_O2O_RELS = 19


@dataclass(frozen=True)
class StaticInstanceData:
    """Immutable static FJSP instance tensors and precomputed DAG statistics."""

    seed: int
    n_operations: int
    n_machines: int
    n_jobs: int
    time_step: float
    base_times: np.ndarray  # float64[N]
    efficiency: np.ndarray  # float32[N, M]
    proc_times: np.ndarray  # float64[N, M]
    elig_mask: np.ndarray  # bool[N, M]
    adj_pred: np.ndarray  # bool[N, N], adj_pred[u, v] == True iff u -> v
    dep_type: np.ndarray  # uint8[N, N]
    job_id: np.ndarray  # int64[N]
    same_job: np.ndarray  # bool[N, N]
    job_sequences: Tuple[Tuple[int, ...], ...]
    precedences: Tuple[Tuple[int, int], ...]
    topo_order: np.ndarray  # int64[N]
    p_min: np.ndarray  # float64[N]
    p_mean: np.ndarray  # float64[N]
    p_std: np.ndarray  # float64[N]
    p_bar: float
    cp_min: np.ndarray  # float64[N]
    cp_mean: np.ndarray  # float64[N]
    in_deg: np.ndarray  # int32[N]
    in_deg_by_type: np.ndarray  # float32[N, 3]
    out_deg: np.ndarray  # float32[N]
    elig_frac: np.ndarray  # float32[N]
    dist_pmin: np.ndarray  # float64[N, N], longest p_min path excluding target
    o2o_rel_id: np.ndarray  # int8[N, N]


def _create_job_sequences(
    np_rng: np.random.RandomState,
    n_jobs: int,
    avg_operations_per_job: int,
    n_operations: int,
) -> List[List[int]]:
    """Partition all operations into ``n_jobs`` non-empty job sequences (legacy exact)."""
    operations = list(range(n_operations))
    np_rng.shuffle(operations)

    raw = [
        max(1, int(np_rng.poisson(avg_operations_per_job)))
        for _ in range(n_jobs)
    ]
    while sum(raw) > n_operations:
        idx = int(np.argmax(raw))
        if raw[idx] > 1:
            raw[idx] -= 1
        else:
            break
    while sum(raw) < n_operations:
        idx = int(np_rng.randint(0, n_jobs))
        raw[idx] += 1

    job_sequences: List[List[int]] = []
    cursor = 0
    for size in raw:
        job_ops = operations[cursor : cursor + size]
        cursor += size
        np_rng.shuffle(job_ops)
        job_sequences.append(job_ops)
    return job_sequences


def _kahn_order(deps: Sequence[Tuple[int, int]], n_operations: int) -> List[int]:
    """Kahn / BFS topological order over ``0..n_operations-1``."""
    adj: List[List[int]] = [[] for _ in range(n_operations)]
    indeg = [0] * n_operations
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    queue_bfs: deque[int] = deque(op for op in range(n_operations) if indeg[op] == 0)
    order: List[int] = []
    while queue_bfs:
        current = queue_bfs.popleft()
        order.append(current)
        for neighbor in adj[current]:
            indeg[neighbor] -= 1
            if indeg[neighbor] == 0:
                queue_bfs.append(neighbor)
    return order


def _create_enhanced_dependencies(
    np_rng: np.random.RandomState,
    job_sequences: Sequence[Sequence[int]],
    n_operations: int,
    shared_dep_prob: float,
    cross_job_dep_prob: float,
) -> List[Tuple[int, int, int]]:
    """Build sequential / parallel / cross-job DAG edges without cycles (legacy exact)."""
    op_to_job = [0] * n_operations
    for job_idx, seq in enumerate(job_sequences):
        for op in seq:
            op_to_job[op] = job_idx

    deps: List[Tuple[int, int, int]] = []
    seen_pairs: Set[Tuple[int, int]] = set()
    reach: List[int] = [1 << op for op in range(n_operations)]

    def _reaches(src: int, dst: int) -> bool:
        return ((reach[src] >> dst) & 1) != 0

    def _try_add(u: int, v: int, dtype: int, *, allow_transitive: bool = False) -> bool:
        pair = (u, v)
        if pair in seen_pairs:
            return False
        if _reaches(v, u):
            return False
        if _reaches(u, v) and not allow_transitive:
            return False
        deps.append((u, v, dtype))
        seen_pairs.add(pair)
        rv = reach[v]
        bit_u = 1 << u
        for src in range(n_operations):
            if reach[src] & bit_u:
                reach[src] |= rv
        return True

    for seq in job_sequences:
        for i in range(len(seq) - 1):
            _try_add(seq[i], seq[i + 1], DEP_SEQ)

    for seq in job_sequences:
        job_length = len(seq)
        for i in range(job_length - 2):
            for j in range(i + 2, job_length):
                if np_rng.rand() >= shared_dep_prob:
                    continue
                _try_add(seq[i], seq[j], DEP_PAR, allow_transitive=True)

    pair_deps = [(f, t) for f, t, _ in deps]
    topo = _kahn_order(pair_deps, n_operations)
    op_order = [0] * n_operations
    for rank, op in enumerate(topo):
        op_order[op] = rank

    ops_list = list(range(n_operations))
    n_cross_deps = int(n_operations * cross_job_dep_prob)
    attempts = 0
    max_attempts = max(n_cross_deps * 3, 1)
    added_cross_deps = 0

    while added_cross_deps < n_cross_deps and attempts < max_attempts:
        attempts += 1
        from_op = int(np_rng.choice(ops_list))
        from_job = op_to_job[from_op]
        from_rank = op_order[from_op]

        eligible_targets = [
            to_op
            for to_op in ops_list
            if (from_op, to_op) not in seen_pairs
            and op_to_job[to_op] != from_job
            and op_order[to_op] > from_rank
            and not _reaches(from_op, to_op)
        ]
        if not eligible_targets:
            continue

        to_op = int(np_rng.choice(eligible_targets))
        if _try_add(from_op, to_op, DEP_CROSS):
            added_cross_deps += 1

    return deps


def build_static_instance_data(
    *,
    seed: int,
    n_operations: int,
    n_machines: int,
    n_jobs: int,
    time_step: float,
    base_times: np.ndarray,
    efficiency: np.ndarray,
    proc_times: np.ndarray,
    elig_mask: np.ndarray,
    job_sequences: Sequence[Sequence[int]],
    typed_deps: Sequence[Tuple[int, int, int]],
) -> StaticInstanceData:
    """Build ``StaticInstanceData`` and derived DAG statistics from raw arrays."""
    n_ops = int(n_operations)
    n_mach = int(n_machines)
    n_j = int(n_jobs)
    base_times_arr = np.asarray(base_times, dtype=np.float64)
    efficiency_arr = np.asarray(efficiency, dtype=np.float32)
    proc_times_arr = np.asarray(proc_times, dtype=np.float64)
    elig_arr = np.asarray(elig_mask, dtype=bool)

    adj_pred = np.zeros((n_ops, n_ops), dtype=bool)
    dep_type = np.zeros((n_ops, n_ops), dtype=np.uint8)
    in_deg = np.zeros(n_ops, dtype=np.int32)
    in_deg_by_type = np.zeros((n_ops, 3), dtype=np.float32)
    out_deg = np.zeros(n_ops, dtype=np.float32)
    precedences_list: List[Tuple[int, int]] = []
    preds: List[List[int]] = [[] for _ in range(n_ops)]
    succs: List[List[int]] = [[] for _ in range(n_ops)]

    for u, v, dtype in typed_deps:
        u_i, v_i, dt_i = int(u), int(v), int(dtype)
        adj_pred[u_i, v_i] = True
        dep_type[u_i, v_i] = dt_i
        in_deg[v_i] += 1
        in_deg_by_type[v_i, dt_i - 1] += 1.0
        out_deg[u_i] += 1.0
        precedences_list.append((u_i, v_i))
        preds[v_i].append(u_i)
        succs[u_i].append(v_i)

    topo_order = np.asarray(_kahn_order(precedences_list, n_ops), dtype=np.int64)

    job_id = np.zeros(n_ops, dtype=np.int64)
    for j_idx, seq in enumerate(job_sequences):
        for op in seq:
            job_id[op] = j_idx
    same_job = job_id[:, None] == job_id[None, :]

    # Processing-time stats over eligible machines only
    p_masked_inf = np.where(elig_arr, proc_times_arr, np.inf)
    p_min = np.min(p_masked_inf, axis=1)
    elig_count = elig_arr.sum(axis=1).astype(np.float64)
    p_sum = np.where(elig_arr, proc_times_arr, 0.0).sum(axis=1)
    p_mean = p_sum / np.maximum(elig_count, 1.0)
    diff_sq = np.where(elig_arr, (proc_times_arr - p_mean[:, None]) ** 2, 0.0)
    p_std = np.sqrt(diff_sq.sum(axis=1) / np.maximum(elig_count, 1.0))
    p_bar = max(float(p_min.mean()) if n_ops > 0 else 1.0, 1e-6)

    # Reverse-topological critical paths (self + longest successor path)
    cp_min = p_min.copy()
    cp_mean = p_mean.copy()
    for u in reversed(topo_order.tolist()):
        s_list = succs[u]
        if s_list:
            cp_min[u] = p_min[u] + float(cp_min[s_list].max())
            cp_mean[u] = p_mean[u] + float(cp_mean[s_list].max())

    elig_frac = (elig_count / float(max(n_mach, 1))).astype(np.float32)

    # Exact all-pairs longest p_min-weighted path excluding target p_min[v]
    dist_pmin = np.full((n_ops, n_ops), -np.inf, dtype=np.float64)
    np.fill_diagonal(dist_pmin, 0.0)
    inf_hop = n_ops + 1
    hop_dist = np.full((n_ops, n_ops), inf_hop, dtype=np.int32)
    np.fill_diagonal(hop_dist, 0)
    for v in topo_order.tolist():
        p_list = preds[v]
        if p_list:
            cand = dist_pmin[:, p_list] + p_min[p_list][None, :]
            dist_pmin[:, v] = np.maximum(dist_pmin[:, v], cand.max(axis=1))
            hop_dist[:, v] = np.minimum(hop_dist[:, v], (hop_dist[:, p_list] + 1).min(axis=1))

    o2o_rel_id = np.zeros((n_ops, n_ops), dtype=np.int8)
    o2o_rel_id[same_job] = O2O_SAME_JOB_OTHER
    # hop_dist[u, v] = shortest directed path length u ->+ v.
    # Row u attending to col v: v is descendant of u.
    # Row v attending to col u (hop_dist.T): u is ancestor of v.
    hop_t = hop_dist.T
    for lo, hi, desc_code, anc_code in (
        (2, 2, O2O_DESCENDANT_2, O2O_ANCESTOR_2),
        (3, 3, O2O_DESCENDANT_3, O2O_ANCESTOR_3),
        (4, 4, O2O_DESCENDANT_4, O2O_ANCESTOR_4),
        (5, 7, O2O_DESCENDANT_5_7, O2O_ANCESTOR_5_7),
        (8, n_ops, O2O_DESCENDANT_8P, O2O_ANCESTOR_8P),
    ):
        o2o_rel_id[(hop_dist >= lo) & (hop_dist <= hi)] = desc_code
        o2o_rel_id[(hop_t >= lo) & (hop_t <= hi)] = anc_code

    seq_mask = dep_type == DEP_SEQ
    par_mask = dep_type == DEP_PAR
    cross_mask = dep_type == DEP_CROSS
    o2o_rel_id[seq_mask] = O2O_SEQ_SUCC
    o2o_rel_id[seq_mask.T] = O2O_SEQ_PRED
    o2o_rel_id[par_mask] = O2O_PAR_SUCC
    o2o_rel_id[par_mask.T] = O2O_PAR_PRED
    o2o_rel_id[cross_mask] = O2O_CROSS_SUCC
    o2o_rel_id[cross_mask.T] = O2O_CROSS_PRED
    np.fill_diagonal(o2o_rel_id, O2O_SELF)

    return StaticInstanceData(
        seed=int(seed),
        n_operations=n_ops,
        n_machines=n_mach,
        n_jobs=n_j,
        time_step=float(time_step),
        base_times=base_times_arr,
        efficiency=efficiency_arr,
        proc_times=proc_times_arr,
        elig_mask=elig_arr,
        adj_pred=adj_pred,
        dep_type=dep_type,
        job_id=job_id,
        same_job=same_job,
        job_sequences=tuple(tuple(int(op) for op in seq) for seq in job_sequences),
        precedences=tuple(precedences_list),
        topo_order=topo_order,
        p_min=p_min,
        p_mean=p_mean,
        p_std=p_std,
        p_bar=p_bar,
        cp_min=cp_min,
        cp_mean=cp_mean,
        in_deg=in_deg,
        in_deg_by_type=in_deg_by_type,
        out_deg=out_deg,
        elig_frac=elig_frac,
        dist_pmin=dist_pmin,
        o2o_rel_id=o2o_rel_id,
    )


def generate_instance(env_cfg: EnvConfig, seed: int) -> StaticInstanceData:
    """Generate one FJSP instance matching the legacy RNG draw sequence."""
    n_ops = int(env_cfg.n_operations)
    n_mach = int(env_cfg.n_machines)
    n_jobs = int(env_cfg.n_jobs)

    np_rng = np.random.RandomState(int(seed))
    torch_gen = torch.Generator(device="cpu")
    torch_gen.manual_seed(int(np_rng.randint(0, 2**31 - 1)))

    # 1. Job sequences
    job_seqs = _create_job_sequences(
        np_rng,
        n_jobs=n_jobs,
        avg_operations_per_job=int(env_cfg.avg_operations_per_job),
        n_operations=n_ops,
    )

    # 2. Enhanced DAG dependencies
    typed_deps = _create_enhanced_dependencies(
        np_rng,
        job_sequences=job_seqs,
        n_operations=n_ops,
        shared_dep_prob=float(env_cfg.shared_dep_prob),
        cross_job_dep_prob=float(env_cfg.cross_job_dep_prob),
    )

    # 3. Eligibility matrix (exact legacy CPU torch.Generator draws)
    keep_k = min(int(env_cfg.min_eligible_machines), n_mach)
    scores = torch.rand((n_ops, n_mach), generator=torch_gen, device="cpu")
    perm = torch.argsort(scores, dim=1)
    elig_t = torch.zeros((n_ops, n_mach), dtype=torch.bool, device="cpu")
    elig_t.scatter_(1, perm[:, :keep_k], True)
    extra = n_mach - keep_k
    if extra > 0:
        keep = (
            torch.rand((n_ops, extra), generator=torch_gen, device="cpu")
            > float(env_cfg.connection_drop_prob)
        )
        elig_t.scatter_(1, perm[:, keep_k:], keep)
    elig_mask = elig_t.numpy()

    # 4. Efficiency modifiers (exact legacy CPU torch.Generator draws)
    modifiers = torch.normal(
        mean=torch.ones((n_ops, n_mach), dtype=torch.float32, device="cpu"),
        std=float(env_cfg.compatible_efficiency_std)
        * torch.ones((n_ops, n_mach), dtype=torch.float32, device="cpu"),
        generator=torch_gen,
    ).clamp(min=0.5, max=1.5)
    efficiency = modifiers.numpy().astype(np.float32, copy=False)

    # 5. Base durations (exact legacy CPU torch.Generator draws)
    mean_t = torch.tensor(float(env_cfg.max_operation_duration) / 2.0, device="cpu")
    std_t = torch.tensor(float(env_cfg.max_operation_duration) / 4.0, device="cpu")
    loc = torch.log(mean_t / torch.sqrt(1.0 + (std_t / mean_t) ** 2))
    scale = torch.sqrt(torch.log(1.0 + (std_t / mean_t) ** 2))
    normal_sample = loc + scale * torch.randn((n_ops, 1), generator=torch_gen, device="cpu")
    log_normal_sample = torch.exp(normal_sample)
    base_times_t = float(env_cfg.time_step) * torch.clamp(
        log_normal_sample,
        min=1.0,
        max=float(env_cfg.max_operation_duration),
    )
    base_times = base_times_t.squeeze(1).numpy().astype(np.float64)

    proc_times = base_times[:, None] * efficiency.astype(np.float64)

    return build_static_instance_data(
        seed=int(seed),
        n_operations=n_ops,
        n_machines=n_mach,
        n_jobs=n_jobs,
        time_step=float(env_cfg.time_step),
        base_times=base_times,
        efficiency=efficiency,
        proc_times=proc_times,
        elig_mask=elig_mask,
        job_sequences=job_seqs,
        typed_deps=typed_deps,
    )


def static_to_fjsp_instance(data: StaticInstanceData):
    """Convert ``StaticInstanceData`` to ``solvers.milp.FJSPInstance``."""
    from solvers.milp import FJSPInstance

    return FJSPInstance(
        n_operations=data.n_operations,
        n_machines=data.n_machines,
        proc_times=data.proc_times.copy(),
        eligibility=data.elig_mask.copy(),
        precedences=data.precedences,
        time_step=data.time_step,
    )


class InstancePrefetcher:
    """Background daemon ring-buffer pre-generating ``StaticInstanceData``."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        seed: int = 42,
        *,
        prefetch_size: int = 64,
    ) -> None:
        self.env_cfg = env_cfg
        self._seed_rng = np.random.RandomState(int(seed))
        self._queue: queue.Queue[Optional[StaticInstanceData]] = queue.Queue(
            maxsize=max(4, int(prefetch_size))
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._worker,
            name="fjsp-instance-prefetcher",
            daemon=True,
        )
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            next_seed = int(self._seed_rng.randint(0, 2**31 - 1))
            inst = generate_instance(self.env_cfg, next_seed)
            while not self._stop.is_set():
                try:
                    self._queue.put(inst, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def get(self) -> StaticInstanceData:
        """Pop the next pre-generated instance (blocks only if queue is empty)."""
        item = self._queue.get()
        if item is None:
            next_seed = int(self._seed_rng.randint(0, 2**31 - 1))
            return generate_instance(self.env_cfg, next_seed)
        return item

    def close(self) -> None:
        """Signal background worker to exit cleanly."""
        self._stop.set()
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.0)


__all__ = [
    "DEP_CROSS",
    "DEP_PAR",
    "DEP_SEQ",
    "InstancePrefetcher",
    "NUM_O2O_RELS",
    "O2O_ANCESTOR_2",
    "O2O_ANCESTOR_3",
    "O2O_ANCESTOR_4",
    "O2O_ANCESTOR_5_7",
    "O2O_ANCESTOR_8P",
    "O2O_CROSS_PRED",
    "O2O_CROSS_SUCC",
    "O2O_DESCENDANT_2",
    "O2O_DESCENDANT_3",
    "O2O_DESCENDANT_4",
    "O2O_DESCENDANT_5_7",
    "O2O_DESCENDANT_8P",
    "O2O_MASKED",
    "O2O_PAR_PRED",
    "O2O_PAR_SUCC",
    "O2O_SAME_JOB_OTHER",
    "O2O_SELF",
    "O2O_SEQ_PRED",
    "O2O_SEQ_SUCC",
    "StaticInstanceData",
    "build_static_instance_data",
    "generate_instance",
    "static_to_fjsp_instance",
]
