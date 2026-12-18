"""Precedence-aware insertion list scheduling and local search for FJSP."""

from __future__ import annotations

import heapq
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from solvers.milp import DAGStructure, FJSPInstance, MilpResult, prepare_dag

STATIC_LIST_RULES: Tuple[str, ...] = ("LRPT", "CP")
LP_LIST_RULES: Tuple[str, ...] = ("LP_EST", "LP_MID", "LP_ECT")
LIST_RULES: Tuple[str, ...] = STATIC_LIST_RULES + LP_LIST_RULES
_INSERT_TOL = 1e-9

_ALPHA_BY_RULE: Dict[str, float] = {
    "LP_EST": 0.0,
    "LP_MID": 0.5,
    "LP_ECT": 1.0,
}


def _scan_sorted_gap(
    starts_m: Sequence[float],
    ends_m: Sequence[float],
    ready: float,
    proc: float,
    tol: float = _INSERT_TOL,
) -> Tuple[float, int]:
    """Return ``(earliest_start, insert_pos)`` on already-sorted machine intervals."""
    t = float(ready)
    n = len(starts_m)
    if proc <= tol:
        pos = 0
        while pos < n and starts_m[pos] < t:
            pos += 1
        return t, pos
    for idx in range(n):
        s_i = starts_m[idx]
        e_i = ends_m[idx]
        if t + proc <= s_i + tol:
            return t, idx
        if e_i > t:
            t = float(e_i)
    return t, n


def earliest_insertion_start(
    intervals: Sequence[Tuple[float, float]],
    ready: float,
    proc: float,
    *,
    tol: float = _INSERT_TOL,
) -> float:
    """Earliest start >= ``ready`` that does not overlap existing intervals.

    ``intervals`` are ``(start, end)`` processing windows already on the machine.
    """
    if proc < 0.0:
        raise ValueError(f"processing time must be >= 0, got {proc}")
    ordered = sorted(((float(s), float(e)) for s, e in intervals), key=lambda se: (se[0], se[1]))
    starts_m = [se[0] for se in ordered]
    ends_m = [se[1] for se in ordered]
    start, _ = _scan_sorted_gap(starts_m, ends_m, ready, proc, tol=tol)
    return start


def _insert_sorted_interval(
    starts_m: List[float],
    ends_m: List[float],
    ready: float,
    proc: float,
    *,
    tol: float = _INSERT_TOL,
) -> float:
    """Find earliest feasible gap in already-sorted machine intervals and insert."""
    t, insert_pos = _scan_sorted_gap(starts_m, ends_m, ready, proc, tol=tol)
    starts_m.insert(insert_pos, t)
    ends_m.insert(insert_pos, t + proc)
    return t


def _cp_priorities(proc: np.ndarray, dag: DAGStructure) -> np.ndarray:
    """Linear-time bottom-level longest path including self."""
    cp = proc.astype(np.float64, copy=True)
    succs = dag.succs
    for u in dag.topo_order[::-1]:
        tail = 0.0
        for v in succs[int(u)]:
            if cp[v] > tail:
                tail = float(cp[v])
        cp[u] += tail
    return cp


def _fallback_starts(proc: np.ndarray, dag: DAGStructure) -> np.ndarray:
    """DAG earliest start times using realized operation durations."""
    est = np.zeros(dag.n_operations, dtype=np.float64)
    succs = dag.succs
    for u in dag.topo_order:
        fin = est[int(u)] + float(proc[int(u)])
        for v in succs[int(u)]:
            if fin > est[v]:
                est[v] = fin
    return est


def _compute_heap_keys(
    rule: str,
    proc: np.ndarray,
    dag: DAGStructure,
    lp_starts: Optional[Sequence[float]],
    lp_proc: Optional[Sequence[float]],
) -> np.ndarray:
    """Compute min-heap priority keys (smaller key pops first)."""
    if rule == "CP":
        return -_cp_priorities(proc, dag)
    if rule == "LRPT":
        return -(dag.reach_matrix @ proc)
    alpha = _ALPHA_BY_RULE[rule]
    if lp_starts is not None:
        s_arr = np.asarray(lp_starts, dtype=np.float64)
    else:
        s_arr = _fallback_starts(proc, dag)
    p_arr = np.asarray(lp_proc, dtype=np.float64) if lp_proc is not None else proc
    return s_arr + alpha * p_arr


def _schedule_order_with_assignment(
    instance: FJSPInstance,
    order: Sequence[int],
    assigned_mach: np.ndarray,
    dag: DAGStructure,
) -> MilpResult:
    """Reconstruct exact gap-inserted schedule for a fixed topological order & assignment."""
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc_mat = np.asarray(instance.proc_times, dtype=np.float64)
    preds = dag.preds

    starts = np.zeros(n_ops, dtype=np.float64)
    completions = np.zeros(n_ops, dtype=np.float64)
    mach_starts: List[List[float]] = [[] for _ in range(n_machines)]
    mach_ends: List[List[float]] = [[] for _ in range(n_machines)]

    for op in order:
        pred_ready = 0.0
        for p in preds[op]:
            c_p = completions[p]
            if c_p > pred_ready:
                pred_ready = c_p
        m = int(assigned_mach[op])
        p_dur = float(proc_mat[op, m])
        s = _insert_sorted_interval(mach_starts[m], mach_ends[m], pred_ready, p_dur)
        starts[op] = s
        completions[op] = s + p_dur

    return MilpResult(
        status="Feasible",
        makespan=float(completions.max()) if n_ops else 0.0,
        solve_time_s=0.0,
        assignment=tuple((i, int(assigned_mach[i])) for i in range(n_ops)),
        starts=tuple(float(s) for s in starts),
    )


def list_schedule(
    instance: FJSPInstance,
    assignment: Sequence[Tuple[int, int]],
    rule: str = "LRPT",
    *,
    lp_starts: Optional[Sequence[float]] = None,
    lp_proc: Optional[Sequence[float]] = None,
    dag: Optional[DAGStructure] = None,
) -> MilpResult:
    """Build a feasible classic FJSP schedule by insertion list scheduling.

    Supports static rules (``LRPT``, ``CP``) and LP alpha-point priority rules
    (``LP_EST`` alpha=0, ``LP_MID`` alpha=0.5, ``LP_ECT`` alpha=1.0).
    """
    key = str(rule).upper()
    if key not in LIST_RULES:
        raise ValueError(f"unknown list rule {rule!r}; choose from {LIST_RULES}")

    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc_mat = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    incomplete = MilpResult(status="Incomplete", makespan=float("inf"), solve_time_s=0.0)

    assigned = np.full(n_ops, -1, dtype=np.int64)
    seen_ops = 0
    for op, machine in assignment:
        op_i, m_i = int(op), int(machine)
        if not (0 <= op_i < n_ops) or assigned[op_i] >= 0:
            return incomplete
        if not (0 <= m_i < n_machines) or not bool(elig[op_i, m_i]):
            return incomplete
        assigned[op_i] = m_i
        seen_ops += 1
    if seen_ops != n_ops:
        return incomplete

    proc = proc_mat[np.arange(n_ops), assigned]
    dag_s = dag if dag is not None else prepare_dag(instance)
    keys = _compute_heap_keys(key, proc, dag_s, lp_starts, lp_proc)

    rem_pred = dag_s.in_deg.tolist()
    preds = dag_s.preds
    succs = dag_s.succs

    heap: List[Tuple[float, int]] = [
        (float(keys[i]), i) for i in range(n_ops) if rem_pred[i] == 0
    ]
    heapq.heapify(heap)

    starts = np.full(n_ops, np.nan, dtype=np.float64)
    completions = np.zeros(n_ops, dtype=np.float64)
    mach_starts: List[List[float]] = [[] for _ in range(n_machines)]
    mach_ends: List[List[float]] = [[] for _ in range(n_machines)]
    scheduled_count = 0

    while heap:
        _, best_op = heapq.heappop(heap)
        pred_ready = 0.0
        for pred in preds[best_op]:
            c_p = completions[pred]
            if c_p > pred_ready:
                pred_ready = c_p
        m = int(assigned[best_op])
        p_dur = float(proc[best_op])
        start = _insert_sorted_interval(mach_starts[m], mach_ends[m], pred_ready, p_dur)
        end = start + p_dur
        starts[best_op] = start
        completions[best_op] = end
        scheduled_count += 1
        for succ in succs[best_op]:
            rem_pred[succ] -= 1
            if rem_pred[succ] == 0:
                heapq.heappush(heap, (float(keys[succ]), succ))

    if scheduled_count != n_ops:
        return incomplete

    return MilpResult(
        status="Feasible",
        makespan=float(completions.max()) if n_ops else 0.0,
        solve_time_s=0.0,
        assignment=tuple((i, int(assigned[i])) for i in range(n_ops)),
        starts=tuple(float(s) for s in starts),
    )


def schedule_best_rule(
    instance: FJSPInstance,
    assignment: Sequence[Tuple[int, int]],
    rules: Sequence[str] = LIST_RULES,
    *,
    lp_starts: Optional[Sequence[float]] = None,
    lp_proc: Optional[Sequence[float]] = None,
    dag: Optional[DAGStructure] = None,
) -> Tuple[MilpResult, str]:
    """List-schedule ``assignment`` under each rule; keep the lowest Cmax."""
    if not rules:
        raise ValueError("rules must be non-empty")
    dag_s = dag if dag is not None else prepare_dag(instance)
    best: Optional[MilpResult] = None
    best_rule = str(rules[0]).upper()
    for rule in rules:
        scheduled = list_schedule(
            instance,
            assignment,
            rule,
            lp_starts=lp_starts,
            lp_proc=lp_proc,
            dag=dag_s,
        )
        if best is None:
            best = scheduled
            best_rule = str(rule).upper()
            continue
        if scheduled.makespan < best.makespan - 1e-12:
            best = scheduled
            best_rule = str(rule).upper()
    assert best is not None
    return best, best_rule


def dynamic_ect_list_schedule(
    instance: FJSPInstance,
    lp_starts: Sequence[float],
    lp_proc: Sequence[float],
    fractional_assignment: Mapping[int, Mapping[int, float]],
    *,
    alpha: float = 0.5,
    prior_weight: float = 0.15,
    dag: Optional[DAGStructure] = None,
) -> MilpResult:
    """List-route operations in LP alpha-point order with dynamic gap-inserted ECT.

    For each popped ready operation, evaluates exact gap-inserted completion
    ``E_{i,m}`` across all eligible machines and selects the machine minimizing
    ``E_{i,m} * (1 - prior_weight * x_frac[i,m])``, breaking ties by ``E_{i,m}``
    then lowest machine index.
    """
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc_mat = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    dag_s = dag if dag is not None else prepare_dag(instance)

    s_arr = np.asarray(lp_starts, dtype=np.float64)
    p_arr = np.asarray(lp_proc, dtype=np.float64)
    keys = s_arr + float(alpha) * p_arr

    elig_machines = [
        [m for m in range(n_machines) if bool(elig[i, m])] for i in range(n_ops)
    ]

    rem_pred = dag_s.in_deg.tolist()
    preds = dag_s.preds
    succs = dag_s.succs

    heap: List[Tuple[float, int]] = [
        (float(keys[i]), i) for i in range(n_ops) if rem_pred[i] == 0
    ]
    heapq.heapify(heap)

    assigned = np.full(n_ops, -1, dtype=np.int64)
    starts = np.zeros(n_ops, dtype=np.float64)
    completions = np.zeros(n_ops, dtype=np.float64)
    mach_starts: List[List[float]] = [[] for _ in range(n_machines)]
    mach_ends: List[List[float]] = [[] for _ in range(n_machines)]
    scheduled_count = 0

    while heap:
        _, op = heapq.heappop(heap)
        pred_ready = 0.0
        for p in preds[op]:
            c_p = completions[p]
            if c_p > pred_ready:
                pred_ready = c_p

        frac_row = fractional_assignment.get(op, {})
        best_score = float("inf")
        best_ect = float("inf")
        best_m = -1
        best_start = 0.0

        for m in elig_machines[op]:
            p_dur = float(proc_mat[op, m])
            s_m, _ = _scan_sorted_gap(mach_starts[m], mach_ends[m], pred_ready, p_dur)
            e_m = s_m + p_dur
            x_val = float(frac_row.get(m, 0.0))
            score = e_m * (1.0 - float(prior_weight) * x_val)
            if score < best_score - 1e-12 or (
                abs(score - best_score) <= 1e-12
                and (e_m < best_ect - 1e-12 or (abs(e_m - best_ect) <= 1e-12 and m < best_m))
            ):
                best_score = score
                best_ect = e_m
                best_m = m
                best_start = s_m

        if best_m < 0:
            return MilpResult(status="Incomplete", makespan=float("inf"), solve_time_s=0.0)

        p_dur = float(proc_mat[op, best_m])
        _insert_sorted_interval(mach_starts[best_m], mach_ends[best_m], best_start, p_dur)
        assigned[op] = best_m
        starts[op] = best_start
        completions[op] = best_start + p_dur
        scheduled_count += 1
        for succ in succs[op]:
            rem_pred[succ] -= 1
            if rem_pred[succ] == 0:
                heapq.heappush(heap, (float(keys[succ]), succ))

    if scheduled_count != n_ops:
        return MilpResult(status="Incomplete", makespan=float("inf"), solve_time_s=0.0)

    return MilpResult(
        status="Feasible",
        makespan=float(completions.max()) if n_ops else 0.0,
        solve_time_s=0.0,
        assignment=tuple((i, int(assigned[i])) for i in range(n_ops)),
        starts=tuple(float(s) for s in starts),
    )


def _critical_operations(
    instance: FJSPInstance,
    assigned_mach: np.ndarray,
    starts: np.ndarray,
    completions: np.ndarray,
    makespan: float,
    dag: DAGStructure,
    *,
    tol: float = 1e-7,
) -> List[int]:
    """Identify operations on any tight critical path (precedence + machine arcs)."""
    n_ops = instance.n_operations
    if n_ops == 0:
        return []

    by_machine: Dict[int, List[int]] = {}
    for i in range(n_ops):
        by_machine.setdefault(int(assigned_mach[i]), []).append(i)

    mach_pred: List[Optional[int]] = [None] * n_ops
    for ops_on_m in by_machine.values():
        ops_on_m.sort(key=lambda idx: (starts[idx], idx))
        for prev_op, cur_op in zip(ops_on_m, ops_on_m[1:]):
            mach_pred[cur_op] = prev_op

    in_crit = [False] * n_ops
    stack: List[int] = [i for i in range(n_ops) if completions[i] >= makespan - tol]
    for i in stack:
        in_crit[i] = True

    preds = dag.preds
    while stack:
        cur = stack.pop()
        s_cur = starts[cur]
        for p in preds[cur]:
            if not in_crit[p] and abs(completions[p] - s_cur) <= tol:
                in_crit[p] = True
                stack.append(p)
        mp = mach_pred[cur]
        if mp is not None and not in_crit[mp] and abs(completions[mp] - s_cur) <= tol:
            in_crit[mp] = True
            stack.append(mp)

    return [i for i in range(n_ops) if in_crit[i]]


def critical_path_local_search(
    instance: FJSPInstance,
    schedule: MilpResult,
    *,
    dag: Optional[DAGStructure] = None,
    max_passes: int = 8,
) -> MilpResult:
    """1-opt machine reassignment over critical-path operations.

    Always preserves schedule feasibility and monotonically improves (or leaves
    unchanged) makespan.
    """
    if (
        schedule.assignment is None
        or schedule.starts is None
        or not np.isfinite(schedule.makespan)
    ):
        return schedule

    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc_mat = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    dag_s = dag if dag is not None else prepare_dag(instance)

    best_sched = schedule
    best_cmax = float(schedule.makespan)
    assigned = np.empty(n_ops, dtype=np.int64)
    for op, m in schedule.assignment:
        assigned[int(op)] = int(m)

    for _ in range(max(int(max_passes), 1)):
        starts = np.asarray(best_sched.starts, dtype=np.float64)
        completions = starts + proc_mat[np.arange(n_ops), assigned]
        crit_ops = _critical_operations(
            instance, assigned, starts, completions, best_cmax, dag_s
        )
        order = sorted(range(n_ops), key=lambda k: (float(starts[k]), k))
        improved = False

        for op in crit_ops:
            orig_m = int(assigned[op])
            pred_ready = 0.0
            for p in dag_s.preds[op]:
                if completions[p] > pred_ready:
                    pred_ready = float(completions[p])
            tail_lb = float(dag_s.q_min[op])

            best_move_sched: Optional[MilpResult] = None
            best_move_m = orig_m
            best_move_cmax = best_cmax

            for m_new in range(n_machines):
                if m_new == orig_m or not bool(elig[op, m_new]):
                    continue
                if pred_ready + float(proc_mat[op, m_new]) + tail_lb >= best_move_cmax - 1e-9:
                    continue
                cand_assigned = assigned.copy()
                cand_assigned[op] = m_new
                cand_sched = _schedule_order_with_assignment(
                    instance, order, cand_assigned, dag_s
                )
                if cand_sched.makespan < best_move_cmax - 1e-9:
                    best_move_cmax = float(cand_sched.makespan)
                    best_move_sched = cand_sched
                    best_move_m = m_new

            if best_move_sched is not None:
                assigned[op] = best_move_m
                best_sched = best_move_sched
                best_cmax = best_move_cmax
                improved = True
                break

        if not improved:
            break

    return best_sched


__all__ = [
    "LIST_RULES",
    "LP_LIST_RULES",
    "STATIC_LIST_RULES",
    "critical_path_local_search",
    "dynamic_ect_list_schedule",
    "earliest_insertion_start",
    "list_schedule",
    "schedule_best_rule",
]
