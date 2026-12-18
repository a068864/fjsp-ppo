"""Exact MILP makespan solver for FJSP instances (in-memory HiGHS via SciPy)."""

from __future__ import annotations

from collections import deque
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp


@dataclass(frozen=True)
class FJSPInstance:
    """Static FJSP instance for exact/heuristic solvers."""

    n_operations: int
    n_machines: int
    proc_times: np.ndarray  # (n_ops, n_machines); unused cells ignored
    eligibility: np.ndarray  # bool (n_ops, n_machines)
    precedences: Tuple[Tuple[int, int], ...]  # (pred, succ)
    time_step: float = 1.0


@dataclass(frozen=True)
class DAGStructure:
    """Precomputed DAG topology, release/tail bounds, and transitive reachability."""

    n_operations: int
    preds: Tuple[Tuple[int, ...], ...]
    succs: Tuple[Tuple[int, ...], ...]
    precedences: Tuple[Tuple[int, int], ...]
    in_deg: np.ndarray  # int32[N]
    topo_order: np.ndarray  # int64[N]
    p_min: np.ndarray  # float64[N]
    r_min: np.ndarray  # float64[N], earliest head excluding self
    q_min: np.ndarray  # float64[N], longest tail excluding self
    reach_masks: Tuple[int, ...]  # bit j set in reach_masks[i] iff i ->+ j
    reach_matrix: np.ndarray  # bool[N, N], True for self and all descendants


@dataclass(frozen=True)
class MilpResult:
    """Outcome of a single MILP or constructive schedule solve."""

    status: str
    makespan: float
    solve_time_s: float
    assignment: Optional[Tuple[Tuple[int, int], ...]] = None  # (op, machine)
    starts: Optional[Tuple[float, ...]] = None  # processing start per operation
    lower_bound: float = 0.0
    is_optimal: bool = False
    n_disjunctive_vars: int = 0


def validate_instance(instance: FJSPInstance) -> Tuple[np.ndarray, np.ndarray]:
    """Validate shapes and eligibility of an ``FJSPInstance``."""
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    elig = np.asarray(instance.eligibility, dtype=bool)
    proc = np.asarray(instance.proc_times, dtype=np.float64)

    if n_ops <= 0 or n_machines <= 0:
        raise ValueError("instance must have positive n_operations and n_machines")
    if elig.shape != (n_ops, n_machines) or proc.shape != (n_ops, n_machines):
        raise ValueError("eligibility/proc_times shape mismatch")
    if not np.all(elig.any(axis=1)):
        raise ValueError("every operation needs at least one eligible machine")
    return proc, elig


def prepare_dag(instance: FJSPInstance) -> DAGStructure:
    """Precompute topological order, DAG head/tail lower bounds, and reachability."""
    proc, elig = validate_instance(instance)
    n_ops = instance.n_operations

    preds_l: List[List[int]] = [[] for _ in range(n_ops)]
    succs_l: List[List[int]] = [[] for _ in range(n_ops)]
    seen: set[Tuple[int, int]] = set()
    unique_prec: List[Tuple[int, int]] = []
    for pred, succ in instance.precedences:
        pair = (int(pred), int(succ))
        if not (0 <= pair[0] < n_ops and 0 <= pair[1] < n_ops):
            raise ValueError(f"precedence out of range: {pair}")
        if pair[0] == pair[1]:
            raise ValueError("precedence graph has a cycle")
        if pair in seen:
            continue
        seen.add(pair)
        unique_prec.append(pair)
        preds_l[pair[1]].append(pair[0])
        succs_l[pair[0]].append(pair[1])

    in_deg = np.array([len(preds_l[i]) for i in range(n_ops)], dtype=np.int32)
    rem = in_deg.copy()
    q: deque[int] = deque(i for i in range(n_ops) if rem[i] == 0)
    topo: List[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in succs_l[u]:
            rem[v] -= 1
            if rem[v] == 0:
                q.append(v)
    if len(topo) != n_ops:
        raise ValueError("precedence graph has a cycle")

    p_min = np.array([float(np.min(proc[i, elig[i]])) for i in range(n_ops)], dtype=np.float64)
    r_min = np.zeros(n_ops, dtype=np.float64)
    for u in topo:
        finish_u = r_min[u] + p_min[u]
        for v in succs_l[u]:
            if finish_u > r_min[v]:
                r_min[v] = finish_u

    q_min = np.zeros(n_ops, dtype=np.float64)
    reach_masks = [0] * n_ops
    for u in reversed(topo):
        mask = 0
        best_tail = 0.0
        for v in succs_l[u]:
            cand = p_min[v] + q_min[v]
            if cand > best_tail:
                best_tail = cand
            mask |= (1 << v) | reach_masks[v]
        q_min[u] = best_tail
        reach_masks[u] = mask

    reach_matrix = np.zeros((n_ops, n_ops), dtype=bool)
    for u in range(n_ops):
        reach_matrix[u, u] = True
        m = reach_masks[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            reach_matrix[u, v] = True
            m ^= lsb

    return DAGStructure(
        n_operations=n_ops,
        preds=tuple(tuple(p) for p in preds_l),
        succs=tuple(tuple(s) for s in succs_l),
        precedences=tuple(unique_prec),
        in_deg=in_deg,
        topo_order=np.array(topo, dtype=np.int64),
        p_min=p_min,
        r_min=r_min,
        q_min=q_min,
        reach_masks=tuple(reach_masks),
        reach_matrix=reach_matrix,
    )


def _extract_schedule_from_vec(
    instance: FJSPInstance,
    x_vec: np.ndarray,
    var_x_idx: Dict[Tuple[int, int], int],
    s_offset: int,
) -> Optional[MilpResult]:
    """Reconstruct and validate a ``MilpResult`` from an HiGHS solution vector."""
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc = np.asarray(instance.proc_times, dtype=np.float64)

    assignment_list: List[Tuple[int, int]] = []
    assigned_mach = np.empty(n_ops, dtype=np.int64)
    for i in range(n_ops):
        best_m = -1
        best_val = -1.0
        for m in range(n_machines):
            idx = var_x_idx.get((i, m))
            if idx is None:
                continue
            val = float(x_vec[idx])
            if val > best_val:
                best_val = val
                best_m = m
        if best_m < 0 or best_val < 0.5:
            return None
        assignment_list.append((i, best_m))
        assigned_mach[i] = best_m

    starts = np.maximum(0.0, np.asarray(x_vec[s_offset : s_offset + n_ops], dtype=np.float64))
    completions = np.array(
        [starts[i] + float(proc[i, assigned_mach[i]]) for i in range(n_ops)],
        dtype=np.float64,
    )
    makespan = float(completions.max()) if n_ops else 0.0
    cand = MilpResult(
        status="Feasible",
        makespan=makespan,
        solve_time_s=0.0,
        assignment=tuple(assignment_list),
        starts=tuple(float(s) for s in starts),
    )
    if validate_milp_schedule(instance, cand, tol=1e-4):
        return None
    return cand


def solve_makespan(
    instance: FJSPInstance,
    *,
    time_limit: Optional[float] = None,
    msg: bool = False,
    warm_start: bool = True,
) -> MilpResult:
    """Minimize makespan with a tightened disjunctive MILP (in-memory HiGHS).

    Uses DAG head/tail bounds to tighten pairwise Big-M values and eliminate
    disjunctive binaries for DAG-comparable operations, plus a fast LP-rounding
    warm-start upper bound. On ``TimeLimit``, preserves the best valid feasible
    incumbent alongside the proven dual lower bound.
    """
    proc, elig = validate_instance(instance)
    if time_limit is not None and float(time_limit) <= 0.0:
        raise ValueError(f"time_limit must be positive, got {time_limit}")

    t0 = time.perf_counter()
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    dag = prepare_dag(instance)

    # Analytical DAG + total-work lower bound
    cp_lb = float(np.max(dag.r_min + dag.p_min + dag.q_min)) if n_ops else 0.0
    work_lb = float(np.sum(dag.p_min)) / float(n_machines)
    lb_lb = max(cp_lb, work_lb)

    worst_ub = float(sum(float(np.max(proc[i, elig[i]])) for i in range(n_ops)))
    if not np.isfinite(worst_ub) or worst_ub <= 0.0:
        worst_ub = 1.0

    warm_sched: Optional[MilpResult] = None
    if warm_start:
        from solvers.lp_rounding import solve_lp_rounding

        lp_tl: Optional[float] = None
        if time_limit is not None:
            lp_tl = max(min(float(time_limit) * 0.25, 2.0), 1e-3)
        lp_res = solve_lp_rounding(
            instance,
            seed=0,
            rounding_trials=5,
            time_limit=lp_tl,
            msg=False,
            polish=True,
        )
        if np.isfinite(lp_res.lp_lower_bound) and lp_res.lp_lower_bound > lb_lb:
            lb_lb = float(lp_res.lp_lower_bound)
        cand_warm = lp_res.as_schedule()
        if cand_warm.status == "Feasible" and np.isfinite(cand_warm.makespan):
            if not validate_milp_schedule(instance, cand_warm, tol=1e-4):
                warm_sched = cand_warm

    ub = float(warm_sched.makespan) if warm_sched is not None else worst_ub

    # Enumerate non-transitive disjunctive pairs (skip DAG-comparable ops)
    disj_pairs: List[Tuple[int, int, int]] = []
    for m in range(n_machines):
        eligible_ops = [i for i in range(n_ops) if bool(elig[i, m])]
        for a_idx in range(len(eligible_ops)):
            i = eligible_ops[a_idx]
            for b_idx in range(a_idx + 1, len(eligible_ops)):
                j = eligible_ops[b_idx]
                if ((dag.reach_masks[i] >> j) | (dag.reach_masks[j] >> i)) & 1:
                    continue
                disj_pairs.append((i, j, m))
    n_disj = len(disj_pairs)

    # Fast optimality certificate when warm-start already hits LP lower bound
    if warm_sched is not None and ub <= lb_lb + 1e-7:
        elapsed = time.perf_counter() - t0
        return MilpResult(
            status="Optimal",
            makespan=ub,
            solve_time_s=float(elapsed),
            assignment=warm_sched.assignment,
            starts=warm_sched.starts,
            lower_bound=min(ub, lb_lb),
            is_optimal=True,
            n_disjunctive_vars=n_disj,
        )

    # Variable indexing: [x_{i,m}, S_i, Cmax, y_{i,j,m}]
    x_pairs: List[Tuple[int, int]] = [
        (i, m) for i in range(n_ops) for m in range(n_machines) if bool(elig[i, m])
    ]
    var_x_idx: Dict[Tuple[int, int], int] = {pair: idx for idx, pair in enumerate(x_pairs)}
    n_x = len(x_pairs)
    s_offset = n_x
    cmax_idx = s_offset + n_ops
    y_offset = cmax_idx + 1
    n_vars = y_offset + n_disj

    ub_safe = ub + max(1e-3, 1e-5 * ub)

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[cmax_idx] = 1.0

    integrality = np.zeros(n_vars, dtype=np.int32)
    integrality[:n_x] = 1
    integrality[y_offset:] = 1

    lb_var = np.zeros(n_vars, dtype=np.float64)
    ub_var = np.ones(n_vars, dtype=np.float64)
    for i in range(n_ops):
        lb_var[s_offset + i] = float(dag.r_min[i])
        s_hi = max(float(dag.r_min[i]), ub_safe - float(dag.p_min[i]) - float(dag.q_min[i]))
        ub_var[s_offset + i] = s_hi
    lb_var[cmax_idx] = max(0.0, lb_lb - 1e-6)
    ub_var[cmax_idx] = ub_safe

    # Sparse COO triplets
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    b_l: List[float] = []
    b_u: List[float] = []
    row_id = 0

    def _add_row(entries: Sequence[Tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal row_id
        for col, val in entries:
            if val != 0.0:
                rows.append(row_id)
                cols.append(col)
                vals.append(float(val))
        b_l.append(float(lo))
        b_u.append(float(hi))
        row_id += 1

    # 1. Assignment: sum_m x_{i,m} == 1
    elig_by_op: List[List[int]] = [
        [m for m in range(n_machines) if bool(elig[i, m])] for i in range(n_ops)
    ]
    for i in range(n_ops):
        _add_row([(var_x_idx[(i, m)], 1.0) for m in elig_by_op[i]], 1.0, 1.0)

    # 2. Precedences: S[u] + sum_m p[u,m] x[u,m] - S[v] <= 0
    for u, v in dag.precedences:
        entries = [(s_offset + u, 1.0), (s_offset + v, -1.0)]
        for m in elig_by_op[u]:
            entries.append((var_x_idx[(u, m)], float(proc[u, m])))
        _add_row(entries, -np.inf, 0.0)

    # 3. Strengthened release-tail makespan: S[i] + sum_m p[i,m] x[i,m] - Cmax <= -q_min[i]
    for i in range(n_ops):
        entries = [(s_offset + i, 1.0), (cmax_idx, -1.0)]
        for m in elig_by_op[i]:
            entries.append((var_x_idx[(i, m)], float(proc[i, m])))
        _add_row(entries, -np.inf, -float(dag.q_min[i]))

    # 4. Valid machine-load lower cuts: sum_i p[i,m] x[i,m] - Cmax <= 0
    for m in range(n_machines):
        entries = [(cmax_idx, -1.0)]
        for i in range(n_ops):
            idx = var_x_idx.get((i, m))
            if idx is not None:
                entries.append((idx, float(proc[i, m])))
        if len(entries) > 1:
            _add_row(entries, -np.inf, 0.0)

    # 5. Tightened pairwise disjunctive constraints
    for k, (i, j, m) in enumerate(disj_pairs):
        y_idx = y_offset + k
        xi = var_x_idx[(i, m)]
        xj = var_x_idx[(j, m)]
        p_im = float(proc[i, m])
        p_jm = float(proc[j, m])

        m_ij = max(0.0, ub_safe - float(dag.q_min[i]) - float(dag.r_min[j]))
        m_ji = max(0.0, ub_safe - float(dag.q_min[j]) - float(dag.r_min[i]))

        # S[i] + p[i,m]*x[i,m] - S[j] <= M_ij*(1-y) + M_ij*(1-x[i,m]) + M_ij*(1-x[j,m])
        _add_row(
            [
                (s_offset + i, 1.0),
                (s_offset + j, -1.0),
                (xi, p_im + m_ij),
                (xj, m_ij),
                (y_idx, m_ij),
            ],
            -np.inf,
            3.0 * m_ij,
        )
        # S[j] + p[j,m]*x[j,m] - S[i] <= M_ji*y + M_ji*(1-x[i,m]) + M_ji*(1-x[j,m])
        _add_row(
            [
                (s_offset + j, 1.0),
                (s_offset + i, -1.0),
                (xj, p_jm + m_ji),
                (xi, m_ji),
                (y_idx, -m_ji),
            ],
            -np.inf,
            2.0 * m_ji,
        )

    a_csc = sp.csc_matrix((vals, (rows, cols)), shape=(row_id, n_vars), dtype=np.float64)
    constraints = opt.LinearConstraint(a_csc, np.asarray(b_l, dtype=np.float64), np.asarray(b_u, dtype=np.float64))
    bounds = opt.Bounds(lb_var, ub_var)

    options: dict = {"disp": bool(msg), "mip_rel_gap": 1e-7}
    if time_limit is not None:
        remaining = float(time_limit) - (time.perf_counter() - t0)
        if remaining <= 1e-4 and warm_sched is not None:
            return MilpResult(
                status="TimeLimit",
                makespan=float(warm_sched.makespan),
                solve_time_s=float(time.perf_counter() - t0),
                assignment=warm_sched.assignment,
                starts=warm_sched.starts,
                lower_bound=min(float(warm_sched.makespan), lb_lb),
                is_optimal=False,
                n_disjunctive_vars=n_disj,
            )
        options["time_limit"] = max(remaining, 1e-3)

    res = opt.milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=options,
    )
    total_s = float(time.perf_counter() - t0)

    dual_lb = float(lb_lb)
    mip_dual = getattr(res, "mip_dual_bound", None)
    if mip_dual is not None and np.isfinite(mip_dual):
        dual_lb = max(dual_lb, float(mip_dual))

    extracted: Optional[MilpResult] = None
    if getattr(res, "x", None) is not None:
        extracted = _extract_schedule_from_vec(instance, np.asarray(res.x, dtype=np.float64), var_x_idx, s_offset)

    if int(res.status) == 0 and extracted is not None:
        return MilpResult(
            status="Optimal",
            makespan=float(extracted.makespan),
            solve_time_s=total_s,
            assignment=extracted.assignment,
            starts=extracted.starts,
            lower_bound=min(float(extracted.makespan), dual_lb),
            is_optimal=True,
            n_disjunctive_vars=n_disj,
        )

    # Pick the best valid incumbent on TimeLimit or non-optimal exit
    best_inc: Optional[MilpResult] = None
    for cand in (extracted, warm_sched):
        if cand is not None and np.isfinite(cand.makespan):
            if best_inc is None or cand.makespan < best_inc.makespan:
                best_inc = cand

    if int(res.status) == 1:
        if best_inc is not None:
            return MilpResult(
                status="TimeLimit",
                makespan=float(best_inc.makespan),
                solve_time_s=total_s,
                assignment=best_inc.assignment,
                starts=best_inc.starts,
                lower_bound=min(float(best_inc.makespan), dual_lb),
                is_optimal=False,
                n_disjunctive_vars=n_disj,
            )
        return MilpResult(
            status="TimeLimit",
            makespan=float("inf"),
            solve_time_s=total_s,
            assignment=None,
            starts=None,
            lower_bound=dual_lb,
            is_optimal=False,
            n_disjunctive_vars=n_disj,
        )

    if best_inc is not None:
        return MilpResult(
            status="Feasible",
            makespan=float(best_inc.makespan),
            solve_time_s=total_s,
            assignment=best_inc.assignment,
            starts=best_inc.starts,
            lower_bound=min(float(best_inc.makespan), dual_lb),
            is_optimal=False,
            n_disjunctive_vars=n_disj,
        )

    status_map = {2: "Infeasible", 3: "Unbounded"}
    return MilpResult(
        status=status_map.get(int(res.status), "Not Solved"),
        makespan=float("inf"),
        solve_time_s=total_s,
        assignment=None,
        starts=None,
        lower_bound=dual_lb,
        is_optimal=False,
        n_disjunctive_vars=n_disj,
    )


def decode_assignment_schedule(
    instance: FJSPInstance,
    assignment_order: Sequence[Tuple[int, int]],
) -> MilpResult:
    """Earliest-start classic FJSP schedule for a constructive assignment sequence.

    ``assignment_order`` is ``(operation, machine)`` in decision order. Machine
    sequences follow that order. Start times are
    ``max(machine_free, predecessor completions)``. This is the instance
    schedule a sequential policy infers, not the env tick clock.

    Incomplete or ineligible sequences return status ``Incomplete``.
    """
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    incomplete = MilpResult(
        status="Incomplete",
        makespan=float("inf"),
        solve_time_s=0.0,
    )
    order = [(int(op), int(machine)) for op, machine in assignment_order]
    if len(order) != n_ops or {op for op, _ in order} != set(range(n_ops)):
        return incomplete

    preds: List[List[int]] = [[] for _ in range(n_ops)]
    for pred, succ in instance.precedences:
        preds[int(succ)].append(int(pred))

    starts = np.zeros(n_ops, dtype=np.float64)
    completions = np.zeros(n_ops, dtype=np.float64)
    machine_free = np.zeros(n_machines, dtype=np.float64)
    assigned: dict[int, int] = {}
    done = [False] * n_ops
    for op, machine in order:
        if not (0 <= machine < n_machines) or not bool(elig[op, machine]):
            return incomplete
        start = float(machine_free[machine])
        for pred in preds[op]:
            if not done[pred]:
                return incomplete
            pred_done = float(completions[pred])
            if pred_done > start:
                start = pred_done
        ptime = float(proc[op, machine])
        starts[op] = start
        completions[op] = start + ptime
        machine_free[machine] = completions[op]
        assigned[op] = machine
        done[op] = True

    return MilpResult(
        status="Feasible",
        makespan=float(completions.max()) if n_ops else 0.0,
        solve_time_s=0.0,
        assignment=tuple(sorted(assigned.items())),
        starts=tuple(float(s) for s in starts),
    )


def validate_milp_schedule(
    instance: FJSPInstance,
    result: MilpResult,
    *,
    tol: float = 1e-4,
) -> List[str]:
    """Return constraint violations for a claimed classic-FJSP schedule.

    Checks assignment, eligibility, finish-to-start precedences, machine
    non-overlap, and that ``Cmax`` matches the latest completion. Empty list
    means the returned start times are a feasible classic FJSP schedule.
    """
    violations: List[str] = []
    if result.assignment is None or result.starts is None:
        return [f"status is {result.status!r}; missing assignment or start times"]

    n_ops = instance.n_operations
    proc = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    assigned = dict(result.assignment)
    starts = np.asarray(result.starts, dtype=np.float64)
    if len(assigned) != n_ops:
        violations.append(f"assignment covers {len(assigned)} ops, expected {n_ops}")
    if starts.shape != (n_ops,):
        violations.append(f"starts shape {starts.shape} != ({n_ops},)")
        return violations

    completions = np.zeros(n_ops, dtype=np.float64)
    for i in range(n_ops):
        if i not in assigned:
            violations.append(f"op {i} has no machine")
            continue
        m = int(assigned[i])
        if not (0 <= m < instance.n_machines) or not bool(elig[i, m]):
            violations.append(f"op {i} assigned to ineligible machine {m}")
            continue
        if starts[i] < -tol:
            violations.append(f"op {i} start {starts[i]} < 0")
        completions[i] = float(starts[i] + proc[i, m])

    latest = float(completions.max()) if n_ops else 0.0
    if abs(float(result.makespan) - latest) > tol:
        violations.append(
            f"Cmax {result.makespan} != latest completion {latest}"
        )

    for pred, succ in instance.precedences:
        if completions[pred] - starts[succ] > tol:
            violations.append(
                f"precedence {pred}->{succ}: start[{succ}]={starts[succ]} "
                f"< completion[{pred}]={completions[pred]}"
            )

    by_machine: dict[int, List[int]] = {}
    for i, m in assigned.items():
        by_machine.setdefault(int(m), []).append(int(i))
    for m, ops_on_m in by_machine.items():
        ordered = sorted(ops_on_m, key=lambda i: (starts[i], i))
        for a, b in zip(ordered, ordered[1:]):
            if completions[a] - starts[b] > tol:
                violations.append(
                    f"machine {m} overlap: op {a} completes {completions[a]} "
                    f"but op {b} starts {starts[b]}"
                )
    return violations


def milp_episode_metrics(instance: FJSPInstance, result: MilpResult) -> dict:
    """Map a classic FJSP schedule into EvalResult-compatible episode fields."""
    if (
        result.status in {"Optimal", "Feasible", "TimeLimit"}
        and result.assignment is not None
        and result.starts is not None
        and np.isfinite(result.makespan)
    ):
        is_opt = bool(result.status == "Optimal" or result.is_optimal)
        return {
            "l": float(instance.n_operations),
            "makespan": float(result.makespan),
            "success": True,
            "truncated": not is_opt,
            "is_optimal": is_opt,
            "lower_bound": float(result.lower_bound),
        }
    return {
        "l": float(instance.n_operations),
        "makespan": float("inf"),
        "success": False,
        "truncated": result.status != "Optimal",
        "is_optimal": False,
        "lower_bound": float(result.lower_bound),
    }


__all__ = [
    "DAGStructure",
    "FJSPInstance",
    "MilpResult",
    "decode_assignment_schedule",
    "extract_fjsp_instance",
    "milp_episode_metrics",
    "prepare_dag",
    "solve_makespan",
    "validate_instance",
    "validate_milp_schedule",
]
