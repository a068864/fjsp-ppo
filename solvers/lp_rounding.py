"""Tightened LP relaxation + alpha-point rounding baseline for FJSP (HiGHS)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

from solvers.list_scheduler import (
    LIST_RULES,
    LP_LIST_RULES,
    critical_path_local_search,
    dynamic_ect_list_schedule,
    list_schedule,
)
from solvers.milp import DAGStructure, FJSPInstance, MilpResult, prepare_dag, validate_instance

LP_TOL = 1e-6


@dataclass(frozen=True)
class LpRelaxationResult:
    """Outcome of the continuous assignment LP (no rounding)."""

    status: str
    lp_lower_bound: float
    solve_time_s: float
    fractional_assignment: Dict[int, Dict[int, float]]
    starts: Optional[Tuple[float, ...]] = None
    max_constraint_violation: float = float("inf")
    assignment_sum_violation: float = float("inf")
    n_fractional: int = 0


@dataclass(frozen=True)
class LpRoundingResult:
    """LP lower bound plus a feasible rounded/list-scheduled schedule."""

    status: str
    lp_lower_bound: float
    makespan: float
    fractional_assignment: Dict[int, Dict[int, float]]
    assignment: Optional[Tuple[Tuple[int, int], ...]] = None
    starts: Optional[Tuple[float, ...]] = None
    best_rule: Optional[str] = None
    rounding_trials: int = 0
    n_fractional: int = 0
    max_constraint_violation: float = float("inf")
    assignment_sum_violation: float = float("inf")
    solve_time_s: float = 0.0
    rounding_time_s: float = 0.0
    lp_status: str = ""
    rule_makespans: Tuple[Tuple[str, float], ...] = ()

    def as_schedule(self) -> MilpResult:
        """Feasible classic-FJSP schedule, or Incomplete if rounding failed."""
        if (
            self.status in {"Optimal", "Feasible"}
            and self.assignment is not None
            and self.starts is not None
            and np.isfinite(self.makespan)
        ):
            return MilpResult(
                status="Feasible",
                makespan=float(self.makespan),
                solve_time_s=float(self.solve_time_s + self.rounding_time_s),
                assignment=self.assignment,
                starts=self.starts,
                lower_bound=float(self.lp_lower_bound),
            )
        return MilpResult(
            status="Incomplete",
            makespan=float("inf"),
            solve_time_s=float(self.solve_time_s + self.rounding_time_s),
            lower_bound=float(self.lp_lower_bound),
        )


def _failed_relaxation(status: str, solve_time_s: float) -> LpRelaxationResult:
    return LpRelaxationResult(
        status=status,
        lp_lower_bound=float("inf"),
        solve_time_s=float(solve_time_s),
        fractional_assignment={},
        starts=None,
        max_constraint_violation=float("inf"),
        assignment_sum_violation=float("inf"),
        n_fractional=0,
    )


def _failed_rounding(
    lp: LpRelaxationResult,
    *,
    rounding_trials: int,
    rounding_time_s: float = 0.0,
) -> LpRoundingResult:
    return LpRoundingResult(
        status=lp.status,
        lp_lower_bound=float(lp.lp_lower_bound),
        makespan=float("inf"),
        fractional_assignment=lp.fractional_assignment,
        assignment=None,
        starts=None,
        best_rule=None,
        rounding_trials=int(rounding_trials),
        n_fractional=int(lp.n_fractional),
        max_constraint_violation=float(lp.max_constraint_violation),
        assignment_sum_violation=float(lp.assignment_sum_violation),
        solve_time_s=float(lp.solve_time_s),
        rounding_time_s=float(rounding_time_s),
        lp_status=lp.status,
        rule_makespans=(),
    )


def solve_lp_relaxation(
    instance: FJSPInstance,
    *,
    time_limit: Optional[float] = None,
    msg: bool = False,
    tol: float = LP_TOL,
) -> LpRelaxationResult:
    """Minimize Cmax over a tightened continuous LP relaxation (in-memory HiGHS).

    Includes exact DAG release heads ``S_i >= r_min[i]`` and tail lower bounds
    ``Cmax >= S_i + sum_m p[i,m] x[i,m] + q_min[i]``, plus machine load bounds
    ``sum_i p[i,m] x[i,m] <= Cmax``.
    """
    proc, elig = validate_instance(instance)
    if time_limit is not None and float(time_limit) <= 0.0:
        raise ValueError(f"time_limit must be positive, got {time_limit}")

    dag = prepare_dag(instance)

    n_ops = instance.n_operations
    n_machines = instance.n_machines

    x_pairs: List[Tuple[int, int]] = [
        (i, m) for i in range(n_ops) for m in range(n_machines) if bool(elig[i, m])
    ]
    var_x_idx: Dict[Tuple[int, int], int] = {pair: idx for idx, pair in enumerate(x_pairs)}
    n_x = len(x_pairs)
    s_offset = n_x
    cmax_idx = s_offset + n_ops
    n_vars = cmax_idx + 1

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[cmax_idx] = 1.0

    bounds: List[Tuple[float, Optional[float]]] = [(0.0, 1.0)] * n_x
    for i in range(n_ops):
        bounds.append((float(dag.r_min[i]), None))
    bounds.append((0.0, None))

    eq_rows: List[int] = []
    eq_cols: List[int] = []
    eq_vals: List[float] = []
    b_eq: List[float] = []
    eq_r = 0

    elig_by_op: List[List[int]] = [
        [m for m in range(n_machines) if bool(elig[i, m])] for i in range(n_ops)
    ]
    for i in range(n_ops):
        for m in elig_by_op[i]:
            eq_rows.append(eq_r)
            eq_cols.append(var_x_idx[(i, m)])
            eq_vals.append(1.0)
        b_eq.append(1.0)
        eq_r += 1

    ub_rows: List[int] = []
    ub_cols: List[int] = []
    ub_vals: List[float] = []
    b_ub: List[float] = []
    ub_r = 0

    def _add_ub(entries: Sequence[Tuple[int, float]], rhs: float) -> None:
        nonlocal ub_r
        for col, val in entries:
            if val != 0.0:
                ub_rows.append(ub_r)
                ub_cols.append(col)
                ub_vals.append(float(val))
        b_ub.append(float(rhs))
        ub_r += 1

    # Precedence: S[u] + sum_m p[u,m] x[u,m] - S[v] <= 0
    for u, v in dag.precedences:
        entries = [(s_offset + u, 1.0), (s_offset + v, -1.0)]
        for m in elig_by_op[u]:
            entries.append((var_x_idx[(u, m)], float(proc[u, m])))
        _add_ub(entries, 0.0)

    # Strengthened release-tail makespan: S[i] + sum_m p[i,m] x[i,m] - Cmax <= -q_min[i]
    for i in range(n_ops):
        entries = [(s_offset + i, 1.0), (cmax_idx, -1.0)]
        for m in elig_by_op[i]:
            entries.append((var_x_idx[(i, m)], float(proc[i, m])))
        _add_ub(entries, -float(dag.q_min[i]))

    # Machine load bounds: sum_i p[i,m] x[i,m] - Cmax <= 0
    for m in range(n_machines):
        entries = [(cmax_idx, -1.0)]
        for i in range(n_ops):
            idx = var_x_idx.get((i, m))
            if idx is not None:
                entries.append((idx, float(proc[i, m])))
        if len(entries) > 1:
            _add_ub(entries, 0.0)

    a_eq = sp.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(eq_r, n_vars), dtype=np.float64)
    a_ub = sp.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(ub_r, n_vars), dtype=np.float64)

    options: dict = {"disp": bool(msg)}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)

    t0 = time.perf_counter()
    res = opt.linprog(
        c=c_obj,
        A_ub=a_ub,
        b_ub=np.asarray(b_ub, dtype=np.float64),
        A_eq=a_eq,
        b_eq=np.asarray(b_eq, dtype=np.float64),
        bounds=bounds,
        method="highs",
        options=options,
    )
    solve_time_s = float(time.perf_counter() - t0)

    if int(res.status) != 0 or getattr(res, "x", None) is None:
        status_map = {1: "Not Solved", 2: "Infeasible", 3: "Unbounded", 4: "Not Solved"}
        return _failed_relaxation(status_map.get(int(res.status), "Not Solved"), solve_time_s)

    x_vec = np.asarray(res.x, dtype=np.float64)
    fractional: Dict[int, Dict[int, float]] = {}
    for i in range(n_ops):
        row_d: Dict[int, float] = {}
        for m in elig_by_op[i]:
            val = float(x_vec[var_x_idx[(i, m)]])
            if abs(val) <= 1e-12:
                val = 0.0
            row_d[m] = min(max(val, 0.0), 1.0)
        fractional[i] = row_d

    starts = tuple(max(float(dag.r_min[i]), float(x_vec[s_offset + i])) for i in range(n_ops))
    lb = float(res.fun)
    assignment_sum_violation, max_violation, n_fractional = _lp_diagnostics(
        instance, fractional, starts, lb, tol=tol, dag=dag
    )
    return LpRelaxationResult(
        status="Optimal",
        lp_lower_bound=lb,
        solve_time_s=solve_time_s,
        fractional_assignment=fractional,
        starts=starts,
        max_constraint_violation=max_violation,
        assignment_sum_violation=assignment_sum_violation,
        n_fractional=n_fractional,
    )


def _lp_diagnostics(
    instance: FJSPInstance,
    fractional: Mapping[int, Mapping[int, float]],
    starts: Sequence[float],
    cmax: float,
    *,
    tol: float,
    dag: Optional[DAGStructure] = None,
) -> Tuple[float, float, int]:
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    dag_s = dag if dag is not None else prepare_dag(instance)

    assign_viol = 0.0
    max_viol = 0.0
    n_fractional = 0

    def _note(v: float) -> None:
        nonlocal max_viol
        if v > max_viol:
            max_viol = v

    p_frac = np.zeros(n_ops, dtype=np.float64)
    load = np.zeros(n_machines, dtype=np.float64)
    for i in range(n_ops):
        row = fractional.get(i, {})
        total = 0.0
        n_pos = 0
        for m in range(n_machines):
            val = float(row.get(m, 0.0))
            if not bool(elig[i, m]):
                _note(abs(val))
                continue
            _note(max(0.0, -val, val - 1.0))
            total += val
            p_frac[i] += float(proc[i, m]) * val
            load[m] += float(proc[i, m]) * val
            if val > tol:
                n_pos += 1
        assign_i = abs(total - 1.0)
        if assign_i > assign_viol:
            assign_viol = assign_i
        _note(assign_i)
        if n_pos > 1 or (n_pos == 1 and abs(total - 1.0) > tol):
            n_fractional += 1
        _note(max(0.0, float(dag_s.r_min[i]) - float(starts[i])))
        _note(max(0.0, float(starts[i]) + float(p_frac[i]) + float(dag_s.q_min[i]) - float(cmax)))

    for pred, succ in dag_s.precedences:
        gap = float(starts[pred]) + float(p_frac[pred]) - float(starts[succ])
        _note(max(0.0, gap))

    for m in range(n_machines):
        _note(max(0.0, float(load[m]) - float(cmax)))
    _note(max(0.0, -float(cmax)))
    return float(assign_viol), float(max_viol), int(n_fractional)


def largest_fraction_assignment(
    fractional_assignment: Mapping[int, Mapping[int, float]],
    n_operations: int,
) -> Tuple[Tuple[int, int], ...]:
    """Assign each op to the eligible machine with largest LP fraction.

    Ties break by lowest machine index. Ineligible machines must not appear
    in ``fractional_assignment``.
    """
    assigned: List[Tuple[int, int]] = []
    for i in range(n_operations):
        row = fractional_assignment.get(i, {})
        if not row:
            raise ValueError(f"operation {i} has no fractional assignment")
        best_m = min(row.keys(), key=lambda m: (-float(row[m]), int(m)))
        assigned.append((i, int(best_m)))
    return tuple(assigned)


def load_balanced_rounding_assignment(
    instance: FJSPInstance,
    fractional_assignment: Mapping[int, Mapping[int, float]],
    *,
    tol: float = LP_TOL,
) -> Tuple[Tuple[int, int], ...]:
    """Water-filling greedy rounding over LP support machines.

    Locks near-integral ops first, then processes fractional ops by decreasing
    ambiguity-weighted duration and assigns to minimize running ``load[m] + p[i,m]``.
    """
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)

    assigned = [-1] * n_ops
    load = np.zeros(n_machines, dtype=np.float64)
    fractional_ops: List[Tuple[float, float, int]] = []

    for i in range(n_ops):
        row = fractional_assignment.get(i, {})
        if not row:
            raise ValueError(f"operation {i} has no fractional assignment")
        pos_m = [int(m) for m, v in row.items() if float(v) > tol and bool(elig[i, int(m)])]
        if not pos_m:
            pos_m = [int(m) for m in row if bool(elig[i, int(m)])]
        if len(pos_m) == 1:
            m0 = pos_m[0]
            assigned[i] = m0
            load[m0] += float(proc[i, m0])
        else:
            max_x = max(float(row[m]) for m in pos_m)
            p_min_i = min(float(proc[i, m]) for m in pos_m)
            ambiguity = (1.0 - max_x) * p_min_i
            fractional_ops.append((-ambiguity, -p_min_i, i))

    fractional_ops.sort()
    for _, _, i in fractional_ops:
        row = fractional_assignment[i]
        cand_m = [int(m) for m, v in row.items() if float(v) > tol and bool(elig[i, int(m)])]
        if not cand_m:
            cand_m = [int(m) for m in row if bool(elig[i, int(m)])]
        best_m = min(
            cand_m,
            key=lambda m: (
                float(load[m] + proc[i, m]),
                -float(row.get(m, 0.0)),
                m,
            ),
        )
        assigned[i] = best_m
        load[best_m] += float(proc[i, best_m])

    return tuple((i, int(assigned[i])) for i in range(n_ops))


def sample_rounded_assignment(
    fractional_assignment: Mapping[int, Mapping[int, float]],
    n_operations: int,
    rng: np.random.Generator,
    *,
    tol: float = LP_TOL,
) -> Tuple[Tuple[int, int], ...]:
    """Sample one machine per op with probability proportional to ``x[i,m]``."""
    assigned: List[Tuple[int, int]] = []
    for i in range(n_operations):
        row = fractional_assignment.get(i, {})
        if not row:
            raise ValueError(f"operation {i} has no fractional assignment")
        machines = sorted(int(m) for m in row)
        probs = np.array([max(float(row[m]), 0.0) for m in machines], dtype=np.float64)
        total = float(probs.sum())
        if total <= tol:
            best_m = min(machines, key=lambda m: (-float(row[m]), m))
            assigned.append((i, best_m))
            continue
        probs = probs / total
        assigned.append((i, int(rng.choice(machines, p=probs))))
    return tuple(assigned)


def sample_load_penalized_assignment(
    instance: FJSPInstance,
    fractional_assignment: Mapping[int, Mapping[int, float]],
    rng: np.random.Generator,
    *,
    lp_lower_bound: float = 1.0,
    tol: float = LP_TOL,
) -> Tuple[Tuple[int, int], ...]:
    """Load-aware randomized rounding from LP fractions ``x[i,m]``."""
    n_ops = instance.n_operations
    n_machines = instance.n_machines
    proc = np.asarray(instance.proc_times, dtype=np.float64)
    elig = np.asarray(instance.eligibility, dtype=bool)
    scale = max(float(lp_lower_bound), 1e-6)

    assigned = [-1] * n_ops
    load = np.zeros(n_machines, dtype=np.float64)
    pending: List[int] = []

    for i in range(n_ops):
        row = fractional_assignment.get(i, {})
        if not row:
            raise ValueError(f"operation {i} has no fractional assignment")
        pos_m = [int(m) for m, v in row.items() if float(v) > tol and bool(elig[i, int(m)])]
        if len(pos_m) == 1:
            m0 = pos_m[0]
            assigned[i] = m0
            load[m0] += float(proc[i, m0])
        else:
            pending.append(i)

    for i in rng.permutation(pending):
        op = int(i)
        row = fractional_assignment[op]
        machines = sorted(int(m) for m in row if bool(elig[op, int(m)]))
        weights = np.array(
            [
                max(float(row[m]), 0.0) / (1.0 + (float(load[m]) + float(proc[op, m])) / scale)
                for m in machines
            ],
            dtype=np.float64,
        )
        total = float(weights.sum())
        if total <= tol:
            best_m = min(machines, key=lambda m: (-float(row[m]), float(load[m] + proc[op, m]), m))
        else:
            best_m = int(rng.choice(machines, p=weights / total))
        assigned[op] = best_m
        load[best_m] += float(proc[op, best_m])

    return tuple((i, int(assigned[i])) for i in range(n_ops))


def generate_rounded_assignments(
    fractional_assignment: Mapping[int, Mapping[int, float]],
    n_operations: int,
    *,
    n_trials: int,
    seed: int,
    tol: float = LP_TOL,
) -> List[Tuple[Tuple[int, int], ...]]:
    """Largest-fraction assignment plus up to ``n_trials-1`` randomized draws."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    first = largest_fraction_assignment(fractional_assignment, n_operations)
    candidates = [first]
    seen = {first}
    if n_trials == 1:
        return candidates
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_trials) - 1):
        draw = sample_rounded_assignment(
            fractional_assignment, n_operations, rng, tol=tol
        )
        if draw not in seen:
            seen.add(draw)
            candidates.append(draw)
    return candidates


def solve_lp_rounding(
    instance: FJSPInstance,
    *,
    seed: int = 42,
    rounding_trials: int = 20,
    time_limit: Optional[float] = None,
    msg: bool = False,
    rules: Sequence[str] = LIST_RULES,
    tol: float = LP_TOL,
    polish: bool = True,
) -> LpRoundingResult:
    """Solve the LP once, apply deterministic + randomized rounding, list-schedule, and polish.

    - Trial 0: ``largest_fraction_assignment``
    - Trial 1 (if ``rounding_trials >= 2``): ``load_balanced_rounding_assignment``
    - Trial 2 (if ``rounding_trials >= 3``): dynamic ECT list-routing along LP alpha-points
    - Trials ``3..K-1``: seeded load-penalized randomized rounding
    - Optional 1-opt critical-path local search polish across each rule's best schedule
    """
    lp = solve_lp_relaxation(
        instance, time_limit=time_limit, msg=msg, tol=tol
    )
    if lp.status != "Optimal":
        return _failed_rounding(lp, rounding_trials=rounding_trials)

    t0 = time.perf_counter()
    n_ops = instance.n_operations
    proc = np.asarray(instance.proc_times, dtype=np.float64)
    dag = prepare_dag(instance)

    lp_proc = np.zeros(n_ops, dtype=np.float64)
    for i in range(n_ops):
        row = lp.fractional_assignment.get(i, {})
        lp_proc[i] = sum(float(proc[i, m]) * float(v) for m, v in row.items())
    lp_starts = (
        np.asarray(lp.starts, dtype=np.float64)
        if lp.starts is not None
        else dag.r_min
    )

    norm_rules = tuple(str(r).upper() for r in rules)
    first = largest_fraction_assignment(lp.fractional_assignment, n_ops)
    candidates: List[Tuple[Tuple[int, int], ...]] = [first]
    seen = {first}

    if int(rounding_trials) >= 2:
        lb_round = load_balanced_rounding_assignment(
            instance, lp.fractional_assignment, tol=tol
        )
        if lb_round not in seen:
            seen.add(lb_round)
            candidates.append(lb_round)

    # Extra randomized draws for remaining trial slots (Trial 2 is dynamic ECT below)
    n_rand = max(0, int(rounding_trials) - 3) if int(rounding_trials) >= 3 else max(0, int(rounding_trials) - 2)
    if n_rand > 0:
        rng = np.random.default_rng(int(seed))
        for _ in range(n_rand):
            draw = sample_load_penalized_assignment(
                instance,
                lp.fractional_assignment,
                rng,
                lp_lower_bound=lp.lp_lower_bound,
                tol=tol,
            )
            if draw not in seen:
                seen.add(draw)
                candidates.append(draw)

    rule_best_sched: Dict[str, Optional[MilpResult]] = {r: None for r in norm_rules}

    def _record(rule_key: str, sched: MilpResult) -> None:
        if sched.status != "Feasible" or not np.isfinite(sched.makespan):
            return
        cur = rule_best_sched[rule_key]
        if cur is None or sched.makespan < cur.makespan - 1e-12:
            rule_best_sched[rule_key] = sched

    for assignment in candidates:
        for key in norm_rules:
            scheduled = list_schedule(
                instance,
                assignment,
                rule=key,
                lp_starts=lp_starts,
                lp_proc=lp_proc,
                dag=dag,
            )
            _record(key, scheduled)

    if int(rounding_trials) >= 3:
        alpha_map = {"LP_EST": 0.0, "LP_MID": 0.5, "LP_ECT": 1.0}
        alpha_rules = [r for r in norm_rules if r in LP_LIST_RULES]
        if not alpha_rules:
            alpha_rules = ["LP_MID"]
        for r_key in alpha_rules:
            alpha_val = alpha_map.get(r_key, 0.5)
            for pw in (0.15, 0.0):
                dyn_sched = dynamic_ect_list_schedule(
                    instance,
                    lp_starts,
                    lp_proc,
                    lp.fractional_assignment,
                    alpha=alpha_val,
                    prior_weight=pw,
                    dag=dag,
                )
                target_key = r_key if r_key in rule_best_sched else norm_rules[0]
                _record(target_key, dyn_sched)

    if polish:
        for key in norm_rules:
            cur = rule_best_sched[key]
            if cur is not None:
                rule_best_sched[key] = critical_path_local_search(
                    instance, cur, dag=dag
                )

    best_sched: Optional[MilpResult] = None
    best_rule: Optional[str] = None
    for key in norm_rules:
        cur = rule_best_sched[key]
        if cur is None:
            continue
        if best_sched is None or cur.makespan < best_sched.makespan - 1e-12:
            best_sched = cur
            best_rule = key

    rounding_time_s = time.perf_counter() - t0
    if best_sched is None or best_sched.status != "Feasible":
        return _failed_rounding(
            lp, rounding_trials=rounding_trials, rounding_time_s=rounding_time_s
        )

    return LpRoundingResult(
        status="Feasible",
        lp_lower_bound=float(lp.lp_lower_bound),
        makespan=float(best_sched.makespan),
        fractional_assignment=lp.fractional_assignment,
        assignment=best_sched.assignment,
        starts=best_sched.starts,
        best_rule=best_rule,
        rounding_trials=int(rounding_trials),
        n_fractional=int(lp.n_fractional),
        max_constraint_violation=float(lp.max_constraint_violation),
        assignment_sum_violation=float(lp.assignment_sum_violation),
        solve_time_s=float(lp.solve_time_s),
        rounding_time_s=float(rounding_time_s),
        lp_status=lp.status,
        rule_makespans=tuple(
            (name, float(sched.makespan))
            for name, sched in rule_best_sched.items()
            if sched is not None and np.isfinite(sched.makespan)
        ),
    )


__all__ = [
    "LP_TOL",
    "LpRelaxationResult",
    "LpRoundingResult",
    "generate_rounded_assignments",
    "largest_fraction_assignment",
    "load_balanced_rounding_assignment",
    "sample_load_penalized_assignment",
    "sample_rounded_assignment",
    "solve_lp_relaxation",
    "solve_lp_rounding",
]
