"""Exact small-model diagnostics lab: silent OPTIMAL errors, push/pop blocks,
IIS localization, LP cut margins, and formal-alert gating.

All arithmetic is Fraction-exact.  LP optima are found by vertex enumeration,
unboundedness by extreme-ray enumeration of the recession cone, integer optima
by box enumeration (the independent oracle), and IIS by subset enumeration.
The model definitions here are the lab's own explicit reconstruction, inspired
by the abstract of Shi-Bo-Zhan (arXiv:2612.36606); no author system or numbers
are reproduced.
"""
from fractions import Fraction
from itertools import combinations, product

F = Fraction


class Constraint:
    __slots__ = ("coeffs", "sense", "rhs", "block", "name", "big_m")

    def __init__(self, coeffs, sense, rhs, block, name, big_m=None):
        self.coeffs = tuple(F(c) for c in coeffs)
        self.sense = sense  # '<=', '>=', '=='
        self.rhs = F(rhs)
        self.block = block
        self.name = name
        self.big_m = None if big_m is None else F(big_m)

    def lhs(self, x):
        return sum(c * v for c, v in zip(self.coeffs, x))

    def slack(self, x):
        """Signed slack: >= 0 iff satisfied (equality: -|violation|)."""
        d = self.lhs(x) - self.rhs
        if self.sense == "<=":
            return -d
        if self.sense == ">=":
            return d
        return -abs(d)

    def satisfied(self, x):
        return self.slack(x) >= 0

    def flipped(self):
        sense = {"<=": ">=", ">=": "<=", "==": "=="}[self.sense]
        return Constraint(self.coeffs, sense, self.rhs, self.block,
                          self.name + "'", self.big_m)

    def scaled_rhs(self, factor):
        return Constraint(self.coeffs, self.sense, self.rhs * F(factor),
                          self.block, self.name + "'", self.big_m)

    def negated_coeff(self, j):
        coeffs = list(self.coeffs)
        coeffs[j] = -coeffs[j]
        return Constraint(coeffs, self.sense, self.rhs, self.block,
                          self.name + "'", self.big_m)

    def __repr__(self):
        return f"<{self.name} {self.coeffs} {self.sense} {self.rhs} [{self.block}]>"


class Model:
    """Maximize c.x subject to constraints, x >= 0.

    integer: tuple of bool per variable (skeleton integrality declaration).
    upper:   tuple of int-or-None enumeration caps for integer variables.
    blocks:  ordered tuple of block names (push order).
    """

    def __init__(self, c, constraints, integer, upper, blocks):
        self.c = tuple(F(v) for v in c)
        self.constraints = list(constraints)
        self.integer = tuple(integer)
        self.upper = tuple(upper)
        self.blocks = tuple(blocks)
        self.n = len(self.c)

    def with_constraints(self, constraints, integer=None, c=None):
        return Model(self.c if c is None else c, constraints,
                     self.integer if integer is None else integer,
                     self.upper, self.blocks)

    def block_constraints(self, upto=None):
        names = self.blocks if upto is None else self.blocks[:upto]
        keep = set(names)
        return [k for k in self.constraints if k.block in keep]

    def value(self, x):
        return sum(c * v for c, v in zip(self.c, x))


# ---------------------------------------------------------------- linear algebra

def solve_square(rows, rhs):
    """Exact Gaussian elimination; None if singular."""
    n = len(rows)
    a = [list(rows[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r][col] != 0), None)
        if piv is None:
            return None
        a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        a[col] = [v / pv for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col])]
    return tuple(a[i][n] for i in range(n))


def null_vector(rows, n):
    """One nonzero vector in the nullspace of rows (n-1 rows), or None."""
    a = [list(r) for r in rows]
    pivots = []
    r = 0
    for col in range(n):
        piv = next((i for i in range(r, len(a)) if a[i][col] != 0), None)
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        pv = a[r][col]
        a[r] = [v / pv for v in a[r]]
        for i in range(len(a)):
            if i != r and a[i][col] != 0:
                f = a[i][col]
                a[i] = [v - f * w for v, w in zip(a[i], a[r])]
        pivots.append(col)
        r += 1
        if r == len(a):
            break
    free = [c for c in range(n) if c not in pivots]
    if not free:
        return None
    x = [F(0)] * n
    x[free[0]] = F(1)
    for i, col in enumerate(pivots):
        x[col] = -a[i][free[0]]
    return tuple(x)


# ---------------------------------------------------------------- LP / ILP oracle

def _all_rows(model, constraints):
    """Constraints plus x_j >= 0 as rows (coeffs, sense, rhs, ref-or-None)."""
    rows = [(k.coeffs, k.sense, k.rhs, k) for k in constraints]
    for j in range(model.n):
        e = tuple(F(1) if i == j else F(0) for i in range(model.n))
        rows.append((e, ">=", F(0), None))
    return rows


def _row_slack(row, x):
    coeffs, sense, rhs, _ = row
    d = sum(c * v for c, v in zip(coeffs, x)) - rhs
    if sense == "<=":
        return -d
    if sense == ">=":
        return d
    return -abs(d)


def lp_vertices(model, constraints=None):
    """All feasible vertices (exact), deduplicated."""
    constraints = model.constraints if constraints is None else constraints
    rows = _all_rows(model, constraints)
    out = []
    seen = set()
    for active in combinations(range(len(rows)), model.n):
        x = solve_square([rows[i][0] for i in active],
                         [rows[i][2] for i in active])
        if x is None or x in seen:
            continue
        if all(_row_slack(row, x) >= 0 for row in rows):
            seen.add(x)
            out.append(x)
    return out


def lp_feasible(model, constraints=None):
    return bool(lp_vertices(model, constraints))


def extreme_rays(model, constraints=None):
    """Extreme rays of the recession cone {d>=0 : A d sense-homogeneous}."""
    constraints = model.constraints if constraints is None else constraints
    rows = _all_rows(model, constraints)
    rays = []
    seen = set()
    for active in combinations(range(len(rows)), model.n - 1):
        d = null_vector([rows[i][0] for i in active], model.n)
        if d is None:
            continue
        for cand in (d, tuple(-v for v in d)):
            if all(v == 0 for v in cand):
                continue
            ok = True
            for coeffs, sense, _rhs, _ in rows:
                s = sum(c * v for c, v in zip(coeffs, cand))
                if (sense == "<=" and s > 0) or (sense == ">=" and s < 0) \
                        or (sense == "==" and s != 0):
                    ok = False
                    break
            if ok:
                scale = max(abs(v) for v in cand)
                key = tuple(v / scale for v in cand)
                if key not in seen:
                    seen.add(key)
                    rays.append(cand)
    return rays


def solve_lp(model, constraints=None):
    """Return (status, value, x); status in OPTIMAL/INFEASIBLE/UNBOUNDED."""
    verts = lp_vertices(model, constraints)
    if not verts:
        return ("INFEASIBLE", None, None)
    for d in extreme_rays(model, constraints):
        if sum(c * v for c, v in zip(model.c, d)) > 0:
            return ("UNBOUNDED", None, None)
    best = max(verts, key=lambda x: model.value(x))
    return ("OPTIMAL", model.value(best), best)


def integer_points(model, constraints=None):
    constraints = model.constraints if constraints is None else constraints
    ranges = []
    for j in range(model.n):
        if model.integer[j]:
            cap = model.upper[j]
            ranges.append(range(cap + 1))
        else:
            ranges.append([None])  # continuous: handled by caller restriction
    pts = []
    for combo in product(*ranges):
        if any(v is None for v in combo):
            raise ValueError("integer_points needs all-integer model")
        x = tuple(F(v) for v in combo)
        if all(k.satisfied(x) for k in constraints):
            pts.append(x)
    return pts


def solve_ilp(model, constraints=None):
    """Oracle: enumerate the integer box. All variables must be integer."""
    pts = integer_points(model, constraints)
    if not pts:
        return ("INFEASIBLE", None, None)
    best = max(pts, key=lambda x: model.value(x))
    return ("OPTIMAL", model.value(best), best)


def solve(model, constraints=None):
    """Solve respecting declared integrality (all-integer or all-continuous
    in this lab; mixed models are solved as LP and flagged by the caller)."""
    if all(model.integer):
        return solve_ilp(model, constraints)
    return solve_lp(model, constraints)


# ---------------------------------------------------------------- diagnostics

def push_pop_trace(model, integer_aware=True):
    """Push blocks in order; report first prefix that becomes infeasible and
    every block whose addition breaks feasibility of the accepted prefix
    (pop-and-skip continuation)."""
    accepted = []
    first_bad = None
    bad_blocks = []
    for i, block in enumerate(model.blocks):
        trial = accepted + [k for k in model.constraints if k.block == block]
        feas = (solve(model, trial)[0] != "INFEASIBLE") if integer_aware \
            else lp_feasible(model, trial)
        if feas:
            accepted = trial
        else:
            bad_blocks.append(block)
            if first_bad is None:
                first_bad = block
    return {"first_bad": first_bad, "bad_blocks": bad_blocks,
            "accepted_blocks": [b for b in model.blocks if b not in bad_blocks]}


def all_iis(model, integer_aware=False, max_size=None):
    """All irreducible infeasible subsystems (constraint subsets), by
    increasing size; supersets of a found IIS are skipped."""
    cons = model.constraints
    found = []
    found_sets = []
    limit = len(cons) if max_size is None else min(max_size, len(cons))
    for size in range(1, limit + 1):
        for idxs in combinations(range(len(cons)), size):
            s = frozenset(idxs)
            if any(fs <= s for fs in found_sets):
                continue
            sub = [cons[i] for i in idxs]
            feas = (solve(model, sub)[0] != "INFEASIBLE") if integer_aware \
                else lp_feasible(model, sub)
            if not feas:
                found.append(sub)
                found_sets.append(s)
    return found


def margins(model, x):
    """LP cut margins: slack of every constraint at x, plus binding names."""
    return {k.name: k.slack(x) for k in model.constraints}


def formal_alerts(model, lp_result):
    """Paper-style formal alerts, computed without knowing the true model:
    missing integrality (fractional LP optimum on integer-declared vars),
    Big-M bleed (big-M constraint binding at LP optimum while its binary
    companion is fractional, or slack/M below 1/20), unbounded ray."""
    alerts = []
    status, _val, x = lp_result
    if status == "UNBOUNDED":
        alerts.append("unbounded_ray")
    if status == "OPTIMAL" and x is not None:
        if any(model.integer[j] and x[j].denominator != 1
               for j in range(model.n)):
            alerts.append("missing_integrality")
        fractional = any(model.integer[j] and x[j].denominator != 1
                         for j in range(model.n))
        for k in model.constraints:
            if k.big_m is not None and k.big_m > 0 and fractional:
                ratio = k.slack(x) / k.big_m
                if ratio < F(1, 20):
                    alerts.append("big_m_bleed")
                    break
    return alerts


def classify(truth, mutant):
    """Compare mutant solve against truth solve (both respecting their own
    declared integrality). Categories: correct / silent_wrong / infeasible /
    unbounded. Silent = OPTIMAL with wrong value, or optimal point that the
    true model rejects."""
    t_status, t_val, _tx = solve(truth)
    m_status, m_val, m_x = solve(mutant)
    assert t_status == "OPTIMAL"
    if m_status == "INFEASIBLE":
        return "infeasible"
    if m_status == "UNBOUNDED":
        return "unbounded"
    point_ok = all(k.satisfied(m_x) for k in truth.constraints) and \
        all(not truth.integer[j] or m_x[j].denominator == 1
            for j in range(truth.n))
    # Score the mutant's point under the TRUE objective: comparing the
    # mutant's own reported value with the true optimum is meaningless when
    # the objective itself is the mutated part.
    if point_ok and truth.value(m_x) == t_val:
        return "correct"
    return "silent_wrong"


# ---------------------------------------------------------------- model families

def production_model(a, b, cap1, cap2, demand, integer=True):
    """2 products, resource + demand blocks. Maximize a x + b y."""
    cons = [
        Constraint((2, 1), "<=", cap1, "resource", "res1"),
        Constraint((1, 2), "<=", cap2, "resource", "res2"),
        Constraint((1, 1), ">=", demand, "demand", "demand"),
        Constraint((1, 0), "<=", 12, "bounds", "x_cap"),
        Constraint((0, 1), "<=", 12, "bounds", "y_cap"),
    ]
    return Model((a, b), cons, (integer, integer), (12, 12),
                 ("resource", "demand", "bounds"))


def knapsack_model(weights, values, capacity):
    n = len(weights)
    cons = [Constraint(weights, "<=", capacity, "capacity", "capacity")]
    for j in range(n):
        e = tuple(1 if i == j else 0 for i in range(n))
        cons.append(Constraint(e, "<=", 1, "bounds", f"bin{j}"))
    return Model(values, cons, (True,) * n, (1,) * n, ("capacity", "bounds"))


def facility_model(M, fixed=3):
    """Open facility y in {0,1}, produce x <= M y, x <= 10, demand x >= 6.
    Maximize x - fixed*y.  True M = 10 exactly suffices."""
    cons = [
        Constraint((1, -M), "<=", 0, "linking", "link", big_m=M),
        Constraint((1, 0), "<=", 10, "capacity", "cap"),
        Constraint((1, 0), ">=", 6, "demand", "demand"),
        Constraint((0, 1), "<=", 1, "bounds", "y_cap"),
        Constraint((1, 0), "<=", 12, "bounds", "x_cap"),
    ]
    return Model((1, -fixed), cons, (True, True), (12, 1),
                 ("linking", "capacity", "demand", "bounds"))


def diet_model():
    """3-variable continuous model with three blocks."""
    cons = [
        Constraint((2, 1, 1), ">=", 8, "nutrition", "protein"),
        Constraint((1, 2, 1), ">=", 7, "nutrition", "vitamin"),
        Constraint((1, 1, 2), "<=", 12, "budget", "budget"),
        Constraint((1, 0, 0), "<=", 6, "bounds", "x_cap"),
        Constraint((0, 1, 0), "<=", 6, "bounds", "y_cap"),
        Constraint((0, 0, 1), "<=", 6, "bounds", "z_cap"),
    ]
    # maximize -(cost) via negative coefficients handled by caller sign flip:
    return Model((-3, -2, -4), cons, (False,) * 3, (None,) * 3,
                 ("nutrition", "budget", "bounds"))


# ---------------------------------------------------------------- mutations

def mutate(model, kind, target_name=None):
    """Return (mutant, mutated_block). Kinds mirror common modeling errors."""
    cons = list(model.constraints)
    if kind == "drop_integrality":
        return model.with_constraints(cons, integer=(False,) * model.n), None
    if kind == "swap_objective":
        c = list(model.c)
        c[0], c[1] = c[1], c[0]
        return model.with_constraints(cons, c=c), None
    idx = next(i for i, k in enumerate(cons) if k.name == target_name)
    k = cons[idx]
    if kind == "flip_sense":
        cons[idx] = k.flipped()
    elif kind == "drop_constraint":
        cons.pop(idx)
    elif kind == "rhs_half":
        cons[idx] = k.scaled_rhs(F(1, 2))
    elif kind == "rhs_double":
        cons[idx] = k.scaled_rhs(2)
    elif kind == "negate_coeff":
        j = next(j for j in range(model.n) if k.coeffs[j] != 0)
        cons[idx] = k.negated_coeff(j)
    elif kind == "spurious_tighten":
        cons.append(Constraint(k.coeffs, k.sense,
                               k.rhs * F(2, 3) if k.sense == "<="
                               else k.rhs * F(3, 2),
                               k.block, k.name + "_extra"))
    else:
        raise ValueError(kind)
    return model.with_constraints(cons), k.block
