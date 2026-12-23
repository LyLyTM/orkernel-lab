"""Benchmarks for orkernel-lab: 8 exact tables. Run: python3 -m benchmarks.bench"""
from collections import Counter
from fractions import Fraction as F

from orkernel.core import (Model, Constraint, production_model, knapsack_model,
                           facility_model, diet_model, mutate, classify, solve,
                           solve_lp, solve_ilp, push_pop_trace, all_iis,
                           margins, formal_alerts)

PROD_PARAMS = [(a, b, c1, c2, d)
               for a, b in [(3, 2), (2, 3), (5, 4), (4, 5), (3, 5)]
               for c1, c2, d in [(14, 14, 4), (10, 16, 5), (16, 10, 3),
                                 (12, 12, 6), (18, 12, 5), (12, 18, 4)]]
KINDS = ["flip_sense", "drop_constraint", "rhs_half", "rhs_double",
         "negate_coeff", "spurious_tighten"]
TARGETS = ["res1", "res2", "demand"]


def prod_census():
    rows = []
    for params in PROD_PARAMS:
        m = production_model(*params)
        for kind in KINDS:
            for name in TARGETS:
                mut, blk = mutate(m, kind, name)
                rows.append((m, mut, kind, name, blk))
        for kind in ["drop_integrality", "swap_objective"]:
            mut, blk = mutate(m, kind)
            rows.append((m, mut, kind, None, blk))
    return rows


def table1_silent_census():
    print("== 1. Production census: status category by mutation kind ==")
    cnt, tot = Counter(), Counter()
    for m, mut, kind, _name, _blk in prod_census():
        cnt[(kind, classify(m, mut))] += 1
        tot[kind] += 1
    for kind in KINDS + ["drop_integrality", "swap_objective"]:
        row = {c: cnt[(kind, c)] for c in
               ["correct", "silent_wrong", "infeasible", "unbounded"]}
        print(f"  {kind:18s} n={tot[kind]:3d} {row} "
              f"silent={F(row['silent_wrong'], tot[kind])} "
              f"({row['silent_wrong'] / tot[kind]:.3f})")
    total = sum(tot.values())
    silent = sum(v for (k, c), v in cnt.items() if c == "silent_wrong")
    loud = sum(v for (k, c), v in cnt.items() if c in ("infeasible", "unbounded"))
    correct = sum(v for (k, c), v in cnt.items() if c == "correct")
    print(f"  TOTAL n={total} correct={correct} silent={silent} loud={loud} "
          f"silent share of failures={silent / (silent + loud):.3f}")


def table2_families():
    print("== 2. Other families: knapsack / diet / facility / dropped blocks ==")
    cnt = Counter()
    for weights, values, cap in [((3, 4, 5, 6), (4, 5, 7, 8), 11),
                                 ((2, 3, 4, 5), (3, 4, 6, 7), 9),
                                 ((4, 4, 5, 5), (5, 6, 6, 7), 12)]:
        m = knapsack_model(weights, values, cap)
        for kind in KINDS:
            mut, _ = mutate(m, kind, "capacity")
            cnt[("knapsack", kind, classify(m, mut))] += 1
        mut, _ = mutate(m, "drop_integrality")
        cnt[("knapsack", "drop_integrality", classify(m, mut))] += 1
    m = diet_model()
    for kind in KINDS:
        for name in ["protein", "vitamin", "budget"]:
            mut, _ = mutate(m, kind, name)
            cnt[("diet", kind, classify(m, mut))] += 1
    for fam in ["knapsack", "diet"]:
        kinds = sorted({k for f, k, _c in cnt if f == fam})
        for kind in kinds:
            row = {c: cnt[(fam, kind, c)] for c in
                   ["correct", "silent_wrong", "infeasible", "unbounded"]}
            print(f"  {fam:9s} {kind:18s} {row}")
    truth = facility_model(10)
    for M in [4, 6, 8, 10, 20, 100, 1000]:
        mut = facility_model(M)
        print(f"  facility M={M:5d} ILP={solve_ilp(mut)[1]} "
              f"class={classify(truth, mut)} alerts={formal_alerts(mut, solve_lp(mut))}")
    m = production_model(3, 2, 14, 14, 4, integer=False)
    for drop in [("bounds",), ("resource",), ("bounds", "resource"),
                 ("demand", "bounds")]:
        mut = m.with_constraints([k for k in m.constraints
                                  if k.block not in drop])
        print(f"  continuous drop blocks {drop}: {solve(mut)[0]} "
              f"class={classify(m, mut)}")


def infeasible_rows():
    return [(m, mut, kind, name, blk) for m, mut, kind, name, blk
            in prod_census() if classify(m, mut) == "infeasible"]


def table3_push_pop():
    print("== 3. Push/pop localization on infeasible mutants ==")
    rows = infeasible_rows()
    print(f"  infeasible mutants: {len(rows)}")
    hit = Counter()
    for m, mut, kind, name, blk in rows:
        tr = push_pop_trace(mut)
        hit[("first_bad==mutated_block", tr["first_bad"] == blk)] += 1
        hit[("mutated_in_bad_blocks", blk in tr["bad_blocks"])] += 1
        lp_infeas = solve_lp(mut)[0] == "INFEASIBLE"
        hit[("lp_also_infeasible", lp_infeas)] += 1
        # reversed push order
        rev = Model(mut.c, mut.constraints, mut.integer, mut.upper,
                    tuple(reversed(mut.blocks)))
        tr2 = push_pop_trace(rev)
        hit[("reversed_first_bad==mutated", tr2["first_bad"] == blk)] += 1
    for key in sorted(hit):
        print(f"  {key}: {hit[key]}")


def table4_iis():
    print("== 4. IIS (LP) on infeasible mutants ==")
    rows = infeasible_rows()
    stat = Counter()
    for m, mut, kind, name, blk in rows:
        iiss = all_iis(mut)
        stat[("n_iis", len(iiss))] += 1
        tgt = name + "_extra" if kind == "spurious_tighten" else name + "'"
        if iiss:
            stat[("mutated_in_some_iis",
                  any(any(k.name == tgt for k in s) for s in iiss))] += 1
            stat[("mutated_in_all_iis",
                  all(any(k.name == tgt for k in s) for s in iiss))] += 1
            stat[("iis_sizes", tuple(sorted(len(s) for s in iiss)))] += 1
            blocks = {k.block for s in iiss for k in s}
            stat[("iis_blocks_cover_mutated", blk in blocks)] += 1
    for key in sorted(stat, key=str):
        print(f"  {key}: {stat[key]}")


def table5_margins():
    print("== 5. LP cut margins at mutant optimum (silent mutants) ==")
    bind = Counter()
    slack_mut, slack_other = [], []
    for m, mut, kind, name, blk in prod_census():
        if name is None or classify(m, mut) != "silent_wrong":
            continue
        status, _val, x = solve_lp(mut)
        if status != "OPTIMAL":
            continue
        mg = margins(mut, x)
        tgt = name + "_extra" if kind == "spurious_tighten" else name + "'"
        if tgt not in mg:
            bind[("target_absent_drop", 1)] += 1
            continue
        bind[("n", 1)] += 1
        bind[("mutated_binding", mg[tgt] == 0)] += 1
        bind[("kind_n", kind)] += 1
        if mg[tgt] == 0:
            bind[("kind_bind", kind)] += 1
        others = [v for k2, v in mg.items() if k2 != tgt]
        bind[("other_binding_total", 1)] += sum(1 for v in others if v == 0)
        bind[("other_total_all", 1)] += len(others)
        slack_mut.append(mg[tgt])
        slack_other.extend(others)
        # rank of mutated slack among all slacks (0 = smallest)
        rank = sum(1 for v in mg.values() if v < mg[tgt])
        bind[("mutated_smallest_slack", rank == 0)] += 1
    n = bind[("n", 1)]
    print(f"  silent mutants with LP optimum: {n} "
          f"(+{bind[('target_absent_drop', 1)]} dropped-target)")
    print(f"  mutated constraint binding: {bind[('mutated_binding', True)]}/{n} "
          f"= {bind[('mutated_binding', True)] / n:.3f}")
    ob, ot = bind[("other_binding_total", 1)], bind[("other_total_all", 1)]
    print(f"  other constraints binding: {ob}/{ot} = {ob / ot:.3f}")
    print(f"  mutated slack is smallest: {bind[('mutated_smallest_slack', True)]}/{n}")
    print(f"  mean slack mutated={float(sum(slack_mut) / len(slack_mut)):.3f} "
          f"other={float(sum(slack_other) / len(slack_other)):.3f}")
    for kind in sorted({k[1] for k in bind if k[0] == "kind_n"}):
        print(f"  binding by kind {kind}: {bind[('kind_bind', kind)]}/"
              f"{bind[('kind_n', kind)]}")


def table6_big_m():
    print("== 6. Big-M sweep: ILP truth vs LP relaxation ==")
    truth = facility_model(10)
    print(f"  truth M=10 ILP value {solve_ilp(truth)[1]}")
    for M in [4, 5, 6, 8, 10, 12, 20, 50, 100, 1000, 1000000]:
        mut = facility_model(M)
        ilp = solve_ilp(mut)
        lp = solve_lp(mut)
        gap = None if ilp[1] is None or lp[1] is None else lp[1] - ilp[1]
        print(f"  M={M:8d} ILP={ilp[0]}/{ilp[1]} LP={lp[1]} gap={gap} "
              f"y*_lp={None if lp[2] is None else lp[2][1]} "
              f"class={classify(truth, mut)} alerts={formal_alerts(mut, lp)}")


def table7_gate():
    print("== 7. Formal-alert gate: audit only on alert vs audit all ==")
    stat = Counter()
    rows = prod_census()
    # add facility variants as extra models with known truth
    truth_f = facility_model(10)
    extra = [(truth_f, facility_model(M), "big_m", None, "linking")
             for M in [4, 6, 8, 10, 20, 100, 1000]]
    for m, mut, kind, name, blk in rows + extra:
        cat = classify(m, mut)
        alerts = formal_alerts(mut, solve_lp(mut))
        stat[("n", 1)] += 1
        stat[(cat, "alert" if alerts else "no_alert")] += 1
        for a in alerts:
            stat[("alert_kind", a)] += 1
    n = stat[("n", 1)]
    for cat in ["correct", "silent_wrong", "infeasible", "unbounded"]:
        a, na = stat[(cat, "alert")], stat[(cat, "no_alert")]
        if a + na:
            print(f"  {cat:14s} n={a + na:4d} alert={a} no_alert={na} "
                  f"alert_rate={a / (a + na):.3f}")
    audits = sum(v for (c, s), v in stat.items() if s == "alert")
    silent_caught = stat[("silent_wrong", "alert")]
    silent_total = stat[("silent_wrong", "alert")] + stat[("silent_wrong", "no_alert")]
    print(f"  gate audits {audits}/{n} ({audits / n:.3f}), skips "
          f"{1 - audits / n:.3f}; silent caught by gate "
          f"{silent_caught}/{silent_total}")
    print(f"  alert kinds: { {k[1]: v for k, v in stat.items() if k[0] == 'alert_kind'} }")


def table8_repair():
    print("== 8. Local repair: drop one block, re-solve ==")
    stat = Counter()
    for m, mut, kind, name, blk in prod_census():
        cat = classify(m, mut)
        if cat == "correct" or blk is None:
            continue
        t_val = solve(m)[1]
        # oracle-block repair: drop the truly mutated block
        for label, drop_block in [("oracle_block", blk)]:
            repaired = mut.with_constraints(
                [k for k in mut.constraints if k.block != drop_block])
            st, val, x = solve(repaired)
            if st != "OPTIMAL":
                outcome = st.lower()
            elif val == t_val and all(k.satisfied(x) for k in m.constraints):
                outcome = "exact_recovery"
            elif val > t_val:
                outcome = "overshoot"
            elif val == t_val:
                outcome = "value_only_point_invalid"
            else:
                outcome = "still_wrong"
            stat[(cat, label, outcome)] += 1
        # diagnostic repair for infeasible: drop first_bad block
        if cat == "infeasible":
            first_bad = push_pop_trace(mut)["first_bad"]
            repaired = mut.with_constraints(
                [k for k in mut.constraints if k.block != first_bad])
            st, val, x = solve(repaired)
            outcome = ("exact_recovery" if st == "OPTIMAL" and val == t_val
                       and all(k.satisfied(x) for k in m.constraints)
                       else "overshoot" if st == "OPTIMAL" and val > t_val
                       else st.lower() if st != "OPTIMAL" else "still_wrong")
            stat[(cat, "first_bad_block", outcome)] += 1
    for key in sorted(stat, key=str):
        print(f"  {key}: {stat[key]}")


if __name__ == "__main__":
    table1_silent_census()
    table2_families()
    table3_push_pop()
    table4_iis()
    table5_margins()
    table6_big_m()
    table7_gate()
    table8_repair()
