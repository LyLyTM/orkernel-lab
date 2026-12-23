import unittest
from fractions import Fraction as F
from itertools import product

from orkernel.core import (Constraint, Model, production_model, knapsack_model,
                           facility_model, diet_model, mutate, classify, solve,
                           solve_lp, solve_ilp, lp_vertices, extreme_rays,
                           push_pop_trace, all_iis, margins, formal_alerts,
                           solve_square, null_vector)


def grid_lp_oracle(model, step=F(1, 4), cap=13):
    """Independent brute-force over a rational grid (lower bound check)."""
    best = None
    vals = [step * i for i in range(int(cap / step) + 1)]
    for combo in product(vals, repeat=model.n):
        if all(k.satisfied(combo) for k in model.constraints):
            v = model.value(combo)
            if best is None or v > best:
                best = v
    return best


class TestLinearAlgebra(unittest.TestCase):
    def test_solve_square(self):
        x = solve_square([(F(2), F(1)), (F(1), F(2))], [F(14), F(14)])
        self.assertEqual(x, (F(14, 3), F(14, 3)))

    def test_solve_square_singular(self):
        self.assertIsNone(solve_square([(F(1), F(1)), (F(2), F(2))],
                                       [F(1), F(2)]))

    def test_null_vector(self):
        d = null_vector([(F(2), F(1))], 2)
        self.assertEqual(2 * d[0] + d[1], 0)
        self.assertTrue(any(v != 0 for v in d))


class TestSolvers(unittest.TestCase):
    def test_production_ilp_vs_bruteforce(self):
        m = production_model(3, 2, 14, 14, 4)
        status, val, x = solve_ilp(m)
        self.assertEqual(status, "OPTIMAL")
        brute = max(3 * a + 2 * b for a in range(13) for b in range(13)
                    if 2 * a + b <= 14 and a + 2 * b <= 14 and a + b >= 4)
        self.assertEqual(val, brute)
        self.assertTrue(all(k.satisfied(x) for k in m.constraints))

    def test_lp_dominates_ilp_and_grid(self):
        m = production_model(5, 4, 16, 10, 3)
        lp = solve_lp(m)
        ilp = solve_ilp(m)
        self.assertGreaterEqual(lp[1], ilp[1])
        self.assertGreaterEqual(lp[1], grid_lp_oracle(m))

    def test_lp_vertex_feasible_and_tight(self):
        m = diet_model()
        status, val, x = solve_lp(m)
        self.assertEqual(status, "OPTIMAL")
        self.assertEqual(val, F(-13))
        self.assertTrue(all(k.satisfied(x) for k in m.constraints))
        self.assertIn(x, lp_vertices(m))

    def test_unbounded_detection(self):
        m = production_model(3, 2, 14, 14, 4, integer=False)
        mut = m.with_constraints([k for k in m.constraints
                                  if k.block not in ("bounds", "resource")])
        self.assertEqual(solve_lp(mut)[0], "UNBOUNDED")
        rays = extreme_rays(mut)
        self.assertTrue(any(sum(c * v for c, v in zip(mut.c, d)) > 0
                            for d in rays))

    def test_bounded_has_no_improving_ray(self):
        m = production_model(3, 2, 14, 14, 4, integer=False)
        for d in extreme_rays(m):
            self.assertLessEqual(sum(c * v for c, v in zip(m.c, d)), 0)

    def test_infeasible_detection(self):
        self.assertEqual(solve_ilp(facility_model(4))[0], "INFEASIBLE")
        self.assertEqual(solve_lp(facility_model(4))[0], "INFEASIBLE")

    def test_knapsack_oracle(self):
        m = knapsack_model((3, 4, 5, 6), (4, 5, 7, 8), 11)
        self.assertEqual(solve_ilp(m)[1], 15)


class TestClassify(unittest.TestCase):
    def test_flip_sense_silent(self):
        m = production_model(3, 2, 14, 14, 4)
        mut, _ = mutate(m, "flip_sense", "demand")
        self.assertEqual(classify(m, mut), "silent_wrong")
        self.assertEqual(solve(mut)[0], "OPTIMAL")

    def test_drop_redundant_correct(self):
        m = production_model(3, 2, 14, 14, 4)
        mut, _ = mutate(m, "drop_constraint", "demand")
        self.assertEqual(classify(m, mut), "correct")

    def test_rhs_double_demand_infeasible(self):
        m = production_model(3, 2, 10, 10, 6)
        mut, _ = mutate(m, "rhs_double", "demand")
        self.assertEqual(classify(m, mut), "infeasible")

    def test_drop_integrality_fractional(self):
        m = knapsack_model((3, 4, 5, 6), (4, 5, 7, 8), 11)
        mut, _ = mutate(m, "drop_integrality")
        self.assertEqual(classify(m, mut), "silent_wrong")
        # LP value equals ILP value here; silence comes from the fractional
        # point itself, which the true integer model rejects.
        self.assertEqual(solve_lp(mut)[1], solve_ilp(m)[1])
        self.assertTrue(any(v.denominator != 1 for v in solve_lp(mut)[2]))

    def test_swap_objective_silent(self):
        m = production_model(5, 2, 14, 14, 4)  # symmetric caps
        mut, _ = mutate(m, "swap_objective")
        self.assertEqual(classify(m, mut), "silent_wrong")


class TestDiagnostics(unittest.TestCase):
    def test_push_pop_first_bad(self):
        m = production_model(3, 2, 10, 10, 6)
        mut, blk = mutate(m, "rhs_double", "demand")
        tr = push_pop_trace(mut)
        self.assertEqual(tr["first_bad"], "demand")
        self.assertEqual(blk, "demand")

    def test_push_pop_order_dependence(self):
        m = production_model(3, 2, 10, 10, 6)
        mut, _ = mutate(m, "rhs_double", "demand")
        rev = Model(mut.c, mut.constraints, mut.integer, mut.upper,
                    tuple(reversed(mut.blocks)))
        self.assertNotEqual(push_pop_trace(rev)["first_bad"], "demand")

    def test_iis_minimal_and_contains_mutant(self):
        m = production_model(3, 2, 10, 10, 6)
        mut, _ = mutate(m, "rhs_double", "demand")
        iiss = all_iis(mut)
        self.assertEqual(len(iiss), 2)
        self.assertTrue(all(any(k.name == "demand'" for k in s)
                            for s in iiss))
        # minimality: dropping any member restores LP feasibility
        from orkernel.core import lp_feasible
        for s in iiss:
            for k in s:
                sub = [j for j in s if j is not k]
                self.assertTrue(lp_feasible(mut, sub))

    def test_margins_binding_tightening(self):
        m = production_model(3, 2, 14, 14, 4)
        mut, _ = mutate(m, "rhs_half", "res1")
        _st, _val, x = solve_lp(mut)
        self.assertEqual(margins(mut, x)["res1'"], 0)

    def test_big_m_alerts(self):
        # tight-but-wrong M: silent, no alert; huge-but-correct M: alert
        self.assertEqual(formal_alerts(facility_model(8),
                                       solve_lp(facility_model(8))), [])
        alerts = formal_alerts(facility_model(1000),
                               solve_lp(facility_model(1000)))
        self.assertIn("big_m_bleed", alerts)
        self.assertIn("missing_integrality", alerts)
        self.assertEqual(formal_alerts(facility_model(10),
                                       solve_lp(facility_model(10))), [])

    def test_big_m_gap_grows_to_fixed_cost(self):
        gaps = []
        for M in [12, 20, 100, 1000]:
            mut = facility_model(M)
            gaps.append(solve_lp(mut)[1] - solve_ilp(mut)[1])
        self.assertEqual(gaps, sorted(gaps))
        self.assertLess(gaps[-1], 3)  # approaches fixed cost 3 from below
        self.assertEqual(gaps[-1], F(297, 100))

    def test_repair_drop_block_overshoots_silent(self):
        m = production_model(3, 2, 14, 14, 4)
        mut, blk = mutate(m, "rhs_half", "res1")
        repaired = mut.with_constraints(
            [k for k in mut.constraints if k.block != blk])
        self.assertGreater(solve(repaired)[1], solve(m)[1])


if __name__ == "__main__":
    unittest.main()
