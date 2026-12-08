"""Small dense box-constrained QP solver (primal-dual active set).

    minimise 0.5 x'Hx + g'x   subject to   lb <= x <= ub

Used by the local planner (lateral offset profile) and by the MPC (steering sequence).
Both problems have fewer than ~100 variables, so a dense solver in numpy is fast and
needs no extra dependency in the offline evaluation PC.

Reference: M. Hintermueller, K. Ito, K. Kunisch, "The primal-dual active set strategy as a
semismooth Newton method", SIAM J. Optim. 13(3), 2002.
"""
import numpy as np


def solve_box_qp(H, g, lb, ub, max_iter=40):
    n = len(g)
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    # an infeasible pair (lb > ub) is resolved to the mid point
    bad = lb > ub
    if np.any(bad):
        mid = 0.5 * (lb[bad] + ub[bad])
        lb = lb.copy(); ub = ub.copy()
        lb[bad] = mid; ub[bad] = mid

    x = np.linalg.solve(H, -g)
    lam = np.zeros(n)          # >0 : lower bound active, <0 : upper bound active
    c = max(float(np.mean(np.diag(H))), 1e-6)
    A_lo = np.zeros(n, bool)
    A_up = np.zeros(n, bool)
    for _ in range(max_iter):
        new_lo = (lam + c * (lb - x)) > 0
        new_up = (-lam + c * (x - ub)) > 0
        new_up &= ~new_lo
        if _ > 0 and np.array_equal(new_lo, A_lo) and np.array_equal(new_up, A_up):
            break
        A_lo, A_up = new_lo, new_up
        A = A_lo | A_up
        I = ~A
        x = np.empty(n)
        x[A_lo] = lb[A_lo]
        x[A_up] = ub[A_up]
        if np.any(I):
            rhs = -(g[I] + H[np.ix_(I, A)] @ x[A]) if np.any(A) else -g[I]
            x[I] = np.linalg.solve(H[np.ix_(I, I)], rhs)
        r = H @ x + g
        lam = np.zeros(n)
        lam[A_lo] = r[A_lo]
        lam[A_up] = r[A_up]
    return np.clip(x, lb, ub)


def solve_qp_ineq(H, g, A, b, lb, ub):
    """minimise 0.5 x'Hx + g'x  s.t.  A x >= b,  lb <= x <= ub.

    Uses quadprog (Goldfarb-Idnani dual active set; installed in the race_stack image for
    the global planner). Returns (x, ok). If the problem is infeasible the general
    constraints are dropped and the box-only problem is solved (ok=False).

    Reference: D. Goldfarb, A. Idnani, "A numerically stable dual method for solving
    strictly convex quadratic programs", Mathematical Programming 27, 1983.
    """
    n = len(g)
    try:
        import quadprog
        finite_lb = lb > -1e5
        finite_ub = ub < 1e5
        C = np.vstack([A, np.eye(n)[finite_lb], -np.eye(n)[finite_ub]])
        bb = np.concatenate([b, lb[finite_lb], -ub[finite_ub]])
        x = quadprog.solve_qp(np.ascontiguousarray(H, float), -np.asarray(g, float),
                              np.ascontiguousarray(C.T, float), bb, 0)[0]
        return x, True
    except Exception:
        return solve_box_qp(H, g, lb, ub), False
