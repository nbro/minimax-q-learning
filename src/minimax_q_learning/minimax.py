"""Solving a zero-sum matrix game with linear programming."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def solve_matrix_game(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve the zero-sum matrix game R (m x n): R[i, j] is the payoff of the
    row player for its action i and the column player's (the opponent's)
    action j. Return (pi, v): the row player's minimax policy

      pi = argmax_pi min_j sum_i pi[i] * R[i, j]

    and its value v = max_pi min_j sum_i pi[i] * R[i, j]. In minimax Q-learning, R is
    Q[s] (rows: the agent's actions a', columns: the opponent's actions o').

    The max-min is not linear, so we add an extra variable v ("the worst
    case over j") and solve the linear program (LP):

      maximize    v
      subject to  v <= sum_i pi[i] * R[i, j]   for every j
                  sum_i pi[i] = 1
                  pi[i] >= 0                    for every i

    Since v is below every sum_i pi[i] * R[i, j], it is below the smallest
    one; maximizing v pushes it up to exactly that minimum, so the optimal v
    is max_pi min_j sum_i pi[i] * R[i, j].

    Variables: x = (pi[0], ..., pi[m-1], v).
    """
    m, n = R.shape

    # linprog minimizes c @ x, so we minimize -v to maximize v:
    #
    #        pi[0]  pi[1]  ...  pi[m-1]   v
    #   c = [  0      0    ...     0     -1 ]
    c = np.zeros(m + 1)
    c[-1] = -1

    # One row per action j of the opponent: v - sum_i pi[i] * R[i, j] <= 0,
    # i.e. v <= sum_i pi[i] * R[i, j]:
    #
    #             pi[0]       pi[1]      ...  pi[m-1]       v
    #   a_ub = [ -R[0, 0]    -R[1, 0]    ...  -R[m-1, 0]    1 ]   j = 0
    #          [ -R[0, 1]    -R[1, 1]    ...  -R[m-1, 1]    1 ]   j = 1
    #          [   ...                                     ... ]
    #          [ -R[0, n-1]  -R[1, n-1]  ...  -R[m-1, n-1]  1 ]   j = n-1
    #
    #   b_ub = [ 0  0  ...  0 ]   (one 0 per row of a_ub)
    a_ub = np.hstack([-R.T, np.ones((n, 1))])
    b_ub = np.zeros(n)

    # sum_i pi[i] = 1 (v has coefficient 0):
    #
    #           pi[0]  pi[1]  ...  pi[m-1]  v
    #   a_eq = [  1      1    ...     1     0 ]
    #
    #   b_eq = [ 1 ]
    a_eq = np.append(np.ones(m), 0).reshape(1, -1)
    b_eq = [1]

    # 0 <= pi[i] <= 1; v is unbounded:
    #
    #              pi[0]   pi[1]  ...  pi[m-1]       v
    #   bounds = [ (0, 1), (0, 1), ..., (0, 1), (None, None) ]
    bounds = [(0, 1)] * m + [(None, None)]

    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert result.success, result.message
    assert result.x is not None

    # result.x = (pi[0], ..., pi[m-1], v). Remove possible floating-point
    # round-off (e.g. -1e-15) from pi, which np.random.choice in
    # MinimaxQLearningAgent.act() would reject.
    pi = np.clip(result.x[:m], 0, None)
    return pi / pi.sum(), float(result.x[-1])
