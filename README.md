# Minimax Q-learning

An implementation of minimax Q-learning from "[Markov games as a framework for multi-agent reinforcement learning](https://doi.org/10.1016/B978-1-55860-335-6.50027-1)" (Michael L. Littman, 1994).
To reproduce the paper's experiments, it also implements the soccer game, Q-learning, a random agent, a solver of zero-sum matrix games with linear programming, the training and the evaluation of the agents, and an animation of the games.

So far, it reproduces the first test of Section 6: the 4 policies of the paper, minimax Q-learning (MR, MM) and Q-learning (QR, QQ), trained against a random agent or against an agent of the same kind, all evaluated against a random agent; the rest is in the [TODO](#todo).

The notes, [`notes/minimax_q_learning.pdf`](notes/minimax_q_learning.pdf), explain minimax Q-learning: matrix games, rock-paper-scissors as a linear program, the algorithm and the soccer game.

I wrote most of the code and the notes in 2022, and finished them in 2026 with AI assistance. The [blog post](https://nbro.gitlab.io/reinforcement-learning/2026/12/17/minimax-q-learning/) describes the challenges, the AI-assisted changes and the results.

## Install

Requires Python 3.12+ and [Poetry](https://python-poetry.org/).

    poetry install

## Development

All commands are [Poe the Poet](https://poethepoet.natn.io/) tasks defined in `pyproject.toml`; CI runs the same `check` task.

Format the code (isort and black):

    poetry run poe format

Run all checks (format check, pylint, mypy, pytest):

    poetry run poe check

## How to train?

    poetry run python -m minimax_q_learning.train

This trains MR, minimax Q-learning (A) against a random agent (B), with the paper's parameters. To train another setup, pass `--setup`: `MM` (minimax Q-learning against minimax Q-learning), `QR` (Q-learning against a random agent) or `QQ` (Q-learning against Q-learning), e.g.:

    poetry run python -m minimax_q_learning.train --setup MM

To change the parameters, e.g. for a short run with a fixed seed:

    poetry run python -m minimax_q_learning.train --num-steps 1000 --seed 42

See `--help` for all parameters.

## How to use?

Each training run is saved in `runs/<timestamp>/`:

| File | Content |
|---|---|
| `params.json` | the parameters of the run, to reproduce it: `training_params` (the setup, the number of steps and the seed) and `agent_params` (the parameters of the learning agents) |
| `summary.json` | the results: training time, goals of A and B and, for each learning agent (`learners`), its training steps and final learning rate |
| `system.json` | the system that ran the training (the OS without its build number, the number of logical CPUs and the versions of Python, NumPy and SciPy), e.g. to compare training times |
| `agent.npz` | the trained agent (A): `Q`, `V`, `pi` and the hyperparameters |
| `opponent.npz` | only in MM and QQ: the trained opponent (B), like `agent.npz` |
| `evaluation.json` | after `evaluate`: the results of each evaluation and their average (wins, losses, draws, games, % won) |

To load a trained agent and choose an action:

```python
from minimax_q_learning.agents import MinimaxQLearningAgent
from minimax_q_learning.soccer_env import SoccerEnv

env = SoccerEnv()
agent = MinimaxQLearningAgent.load(env, "runs/<timestamp>/agent.npz")
a = agent.act(env.state)
```

To show a start board:

    poetry run python -m minimax_q_learning.visualization

To watch a trained agent (A) play against a random agent (B), e.g. for 200 steps with 0.3 seconds between steps:

    poetry run python -m minimax_q_learning.watch --run runs/<timestamp> --steps 200 --delay 0.3

By default, the title shows the seed below the step; to show your own text instead, pass `--subtitle`, e.g. `--subtitle "MR, seed 0"`.

Add `--save game.gif` to save the game to a file instead of showing it. See `--help` for the other options.

## How to evaluate?

After training (any setup), evaluate the trained agent (A) against a random agent (B), as in the first test of Section 6 (100,000 steps, 3 evaluations, averaged):

    poetry run python -m minimax_q_learning.evaluate --run runs/<timestamp>

See `--help` for the other options.

## Notation

The paper, the notes and the code do not always use the same symbols. Section numbers are the paper's.

| Paper | Notes | Code | Meaning |
|---|---|---|---|
| agent, opponent; $`A`$, $`B`$ in soccer | $`A`$, $`B`$ (players) | "player" (A), "opponent" (B), e.g. `player_coord()`, `opponent_coord()` | the 2 players; the agent is the one that learns |
| $`S`$ | $`\mathcal{S}`$ | `env.num_states` states, indices `0` to `759` | set of states |
| $`s`$, $`s'`$ | $`s`$, $`s'`$ | `s`, `next_s` | current / next state (an integer index) |
| $`A`$, $`O`$ ($`A_1, \dots, A_k`$ for $`k`$ agents, Section 2) | $`\mathcal{A}`$, $`\mathcal{O}`$ | `env.actions` (`0` to `4`: N, S, E, W, stand) | the agent's / the opponent's action set ($`A`$ is a player in the notes) |
| $`a`$, $`o`$ | $`a`$, $`o`$ | `a`, `o` | the agent's (A's) / the opponent's (B's) action |
| $`a'`$, $`o'`$ | $`a'`$, $`o'`$ | `a_prime`, `o_prime` | the variables of the sum and the min in $`V[s]`$ |
| $`T(s, a, o, s')`$, with values in PD($`S`$) | $`T`$ | `SoccerEnv.step()` | transition function |
| $`R(s, a, o)`$ ($`R_i`$ for agent $`i`$, Section 2) | $`\mathcal{R}(s, a, o)`$ | the reward returned by `SoccerEnv.step()` | reward function, from A's point of view (an expected reward in soccer, where the order of the moves is random) |
| `rew`, $`r_{t+j}`$ | $`r`$ | `r` | reward |
| $`R`$, $`R_{i,j}`$ and $`R_{o,a}`$: **rows are the opponent's actions** (Table 1, Section 4.1) | $`\mathbf{R}_A`$, $`r^A_{ij}`$: **rows are A's actions** ($`i`$ is A's, $`j`$ is B's); $`\mathbf{R}_B = -\mathbf{R}_A`$ | `R`, `R[i, j]` in `solve_matrix_game()`: rows are the agent's actions; `Q[s]` (rows $`a'`$, columns $`o'`$) | payoff matrix of a matrix game: the notes and the code use the transpose of the paper's |
| PD($`A`$) | $`\Pi`$, $`\Pi(\mathcal{A})`$ | | set of probability distributions over the actions |
| $`\pi`$; $`\pi_{\text{rock}}`$, $`\pi_{\text{paper}}`$, $`\pi_{\text{scissors}}`$ | $`\pi`$; $`\pi_R`$, $`\pi_P`$, $`\pi_S`$ | `pi` | policy of a matrix game; its probabilities in rock-paper-scissors |
| `pi'` (Figure 1, inside the argmax) | $`\pi'`$ | | the variable of the argmax (Figure 1 writes `pi[s,a']` where `pi'[s,a']` is meant) |
| $`V`$ (Section 4.1, both the value and the unknown of Table 2) | $`V^*`$ (the value, i.e. the result of the minimax equation); $`V`$ (the unknown of the constraints and of the LP); $`U`$ is mentioned as the game-theory name | `v` (returned by `solve_matrix_game()`; the last unknown of the LP) | value of a matrix game; at the solution of the LP, $`V = V^*`$ |
| | $`E_R(\pi)`$, $`E_P(\pi)`$, $`E_S(\pi)`$, $`E_j(\pi)`$ | | A's expected reward when B plays rock, paper, scissors, action $`j`$ |
| | $`\mathbf{x}`$, $`\mathbf{c}`$, $`\mathbf{A}_{ub}`$, $`\mathbf{b}_{ub}`$, $`\mathbf{A}_{eq}`$, $`\mathbf{b}_{eq}`$; $`\mathbf{x} = [V, \pi_R, \pi_P, \pi_S]`$ | `result.x`, `c`, `a_ub`, `b_ub`, `a_eq`, `b_eq`, `bounds`; `result.x = [pi[0], ..., pi[m-1], v]` | the LP in the solver's form (the notes put $`V`$ first, the code puts `v` last) |
| $`Q[s,a,o]`$, $`V[s]`$, $`\pi[s,a]`$ (Figure 1) | $`Q(s,a,o)`$, $`V(s)`$, $`\pi(s,a)`$ | `Q`, `V`, `pi` | minimax Q-learning's estimates of the Q-values and state values, and its policy |
| $`Q(s, a, o)`$, $`V(s)`$ (Section 4.3) | $`Q^*(s, a, o)`$, $`V^*(s)`$ | | the true (minimax) Q-values and state values, which minimax Q-learning estimates |
| $`Q(s, a)`$, $`V(s)`$, $`T(s, a, s')`$, $`R(s, a)`$ (MDPs, Sections 4.2 and 5) | $`Q(s, a)`$, $`V(s)`$ | | Q-values, state values, transition and reward functions of an MDP (Q-learning) |
| | $`Q^*`$ | | the optimal Q-values (in a footnote, to compare with $`V^*`$) |
| `alpha`, `decay`, $`\gamma`$, `explor` | $`\alpha`$, $`\mathit{decay}`$, $`\gamma`$, $`\epsilon`$ | `alpha`, `decay`, `gamma`, `epsilon` | learning rate, its decay, discount, exploration probability (`explor` → $`\epsilon`$, the usual RL symbol) |

## Choices not stated in the paper

| # | Not stated in the paper | Choice |
|---|---|---|
| 1 | the reward values | +1 when A scores, −1 when B scores, 0 otherwise (a single reward, which A maximizes and B minimizes) |
| 2 | the next state after a goal | the start state after the reset: the game is episodic (it ends when someone scores), but the learning doesn't treat it in episodes: there is no terminal state, so the update of the scoring step uses γV of the start state of the next game; the paper doesn't say how it treated this step |
| 3 | the ball carrier stepping into the goal it defends (own goal) | no effect, like a move off the pitch |
| 4 | the second move of a step after a goal | not executed: a goal ends the step |
| 5 | a move off the pitch | no effect: the player stays |
| 6 | the goals and the start squares | from Figure 2: the goals are next to rows 1 and 2 on each side; A starts at (1, 3), B at (2, 1) (row, column, from 0); who has the ball is random, as in the text (Figure 2 shows B with it) |
| 7 | the state | the squares of A and B and who has the ball: 20 · 19 · 2 = 760 states |
| 8 | which side the learner plays | A (scores in the left goal); the opponent plays B. The game is symmetric (a 180° rotation swaps A and B) |
| 9 | when a game can end in a draw | only in evaluation (the paper mentions the draw only for the tests), and only after a step without a goal, with probability 0.1 |
| 10 | what a draw does | the game ends with no point for either player, and the board goes back to the start state |
| 11 | what "games" and "% won" (Table 3) count | games = wins + losses (games ended by a goal; "completed games" in the paper) and % won = wins / games; the number of draws is reported too |
| 12 | exploration of the evaluated policy | none (ε = 0): the evaluated agent follows its learned policy |
| 13 | the initial Q of Q-learning | 1, as in minimax Q-learning (Figure 1), since the paper's Q-learning is "identical" except for the max |
| 14 | ties in Q-learning's greedy action | broken at random among the actions with the highest Q, so that equal values (e.g. all 1s at the start) don't always pick the same action |

## TODO

- Explain the parts of the paper that are unclear
- Reproduce the rest of Section 6: the hand-built policy and the challengers (MR, MM, QR and QQ vs random are done)
- Evaluate MM against itself (A vs B, both trained), not in the paper
- Implement a rock-paper-scissors environment
- Learn the game in episodes, with a terminal state after a goal (the target of the scoring step is just the reward), and compare the results
- Add tests
- Optional: learning curves
- Optional: record training, for debugging
- Optional: implement `SoccerEnv` with the PettingZoo Parallel API

## References

- Michael L. Littman. [Markov games as a framework for multi-agent reinforcement learning](https://doi.org/10.1016/B978-1-55860-335-6.50027-1). ICML, 1994.

## Related papers

Extensions of Q-learning (and of minimax Q-learning) to more general settings.

- Michael L. Littman and Csaba Szepesvári. [A Generalized Reinforcement-Learning Model: Convergence and Applications](https://mlanthology.org/icml/1996/littman1996icml-generalized/). ICML, 1996.
- Michael L. Littman. [Friend-or-Foe Q-learning in General-Sum Games](https://mlanthology.org/icml/2001/littman2001icml-friend/). ICML, 2001.
- Junling Hu and Michael P. Wellman. [Nash Q-Learning for General-Sum Stochastic Games](https://jmlr.org/papers/v4/hu03a.html). *Journal of Machine Learning Research*, 4:1039–1069, 2003.
- Amy Greenwald and Keith Hall. [Correlated-Q Learning](https://mlanthology.org/icml/2003/greenwald2003icml-correlated/). ICML, 2003.
- Amy Greenwald, Keith Hall and Martin Zinkevich. [Correlated Q-Learning](https://cs.brown.edu/research/pubs/techreports/reports/CS-05-08.html). Extended version (Brown University technical report CS-05-08, 2005).

## License

By [nbro](https://github.com/nbro).

- Code: MIT (see [`LICENSE`](LICENSE)).
- Notes (`notes/`): [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (see [`notes/LICENSE`](notes/LICENSE)).
