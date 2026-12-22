"""The agents of Littman (1994): random, minimax Q-learning (Figure 1), Q-learning and
the hand-built policy.

References:
    Caroline Claus and Craig Boutilier. The dynamics of reinforcement
    learning in cooperative multiagent systems. AAAI, 1998.
    https://mlanthology.org/aaai/1998/claus1998aaai-dynamics

    Stefano V. Albrecht, Filippos Christianos and Lukas Schäfer. Multi-Agent
    Reinforcement Learning: Foundations and Modern Approaches. MIT Press,
    2024. https://marl-book.com

    Volodymyr Mnih et al. Playing Atari with Deep Reinforcement Learning. 2013.
    https://arxiv.org/abs/1312.5602

    Richard S. Sutton and Andrew G. Barto. Reinforcement Learning: An
    Introduction. 2nd edition. MIT Press, 2018.
    http://incompleteideas.net/book/RLbook2020.pdf
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Self

import numpy as np

from minimax_q_learning.markov_game import MarkovGame
from minimax_q_learning.minimax import solve_matrix_game

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Experience:
    """The data of a step (the state, the actions, the reward and the next state), from
    the point of view of the agent that receives it, which the agent may use to update
    itself (e.g. its value function or policy).

    In the literature, the variables of a step are often indexed by the time step t,
    e.g. s is written as s_t, a as a_t and next_s as s_{t+1}. The reward is written
    either as r_t (e.g. Mnih et al., 2013) or as r_{t+1} (e.g. Sutton and Barto, 2018).
    Here, it makes more sense to think of r as r_{t+1}: it comes with next_s, so it is
    a function of the actions a and o in the current state s.
    """

    s: int  # the state at the current step
    a: int  # the agent's action at the current step
    o: int  # the opponent's action at the current step
    r: float  # the agent's reward, received with next_s, for the actions at the current step
    next_s: int  # the state at the next step


class Agent(ABC):
    """A player of a Markov game: it chooses an action in each state."""

    # A short name of the agent (e.g. shown when watching a game).
    name: str

    def __init__(self, env: MarkovGame) -> None:
        """Store the environment, whose states and actions the agent uses."""
        self.env = env

    @abstractmethod
    def act(self, s: int) -> int:
        """Return the action of the agent in state s."""

    def update(self, e: Experience) -> None:
        """Update the agent after a step. By default, do nothing (e.g. a random agent)."""


class LearningAgent(Agent):
    """An agent that also learns from each step.

    There are 2 kinds of learners, depending on whether they learn from the
    opponent's actions (Claus and Boutilier, 1998; Albrecht, Christianos and
    Schäfer, 2024): IndependentLearner and JointActionLearner.
    """

    @abstractmethod
    def save(self, path: str) -> None:
        """Save the agent to path, so that load() can restore it."""

    @classmethod
    @abstractmethod
    def load(cls, env: MarkovGame, path: str) -> Self:
        """Load an agent saved with save() at path, for env."""


class IndependentLearner(LearningAgent):
    """A learner that ignores the opponent's actions: it learns as if it were
    alone, with the opponent as part of the environment (e.g. Q-learning).
    """

    @abstractmethod
    def learn(self, s: int, a: int, r: float, next_s: int) -> None:
        """Update the agent after a step: in state s, the agent took action a,
        got reward r and the next state is next_s.
        """

    def update(self, e: Experience) -> None:
        """Learn from the experience, ignoring the opponent's action."""
        self.learn(e.s, e.a, e.r, e.next_s)


class JointActionLearner(LearningAgent):
    """A learner that learns the values of the joint actions, i.e. of its own
    action and the opponent's (e.g. minimax Q-learning).
    """

    @abstractmethod
    def learn(self, s: int, a: int, o: int, r: float, next_s: int) -> None:
        """Update the agent after a step: in state s, the agent took action a,
        the opponent took action o, the agent got reward r and the next state
        is next_s.
        """

    def update(self, e: Experience) -> None:
        """Learn from the experience, including the opponent's action."""
        self.learn(e.s, e.a, e.o, e.r, e.next_s)


class RandomAgent(Agent):
    """An agent that chooses its actions uniformly at random."""

    name = "random"

    def act(self, s: int) -> int:
        """Return an action chosen uniformly at random (whatever the state s)."""
        return np.random.choice(self.env.actions)


class MinimaxQLearningAgent(JointActionLearner):
    """The minimax Q-learning agent of Figure 1 of Littman (1994)."""

    name = "minimax Q-learning"

    def __init__(
        self,
        env: MarkovGame,
        alpha: float = 1.0,
        decay: float = 0.9999954,
        epsilon: float = 0.2,
        gamma: float = 0.9,
    ) -> None:
        """Initialize Q, V and pi as in Figure 1 of Littman (1994), and store the
        hyperparameters.

        Args:
            env: the environment, for its numbers of states and actions.
            alpha: the initial learning rate.
            decay: the factor by which alpha is multiplied after every update.
            epsilon: the exploration probability (explor in the paper).
            gamma: the discount factor.
        """
        # Initialization.
        super().__init__(env)

        # The next 3 statements, and alpha below, are the "Initialise" part of
        # Figure 1 of 94 Littman paper.
        self.Q = np.ones(shape=(env.num_states, env.num_actions, env.num_actions))
        self.V = np.ones(shape=(env.num_states,))
        self.pi = np.full(shape=(env.num_states, env.num_actions), fill_value=1.0 / env.num_actions)

        # Learning rate; decays over time
        self.alpha = alpha

        # How the learning rate should decay.
        # "The value of decay was chosen so that the learning rate reached 0.01
        # at the end of the run" (Littman, 1994), i.e. decay ** num_steps = 0.01,
        # so decay = 0.01 ** (1 / num_steps). The default, 0.9999954, is that
        # value for num_steps = 10 ** 6. See compute_decay() in train.py for
        # the derivation.
        self.decay = decay

        # Exploration probability, epsilon (explor in the paper). Not
        # epsilon-greedy: see act().
        self.epsilon = epsilon

        # discount factor: makes scoring sooner somewhat better than scoring
        # later.
        self.gamma = gamma

        # Number of times learn() has been called (i.e. training steps).
        self.num_updates = 0

    def act(self, s: int) -> int:
        """Choose an action in state s: with probability epsilon, a random one,
        otherwise one sampled from the policy pi(s, *).

        This is the "Choose an action" part of the pseudocode of Figure 1 of 94 Littman paper.
        """
        assert 0 <= s < self.env.num_states
        if np.random.random() < self.epsilon:
            # With probability epsilon, choose an action uniformly at random
            # (exploration).
            return np.random.choice(self.env.actions)

        # Otherwise (with probability 1 - epsilon), sample an action from the
        # current minimax policy pi[s, :]. This is not greedy: pi is in
        # general a mixed (stochastic) policy.
        return np.random.choice(self.env.actions, p=self.pi[s, :])

    def learn(self, s: int, a: int, o: int, r: float | int, next_s: int) -> None:
        """Update Q, pi and V for state s after a step, and decay alpha.

        This tries to implement the "learn" part of the pseudocode in Figure 1
        of the 94 Littman paper.

        It basically has 4 steps:

        1. Update Q
        2. Use linear programming to find pi(s, *)
        3. Update V
        4. Update/decay alpha (learning rate)

        Args:
            s: current state (we encode states as integers)
            a: current action
            o: opponent action
            r: reward for moving from state s to state next_s after the agent
                takes action a and the opponent action o
            next_s: next state
        """
        assert isinstance(s, int) and isinstance(next_s, int)
        assert isinstance(r, (float, int))
        assert self.env.is_valid_action(a)
        assert self.env.is_valid_action(o)

        # Step 1.

        self.Q[s, a, o] = (1 - self.alpha) * self.Q[s, a, o] + self.alpha * (
            r + self.gamma * self.V[next_s]
        )

        # Step 2.

        pi, _ = solve_matrix_game(self.Q[s])

        self.pi[s, :] = pi

        # The sum of probabilities of the policy, for a specific state, should be 1, otherwise
        # it's not a distribution.
        # We use isclose because of round-off errors.
        assert np.isclose(np.sum(self.pi[s, :]), 1)

        # A minimax policy can legitimately give probability 0 to a valid
        # move (e.g. in rock-paper-scissors with an extra "give up" action
        # that always loses, the optimal policy puts 0 on "give up").
        # So check pi >= 0, not pi > 0. No tolerance is needed:
        # solve_matrix_game() clips the solver's round-off (e.g. -1e-15) to 0.
        assert all(self.pi[s, action] >= 0 for action in self.env.actions)

        # Step 3.

        # a_prime and o_prime are the paper's a' and o': the variables of the
        # sum and of the min (not "next" actions).
        self.V[s] = min(
            sum(self.pi[s, a_prime] * self.Q[s, a_prime, o_prime] for a_prime in self.env.actions)
            for o_prime in self.env.actions
        )

        # Step 4.

        self.alpha *= self.decay

        self.num_updates += 1

    def save(self, path: str) -> None:
        """Save the training state (Q, V, pi, the hyperparameters, including
        the current, decayed learning rate, and the number of training steps)
        to a NumPy .npz file.
        """
        np.savez(
            path,
            Q=self.Q,
            V=self.V,
            pi=self.pi,
            alpha=self.alpha,
            decay=self.decay,
            epsilon=self.epsilon,
            gamma=self.gamma,
            num_updates=self.num_updates,
        )

    @classmethod
    def load(cls, env: MarkovGame, path: str) -> Self:
        """Load an agent saved with save(). env must be an environment with the
        same number of states and actions as the one used for training.
        """
        with np.load(path) as data:
            agent = cls(
                env,
                alpha=float(data["alpha"]),
                decay=float(data["decay"]),
                epsilon=float(data["epsilon"]),
                gamma=float(data["gamma"]),
            )
            q = np.asarray(data["Q"])
            assert np.shape(q) == np.shape(agent.Q), "environment does not match"
            agent.Q = q
            agent.V = np.asarray(data["V"])
            agent.pi = np.asarray(data["pi"])
            agent.num_updates = int(data["num_updates"])
        logger.info("Loaded the agent from %s (%d training updates)", path, agent.num_updates)
        return agent


class QLearningAgent(IndependentLearner):
    """The Q-learning agent of the paper (Littman, 1994, section 6.2): like
    minimax Q-learning, but with a max in place of the minimax, and its Q-table does
    not keep the opponent's action.
    """

    name = "Q-learning"

    def __init__(
        self,
        env: MarkovGame,
        alpha: float = 1.0,
        decay: float = 0.9999954,
        epsilon: float = 0.2,
        gamma: float = 0.9,
    ) -> None:
        """Initialize Q to 1, as in minimax Q-learning (the paper's Q-learning is
        "identical" except for the max), and store the hyperparameters.

        Args:
            env: the environment, for its numbers of states and actions.
            alpha: the initial learning rate.
            decay: the factor by which alpha is multiplied after every update.
            epsilon: the exploration probability.
            gamma: the discount factor.
        """
        super().__init__(env)

        self.Q = np.ones(shape=(env.num_states, env.num_actions))

        self.alpha = alpha  # learning rate
        self.decay = decay  # factor by which alpha is multiplied after every update
        self.epsilon = epsilon  # exploration probability
        self.gamma = gamma  # discount factor

        # Number of times learn() has been called (i.e. training steps).
        self.num_updates = 0

    def act(self, s: int) -> int:
        """Choose an action in state s: with probability epsilon, a random one,
        otherwise a greedy one (ties broken at random).
        """
        assert 0 <= s < self.env.num_states

        if np.random.random() < self.epsilon:
            return int(np.random.choice(self.env.actions))

        # All the actions with the highest value: np.argmax() would always
        # return the first one, e.g. always the same action while Q is all 1s.
        best_actions = np.flatnonzero(self.Q[s] == self.Q[s].max())

        return int(np.random.choice(best_actions))

    def learn(self, s: int, a: int, r: float, next_s: int) -> None:
        """Update Q[s, a] after a step, and decay alpha.

        This is the same update as minimax Q-learning's, with max Q[next_s] in
        place of V[next_s].
        """
        target = r + self.gamma * self.Q[next_s].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

        self.alpha *= self.decay

        self.num_updates += 1

    def save(self, path: str) -> None:
        """Save the training state (Q, the hyperparameters, including the current,
        decayed learning rate, and the number of training steps) to a NumPy .npz
        file.
        """
        np.savez(
            path,
            Q=self.Q,
            alpha=self.alpha,
            decay=self.decay,
            epsilon=self.epsilon,
            gamma=self.gamma,
            num_updates=self.num_updates,
        )

    @classmethod
    def load(cls, env: MarkovGame, path: str) -> Self:
        """Load an agent saved with save(). env must be an environment with the
        same number of states and actions as the one used for training.
        """
        with np.load(path) as data:
            agent = cls(
                env,
                alpha=float(data["alpha"]),
                decay=float(data["decay"]),
                epsilon=float(data["epsilon"]),
                gamma=float(data["gamma"]),
            )
            q = np.asarray(data["Q"])
            assert np.shape(q) == np.shape(agent.Q), "environment does not match"
            agent.Q = q
            agent.num_updates = int(data["num_updates"])
        logger.info("Loaded the agent from %s (%d training updates)", path, agent.num_updates)
        return agent


class HandBuiltAgent(Agent):
    """The hand-built policy of the paper (Littman, 1994, section 6.2):
    deterministic, with "simple rules for scoring and blocking" in soccer.

    TODO: decide the rules and implement act().
    """

    name = "hand-built"

    def act(self, s: int) -> int:
        raise NotImplementedError
