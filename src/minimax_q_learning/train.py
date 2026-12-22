"""Training 2 agents (A and B) against each other (e.g. MR or MM) and saving the run."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from importlib.metadata import version
from typing import Literal, get_args

from minimax_q_learning.agents import (
    Agent,
    Experience,
    LearningAgent,
    MinimaxQLearningAgent,
    QLearningAgent,
    RandomAgent,
)
from minimax_q_learning.seeding import set_seed
from minimax_q_learning.soccer_env import SoccerEnv

logger = logging.getLogger(__name__)

# The paper trains 4 policies:
# MM: minimax Q-learning vs minimax Q-learning
# MR: minimax Q-learning vs random player
# QQ: Q-learning vs Q-learning
# QR: Q-learning vs random player
#
# Q-learning is the same as minimax Q-learning, except that
# 1. minimax was replaced with max
# 2. opponents actions were not taken into account
# Parameters were the same as for minimax Q-learning: "Parameters were set
# identically to the minimax-Q case" (Littman, 1994).

# The setups that can be trained (see above).
Setup = Literal["MR", "MM", "QR", "QQ"]

# The classes of the agents of each setup: (A, B).
SETUP_AGENTS: dict[Setup, tuple[type[Agent], type[Agent]]] = {
    "MR": (MinimaxQLearningAgent, RandomAgent),
    "MM": (MinimaxQLearningAgent, MinimaxQLearningAgent),
    "QR": (QLearningAgent, RandomAgent),
    "QQ": (QLearningAgent, QLearningAgent),
}


@dataclass
class TrainingParams:
    """The parameters of a training run (except the agents' parameters)."""

    setup: Setup = "MR"
    num_steps: int = 10**6
    # Seed of np.random, the source of all randomness (actions, exploration,
    # the order of the moves and the start states). None: a random seed is
    # drawn (a different run each time) and stored here, so that the run can
    # still be reproduced.
    seed: int | None = None


@dataclass
class AgentParams:
    """The parameters of each learning agent (the same for all of them, as in the
    paper).
    """

    epsilon: float = 0.2
    alpha: float = 1.0
    # None: computed from num_steps (see compute_decay()).
    decay: float | None = None
    gamma: float = 0.9


def compute_decay(num_steps: int) -> float:
    """Return the decay of the learning rate for a run of num_steps steps.

    "The value of decay was chosen so that the learning rate reached 0.01 at the
    end of the run" (Littman, 1994).

    The learning rate starts at alpha (1.0 in the paper) and, after every step,
    it is multiplied by decay (see MinimaxQLearningAgent.learn()), so after
    num_steps steps it is

      alpha * decay ** num_steps

    With alpha = 1, we want decay ** num_steps = 0.01. Taking the num_steps-th
    root of both sides gives

      decay = 0.01 ** (1 / num_steps)

    E.g. for num_steps = 10 ** 6, decay = 0.9999954 (the value in the paper).
    If alpha != 1, the final learning rate is alpha * 0.01.
    """
    return 0.01 ** (1 / num_steps)


def resolve_decay(agent_params: AgentParams, num_steps: int) -> AgentParams:
    """Return agent_params, with decay set to compute_decay(num_steps) if it is None.

    The decay that is actually used is stored, so that params.json has it.
    """
    if agent_params.decay is not None:
        return agent_params

    decay = compute_decay(num_steps)

    return replace(agent_params, decay=decay)


def make_agent(cls: type[Agent], env: SoccerEnv, agent_params: AgentParams) -> Agent:
    """Return an agent of class cls for env; only learning agents get the parameters."""
    if not issubclass(cls, LearningAgent):
        return cls(env)

    kwargs = asdict(agent_params)

    return cls(env, **kwargs)


def make_agents(env: SoccerEnv, setup: Setup, agent_params: AgentParams) -> tuple[Agent, Agent]:
    """Return the agents (A, B) of setup."""
    cls_a, cls_b = SETUP_AGENTS[setup]

    agent = make_agent(cls_a, env, agent_params)
    opponent = make_agent(cls_b, env, agent_params)

    return agent, opponent


def get_learning_rates(agent: Agent, opponent: Agent) -> dict[str, float]:
    """Return the current learning rate of A and B, if they have one."""
    # TODO: this couples train.py to the concrete agent classes only for logging
    # (each new learner has to be added here). Decide whether to keep it.
    players = {"A": agent, "B": opponent}

    return {
        key: p.alpha
        for key, p in players.items()
        if isinstance(p, (MinimaxQLearningAgent, QLearningAgent))
    }


def get_system_info() -> dict[str, object]:
    """Return information about the system that may affect the training time: the
    OS, the number of logical CPUs and the versions of Python and of the libraries.

    It does not affect the results, so it is saved apart from the parameters.
    """
    return {
        # Without the build number (e.g. "Windows 11"), which says which patches
        # are installed: it is not needed to compare training times.
        "os": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count(),
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "numpy": version("numpy"),
        "scipy": version("scipy"),
    }


def estimate_times(start: float, step: int, num_steps: int) -> tuple[float, float]:
    """Return the seconds elapsed since start and an estimate of the seconds left.

    The estimate assumes that the remaining steps take as long as the previous
    ones (each step solves one LP, so their cost is about the same).

    Args:
        start: The time.perf_counter() at the start of training.
        step: The number of steps done.
        num_steps: The total number of steps.

    Returns:
        The elapsed and the remaining seconds.
    """
    elapsed = time.perf_counter() - start

    return elapsed, elapsed / step * (num_steps - step)


def log_progress(
    step: int, num_steps: int, goals: dict[str, int], agent: Agent, opponent: Agent, start: float
) -> None:
    """Log the progress of training after step steps."""
    learning_rates = get_learning_rates(agent, opponent)
    alphas = ", ".join(f"{key} = {alpha:.4f}" for key, alpha in learning_rates.items())
    elapsed, remaining = estimate_times(start, step, num_steps)
    percent = 100 * step / num_steps

    logger.info(
        "Step %d/%d (%.0f%%): goals A = %d, B = %d, alpha: %s, %.0f s (%.0f s left)",
        step,
        num_steps,
        percent,
        goals["A"],
        goals["B"],
        alphas,
        elapsed,
        remaining,
    )


def train(  # pylint: disable=too-many-locals
    env: SoccerEnv,
    agent: Agent,
    opponent: Agent,
    training_params: TrainingParams,
    log_every: int | None = None,
) -> dict[str, int]:
    """Train agent (A) and opponent (B) against each other, with the parameters in
    training_params, and log the progress every log_every steps (by default, every 10% of
    the run).

    Returns:
        The number of goals scored by A and by B during training, as
        {"A": ..., "B": ...}.
    """
    # Store the seed (random if none is given) in training_params, so that the saved
    # parameters can reproduce the run.
    training_params.seed = set_seed(training_params.seed)

    # Draw the start state again, now that the seed is set.
    env.reset()

    logger.info(
        "Training %s (A) against %s (B): %s", agent.name, opponent.name, asdict(training_params)
    )

    s = env.state

    goals = {"A": 0, "B": 0}

    # By default, log the progress every 10% of the run (at least every step for
    # short runs).
    if log_every is None:
        log_every = max(1, training_params.num_steps // 10)

    start = time.perf_counter()

    for step in range(1, training_params.num_steps + 1):
        a = agent.act(s)
        o = opponent.act(s)

        r, info = env.step(a, o)

        # After a goal, env.step() has already reset the board, so next_s is a
        # start state: the game is episodic, but the learning doesn't treat it in
        # episodes, since there is no terminal state (choice 2 of the README).
        next_s = env.state

        agent_experience = Experience(s, a, o, r, next_s)
        agent.update(agent_experience)

        # B's experience is A's with the roles swapped: its own action is o, its
        # opponent's is a, and its reward is -r (the env gives the reward from A's
        # point of view, and the game is zero-sum).
        opponent_experience = Experience(s, o, a, -r, next_s)
        opponent.update(opponent_experience)

        # Count the goals with info, not with the reward, so that this does not
        # depend on the reward values.
        if "winner" in info:
            goals[info["winner"]] += 1

        s = next_s

        if step % log_every == 0:
            log_progress(step, training_params.num_steps, goals, agent, opponent, start)

    return goals


def save_run(
    agent: Agent,
    opponent: Agent,
    training_params: TrainingParams,
    agent_params: AgentParams,
    summary: dict[str, object],
    system_info: dict[str, object],
    runs_dir: str = "runs",
) -> str:
    """Save a training run to its own folder, runs_dir/<timestamp>/ (the
    timestamp avoids overwriting earlier runs), with these files:

    - params.json: the training and agents' parameters, to reproduce the run.
    - summary.json: the results of the run.
    - system.json: system_info, the system that ran it (e.g. to compare training
      times).
    - agent.npz: the trained agent (A), if it learns (Q, V, pi, the current
      hyperparameters and num_updates), to use it or to continue training. Load
      it with its class's load(env, path), e.g. MinimaxQLearningAgent.load().
    - opponent.npz: the trained opponent (B), if it learns (e.g. in MM), like
      agent.npz.

    Returns:
        The path of the run's folder.
    """
    run_dir = os.path.join(runs_dir, datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir)

    params = {"training_params": asdict(training_params), "agent_params": asdict(agent_params)}

    with open(os.path.join(run_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=4)

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    with open(os.path.join(run_dir, "system.json"), "w", encoding="utf-8") as f:
        json.dump(system_info, f, indent=4)

    if isinstance(agent, LearningAgent):
        agent.save(os.path.join(run_dir, "agent.npz"))

    if isinstance(opponent, LearningAgent):
        opponent.save(os.path.join(run_dir, "opponent.npz"))

    return run_dir


def load_agent(env: SoccerEnv, run_dir: str) -> MinimaxQLearningAgent | QLearningAgent:
    """Load the trained agent (A) of the run in run_dir, with the class of the run's
    setup (see SETUP_AGENTS), as stored in its params.json.
    """
    with open(os.path.join(run_dir, "params.json"), encoding="utf-8") as f:
        params = json.load(f)

    setup = params["training_params"]["setup"]
    cls, _ = SETUP_AGENTS[setup]
    assert issubclass(cls, (MinimaxQLearningAgent, QLearningAgent))

    path = os.path.join(run_dir, "agent.npz")

    return cls.load(env, path)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for the training and agents' parameters; the
    defaults are the paper's (the defaults of TrainingParams and AgentParams).
    """
    training_defaults = TrainingParams()
    agent_defaults = AgentParams()

    parser = argparse.ArgumentParser(
        description="Train 2 agents (A and B) against each other and save the run."
    )

    parser.add_argument("--setup", choices=get_args(Setup), default=training_defaults.setup)
    parser.add_argument("--num-steps", type=int, default=training_defaults.num_steps)
    parser.add_argument("--epsilon", type=float, default=agent_defaults.epsilon)
    parser.add_argument("--alpha", type=float, default=agent_defaults.alpha)
    parser.add_argument(
        "--decay", type=float, default=agent_defaults.decay, help="default: computed from num_steps"
    )
    parser.add_argument("--gamma", type=float, default=agent_defaults.gamma)
    parser.add_argument("--seed", type=int, default=training_defaults.seed, help="default: random")
    parser.add_argument(
        "--log-every", type=int, default=None, help="steps between progress logs (default: 10%%)"
    )

    return parser


def parse_args() -> tuple[TrainingParams, AgentParams, int | None]:
    """Return the training parameters, the agents' parameters and log_every from the
    command line.

    log_every is not a parameter of the run (it does not change the results), so it
    is not saved in params.json.
    """
    args = build_parser().parse_args()

    training_params = TrainingParams(setup=args.setup, num_steps=args.num_steps, seed=args.seed)
    agent_params = AgentParams(
        epsilon=args.epsilon, alpha=args.alpha, decay=args.decay, gamma=args.gamma
    )

    return training_params, agent_params, args.log_every


def make_summary(
    agent: Agent, opponent: Agent, goals: dict[str, int], training_seconds: float
) -> dict[str, object]:
    """Return the summary of a run: its duration, the goals and, for each learning
    agent, its number of updates and final learning rate.
    """
    # TODO: same coupling as in get_learning_rates().
    players = {"A": agent, "B": opponent}

    learners = {
        key: {"num_updates": p.num_updates, "final_alpha": p.alpha}
        for key, p in players.items()
        if isinstance(p, (MinimaxQLearningAgent, QLearningAgent))
    }

    return {
        "training_seconds": round(training_seconds, 1),
        "goals": goals,
        "learners": learners,
    }


def main() -> None:
    """Train the agents of the setup from the command line, and save the run."""
    logging.basicConfig(level=logging.INFO)

    training_params, agent_params, log_every = parse_args()
    agent_params = resolve_decay(agent_params, training_params.num_steps)

    env = SoccerEnv()

    agent, opponent = make_agents(env, training_params.setup, agent_params)

    start = time.perf_counter()
    goals = train(env, agent, opponent, training_params, log_every)
    training_seconds = time.perf_counter() - start

    summary = make_summary(agent, opponent, goals, training_seconds)

    logger.info("Training summary: %s", summary)

    system_info = get_system_info()

    run_dir = save_run(agent, opponent, training_params, agent_params, summary, system_info)

    logger.info("Saved the run to %s", run_dir)


if __name__ == "__main__":
    main()
