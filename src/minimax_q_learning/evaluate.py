"""Evaluating a trained agent (A) against a random agent (B), as in Section 6 of
Littman (1994).
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np

from minimax_q_learning.agents import Agent, MinimaxQLearningAgent, RandomAgent
from minimax_q_learning.seeding import set_seed
from minimax_q_learning.soccer_env import SoccerEnv

logger = logging.getLogger(__name__)


def evaluate(
    env: SoccerEnv,
    agent: Agent,
    opponent: Agent,
    num_steps: int = 10**5,
    draw_prob: float = 0.1,
    seed: int = 0,
) -> dict[str, int]:
    """Play agent (A) against opponent (B) and count the games' results.

    In evaluation, the paper ends each game in a draw with probability 0.1 after
    every step (choice 9 of the README: only after a step without a goal), so
    that games can't last forever. A draw resets the board, like a goal.

    Args:
        env: The soccer game.
        agent: The evaluated agent, which plays A.
        opponent: The agent that plays B.
        num_steps: The number of steps to play.
        draw_prob: The probability of a draw after a step without a goal.
        seed: The seed of np.random, to reproduce the evaluation.

    Returns:
        The number of wins (A scores), losses (B scores) and draws, as
        {"wins": ..., "losses": ..., "draws": ...}.
    """
    set_seed(seed)
    env.reset()
    results = {"wins": 0, "losses": 0, "draws": 0}

    for _ in range(num_steps):
        s = env.state
        _, info = env.step(agent.act(s), opponent.act(s))

        if "winner" in info:
            results["wins" if info["winner"] == "A" else "losses"] += 1
        elif np.random.random() < draw_prob:
            results["draws"] += 1
            env.reset()

    return results


def average_evaluations(
    env: SoccerEnv,
    agent: Agent,
    opponent: Agent,
    num_steps: int = 10**5,
    num_evaluations: int = 3,
) -> tuple[list[dict[str, int]], dict[str, float]]:
    """Evaluate num_evaluations times and average the results.

    "All evaluations were repeated three times and averaged" (Littman, 1994).
    Evaluation i uses seed i, so that the evaluations differ and can be
    reproduced.

    The paper doesn't say what "games" and "% won" count (choice 11 of the
    README); we use games = wins + losses and % won = wins / games, and report the
    draws too.

    Args:
        env: The soccer game.
        agent: The evaluated agent, which plays A.
        opponent: The agent that plays B.
        num_steps: The number of steps of each evaluation.
        num_evaluations: The number of evaluations to average.

    Returns:
        The results of each evaluation, and the average wins, losses, draws and
        games, and the % won.
    """
    evaluations = []
    totals = {"wins": 0, "losses": 0, "draws": 0}
    for seed in range(num_evaluations):
        results = evaluate(env, agent, opponent, num_steps, seed=seed)
        logger.info("Evaluation %d/%d: %s", seed + 1, num_evaluations, results)
        evaluations.append(results)
        for key, value in results.items():
            totals[key] += value

    average = {key: value / num_evaluations for key, value in totals.items()}
    games = average["wins"] + average["losses"]
    average["games"] = games
    average["% won"] = 100 * average["wins"] / games if games > 0 else 0.0
    return evaluations, average


def save_evaluation(
    run_dir: str,
    num_steps: int,
    num_evaluations: int,
    evaluations: list[dict[str, int]],
    average: dict[str, float],
) -> str:
    """Save the evaluation of a run to run_dir/evaluation.json, next to
    params.json and summary.json.

    Evaluating the run again overwrites the file; with the same arguments, the
    results are the same (the seeds are fixed).

    Args:
        run_dir: The run's folder.
        num_steps: The number of steps of each evaluation.
        num_evaluations: The number of evaluations.
        evaluations: The results of each evaluation.
        average: The average results.

    Returns:
        The path of the file.
    """
    path = os.path.join(run_dir, "evaluation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_steps": num_steps,
                "num_evaluations": num_evaluations,
                "evaluations": evaluations,
                "average": average,
            },
            f,
            indent=4,
        )
    return path


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for the evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained minimax Q-learning agent (A) against a random agent (B)."
    )
    parser.add_argument("--run", required=True, help="run folder, e.g. runs/20261211-160512")
    parser.add_argument("--num-steps", type=int, default=10**5, help="steps per evaluation")
    parser.add_argument("--num-evaluations", type=int, default=3)
    return parser


def main() -> None:
    """Evaluate a trained agent against a random agent, log the results and save
    them in the run's folder.
    """
    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args()

    env = SoccerEnv()
    agent = MinimaxQLearningAgent.load(env, os.path.join(args.run, "agent.npz"))
    # Follow the learned policy, without exploration (choice 12 of the README).
    agent.epsilon = 0.0

    logger.info("Evaluating %s against a random agent: %s", args.run, vars(args))
    evaluations, average = average_evaluations(
        env, agent, RandomAgent(env), args.num_steps, args.num_evaluations
    )
    logger.info("Average of %d evaluations: %s", args.num_evaluations, average)

    path = save_evaluation(args.run, args.num_steps, args.num_evaluations, evaluations, average)
    logger.info("Saved the evaluation to %s", path)


if __name__ == "__main__":
    main()
