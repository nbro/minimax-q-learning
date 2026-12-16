"""Watching a trained agent (A) play against a random agent (B)."""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import Event

from minimax_q_learning.agents import Agent, MinimaxQLearningAgent, RandomAgent
from minimax_q_learning.seeding import set_seed
from minimax_q_learning.soccer_env import SoccerEnv, State
from minimax_q_learning.visualization import (
    compute_title_fontsize,
    create_figure,
    draw,
    fit_letters,
)

logger = logging.getLogger(__name__)


def format_result(goals: dict[str, int]) -> str:
    """Return who won the game, given the goals of A and B."""
    if goals["A"] > goals["B"]:
        return "A won!"
    if goals["B"] > goals["A"]:
        return "B won!"
    return "Draw!"


def watch(
    env: SoccerEnv,
    agent: Agent,
    opponent: Agent,
    steps: int,
    delay: float,
    subtitle: str = "",
    save: str | None = None,
) -> None:
    """Show a game between agent (A) and opponent (B) for the given number of
    steps, waiting delay seconds between steps. The title shows the players'
    names and the score, the step (and, at the end, who won) and subtitle
    (e.g. the seed).

    If save is given (e.g. "game.gif"), the game is saved to that file
    instead of shown.

    Note: each step executes the moves of both players (in random order, see
    SoccerEnv.step()), and the board is drawn only after both, so there is
    one frame per step, not per move.
    """
    fig, ax = create_figure()
    goals = {"A": 0, "B": 0}

    def show_board(step: int, state: State | None = None) -> None:
        """Draw state (by default, the current state of env) with the title: the
        score, the step (and, at the last step, who won) and the subtitle.
        """
        draw(ax, env, state)

        score = f"{agent.name} (A) {goals['A']} – {goals['B']} {opponent.name} (B)"

        step_line = f"step {step}"
        if step == steps:
            result = format_result(goals)
            step_line = f"{step_line}: {result}"

        title = f"{score}\n{step_line}\n{subtitle}"
        ax.set_title(title, fontsize=compute_title_fontsize(fig))

    def update(step: int) -> None:
        """Execute one step of the game (except for frame 0) and draw the board.

        Frame 0 is the start board; frame n > 0 is the board after step n or,
        if step n scored a goal, the board at the goal (before the reset), so
        that the ball is shown in the goal.
        """
        info: dict[str, Any] = {}
        if step > 0:
            s = env.state
            _, info = env.step(agent.act(s), opponent.act(s))
            if "winner" in info:
                goals[info["winner"]] += 1
        show_board(step, info.get("final_state"))

    # The start board is drawn now, because FuncAnimation draws its first
    # frame only after the window is shown (so the window would first be
    # empty).
    show_board(0)

    def fit_to_window(_event: Event | None = None) -> None:
        """Fit the board in the window and scale the title and the letters (the
        only texts of ax) to it: now, after the start board is drawn (the
        letters were scaled to the board before it was fitted), and when the
        window is resized.
        """
        ax.title.set_fontsize(compute_title_fontsize(fig))
        fig.tight_layout()
        fit_letters(ax, list(ax.texts))

    fit_to_window()
    fig.canvas.mpl_connect("resize_event", fit_to_window)

    animation = FuncAnimation(
        fig,
        update,
        frames=steps + 1,
        init_func=lambda: None,
        interval=delay * 1000,
        repeat=False,
    )
    if save is not None:
        # fps must be an integer, so the saved delay is rounded (e.g. 0.3 s
        # becomes 1/3 s).
        animation.save(save, writer="pillow", fps=max(1, round(1 / delay)))
    else:
        plt.show()


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for watching a game."""
    parser = argparse.ArgumentParser(
        description="Watch a trained minimax Q-learning agent (A) play against a random agent (B)."
    )
    parser.add_argument("--run", required=True, help="run folder, e.g. runs/20261211-160512")
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between steps")
    parser.add_argument("--steps", type=int, default=200, help="number of steps")
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="exploration probability of the trained agent (0: follow its learned policy)",
    )
    parser.add_argument("--seed", type=int, default=None, help="default: random")
    parser.add_argument("--save", help="save the game to this file (e.g. game.gif) instead")
    parser.add_argument(
        "--subtitle", default=None, help='text below the step (default: "seed <seed>")'
    )
    return parser


def main() -> None:
    """Show (or save) a game between a trained agent and a random agent."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO)

    env = SoccerEnv()
    agent = MinimaxQLearningAgent.load(env, os.path.join(args.run, "agent.npz"))
    agent.epsilon = args.epsilon

    # Show the seed (random if none is given), so that the game can be reproduced.
    seed = set_seed(args.seed)
    logger.info("Seed: %d", seed)
    # Draw the start state again, now that the seed is set.
    env.reset()

    subtitle = args.subtitle
    if subtitle is None:
        subtitle = f"seed {seed}"

    watch(env, agent, RandomAgent(env), args.steps, args.delay, subtitle, args.save)


if __name__ == "__main__":
    main()
