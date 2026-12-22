"""Drawing the soccer pitch with matplotlib."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from minimax_q_learning.soccer_env import Coord, Player, SoccerEnv, State

PITCH_COLOR = "green"
PLAYER_COLORS = {"A": "red", "B": "blue"}
# Light versions of the players' colours, for the goal that each one defends
# (where the other one scores).
GOAL_COLORS = {"A": "#f4cccc", "B": "#cfe2f3"}


def _draw_square(ax: Axes, row: int, col: int, color: str) -> None:
    """Draw the square (row, col): its top-left corner is at (x, y) = (col, row)
    (the y-axis is inverted in draw(), so that row 0 is at the top).
    """
    ax.add_patch(
        mpatches.Rectangle((col, row), 1, 1, facecolor=color, edgecolor="white", linewidth=1.5)
    )


def create_figure() -> tuple[Figure, Axes]:
    """Return a new figure (window) for drawing the board."""
    fig, ax = plt.subplots(1)
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("Soccer (Littman, 1994)")
    return fig, ax


def fit_letters(ax: Axes, letters: list[Text]) -> None:
    """Scale the letters with the squares, so that they always fit in them,
    also when the window is resized: the font size (in points) is half the
    size of a square.
    """
    # The width of one square in pixels (from x = 0 to x = 1, after the
    # equal aspect ratio is applied), converted to points (72 per inch).
    ax.apply_aspect()
    x0, _ = ax.transData.transform((0, 0))
    x1, _ = ax.transData.transform((1, 0))
    square_points = abs(x1 - x0) * 72 / ax.figure.dpi
    for letter in letters:
        letter.set_fontsize(max(square_points / 2, 1))


def compute_title_fontsize(fig: Figure) -> float:
    """Return a font size (in points) for a title of a few short lines, so that it
    fits in the window, also when the window is resized: it scales with the
    window (about 30 lines high and 40 characters wide; 11.5 points for the
    default window).
    """
    width, height = fig.get_size_inches() * 72
    return max(min(height / 30, width / 40), 1)


def draw(ax: Axes, env: SoccerEnv, state: State | None = None) -> list[Text]:
    """Draw state (by default, the current state of env) on ax (after clearing
    it), e.g. also info["final_state"] of a goal (see SoccerEnv.step()), in
    which the ball is in a goal square:

    - the pitch,
    - the players (coloured squares with their letter),
    - the ball (white circle),
    - the goal squares, which are just outside the pitch (see
      SoccerEnv.get_goal_coords()). The goal squares are not part of the
      states: a player that moves into one of them with the ball scores and
      the board is reset.

    Differences from Figure 2 of Littman (1994), which shows white squares,
    the letters A and B, a circle around the letter of the player with the
    ball, and the goals as narrow boxes outside the grid:

    - the pitch is green and the players' squares are red (A) and blue (B);
    - the ball is a white disc in the square of the player that has it;
    - the goals are drawn as the goal squares that the code uses
      (SoccerEnv.get_goal_coords()), in a light version of the colour
      of the player that defends it.

    Returns:
        The letters (see fit_letters()).
    """
    ax.clear()

    for row in range(env.num_rows):
        for col in range(env.num_cols):
            _draw_square(ax, row, col, PITCH_COLOR)

    # A scores in B's goal and B in A's goal.
    scorer_defender: tuple[tuple[Player, Player], ...] = (("A", "B"), ("B", "A"))
    for scorer, defender in scorer_defender:
        for row, col in SoccerEnv.get_goal_coords(scorer):
            _draw_square(ax, row, col, GOAL_COLORS[defender])

    # The ball is drawn on top of the square of the player that has it, and
    # the letters on top of everything.
    if state is None:
        state = env.board
    # The player with the ball is not in state: it is where the ball is.
    players: dict[Player, Coord] = {
        "A": state.get("A", state["ball"]),
        "B": state.get("B", state["ball"]),
    }
    for player_str, (row, col) in players.items():
        _draw_square(ax, row, col, PLAYER_COLORS[player_str])

    ball_row, ball_col = state["ball"]
    ax.add_patch(
        mpatches.Circle((ball_col + 0.5, ball_row + 0.5), radius=0.3, facecolor="white", zorder=2)
    )

    # va="center_baseline" centres the letters in the squares (and the ball);
    # with va="center" they are a bit too high, because the text box also
    # includes the space below the baseline.
    letters = [
        ax.text(
            col + 0.5,
            row + 0.5,
            player_str,
            ha="center",
            va="center_baseline",
            fontweight="bold",
            zorder=3,
        )
        for player_str, (row, col) in players.items()
    ]

    # One more column on each side, for the goal squares.
    ax.set_xlim(-1, env.num_cols + 1)
    ax.set_ylim(0, env.num_rows)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")

    fit_letters(ax, letters)
    return letters


def plot(env: SoccerEnv) -> None:
    """Plot the current state of env in a new window."""
    fig, ax = create_figure()
    letters = draw(ax, env)
    plt.tight_layout()
    fit_letters(ax, letters)
    fig.canvas.mpl_connect("resize_event", lambda _event: fit_letters(ax, letters))
    plt.show()


if __name__ == "__main__":
    # Show a start board.
    plot(SoccerEnv())
