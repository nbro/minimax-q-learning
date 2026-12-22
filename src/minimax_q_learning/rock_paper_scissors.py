"""Rock-paper-scissors as a Markov game."""

from __future__ import annotations

from typing import Any

from minimax_q_learning.markov_game import MarkovGame


class RockPaperScissors(MarkovGame):
    """Rock-paper-scissors as a Markov game with a single state: the matrix
    game is played again at every step.

    TODO: implement (the payoff matrix is in Section 4.2 of the notes).
    """

    @property
    def num_states(self) -> int:
        raise NotImplementedError

    @property
    def actions(self) -> list[int]:
        raise NotImplementedError

    @property
    def num_actions(self) -> int:
        raise NotImplementedError

    def is_valid_action(self, action: int) -> bool:
        raise NotImplementedError

    @property
    def state(self) -> int:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def step(self, a: int, o: int) -> tuple[float, dict[str, Any]]:
        raise NotImplementedError
