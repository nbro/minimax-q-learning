"""The contract of the games: two-player zero-sum Markov games (Littman, 1994)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MarkovGame(ABC):
    """A two-player zero-sum Markov game in which the players move at the same
    time (Littman, 1994, section 2).

    Why a contract: the agents and the training only use what is here, so
    they work with any game, e.g. soccer or rock-paper-scissors (a matrix
    game, i.e. a Markov game with a single state).

    There is a single reward, from A's point of view: A maximizes it and B
    minimizes it. Both players have the same actions.
    """

    @property
    @abstractmethod
    def num_states(self) -> int:
        """The number of states; states are indices from 0 to num_states - 1."""

    @property
    @abstractmethod
    def actions(self) -> list[int]:
        """The actions of each player."""

    @property
    @abstractmethod
    def num_actions(self) -> int:
        """The number of actions of each player."""

    @abstractmethod
    def is_valid_action(self, action: int) -> bool:
        """Return whether action is one of the actions."""

    @property
    @abstractmethod
    def state(self) -> int:
        """The index of the current state."""

    @abstractmethod
    def reset(self) -> None:
        """Set the state to a start state."""

    @abstractmethod
    def step(self, a: int, o: int) -> tuple[float, dict[str, Any]]:
        """Execute action a of A and action o of B.

        Returns:
            (reward, info): the reward, from A's point of view, and a dict with
            information about the step.
        """
