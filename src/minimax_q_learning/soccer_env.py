"""The soccer game of Section 6.1 of Littman (1994)."""

from __future__ import annotations

import itertools
import json
from typing import Any, Literal, Required, TypedDict

import numpy as np

from minimax_q_learning.markov_game import MarkovGame

# A (row, column) square of the pitch.
Coord = tuple[int, int]

# A player.
Player = Literal["A", "B"]


class State(TypedDict, total=False):
    """A state: the ball's square and the square of the player without the
    ball, e.g. {"ball": (1, 3), "B": (2, 1)}. So "ball" is always there, and
    exactly one of "A" and "B".
    """

    ball: Required[Coord]
    A: Coord
    B: Coord


# TODO: consider implementing the PettingZoo Parallel API.
class SoccerEnv(MarkovGame):
    """The grid contains A, B and a ball in any of the squares.
    The ball is always with either A or B.
    The possession of the ball is given to A or B at random at the
    beginning.

    On each turn of the environment, both agents/players can select one
    action. The two moves/actions are executed in random order.

    The objective of agent A is to bring the ball to the left side,
    while the objective of agent B is to bring the ball the right side.
    When that happens, we have a goal, which is worth 1 reward/point.

    When a player takes an action and that action leads to the position
    of the other player, then that action has no effect, and the ball
    is given to the other player.

    So, a good defensive maneuver is to stand where the other player
    wants to go in order to steal the ball.

    For the offensive player to do better than breaking even against an
    unknown defender, he must use a probabilistic policy.
    """

    def __init__(self) -> None:
        """Create the pitch (num_rows x num_cols squares), the actions, the
        current state (a start state) and the index of every state (see
        _build_state_indices()).
        """
        self.num_rows = 4
        self.num_cols = 5

        self.action_names = {
            0: "N",  # north
            1: "S",  # south
            2: "E",  # east/right
            3: "W",  # west/left
            4: "stand",  # don't move
        }

        self.board = self._get_start_state()  # Current state of the environment
        self._state_indices = self._build_state_indices()

    @property
    def actions(self) -> list[int]:
        """The actions (0 to 4: N, S, E, W, stand)."""
        return list(self.action_names.keys())

    @property
    def num_actions(self) -> int:
        """The number of actions (5)."""
        return len(self.action_names)

    def _build_state_indices(self) -> dict[str, int]:
        """Map each state, as a JSON string (see get_state_index()), to its index.

        Why a JSON string: a state is a dict, which cannot be a dict key; with
        sorted keys, the same state always gives the same string.
        """
        indices = list(itertools.product(list(range(self.num_rows)), list(range(self.num_cols))))
        d = {}
        k = 0
        # i is the square of the ball (and of the player that has it) and j the
        # square of the other player; e.g. {"ball": i, "A": j} means that B has
        # the ball.
        for i in indices:
            for j in indices:
                if i != j:
                    state = {"ball": i, "A": j}
                    d[json.dumps(state, sort_keys=True)] = k
                    k += 1
                    state = {"ball": i, "B": j}
                    d[json.dumps(state, sort_keys=True)] = k
                    k += 1
        assert len(d) == self.num_states
        return d

    def get_state_index(self, state: State) -> int:
        """Return the index of state, from 0 to num_states - 1."""
        assert self.is_valid_state(state)
        return self._state_indices[json.dumps(state, sort_keys=True)]

    @property
    def num_states(self) -> int:
        """A state is: where the ball is (the player holding it stands there too),
        where the other player stands, and which player holds the ball.

        - The ball can be on any of the num_rows * num_cols = 20 squares.
        - The other player can be on any of the remaining
          num_rows * num_cols - 1 = 19 squares.
        - Either A or B holds the ball: 2 options.

        So there are 20 * 19 * 2 = 760 states.

        (Equivalently: A on any of 20 squares, B on any of the other 19, and
        2 options for who has the ball.)
        """
        return (self.num_rows * self.num_cols) * (self.num_rows * self.num_cols - 1) * 2

    @property
    def state(self) -> int:
        """The index of the current state (see get_state_index())."""
        return self.get_state_index(self.board)

    def reset(self) -> None:
        """Set the state to a start state."""
        self.board = self._get_start_state()

    @property
    def player_coord(self) -> Coord:  # A
        """A's square, also when A has the ball (then it is the ball's square)."""
        assert self.is_valid_state(self.board)
        if self.has_ball("A"):
            return self.board["ball"]
        return self.board["A"]  # pyright: ignore[reportTypedDictNotRequiredAccess]

    @property
    def opponent_coord(self) -> Coord:  # B
        """B's square, also when B has the ball (then it is the ball's square)."""
        assert self.is_valid_state(self.board)
        if self.has_ball("B"):
            return self.board["ball"]
        return self.board["B"]  # pyright: ignore[reportTypedDictNotRequiredAccess]

    @property
    def ball_coord(self) -> Coord:
        """The ball's square (also the square of the player that has it)."""
        assert self.is_valid_state(self.board)
        return self.board["ball"]

    def has_ball(self, player_str: Player) -> bool:
        """Return whether player_str (A or B) has the ball: the player with the ball is
        not in the state (it is where the ball is).
        """
        assert self.is_valid_state(self.board)
        return player_str not in self.board

    def _get_start_state(self) -> State:
        """Return a start state, with the ball given to A or B at random.

        Coordinates of A, B and the ball.

        Initially (assuming indexing starts at 0):

        - A is at row 1 and column 3.
        - B is at row 2 and column 1.
        - The ball is given to A or B at random (Littman, 1994); this should
          always correspond to the position of A or B.
        """
        # Choose at random who has the ball.
        if np.random.choice([0, 1]) == 0:
            # A has the ball: the ball is on A's square, and B is stored.
            return {"ball": (1, 3), "B": (2, 1)}
        # B has the ball: the ball is on B's square, and A is stored.
        return {"ball": (2, 1), "A": (1, 3)}

    def _is_valid_coord(self, coord: Coord) -> bool:
        """Return whether coord is a square of the pitch (the goal squares are not)."""
        assert isinstance(coord, tuple) and len(coord) == 2
        return 0 <= coord[0] < self.num_rows and 0 <= coord[1] < self.num_cols

    def is_valid_state(self, state: State) -> bool:
        """Return whether state is a valid state of the game."""
        # A state has exactly 2 entries: the ball and the player without it.
        if len(state) != 2:
            return False

        # The ball must be in the state.
        if "ball" not in state:
            return False

        coords = list(state.values())

        # The objects should not be in the same position.
        if coords[0] == coords[1]:
            return False

        if not ("A" in state or "B" in state):
            return False

        for coord in coords:
            assert isinstance(coord, tuple) and len(coord) == 2
            if not self._is_valid_coord(coord):
                return False

        return True

    def _get_new_coord(self, coord: Coord, a: int) -> Coord:
        """Return the square after moving from coord with action a, without checking the
        pitch: it can be off the pitch or a goal square.

        Why no check: the caller decides, because a move into a goal square with
        the ball is a goal, while any other move off the pitch has no effect.
        """
        if self.action_names[a] == "N":
            new_coord = (coord[0] - 1, coord[1])
        elif self.action_names[a] == "S":
            new_coord = (coord[0] + 1, coord[1])
        elif self.action_names[a] == "E":
            new_coord = (coord[0], coord[1] + 1)
        elif self.action_names[a] == "W":
            new_coord = (coord[0], coord[1] - 1)
        else:
            new_coord = coord
        return new_coord

    @staticmethod
    def get_goal_coords(player_str: Player) -> list[Coord]:
        """Return the goal in which player_str scores: A scores in the left goal, B in
        the right goal (Littman, 1994, section 6.1).
        """
        # Each goal is the 2 middle rows (1 and 2) in the column just outside
        # the pitch: column -1 (left of column 0) or column 5 (right of column
        # 4, the last one).
        if player_str == "A":
            return [(1, -1), (2, -1)]
        return [(1, 5), (2, 5)]

    def _move(
        self,
        mover_coord: Coord,
        action: int,
        other_coord: Coord,
        mover_str: Player,
        other_str: Player,
    ) -> tuple[int, dict[str, Any]]:
        """Execute the move of one player, the "mover" (A or B, given by
        mover_str); "other" is the other player.

        Why one method for both players: the rules are the same for A and B, so
        step() calls it, through _move_player() and _move_opponent(), for each.

        Returns:
            (reward, info):

            - reward: the reward of this move, from A's point of view.
            - info: a dict with information about the move, like the info dict
              returned by step() in Gymnasium/PettingZoo:
                - if this move scored a goal (which ends the round):
                  {"winner": mover_str, "final_state": the state at the goal,
                  before the reset, with the mover in its last square and the ball
                  in the goal square (not a valid state; e.g. to draw the goal)};
                - {} otherwise.
        """

        new_mover_coord = self._get_new_coord(mover_coord, action)

        # TODO: the paper doesn't say what happens when the ball carrier steps
        #  into the goal it defends (an own goal). Here it has no effect, like
        #  any other move off the pitch (see the last branch below). Also try
        #  counting it as a goal for the opponent, behind a constructor flag,
        #  and compare.
        if new_mover_coord in SoccerEnv.get_goal_coords(mover_str) and self.has_ball(mover_str):
            # If a player makes a goal, then the environment is reset.
            # final_state: the mover had the ball, so it is not in the state;
            # add it at its square, and put the ball in the goal square.
            final_state = {**self.board, mover_str: mover_coord, "ball": new_mover_coord}
            self.reset()

            # A goal is worth one point. There is a single reward, which A
            # maximizes and B minimizes, so A scoring is +1 and B scoring is -1.
            return (1 if mover_str == "A" else -1), {
                "winner": mover_str,
                "final_state": final_state,
            }

        if new_mover_coord == other_coord and self.has_ball(mover_str):
            # If the player tries to move into the opponent's position,
            # the ball possession is given to the opponent, if the player
            # has the ball, and the player stays in the same position.
            assert self.board["ball"] != other_coord

            # Player stays in the same position. It loses the ball, so it must
            # now be in the state (before, it was represented by the ball).
            self.board[mover_str] = self.ball_coord

            # Remove the opponent from the state, because it will be
            # represented by the ball.
            self.board.pop(other_str)

            # Set the ball position to the opponent coordinates, i.e.
            # give the ball to the opponent.
            self.board["ball"] = other_coord

            assert self.is_valid_state(self.board)
        elif new_mover_coord == other_coord and not self.has_ball(mover_str):
            # If the player without the ball tries to move into the opponent's
            # position, the action has no effect.
            pass

        elif self._is_valid_coord(new_mover_coord):
            assert new_mover_coord != other_coord

            # If the player has the ball, the new position of the ball
            # is the new position of the player, else just update the position
            # of the player
            if self.has_ball(mover_str):
                self.board["ball"] = new_mover_coord
            else:
                self.board[mover_str] = new_mover_coord

            assert self.is_valid_state(self.board)
        else:
            # If the agent tried to go out of the pitch, the action has no
            # effect
            assert not self._is_valid_coord(new_mover_coord)

        assert self.is_valid_state(self.board)
        return 0, {}

    def _move_player(self, a: int) -> tuple[int, dict[str, Any]]:
        """Execute action a of the player (A)."""
        return self._move(self.player_coord, a, self.opponent_coord, "A", "B")

    def _move_opponent(self, o: int) -> tuple[int, dict[str, Any]]:
        """Execute action o of the opponent (B)."""
        return self._move(self.opponent_coord, o, self.player_coord, "B", "A")

    def step(self, a: int, o: int) -> tuple[int, dict[str, Any]]:
        """Execute the moves of both players, in random order (Littman, 1994,
        section 6.1).

        A goal ends the step: the board has been reset, so the other player's
        move is not executed.

        Args:
            a: the action of A.
            o: the action of B.

        Returns:
            (reward, info), as returned by _move() for the move that
            scored a goal (if any):

            - reward: from A's point of view.
            - info: {"winner": "A" or "B", "final_state": ...} if a goal ended the
              round, {} otherwise.
        """
        assert self.is_valid_state(self.board)
        assert self.is_valid_action(a) and self.is_valid_action(o)

        # So '"winner" not in info' means "the first move did not score, so
        # execute the second one".
        if np.random.random() < 0.5:
            # A moves first, then B
            r, info = self._move_player(a)
            if "winner" not in info:
                r, info = self._move_opponent(o)
        else:
            # B moves first, then A
            r, info = self._move_opponent(o)
            if "winner" not in info:
                r, info = self._move_player(a)

        assert self.is_valid_state(self.board)
        return r, info

    def is_valid_action(self, action: int) -> bool:
        """Return whether action is one of the actions."""
        return action in self.actions
