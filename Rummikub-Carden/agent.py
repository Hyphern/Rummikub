"""Agent definitions for Rummikub ML training.

Provides base agent class and several example agents.
"""

import numpy as np
import random
from typing import Dict, List, Optional, Tuple, Any, TYPE_CHECKING
from abc import ABC, abstractmethod


class RummikubAgent(ABC):
    """Base class for Rummikub agents."""

    def __init__(self, name: str = "Agent"):
        self.name = name
        self.stats = {
            "games_played": 0,
            "wins": 0,
            "total_reward": 0.0,
            "moves_made": 0,
        }

    @abstractmethod
    def select_actions(
        self, observation: Dict[str, np.ndarray], valid_actions: np.ndarray
    ) -> List[int]:
        """Select actions for the current turn.

        Args:
            observation: Current game state
            valid_actions: Binary mask of valid actions

        Returns:
            List of action indices to execute this turn.
            Action 0 (END_TURN) or drawing ends the turn early.
        """
        pass

    def reset(self):
        """Reset agent state for a new game."""
        pass

    def update_stats(self, won: bool, reward: float, moves: int):
        """Update agent statistics after a game."""
        self.stats["games_played"] += 1
        if won:
            self.stats["wins"] += 1
        self.stats["total_reward"] += reward
        self.stats["moves_made"] += moves

    def get_win_rate(self) -> float:
        """Get win rate as percentage."""
        if self.stats["games_played"] == 0:
            return 0.0
        return (self.stats["wins"] / self.stats["games_played"]) * 100

    def __repr__(self):
        return f"{self.name}(win_rate={self.get_win_rate():.1f}%)"


class SmartWormAgent(RummikubAgent):
    """Agent that uses worm.py solver logic intelligently.

    Strategy:
    1. Initial meld: Find groups/runs that sum to 15+ points
    2. After initial: Try to add groups directly from hand to table
    3. Use worm: Check if tiles can be added to board (runs/groups)
    4. If can add: Restart algorithm (order-independent - key insight!)
    """

    DEBUG = False  # Set to True for verbose logging

    def __init__(self, name: str = "SmartWorm"):
        super().__init__(name)
        self._import_worm()

    def _import_worm(self):
        """Import worm functions."""
        try:
            from worm_integration import (
                hand_to_board_matrix,
                table_to_board_matrix,
            )

            self.worm_available = True
            self.hand_to_board_matrix = hand_to_board_matrix
            self.table_to_board_matrix = table_to_board_matrix
        except ImportError as e:
            self.worm_available = False
            print(f"Warning: worm_integration not available: {e}")

    def select_actions(
        self, observation: Dict[str, np.ndarray], valid_actions: np.ndarray
    ) -> List[int]:
        """Select actions for the turn using worm solver logic."""
        valid_indices = np.where(valid_actions == 1)[0]
        if len(valid_indices) == 0:
            return [0]  # Nothing valid - end turn

        # Win immediately if possible
        if 1 in valid_indices:
            return [1]

        if not self.worm_available:
            # Fall back: play one random meld if available, otherwise end turn
            meld_actions = [a for a in valid_indices if 2 <= a < 2 + 30]
            if meld_actions:
                return [random.choice(meld_actions)]
            return [0] if 0 in valid_indices else []

        # Decode game state
        hand = self._decode_hand(observation)
        table = self._decode_table(observation)
        has_initial = observation["has_initial_meld"][0] > 0

        # Build the full list of actions for this turn
        return self._build_action_list(hand, table, has_initial, valid_indices)

    def _build_action_list(
        self,
        hand: List[Any],
        table: List[Any],
        has_initial: bool,
        valid_indices: np.ndarray,
    ) -> List[int]:
        """Build the full list of actions for this turn.

        Strategy:
        1. Initial meld: Find and play ≥15pt meld (only action allowed if no initial)
        2. After initial: Play all definite moves, then remaining melds, then additions
        3. End turn when no more actions are found

        After each PLAY_NEW_MELD, the hand shrinks so we re-find valid melds
        and update the valid_indices accordingly.
        """
        import wormed
        from meld import find_all_valid_melds, Meld
        from copy import deepcopy

        actions: List[int] = []
        current_hand = list(hand)  # Will shrink as melds are played
        current_table = list(table)
        current_has_initial = has_initial

        if self.DEBUG:
            print(
                f"  [SmartWorm] Building action list — "
                f"hand={len(current_hand)}, table={len(current_table)}, "
                f"has_initial={current_has_initial}",
                flush=True,
            )

        # ── Step 1: Initial meld (must play ≥15pt first) ──
        if not current_has_initial:
            cached_melds = find_all_valid_melds(current_hand)
            cached_melds.sort(key=lambda m: Meld.calculate_value(m), reverse=True)
            initial_found = None
            for meld_tiles in cached_melds:
                if Meld.calculate_value(meld_tiles) >= 15:
                    action = self._meld_to_action(
                        meld_tiles, current_hand, valid_indices
                    )
                    if action is not None:
                        initial_found = action
                        break

            if initial_found is not None:
                actions.append(initial_found)
                current_has_initial = True
                current_hand = self._remove_meld_tiles(current_hand, initial_found - 2)
                if self.DEBUG:
                    print(
                        f"  [SmartWorm] Initial meld played: action={initial_found}",
                        flush=True,
                    )
                # Re-fetch valid actions after state change
                valid_indices = self._filter_valid_indices(valid_indices, current_hand)
            else:
                # Can't make initial meld — end turn with DRAW
                if 0 in valid_indices:
                    actions.append(0)
                return actions

        # ── Step 2: Play all definite moves from worm ──
        while True:
            table_board = self.table_to_board_matrix(current_table)
            hand_board = self.hand_to_board_matrix(current_hand)
            combined = [
                [table_board[r][c] + hand_board[r][c] for c in range(13)]
                for r in range(4)
            ]

            board_state = deepcopy(combined)
            definite_moves = []
            while True:
                moves = wormed.find_explicit_moves(board_state)
                if not moves:
                    break
                for move in moves:
                    definite_moves.append(move)
                    board_state = wormed.apply_move(board_state, move)

            if not definite_moves:
                break

            if self.DEBUG:
                print(
                    f"  [SmartWorm] {len(definite_moves)} definite moves found",
                    flush=True,
                )

            # Track which tiles are consumed so we can remove them from hand
            consumed_counts = [[0] * 13 for _ in range(4)]
            for move in definite_moves:
                if move[0] == "run":
                    _, row, start, end = move
                    for col in range(start, end + 1):
                        consumed_counts[row][col] += 1
                elif move[0] == "group":
                    _, col, rows = move
                    for row in rows:
                        consumed_counts[row][col] += 1

            # Play tiles from hand consumed by definite moves
            tiles_played = 0
            row_to_color = {0: "red", 1: "blue", 2: "black", 3: "orange"}
            for row in range(4):
                for col in range(13):
                    while consumed_counts[row][col] > 0:
                        action = self._find_action_for_tile(
                            current_hand,
                            current_table,
                            row_to_color.get(row),
                            col + 1,
                            valid_indices,
                        )
                        if action is not None:
                            actions.append(action)
                            current_hand = self._remove_tile_at_idx(
                                current_hand, action - 2
                            )
                            valid_indices = self._filter_valid_indices(
                                valid_indices, current_hand
                            )
                            consumed_counts[row][col] -= 1
                            tiles_played += 1
                        else:
                            # Can't play this tile - stop
                            consumed_counts[row][col] = 0
                            break

            if tiles_played == 0:
                break  # No more tiles could be played

        # ── Step 3: Play any remaining hand melds (largest first) ──
        while True:
            cached_melds = find_all_valid_melds(current_hand)
            if not cached_melds:
                break

            cached_melds.sort(key=lambda m: len(m), reverse=True)
            meld_played = False
            for meld_tiles in cached_melds:
                action = self._meld_to_action(meld_tiles, current_hand, valid_indices)
                if action is not None:
                    actions.append(action)
                    current_hand = self._remove_tile_at_idx(current_hand, action - 2)
                    valid_indices = self._filter_valid_indices(
                        valid_indices, current_hand
                    )
                    meld_played = True
                    if self.DEBUG:
                        print(
                            f"  [SmartWorm] Playing hand meld: action={action}",
                            flush=True,
                        )
                    break

            if not meld_played:
                break

        # ── Step 4: Add tiles to existing table melds ──
        while True:
            add_action = self._find_add_to_meld_action(
                current_hand, current_table, valid_indices
            )
            if add_action is not None:
                actions.append(add_action)
                # Update hand and table state after adding
                tile_idx = (add_action - (2 + 30)) // 40
                current_hand = self._remove_tile_at_idx(current_hand, tile_idx)
                valid_indices = self._filter_valid_indices(valid_indices, current_hand)
                if self.DEBUG:
                    print(
                        f"  [SmartWorm] Adding to meld: action={add_action}",
                        flush=True,
                    )
            else:
                break

        # ── Step 5: End turn ──
        if 0 in valid_indices:
            actions.append(0)
        elif len(actions) == 0:
            # No valid action and can't end turn — shouldn't happen
            pass

        if self.DEBUG:
            print(f"  [SmartWorm] Turn actions: {actions}", flush=True)

        return actions

    def _filter_valid_indices(
        self, valid_indices: np.ndarray, current_hand: List[Any]
    ) -> np.ndarray:
        """Recalculate valid_actions_mask based on updated hand."""
        from meld import find_all_valid_melds, Meld

        max_hand = 30
        max_melds = 40
        action_size = 2 + max_hand + (max_hand * max_melds)
        new_mask = np.zeros(action_size, dtype=np.float32)

        if len(current_hand) == 0:
            new_mask[0] = 1.0  # END_TURN
            return new_mask

        new_mask[0] = 1.0  # END_TURN always available

        # PLAY_NEW_MELD
        cached_melds = find_all_valid_melds(current_hand)
        for meld_tiles in cached_melds:
            tile_indices = []
            used = set()
            for tile in meld_tiles:
                for idx, hand_tile in enumerate(current_hand):
                    if tile == hand_tile and idx not in used:
                        tile_indices.append(idx)
                        used.add(idx)
                        break
            if len(tile_indices) >= 3 and tile_indices[0] < max_hand:
                new_mask[2 + tile_indices[0]] = 1.0

        # ADD_TO_MELD
        add_base = 2 + max_hand
        for tile_idx, tile in enumerate(current_hand):
            for meld_idx in range(len(current_hand)):  # placeholder
                # Just mark tile indices as usable; full validation done in env
                pass
        # Simpler: mark all ADD_TO_MELD actions as potentially valid
        # (env will validate)
        for tile_idx in range(min(len(current_hand), max_hand)):
            for meld_idx in range(max_melds):
                action_idx = add_base + tile_idx * max_melds + meld_idx
                if action_idx < action_size:
                    # Be permissive here — env enforces real validity
                    new_mask[action_idx] = 1.0

        return new_mask

    def _remove_tile_at_idx(self, hand: List[Any], tile_idx: int) -> List[Any]:
        """Remove tile at index from hand copy."""
        if tile_idx < 0 or tile_idx >= len(hand):
            return hand
        new_hand = list(hand)
        new_hand.pop(tile_idx)
        return new_hand

    def _remove_meld_tiles(self, hand: List[Any], trigger_idx: int) -> List[Any]:
        """Remove tiles for a meld triggered by trigger_idx.

        Since the env finds the full meld, we remove tiles matching the
        encoded tile at trigger_idx. Returns a new hand list.
        """
        # Try to remove the tile at trigger_idx, then attempt to also
        # remove other tiles that form a valid meld
        from meld import find_all_valid_melds

        if trigger_idx >= len(hand):
            return hand

        new_hand = list(hand)
        new_hand.pop(trigger_idx)

        # Try to also remove 2 more tiles that form a valid meld with
        # the original trigger tile (heuristic)
        removed = 1
        candidates = find_all_valid_melds(hand)
        for meld in candidates:
            if hand[trigger_idx] in meld and len(meld) >= 3:
                # Find which indices in original hand correspond to this meld
                used = {trigger_idx}
                for tile in meld:
                    if removed >= 3:
                        break
                    for i, t in enumerate(hand):
                        if i not in used and t == tile:
                            new_hand.pop(new_hand.index(t))
                            used.add(i)
                            removed += 1
                            break
                break

        return new_hand

    def _find_action_for_tile(
        self,
        hand: List[Any],
        table: List[Any],
        color: Optional[str],
        number: int,
        valid_indices: np.ndarray,
    ) -> Optional[int]:
        """Find action for playing a specific tile (row, col) from hand.

        Tries ADD_TO_MELD first (higher value), then PLAY_NEW_MELD.
        """
        from meld import find_all_valid_melds, Meld

        add_base = 2 + 30

        # Try ADD_TO_MELD
        for tile_idx, tile in enumerate(hand):
            if not tile.is_joker and tile.color == color and tile.number == number:
                for meld_idx, meld in enumerate(table):
                    if Meld.can_add_tile(meld.tiles, tile):
                        action_idx = add_base + tile_idx * 40 + meld_idx
                        if action_idx in valid_indices:
                            return action_idx

        # Try PLAY_NEW_MELD
        cached_melds = find_all_valid_melds(hand)
        for meld_tiles in cached_melds:
            for idx, tile in enumerate(hand):
                if tile == color or (
                    not tile.is_joker and tile.color == color and tile.number == number
                ):
                    action_idx = 2 + idx
                    if action_idx in valid_indices:
                        return action_idx

        return None

    def _play_tile_from_hand(
        self,
        tile_pos: tuple,
        hand: List[Any],
        table: List[Any],
        valid_indices: np.ndarray,
        cached_melds: Optional[List] = None,
    ) -> Optional[int]:
        """Try to play a hand tile identified by (row, col) board position.

        Tries adding to existing table meld first, then forming a new meld.
        """
        from meld import Meld, find_all_valid_melds

        row, col = tile_pos
        row_to_color = {0: "red", 1: "blue", 2: "black", 3: "orange"}
        target_color = row_to_color.get(row)
        target_number = col + 1

        if target_color is None:
            return None

        # Find this tile in hand
        for tile_idx, tile in enumerate(hand):
            if (
                not tile.is_joker
                and tile.color == target_color
                and tile.number == target_number
            ):
                # Try adding to existing table melds
                add_base_idx = 2 + 30
                for meld_idx, meld in enumerate(table):
                    if Meld.can_add_tile(meld.tiles, tile):
                        action_idx = add_base_idx + tile_idx * 40 + meld_idx
                        if action_idx in valid_indices:
                            return action_idx

                # Try forming a new meld containing this tile
                melds = (
                    cached_melds
                    if cached_melds is not None
                    else find_all_valid_melds(hand)
                )
                for meld_tiles in melds:
                    if tile in meld_tiles:
                        action = self._meld_to_action(meld_tiles, hand, valid_indices)
                        if action is not None:
                            return action
                break  # Only try first matching tile in hand

        return None

    def _play_single_tile(
        self,
        tile_idx: int,
        hand: List[Any],
        table: List[Any],
        valid_indices: np.ndarray,
        cached_melds: Optional[List] = None,
    ) -> Optional[int]:
        """Try to play a single tile (by index) from hand.

        Tries adding to existing table melds first, then forming a new meld.
        """
        from meld import Meld, find_all_valid_melds

        if tile_idx >= len(hand):
            return None

        tile = hand[tile_idx]

        # Try adding to an existing table meld
        add_base_idx = 2 + 30
        for meld_idx, meld in enumerate(table):
            if Meld.can_add_tile(meld.tiles, tile):
                action_idx = add_base_idx + tile_idx * 40 + meld_idx
                if action_idx in valid_indices:
                    return action_idx

        # Try forming a new meld that includes this tile
        melds = cached_melds if cached_melds is not None else find_all_valid_melds(hand)
        for meld_tiles in melds:
            if tile in meld_tiles:
                action = self._meld_to_action(meld_tiles, hand, valid_indices)
                if action is not None:
                    return action

        return None

    def _find_add_to_meld_action(
        self, hand: List[Any], table: List[Any], valid_indices: np.ndarray
    ) -> Optional[int]:
        """Try to add any hand tile to an existing table meld."""
        from meld import Meld

        add_base_idx = 2 + 30

        for tile_idx, tile in enumerate(hand):
            for meld_idx, meld in enumerate(table):
                if Meld.can_add_tile(meld.tiles, tile):
                    action_idx = add_base_idx + tile_idx * 40 + meld_idx
                    if action_idx in valid_indices:
                        return action_idx

        return None

    def _meld_to_action(
        self, meld_tiles: List[Any], hand: List[Any], valid_indices: np.ndarray
    ) -> Optional[int]:
        """Convert a meld (list of tiles) to an action index.

        Action encoding: action = 2 + tile_hand_index.
        The env finds a valid meld containing that tile.
        """
        # Find indices of meld tiles in hand
        tile_indices = []
        used = set()
        for tile in meld_tiles:
            for idx, hand_tile in enumerate(hand):
                if tile == hand_tile and idx not in used:
                    tile_indices.append(idx)
                    used.add(idx)
                    break

        if len(tile_indices) < 3:
            return None

        # Try each tile in the meld as the action trigger
        for idx in tile_indices:
            action_idx = 2 + idx
            if action_idx in valid_indices:
                return action_idx

        return None

    def _decode_hand(self, observation: Dict[str, np.ndarray]) -> List[Any]:
        """Decode hand tiles from observation."""
        from tile import Tile

        hand = []
        for i, tile_code in enumerate(observation["hand"]):
            if observation["hand_mask"][i] > 0:
                try:
                    hand.append(Tile.decode(int(tile_code)))
                except:
                    pass
        return hand

    def _decode_table(self, observation: Dict[str, np.ndarray]) -> List[Any]:
        """Decode table melds from observation."""
        from meld import Meld
        from tile import Tile

        melds = []
        for meld_idx in range(40):
            tiles = []
            for tile_idx in range(13):
                if observation["table_mask"][meld_idx, tile_idx] > 0:
                    try:
                        tile_code = int(observation["table"][meld_idx, tile_idx])
                        tiles.append(Tile.decode(tile_code))
                    except:
                        pass
            if len(tiles) >= 3:
                try:
                    melds.append(Meld(tiles))
                except:
                    pass
        return melds


if __name__ == "__main__":
    # Test SmartWormAgent
    print("Testing SmartWormAgent...")

    agent = SmartWormAgent("SmartWorm")

    # Mock observation
    obs = {
        "hand": np.zeros(30, dtype=np.int32),
        "hand_mask": np.zeros(30, dtype=np.float32),
        "table": np.zeros((40, 13), dtype=np.int32),
        "table_mask": np.zeros((40, 13), dtype=np.float32),
        "pool_size": np.array([50], dtype=np.int32),
        "has_initial_meld": np.array([0], dtype=np.float32),
        "opponent_hands": np.array([14], dtype=np.int32),
        "valid_actions_mask": np.zeros(1232, dtype=np.float32),
        "current_player": np.array([0], dtype=np.int32),
        "turn_count": np.array([0], dtype=np.int32),
    }

    # Set some valid actions
    obs["valid_actions_mask"][0] = 1.0  # END_TURN
    obs["valid_actions_mask"][2] = 1.0  # PLAY_NEW_MELD

    print(f"\nSmartWormAgent created: {agent.name}")
    print(f"Worm available: {agent.worm_available}")
    print(
        f"select_actions returns: {agent.select_actions(obs, obs['valid_actions_mask'])}"
    )
