"""Machine Learning Environment for Rummikub.

Provides a gym-like interface for training agents to play Rummikub.
Integrates with the local game logic (tile.py, meld.py, game_state.py).
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional, Any
from game_state import GameState
from tile import Tile, TileSet, sort_tiles_for_hand
from meld import (
    Meld,
    find_all_valid_melds,
    INITIAL_MELD_MIN_POINTS,
)


class RummikubMLEnv:
    """ML Environment for Rummikub training.

    Provides:
    - State observation (encoded for neural networks)
    - Action space enumeration
    - Reward signals
    - Episode management
    """

    def __init__(self, num_players: int = 2, max_steps: int = 1000):
        """Initialize environment.

        Args:
            num_players: Number of players (2-4)
            max_steps: Maximum steps per episode
        """
        self.num_players = num_players
        self.max_steps = max_steps
        self.game_state: Optional[GameState] = None
        self.current_step = 0
        self.current_player = 0

        # Action space sizes
        self.max_hand_size = 30  # Can grow if drawing a lot
        self.max_melds = 40
        self.max_tiles_per_meld = 13
        self._turn_meld_cache: Dict[
            Tuple[int, int, Tuple[int, ...]], List[List[Tile]]
        ] = {}

    @staticmethod
    def _hand_meld_cache_key(hand: List[Tile]) -> Tuple[int, ...]:
        """Create stable cache key for hand meld lookup."""
        return tuple(sorted(tile.encode() for tile in hand))

    def _get_cached_valid_melds(self, hand: List[Tile]) -> List[List[Tile]]:
        """Get valid melds with per-turn memoization in current env state."""
        if self.game_state is None:
            return find_all_valid_melds(hand)

        cache_key = (
            self.game_state.current_player,
            self.game_state.turn_count,
            self._hand_meld_cache_key(hand),
        )

        if cache_key not in self._turn_meld_cache:
            self._turn_meld_cache[cache_key] = find_all_valid_melds(hand)

        # Keep cache bounded in long-running training sessions
        if len(self._turn_meld_cache) > 2048:
            self._turn_meld_cache.clear()

        return self._turn_meld_cache[cache_key]

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Reset environment to initial state.

        Args:
            seed: Random seed

        Returns:
            Initial observation
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.game_state = GameState(self.num_players)
        self.game_state.reset()
        self.current_step = 0
        self.current_player = 0
        self._turn_meld_cache.clear()

        return self._get_observation()

    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Get current observation as numpy arrays.

        Returns dict with:
        - hand: Encoded hand tiles (fixed size, padded)
        - hand_mask: Which hand positions are valid
        - table: Encoded table melds (2D: melds x tiles)
        - table_mask: Which table positions are valid
        - pool_size: Tiles remaining in pool
        - has_initial_meld: Whether current player has made initial meld
        - opponent_hands: Sizes of opponent hands
        - valid_actions_mask: Binary mask of valid actions
        """
        if self.game_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        # Get current player's hand
        hand = self.game_state.get_current_player_hand()
        hand_encoded = np.zeros(self.max_hand_size, dtype=np.int32)
        hand_mask = np.zeros(self.max_hand_size, dtype=np.float32)

        for i, tile in enumerate(hand[: self.max_hand_size]):
            hand_encoded[i] = tile.encode()
            hand_mask[i] = 1.0

        # Get table melds
        table = np.zeros((self.max_melds, self.max_tiles_per_meld), dtype=np.int32)
        table_mask = np.zeros(
            (self.max_melds, self.max_tiles_per_meld), dtype=np.float32
        )

        for meld_idx, meld in enumerate(self.game_state.table_melds[: self.max_melds]):
            for tile_idx, tile in enumerate(meld.tiles[: self.max_tiles_per_meld]):
                table[meld_idx, tile_idx] = tile.encode()
                table_mask[meld_idx, tile_idx] = 1.0

        # Get valid actions mask
        valid_actions = self.get_valid_actions()

        return {
            "hand": hand_encoded,
            "hand_mask": hand_mask,
            "table": table,
            "table_mask": table_mask,
            "pool_size": np.array(
                [self.game_state.tile_pool.remaining()], dtype=np.int32
            ),
            "has_initial_meld": np.array(
                [
                    1
                    if self.game_state.has_initial_meld[self.game_state.current_player]
                    else 0
                ],
                dtype=np.float32,
            ),
            "opponent_hands": np.array(
                self.game_state.get_opponent_hand_sizes(), dtype=np.int32
            ),
            "valid_actions_mask": valid_actions,
            "current_player": np.array(
                [self.game_state.current_player], dtype=np.int32
            ),
            "turn_count": np.array([self.game_state.turn_count], dtype=np.int32),
        }

    def get_valid_actions(self) -> np.ndarray:
        """Get binary mask of valid actions for the current turn.

        In multi-action mode, ADD_TO_MELD is only valid after the player has
        played their initial meld (≥15 points). This prevents the agent from
        adding to table melds before fulfilling the initial meld requirement.

        Action encoding:
        - 0: END_TURN (pass / draw - advances to next player)
        - 1: DECLARE_OUT (go out if hand is empty)
        - 2 to 2+max_hand_size: PLAY_NEW_MELD starting with tile at index
        - Remaining: ADD_TO_MELD (encoded as hand_idx * max_melds + meld_idx)

        Returns:
            Binary array indicating which actions are valid
        """
        if self.game_state is None:
            raise RuntimeError("Environment not initialized")

        # Calculate action space size
        action_size = 2 + self.max_hand_size + (self.max_hand_size * self.max_melds)
        valid_mask = np.zeros(action_size, dtype=np.float32)

        player_id = self.game_state.current_player
        hand = self.game_state.get_current_player_hand()
        has_initial = self.game_state.has_initial_meld[player_id]
        can_end = self.game_state.can_go_out(player_id)

        # END_TURN (action 0): always valid if hand not empty
        # (If hand is empty, DECLARE_OUT is the right action instead)
        if not can_end:
            valid_mask[0] = 1.0

        # DECLARE_OUT only if hand is empty
        if can_end:
            valid_mask[1] = 1.0

        # PLAY_NEW_MELD: all valid melds from hand
        # - Before initial: must be ≥15 points
        # - After initial: any valid meld
        valid_melds = self._get_cached_valid_melds(hand)

        for meld_tiles in valid_melds:
            tile_indices = []
            for tile in meld_tiles:
                for idx, hand_tile in enumerate(hand):
                    if tile == hand_tile and idx not in tile_indices:
                        tile_indices.append(idx)
                        break

            if len(tile_indices) >= 3:
                # Enforce initial meld requirement
                if (
                    has_initial
                    or Meld.calculate_value(meld_tiles) >= INITIAL_MELD_MIN_POINTS
                ):
                    if tile_indices[0] < self.max_hand_size:
                        valid_mask[2 + tile_indices[0]] = 1.0

        # ADD_TO_MELD: only allowed after initial meld is played
        if has_initial:
            add_base_idx = 2 + self.max_hand_size
            for tile_idx, tile in enumerate(hand):
                for meld_idx, meld in enumerate(self.game_state.table_melds):
                    if Meld.can_add_tile(meld.tiles, tile):
                        action_idx = add_base_idx + tile_idx * self.max_melds + meld_idx
                        if action_idx < action_size:
                            valid_mask[action_idx] = 1.0

        return valid_mask

    def _execute_single_action(
        self, action: int, player_id: int
    ) -> Tuple[float, bool, Dict[str, Any]]:
        """Execute a single action without advancing to next player.

        Args:
            action: Action index
            player_id: Player taking the action

        Returns:
            (reward, done, info)
        """
        reward = 0.0
        done = False
        info = {
            "action_taken": None,
            "action_success": False,
        }

        if action == 0:
            # DRAW
            tile = self.game_state.draw_tile(player_id)
            if tile:
                info["action_taken"] = "DRAW"
                info["action_success"] = True
                reward = 0.0  # No reward penalty in multi-action model
            else:
                info["action_taken"] = "DRAW_FAILED"
                reward = -1.0
                done = True  # Force end turn if pool empty

        elif action == 1:
            # DECLARE_OUT
            if self.game_state.declare_out(player_id):
                info["action_taken"] = "DECLARE_OUT"
                info["action_success"] = True
                info["winner"] = player_id
                reward = 100.0
                done = True
            else:
                info["action_taken"] = "DECLARE_OUT_FAILED"
                reward = -5.0

        elif action < 2 + self.max_hand_size:
            # PLAY_NEW_MELD
            tile_idx = action - 2
            hand = self.game_state.get_current_player_hand()

            if tile_idx < len(hand):
                valid_melds = self._get_cached_valid_melds(hand)
                played_new_meld = False

                for meld_tiles in valid_melds:
                    tile_indices = []
                    for tile in meld_tiles:
                        for idx, hand_tile in enumerate(hand):
                            if tile == hand_tile and idx not in tile_indices:
                                tile_indices.append(idx)
                                break

                    if tile_idx in tile_indices and len(tile_indices) >= 3:
                        # Check initial meld requirement
                        if (
                            self.game_state.has_initial_meld[player_id]
                            or Meld.calculate_value(meld_tiles)
                            >= INITIAL_MELD_MIN_POINTS
                        ):
                            if self.game_state.play_meld(player_id, tile_indices):
                                info["action_taken"] = "PLAY_NEW_MELD"
                                info["action_success"] = True
                                info["meld_value"] = Meld.calculate_value(meld_tiles)
                                reward = 1.0

                                if self.game_state.can_go_out(player_id):
                                    self.game_state.declare_out(player_id)
                                    info["winner"] = player_id
                                    reward += 100.0
                                    done = True
                                played_new_meld = True
                                break

                if not played_new_meld:
                    info["action_taken"] = "PLAY_NEW_MELD_FAILED"
                    reward = -1.0
            else:
                info["action_taken"] = "INVALID_ACTION"
                reward = -2.0

        else:
            # ADD_TO_MELD
            add_base_idx = 2 + self.max_hand_size
            add_idx = action - add_base_idx

            tile_idx = add_idx // self.max_melds
            meld_idx = add_idx % self.max_melds

            if not self.game_state.has_initial_meld[player_id]:
                info["action_taken"] = "ADD_TO_MELD_REJECTED_NO_INITIAL"
                reward = -1.0  # Must play initial meld first
            elif tile_idx < len(self.game_state.get_current_player_hand()):
                if meld_idx < len(self.game_state.table_melds):
                    if self.game_state.add_to_meld(player_id, tile_idx, meld_idx):
                        info["action_taken"] = "ADD_TO_MELD"
                        info["action_success"] = True
                        reward = 0.5

                        if self.game_state.can_go_out(player_id):
                            self.game_state.declare_out(player_id)
                            info["winner"] = player_id
                            reward += 100.0
                            done = True
                    else:
                        info["action_taken"] = "ADD_TO_MELD_FAILED"
                        reward = -1.0
                else:
                    info["action_taken"] = "INVALID_MELD"
                    reward = -1.0
            else:
                info["action_taken"] = "INVALID_TILE"
                reward = -2.0

        return reward, done, info

    def step(
        self, actions: List[int]
    ) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """Execute one turn in the environment with multiple actions.

        A turn consists of one or more actions. PLAY_NEW_MELD and ADD_TO_MELD
        actions keep the turn going. DRAW or DECLARE_OUT (if not winning) ends
        the turn. After all actions are processed, advances to next player.

        Args:
            actions: List of action indices to execute this turn

        Returns:
            (observation, total_reward, done, info)
        """
        if self.game_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        self.current_step += 1
        player_id = self.game_state.current_player

        total_reward = 0.0
        done = False
        actions_log = []

        for action in actions:
            # Check for game over before executing action
            if self.game_state.game_over or done:
                break

            # If no initial meld yet, only DRAW or PLAY_NEW_MELD (≥15pt) are allowed
            if not self.game_state.has_initial_meld[player_id]:
                if action >= 2 + self.max_hand_size:
                    # ADD_TO_MELD not allowed without initial
                    actions_log.append(
                        {
                            "action": action,
                            "reward": -1.0,
                            "skipped": True,
                            "reason": "ADD_TO_MELD_REJECTED_NO_INITIAL",
                        }
                    )
                    continue

            reward, action_done, info = self._execute_single_action(action, player_id)
            total_reward += reward
            info["action"] = action
            actions_log.append(info)

            if action_done:
                done = True

            # DRAW ends the turn (pool empty or other failure)
            if info.get("action_taken") in ("DRAW", "DRAW_FAILED"):
                break

            # DECLARE_OUT (success) ends the game
            if info.get("action_taken") == "DECLARE_OUT":
                break

        # Advance to next player (if game not over)
        if not done and not self.game_state.game_over:
            self.game_state.next_player()

        # Check max steps
        if not done and self.current_step >= self.max_steps:
            done = True
            info["winner"] = self.game_state.winner

        # Check game over state
        if not done and self.game_state.game_over:
            done = True
            info["winner"] = self.game_state.winner

        return (
            self._get_observation(),
            total_reward,
            done,
            {"actions_log": actions_log, "done_reason": info.get("action_taken")},
        )

    def get_state_for_worm(self) -> List[List[int]]:
        """Convert current game state to worm.py board format.

        Returns 4x13 matrix representing tiles on table.
        """
        if self.game_state is None:
            return [[0] * 13 for _ in range(4)]

        # Initialize empty board
        board = [[0] * 13 for _ in range(4)]
        color_to_row = {"red": 0, "blue": 1, "black": 2, "orange": 3}

        # Fill in tiles from table melds
        for meld in self.game_state.table_melds:
            for tile in meld.tiles:
                if not tile.is_joker and tile.color and tile.number:
                    row = color_to_row.get(tile.color, 0)
                    col = tile.number - 1
                    board[row][col] += 1

        return board


if __name__ == "__main__":
    # Test the environment
    env = RummikubMLEnv(num_players=2)
    obs = env.reset(seed=42)

    print("Initial observation shapes:")
    for key, value in obs.items():
        print(f"  {key}: {value.shape} - {value}")

    print("\nValid actions count:", int(obs["valid_actions_mask"].sum()))

    # Take a few random steps
    for i in range(5):
        valid_actions = np.where(obs["valid_actions_mask"] == 1)[0]
        if len(valid_actions) == 0:
            print(f"Step {i}: No valid actions!")
            break

        action = np.random.choice(valid_actions)
        obs, reward, done, info = env.step([action])

        print(f"\nStep {i}:")
        print(f"  Action: {action} ({info.get('done_reason', 'N/A')})")
        print(f"  Actions log: {info.get('actions_log', [])}")
        print(f"  Reward: {reward}")
        print(f"  Done: {done}")
        print(f"  Valid actions: {int(obs['valid_actions_mask'].sum())}")

        if done:
            print(f"  Winner: {info.get('winner')}")
            break
