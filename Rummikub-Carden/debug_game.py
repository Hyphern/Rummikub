"""Debug script to test a single game and see where it hangs."""

from ml_environment import RummikubMLEnv
from agent import SmartWormAgent
import numpy as np

print("=" * 60)
print("DEBUG: Running single game with verbose output")
print("=" * 60)

# Create simple agents
agents = [
    SmartWormAgent("SmartWorm1"),
    SmartWormAgent("SmartWorm2"),
]

# Create environment
env = RummikubMLEnv(num_players=2)
obs = env.reset(seed=42)

print(f"\nInitial state:")
print(f"  Pool size: {obs['pool_size'][0]}")
print(f"  Hand size: {np.sum(obs['hand_mask'])}")
print(f"  Valid actions: {np.sum(obs['valid_actions_mask'])}")

done = False
step = 0
max_steps = 200  # Limit for debugging
info = {}

while not done and step < max_steps:
    current_player = obs["current_player"][0]
    agent = agents[current_player]
    valid_actions = obs["valid_actions_mask"]

    # Get valid action indices
    valid_indices = np.where(valid_actions == 1)[0]

    print(f"\n[Step {step}] Player {current_player} ({agent.name})")
    print(f"  Hand size: {np.sum(obs['hand_mask'])}")
    print(f"  Valid actions: {len(valid_indices)}")

    if len(valid_indices) == 0:
        print("  ERROR: No valid actions! Breaking.")
        break

    # Select actions (returns a list for multi-action turns)
    actions = agent.select_actions(obs, valid_actions)
    print(f"  Selected actions: {actions}")

    # Execute turn
    obs, reward, done, info = env.step(actions)
    print(
        f"  Result: {info.get('done_reason', 'UNKNOWN')}, reward={reward:.1f}, done={done}"
    )
    print(f"  Actions log: {info.get('actions_log', [])}")

    step += 1

    if step >= max_steps:
        print(f"\n[DEBUG] Reached max steps ({max_steps})")
        break

print(f"\n{'=' * 60}")
print(f"Game ended after {step} steps")
print(f"Done: {done}")
if done:
    print(f"Winner: Player {info.get('winner', 'None')}")
