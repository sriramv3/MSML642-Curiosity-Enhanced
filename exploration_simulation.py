import argparse
import matplotlib.pyplot as plt
import numpy as np
from robot_exploration_env import ExplorationEnv


def main():
    parser = argparse.ArgumentParser(description="Grid-based robot exploration demo")
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--sensor-radius", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = ExplorationEnv(
        grid_size=args.grid_size,
        sensor_radius=args.sensor_radius,
        max_steps=args.max_steps,
    )
    _, info = env.reset(seed=args.seed)
    initial_position = env.position
    print(f"Initial position: {initial_position}")
    print(f"Initial coverage: {info['coverage']:.1%}")

    rng = np.random.default_rng(args.seed)
    total_reward = 0.0
    for _ in range(args.max_steps):
        action = int(rng.integers(0, 4))
        _, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    print(f"Final coverage: {info['coverage']:.1%}")
    print(f"Steps: {info['steps']}")
    print(f"Collisions: {info['collisions']}")
    print(f"Redundant moves: {info['redundant_moves']}")
    print(f"Total reward: {total_reward:.2f}")

    _, axes = plt.subplots(1, 2, figsize=(11, 5))
    env.render(show_true_map=True, ax=axes[0])
    env.render(show_true_map=False, ax=axes[1])
    plt.tight_layout()
    plt.show()
    env.close()


if __name__ == "__main__":
    main()
