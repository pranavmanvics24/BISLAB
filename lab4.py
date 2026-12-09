import numpy as np
import matplotlib.pyplot as plt

# --- Scenario Setup ---
START = np.array([0.0, 0.0, 0.0])
TARGET = np.array([10.0, 10.0, 10.0])
OBSTACLE_CENTER = np.array([5.0, 5.0, 5.0])
OBSTACLE_RADIUS = 2.5

def fitness_function(position):
    """Calculates fitness. Lower is better (minimization)."""
    # 1. Distance cost to target
    dist_to_target = np.linalg.norm(position - TARGET)

    # 2. Obstacle collision penalty
    dist_to_obstacle = np.linalg.norm(position - OBSTACLE_CENTER)
    penalty = 0.0
    if dist_to_obstacle < OBSTACLE_RADIUS:
        penalty = (OBSTACLE_RADIUS - dist_to_obstacle) * 1000.0  # High penalty for collision

    return dist_to_target + penalty

# --- Grey Wolf Optimizer (GWO) ---
def grey_wolf_optimizer(num_wolves=20, max_iter=50, dim=3, bounds=(0, 10)):
    # Initialize positions of wolves randomly within bounds
    positions = np.random.uniform(bounds[0], bounds[1], (num_wolves, dim))

    # Track the top three leaders (Alpha, Beta, Delta)
    alpha_pos = np.zeros(dim)
    alpha_score = float('inf')

    beta_pos = np.zeros(dim)
    beta_score = float('inf')

    delta_pos = np.zeros(dim)
    delta_score = float('inf')

    history = []

    for t in range(max_iter):
        for i in range(num_wolves):
            # Boundary constraint check
            positions[i] = np.clip(positions[i], bounds[0], bounds[1])

            # Evaluate fitness
            fitness = fitness_function(positions[i])

            # Update Alpha, Beta, and Delta
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        # a decreases linearly from 2 to 0 over iterations
        a = 2.0 - t * (2.0 / max_iter)

        # Update positions
        for i in range(num_wolves):
            for j in range(dim):
                # Equations to update position relative to Alpha
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha

                # Equations relative to Beta
                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2 * D_beta

                # Equations relative to Delta
                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3 * D_delta

                # Average to find new position component
                positions[i, j] = (X1 + X2 + X3) / 3.0

        history.append(alpha_score)

    return alpha_pos, alpha_score, history

# Run the optimizer
best_waypoint, best_score, loss_history = grey_wolf_optimizer()
print("Pranav Manvi 1BM24CS215")
print(f"Best Optimized Waypoint: {best_waypoint}")
print(f"Fitness Score: {best_score:.4f} (Distance to Target with collision check)")