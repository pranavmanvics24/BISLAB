import numpy as np
import matplotlib.pyplot as plt
import random

# Configure environment parameters
START = np.array([0.0, 0.0])
TARGET = np.array([10.0, 10.0])
OBSTACLE_CENTER = np.array([5.0, 5.0])
OBSTACLE_RADIUS = 2.0
NUM_WAYPOINTS = 8  # Number of intermediate points in the path

# GA Hyperparameters
POP_SIZE = 100
GENERATIONS = 150
MUTATION_RATE = 0.15
MUTATION_BOUNDS = 1.0  # Max offset change per coordinate
CROSSOVER_RATE = 0.8

def path_distance(path):
    """Calculate total length of the path from START to TARGET."""
    points = np.vstack([START, path, TARGET])
    diffs = np.diff(points, axis=0)
    distances = np.sqrt(np.sum(diffs**2, axis=1))
    return np.sum(distances)

def check_collision(path):
    """Check if any segment of the path intersects the obstacle."""
    points = np.vstack([START, path, TARGET])
    penalty = 0.0
    for i in range(len(points) - 1):
        p1 = points[i]
        p2 = points[i+1]

        # Parametrize the segment p(t) = p1 + t*(p2 - p1) for t in [0, 1]
        d = p2 - p1
        f = p1 - OBSTACLE_CENTER

        a = np.dot(d, d)
        b = 2 * np.dot(f, d)
        c = np.dot(f, f) - OBSTACLE_RADIUS**2

        discriminant = b**2 - 4*a*c
        if discriminant >= 0:
            discriminant = np.sqrt(discriminant)
            t1 = (-b - discriminant) / (2*a)
            t2 = (-b + discriminant) / (2*a)

            # Check if intersection lies within the segment range [0, 1]
            if (0 <= t1 <= 1) or (0 <= t2 <= 1) or (t1 < 0 and t2 > 1):
                penalty += 100.0  # Heavy penalty for intersecting obstacles
    return penalty

def calculate_fitness(individual):
    """Fitness is inversely proportional to path distance and collision penalty."""
    dist = path_distance(individual)
    penalty = check_collision(individual)
    fitness = 1000.0 / (dist + penalty + 1e-5)
    return fitness

def create_individual():
    """Initialize path with points intermediate between START and TARGET."""
    # Create a straight line with some initial random noise
    t = np.linspace(0, 1, NUM_WAYPOINTS + 2)[1:-1]
    straight_line = np.outer(1 - t, START) + np.outer(t, TARGET)
    noise = np.random.uniform(-2.0, 2.0, (NUM_WAYPOINTS, 2))
    return straight_line + noise

def select(population, fitnesses):
    """Roulette wheel selection."""
    total_fit = sum(fitnesses)
    pick = random.uniform(0, total_fit)
    current = 0
    for ind, fit in zip(population, fitnesses):
        current += fit
        if current > pick:
            return ind.copy()
    return population[-1].copy()

def crossover(parent1, parent2):
    """Single-point crossover for coordinate waypoints."""
    if random.random() < CROSSOVER_RATE:
        idx = random.randint(1, NUM_WAYPOINTS - 1)
        child1 = np.vstack([parent1[:idx], parent2[idx:]])
        child2 = np.vstack([parent2[:idx], parent1[idx:]])
        return child1, child2
    return parent1.copy(), parent2.copy()

def mutate(individual):
    """Mutate points slightly by adding random offsets within bounds."""
    for i in range(NUM_WAYPOINTS):
        if random.random() < MUTATION_RATE:
            individual[i] += np.random.uniform(-MUTATION_BOUNDS, MUTATION_BOUNDS, 2)
    return individual

# --- Main Genetic Algorithm Loop ---
population = [create_individual() for _ in range(POP_SIZE)]
best_individual = None
best_fitness = -1
history = []

for generation in range(GENERATIONS):
    fitnesses = [calculate_fitness(ind) for ind in population]

    # Keep track of the best solution
    max_idx = np.argmax(fitnesses)
    if fitnesses[max_idx] > best_fitness:
        best_fitness = fitnesses[max_idx]
        best_individual = population[max_idx].copy()

    history.append(1000.0 / best_fitness)  # True path score (dist + penalty)

    # Generate next generation
    new_population = []
    while len(new_population) < POP_SIZE:
        p1 = select(population, fitnesses)
        p2 = select(population, fitnesses)
        c1, c2 = crossover(p1, p2)
        new_population.append(mutate(c1))
        if len(new_population) < POP_SIZE:
            new_population.append(mutate(c2))

    population = new_population

print(f"Optimized Path Distance (including penalties): {path_distance(best_individual) + check_collision(best_individual):.2f}")
print("PRANAV MANVI 1BM24CS215")