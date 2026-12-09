import numpy as np
import random
import matplotlib.pyplot as plt

# 1. Target Function & Fitness Calculation
def target_function(x, y):
    return (x > 50) and (y < -20) and (abs(x + y) < 5)

def fitness_function(position):
    x, y = position
    if target_function(x, y):
        return 0.0
    return max(0, 50.1 - x) + max(0, y - (-20.1)) + max(0, abs(x + y) - 4.9)

# 2. Lévy Flight Step Generator
def levy_flight(Lambda=1.5):
    return np.random.normal(0, 1) / (np.abs(np.random.normal(0, 1)) ** (1 / Lambda))

# 3. Integrated Cuckoo Search with Convergence Tracking
def cuckoo_search_test_gen(n_cuckoos=15, max_iter=100, pa=0.25):
    bounds = np.array([[-100, 100], [-100, 100]])
    nests = np.random.uniform(bounds[:, 0], bounds[:, 1], (n_cuckoos, 2))
    fitness = np.array([fitness_function(nest) for nest in nests])

    best_idx = np.argmin(fitness)
    best_nest = nests[best_idx]
    best_fitness = fitness[best_idx]

    history = [best_fitness]

    for iteration in range(max_iter):
        if best_fitness == 0.0:
            history.extend([best_fitness] * (max_iter - iteration))
            break

        # Levy flight mutation
        i = random.randint(0, n_cuckoos - 1)
        new_position = np.clip(nests[i] + levy_flight() * (nests[i] - best_nest), bounds[:, 0], bounds[:, 1])
        new_fitness = fitness_function(new_position)

        # Replace random nest if better
        j = random.randint(0, n_cuckoos - 1)
        if new_fitness < fitness[j]:
            nests[j], fitness[j] = new_position, new_fitness

        # Nest abandonment
        for k in range(n_cuckoos):
            if random.random() < pa:
                nests[k] = np.random.uniform(bounds[:, 0], bounds[:, 1])
                fitness[k] = fitness_function(nests[k])

        # Update best
        current_best_idx = np.argmin(fitness)
        if fitness[current_best_idx] < best_fitness:
            best_fitness = fitness[current_best_idx]
            best_nest = nests[current_best_idx]

        history.append(best_fitness)

    return best_nest, best_fitness, iteration + 1, history

# 4. Run and Plot Results
best_inputs, fitness, steps, history = cuckoo_search_test_gen()

print(f"Completed in {steps} steps.")
print(f"Best inputs: x = {best_inputs[0]:.4f}, y = {best_inputs[1]:.4f} (Triggers branch? {target_function(*best_inputs)})")

plt.figure(figsize=(9, 4.5))
plt.plot(history, marker='o', color='g', linestyle='-', markersize=3)
plt.title('Cuckoo Search Convergence Curve')
plt.xlabel('Iteration')
plt.ylabel('Distance to Branch Target')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
print("Pranav Manvi 1BM24CS215")
