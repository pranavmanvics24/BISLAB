import random

# Knapsack parameters: (value, weight)
items = [(60, 10), (100, 20), (120, 30)]
max_weight = 50
population_size = 10
generations = 20
mutation_rate = 0.1

def fitness(chromosome):
    total_value = sum(item[0] for i, item in enumerate(items) if chromosome[i] == 1)
    total_weight = sum(item[1] for i, item in enumerate(items) if chromosome[i] == 1)
    return total_value if total_weight <= max_weight else 0

# Initialize population randomly (0 or 1 for each item)
population = [[random.randint(0, 1) for _ in items] for _ in range(population_size)]

for generation in range(generations):
    # Sort population by fitness
    population = sorted(population, key=fitness, reverse=True)

    # Selection (keep the best 2)
    next_gen = population[:2]

    # Reproduction & Mutation
    while len(next_gen) < population_size:
        parent1, parent2 = random.sample(population[:5], 2)
        # Crossover (single point)
        crossover_point = random.randint(1, len(items) - 1)
        child = parent1[:crossover_point] + parent2[crossover_point:]
        # Mutation
        if random.random() < mutation_rate:
            mutation_idx = random.randint(0, len(items) - 1)
            child[mutation_idx] = 1 - child[mutation_idx]
        next_gen.append(child)

    population = next_gen

best_solution = max(population, key=fitness)
print("Pranav Manvi 1BM24CS215")
print(f"Best Chromosome (0=exclude, 1=include): {best_solution}")
print(f"Best Value: {fitness(best_solution)}")
print(f"Total Weight: {sum(items[i][1] for i, val in enumerate(best_solution) if val == 1)}")