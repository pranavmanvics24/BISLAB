import numpy as np
import matplotlib.pyplot as plt
import random

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

# Scaled up Problem Definition: 20 Jobs to be scheduled on 5 Machines
num_jobs = 20
num_machines = 5

# processing_times[job][machine]
processing_times = np.random.randint(10, 80, size=(num_jobs, num_machines))

def calculate_makespan(schedule):
    end_times = np.zeros((num_jobs, num_machines))
    for i, job in enumerate(schedule):
        for m in range(num_machines):
            prev_machine_time = end_times[job, m-1] if m > 0 else 0
            prev_job_time = end_times[schedule[i-1], m] if i > 0 else 0
            end_times[job, m] = max(prev_machine_time, prev_job_time) + processing_times[job, m]
    return end_times[schedule[-1], num_machines-1]

# ACO Parameters
num_iterations = 60
num_ants = 15
evaporation_rate = 0.2
alpha = 1.0  # Pheromone importance
beta = 2.0   # Heuristic importance (prioritize shorter individual processing times)

# Initialize pheromones matrix (transitions between jobs)
pheromones = np.ones((num_jobs, num_jobs))

# Heuristic matrix (inverse of job average processing times)
avg_processing_times = processing_times.mean(axis=1)
heuristics = 1.0 / (avg_processing_times + 1e-9)

best_overall_history = []
iteration_avg_history = []
best_overall_makespan = float('inf')

# Simulation loop
for iteration in range(num_iterations):
    iteration_makespans = []
    best_ant_schedule = None
    iteration_best_makespan = float('inf')

    for ant in range(num_ants):
        unvisited = list(range(num_jobs))
        schedule = [random.choice(unvisited)]
        unvisited.remove(schedule[0])

        while unvisited:
            current = schedule[-1]

            # Calculate probability combining pheromones (history) and heuristics (greedy choice)
            probs = []
            for candidate in unvisited:
                tau = pheromones[current, candidate] ** alpha
                eta = heuristics[candidate] ** beta
                probs.append(tau * eta)

            total_prob = sum(probs)
            probs = [p / total_prob for p in probs]

            next_job = np.random.choice(unvisited, p=probs)
            schedule.append(next_job)
            unvisited.remove(next_job)

        makespan = calculate_makespan(schedule)
        iteration_makespans.append(makespan)

        if makespan < iteration_best_makespan:
            iteration_best_makespan = makespan
            best_ant_schedule = schedule
        if makespan < best_overall_makespan:
            best_overall_makespan = makespan

    # Update histories
    best_overall_history.append(best_overall_makespan)
    iteration_avg_history.append(np.mean(iteration_makespans))

    # Pheromone evaporation
    pheromones *= (1 - evaporation_rate)

    # Deposit pheromones along the best path found in this iteration
    for i in range(num_jobs - 1):
        pheromones[best_ant_schedule[i], best_ant_schedule[i+1]] += 200.0 / iteration_best_makespan

# Plotting a significantly improved convergence graph
plt.figure(figsize=(12, 6))
plt.plot(range(1, num_iterations + 1), best_overall_history, color='darkgreen', linewidth=2.5, label='Global Best (Minimum Makespan)')
plt.plot(range(1, num_iterations + 1), iteration_avg_history, color='orange', linestyle='--', alpha=0.8, label='Iteration Average Makespan')

plt.title('Ant Colony Optimization Convergence Curve (20 Jobs, 5 Machines)', fontsize=14, fontweight='bold')
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Makespan (Time Units - Lower is Better)', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(fontsize=11, loc='upper right')
plt.tight_layout()
plt.show()
print("Pranav Manvi 1BM24CS215")