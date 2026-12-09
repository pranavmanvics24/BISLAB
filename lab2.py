import numpy as np
import matplotlib.pyplot as plt

def pso(func, bounds, num_particles=20, max_iter=30, w=0.5, c1=1.5, c2=1.5):
    dim = len(bounds)
    low, high = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])

    # Initialize positions and velocities
    pos = np.random.uniform(low, high, (num_particles, dim))
    vel = np.random.uniform((low - high)/10, (high - low)/10, (num_particles, dim))

    p_best = np.copy(pos)
    p_best_scores = np.array([func(p) for p in pos])

    g_best = p_best[np.argmin(p_best_scores)]
    g_best_score = np.min(p_best_scores)

    for _ in range(max_iter):
        r1, r2 = np.random.rand(num_particles, dim), np.random.rand(num_particles, dim)
        vel = w * vel + c1 * r1 * (p_best - pos) + c2 * r2 * (g_best - pos)
        pos = np.clip(pos + vel, low, high)

        scores = np.array([func(p) for p in pos])
        better_indices = scores < p_best_scores
        p_best[better_indices] = pos[better_indices]
        p_best_scores[better_indices] = scores[better_indices]

        if np.min(scores) < g_best_score:
            g_best_score = np.min(scores)
            g_best = pos[np.argmin(scores)]

    print(g_best, g_best_score)
    return g_best, g_best_score
    import numpy as np
import matplotlib.pyplot as plt
from skimage import data

image = data.camera()
hist, bins = np.histogram(image, bins=256, range=(0, 256))
pixel_count = image.size

def threshold_variance(t_arr):
    t = int(t_arr[0])
    w0, w1 = np.sum(hist[:t]) / pixel_count, np.sum(hist[t:]) / pixel_count
    if w0 == 0 or w1 == 0:
        return 0
    m0 = np.sum(np.arange(0, t) * hist[:t]) / (np.sum(hist[:t]) + 1e-10)
    m1 = np.sum(np.arange(t, 256) * hist[t:]) / (np.sum(hist[t:]) + 1e-10)
    return -(w0 * w1 * (m0 - m1)**2) # Negative for minimization

# Optimize threshold with PSO
opt_t, _ = pso(threshold_variance, [(0, 255)], num_particles=10, max_iter=15)
t_val = int(opt_t[0])
print(f"Optimal Threshold: {t_val}")

# Display Results
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image, cmap='gray')
axes[0].set_title("Original Image")
axes[1].imshow(image > t_val, cmap='gray')
axes[1].set_title(f"Thresholded at {t_val}")
plt.show()
print("PRANAV MANVI 1BM24CS215")