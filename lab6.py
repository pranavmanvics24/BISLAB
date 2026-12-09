import numpy as np
from multiprocessing import Pool
import time

def process_slice(args):
    """Simulate processing an individual medical image slice (e.g., thresholding)."""
    slice_idx, slice_data, threshold = args
    # Apply thresholding
    segmented = (slice_data > threshold).astype(np.uint8)
    # Simulate computational load
    time.sleep(0.1)
    return slice_idx, segmented

# Create a mock 3D medical volume (e.g., MRI scan) with 50 slices of 256x256
num_slices = 50
mock_volume = [np.random.normal(loc=120, scale=30, size=(256, 256)) for _ in range(num_slices)]

# Prepare tasks for the pool: (slice_index, slice_data, threshold_value)
tasks = [(i, mock_volume[i], 128) for i in range(num_slices)]

print("Starting parallel processing...")
start_time = time.time()

# Process slices in parallel using a CPU pool
with Pool() as pool:
    results = pool.map(process_slice, tasks)

# Sort results back to original sequence
results.sort(key=lambda x: x[0])
reconstructed_volume = [res[1] for res in results]

end_time = time.time()
print("Pranav Manvi 1BM24CS215")
print(f"Processed {num_slices} slices in {end_time - start_time:.2f} seconds.")
print(f"Reconstructed volume contains {len(reconstructed_volume)} segmented slices.")