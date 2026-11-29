import numpy as np

def k_means_centroid_update(points: list, assignments: list, k: int) -> list:
    points = np.array(points, dtype=float)
    assignments = np.array(assignments)
    centroids = []
    for i in range(k):
        mask = assignments == i
        centroids.append(np.median(points[mask], axis=0).tolist())
    return centroids