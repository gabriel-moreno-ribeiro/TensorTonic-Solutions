def k_means_assignment(points: list, centroids: list) -> list:
    result = []
    for p in points:
        best = 0
        best_dist = float('inf')
        for j, c in enumerate(centroids):
            dist = sum(abs(a - b) for a, b in zip(p, c))
            if dist < best_dist:
                best_dist = dist
                best = j
        result.append(best)
    return result