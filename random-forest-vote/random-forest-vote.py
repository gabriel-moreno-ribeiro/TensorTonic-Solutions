import numpy as np
from collections import Counter

def random_forest_vote(predictions: list) -> list:
    preds = np.array(predictions)
    n_samples = preds.shape[1]
    result = []
    for i in range(n_samples):
        votes = preds[:, i].tolist()
        counts = Counter(votes)
        max_count = max(counts.values())
        candidates = [k for k, v in counts.items() if v == max_count]
        result.append(int(min(candidates)))
    return result