import math
import numpy as np

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    X = np.array(X_train, dtype=float)
    y = np.array(y_train)
    X_t = np.array(X_test, dtype=float)
    classes = np.unique(y)
    eps = 1e-9
    predictions = []
    for x in X_t:
        best_class = classes[0]
        best_log_prob = -float('inf')
        for c in classes:
            mask = y == c
            prior = np.sum(mask) / len(y)
            log_prob = np.log10(prior)
            for j in range(X.shape[1]):
                mean = np.mean(X[mask, j])
                var = np.var(X[mask, j]) + eps
                log_prob += -0.5 * math.log(2 * math.pi * var) - (x[j] - mean)**2 / (2 * var)
            if log_prob > best_log_prob:
                best_log_prob = log_prob
                best_class = c
        predictions.append(int(best_class))
    return predictions