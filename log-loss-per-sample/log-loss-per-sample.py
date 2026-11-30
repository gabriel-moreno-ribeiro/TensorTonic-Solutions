import math

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    result = []
    for t, p in zip(y_true, y_pred):
        p = max(eps, min(1 - eps, p))
        loss = -(t * math.log(p) + (1 - t) * math.log(1 - p))
        result.append(loss)
    return result