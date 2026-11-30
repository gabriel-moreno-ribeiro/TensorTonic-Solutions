import numpy as np

def auc(fpr: list, tpr: list) -> float:
    fpr = np.array(fpr)
    tpr = np.array(tpr)
    dx = np.diff(fpr)
    mid_tpr = (tpr[:-1] + tpr[1:]) / 2
    return float(np.abs(np.sum(dx * mid_tpr)))