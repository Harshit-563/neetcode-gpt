import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        a = np.clip(y_pred,1e-7,1-1e-7)
        l = -1 * (np.sum(y_true*np.log(a)+(1-y_true)*np.log(1-a)))/len(a)
        return np.round(l,4)
        

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        a = np.clip(y_pred,1e-7,1-1e-7)
        b = 0.0
        for i in range(len(a)):
            for c in range(len(a[0])):
                b+=y_true[i][c]*np.log(a[i][c])
        return np.round(-b/len(a),4)        

