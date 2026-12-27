"""
Three simple baselines. Each one predicts the FINAL relative effect from the EARLY points.

Every method has the same two functions:
    fit(train_tasks)   learn from OTHER experiments (some methods learn nothing)
    predict(task)      return a point forecast for this task
"""

import numpy as np

from .data import Task


class NothingChanges:
    """B0 (auto-surrogate): the final effect equals the last early effect."""
    name = "B0 nothing changes"

    def fit(self, train):
        return self

    def predict(self, task: Task) -> float:
        return task.early_rel


class DecayCurve:
    """
    B1: fit  effect(t) = a + b * exp(-t / tau)  to the early points, then extend to t_final.
      a   = where the effect settles in the long run
      b   = the extra early boost (novelty) or dip (primacy)
      tau = how fast the boost fades, in days

    For a fixed tau the curve is a straight line in (a, b), so we try a grid of tau values,
    solve a weighted least squares for each, and keep the best one.
    Points with smaller noise get more weight (weight = 1 / se^2).
    """
    name = "B1 decay curve"
    TAUS = [0.5, 1, 2, 4, 8, 16, 32]

    def fit(self, train):
        return self

    def predict(self, task: Task) -> float:
        t, y, w = task.t, task.rel, 1.0 / task.rel_se ** 2
        best_loss, best_pred = np.inf, task.early_rel
        for tau in self.TAUS:
            X = np.column_stack([np.ones_like(t), np.exp(-t / tau)])
            # weighted least squares: solve (X'WX) beta = X'Wy
            XtW = X.T * w
            try:
                a, b = np.linalg.solve(XtW @ X, XtW @ y)
            except np.linalg.LinAlgError:
                continue
            loss = np.sum(w * (y - X @ np.array([a, b])) ** 2)
            if loss < best_loss:
                best_loss, best_pred = loss, a + b * np.exp(-task.t_final / tau)
        return float(best_pred)


class CrossExperimentRegression:
    """
    B2 (surrogate-inspired): learn  final = alpha + beta * early  from OTHER experiments,
    separately for each metric. If big early effects usually shrink, beta comes out below 1,
    so this method automatically shrinks big early effects (regression to the mean).
    """
    name = "B2 cross-experiment regression"

    def fit(self, train):
        self.coef = {}
        for m in {t.metric_id for t in train}:
            x = np.array([t.early_rel for t in train if t.metric_id == m])
            y = np.array([t.final_rel for t in train if t.metric_id == m])
            beta, alpha = np.polyfit(x, y, 1)   # ordinary least squares line
            self.coef[m] = (alpha, beta)
        return self

    def predict(self, task: Task) -> float:
        alpha, beta = self.coef[task.metric_id]
        return alpha + beta * task.early_rel


ALL_BASELINES = [NothingChanges, DecayCurve, CrossExperimentRegression]
