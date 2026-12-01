"""Learned detector on windows of track-frame innovations.

The CUSUM in spoofdet.cusum looks at each innovation column on its own
and only for a lean in one direction. This model looks at all columns of
a sliding window together: its features are the window mean and mean
square of each column, and a logistic regression trained on clean and
attacked runs turns them into one score per step. The mean picks up a
lean, the mean square a change in spread, and the weights can pick up a
pattern across columns (a slow sideways drag that the hard-iron offset
partly absorbs shows in both the across and the heading column).

It only knows the attacks it was trained on. That is the point of
comparing it with the CUSUM, which assumes nothing about the attack.

The second model, fit_clean_gaussian, needs no attack data at all: it
fits a Gaussian to the features of clean runs and scores a window by its
squared Mahalanobis distance from them. Its threshold is set in the same
far tail of the clean scores that the alarm budget lives in, so the fit
and the operating point are about the same data.
"""

from dataclasses import dataclass

import numpy as np


def window_features(nu, n_win):
    """Window mean and mean square of each column of nu, (n, c).

    Row k describes samples k - n_win + 1 .. k and is NaN unless all of
    them are finite, so the filter's start-up and any dropped row show up
    as NaN rows rather than as short windows. Returns (n, 2 c): the c
    means, then the c mean squares.
    """
    nu = np.asarray(nu, dtype=float)
    n = len(nu)
    ok = np.isfinite(nu).all(axis=1)
    y = np.where(ok[:, None], nu, 0.0)

    def window_sum(a):
        c = np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:]), a]), axis=0)
        return c[n_win:] - c[:-n_win]

    feats = np.full((n, 2 * nu.shape[1]), np.nan)
    if n < n_win:
        return feats
    full = window_sum(ok.astype(float)) == n_win
    s1 = window_sum(y) / n_win
    s2 = window_sum(y**2) / n_win
    rows = np.flatnonzero(full) + n_win - 1
    feats[rows] = np.hstack([s1, s2])[full]
    return feats


@dataclass
class Logistic:
    """Logistic regression on standardised features."""

    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: float

    def logit(self, X):
        """Log-odds of an attack per row of X; NaN rows give NaN."""
        return ((X - self.mean) / self.scale) @ self.w + self.b


def fit_logistic(X, y, l2=1e-3, n_iter=50):
    """Fit by Newton's method (IRLS) with an L2 penalty on the weights.

    X is (n, d), y is (n,) of 0 and 1. Features are standardised first,
    so `l2` acts the same on each. The penalty also keeps the fit finite
    when the classes separate, which they do for large attacks. Rows with
    a NaN are dropped. Stops when the Newton step is below 1e-8.
    """
    keep = np.isfinite(X).all(axis=1)
    X, y = X[keep], np.asarray(y, dtype=float)[keep]
    mean, scale = X.mean(axis=0), X.std(axis=0)
    A = np.hstack([(X - mean) / scale, np.ones((len(X), 1))])
    d = A.shape[1]
    reg = np.full(d, l2 * len(X))
    reg[-1] = 0.0  # no penalty on the intercept
    theta = np.zeros(d)
    for _ in range(n_iter):
        p = 1.0 / (1.0 + np.exp(-(A @ theta)))
        grad = A.T @ (p - y) + reg * theta
        hess = (A * (p * (1.0 - p))[:, None]).T @ A + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return Logistic(mean, scale, theta[:-1], float(theta[-1]))


@dataclass
class CleanGaussian:
    """Gaussian fitted to clean feature rows."""

    mean: np.ndarray
    chol: np.ndarray  # lower Cholesky factor of the covariance

    def score(self, X):
        """Squared Mahalanobis distance of each row of X; NaN rows give NaN.

        For rows drawn from the fitted Gaussian this is chi-square with
        d degrees of freedom, d the number of features.
        """
        X = np.asarray(X, dtype=float)
        ok = np.isfinite(X).all(axis=1)
        out = np.full(len(X), np.nan)
        if ok.any():
            r = np.linalg.solve(self.chol, (X[ok] - self.mean).T)
            out[ok] = np.sum(r**2, axis=0)
        return out


def fit_clean_gaussian(X):
    """Fit mean and covariance to the finite rows of X, (n, d).

    Window rows overlap, so neighbouring rows are strongly correlated and
    n overstates how much data there is; with a few thousand independent
    windows behind it the covariance is still well determined for d of 4
    to 8.
    """
    X = np.asarray(X, dtype=float)
    X = X[np.isfinite(X).all(axis=1)]
    if len(X) <= X.shape[1]:
        raise ValueError(f"need more than {X.shape[1]} finite rows, got {len(X)}")
    mean = X.mean(axis=0)
    cov = np.cov(X, rowvar=False).reshape(X.shape[1], X.shape[1])
    return CleanGaussian(mean, np.linalg.cholesky(cov))


def alarm_onsets(score, threshold):
    """Steps where the score rises above `threshold`, (n,) bool.

    One alarm per excursion: a score that stays above the threshold for a
    minute is one alarm, not 600. NaN counts as below.
    """
    above = np.nan_to_num(score, nan=-np.inf) > threshold
    return above & ~np.r_[False, above[:-1]]
