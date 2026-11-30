import numpy as np
import pytest

from spoofdet.learned import alarm_onsets, fit_logistic, window_features


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def test_window_features_of_a_ramp():
    nu = np.column_stack([np.arange(8.0), np.full(8, -2.0)])
    f = window_features(nu, 3)
    assert np.isnan(f[:2]).all()
    # row 5 covers 3, 4, 5
    np.testing.assert_allclose(f[5], [4.0, -2.0, (9 + 16 + 25) / 3, 4.0])


def test_nan_row_blanks_every_window_that_holds_it():
    nu = np.ones((10, 2))
    nu[4, 1] = np.nan
    f = window_features(nu, 3)
    blank = np.isnan(f).all(axis=1)
    assert np.flatnonzero(~blank).tolist() == [2, 3, 7, 8, 9]


def test_short_input_gives_only_nan_rows():
    assert np.isnan(window_features(np.ones((2, 3)), 5)).all()


def test_logistic_fit_recovers_the_generating_weights(rng):
    n = 20_000
    X = rng.normal(0.0, 1.0, size=(n, 2)) * [1.0, 3.0] + [0.0, 5.0]
    log_odds = 1.5 * X[:, 0] - 0.4 * (X[:, 1] - 5.0) - 0.5
    y = rng.random(n) < 1.0 / (1.0 + np.exp(-log_odds))
    model = fit_logistic(X, y, l2=0.0)
    # standardised weights are the raw ones times the feature sd; with
    # n = 20000 their standard errors are about 0.02
    np.testing.assert_allclose(model.w, [1.5, -1.2], atol=0.08)
    assert abs(model.b + 0.5) < 0.08
    np.testing.assert_allclose(model.logit(X), log_odds, atol=0.3)


def test_logistic_fit_stays_finite_on_separable_classes():
    X = np.r_[-1.0 - np.arange(5.0), 1.0 + np.arange(5.0)][:, None]
    y = np.r_[np.zeros(5), np.ones(5)]
    model = fit_logistic(X, y, l2=1e-2)
    assert np.isfinite(model.w).all()
    assert model.logit(np.array([[3.0]]))[0] > 0 > model.logit(np.array([[-3.0]]))[0]


def test_one_alarm_per_excursion_above_threshold():
    score = np.array([0.0, 2.0, 3.0, 2.5, 0.5, np.nan, 2.0, 2.0, 0.0])
    assert np.flatnonzero(alarm_onsets(score, 1.0)).tolist() == [1, 6]
