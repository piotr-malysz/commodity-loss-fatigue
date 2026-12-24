"""Four formulas from the design of bridges, read with prices: a beam, a cable, a column and a spring.

The path is the cumulative log return of a position, so that a loss is a fall for longs and shorts alike."""
import numpy as np
import pandas as pd

from .config import YEAR

BEAM, SPRING = 126, 50          # sessions: length of the beam, and the mean to which the spring pulls


def beam_curvature(path: np.ndarray, vol: np.ndarray, span: int = BEAM) -> np.ndarray:
    """Deflection of a beam, E I w'' = -M: the curvature of the path over the span, by least squares, as the change of
    slope from end to end in daily volatilities."""
    t = np.arange(span, dtype=float)
    weights = np.linalg.pinv(np.column_stack([np.ones(span), t, t * t]))[2]
    out = np.full(path.shape, np.nan)
    if len(path) >= span:
        out[span - 1:] = np.lib.stride_tricks.sliding_window_view(path, span, axis=0) @ weights
    return np.clip(2 * out * span**2 / vol, -50, 50)


def excursions(path: np.ndarray, window: int = YEAR) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sessions since the high of the window and the fall from it, sessions since the low and the rise from it."""
    out = [np.full(path.shape, np.nan) for _ in range(4)]
    if len(path) >= window:
        view = np.lib.stride_tricks.sliding_window_view(path, window, axis=0)[..., ::-1]
        now = path[window - 1:]
        out[0][window - 1:], out[1][window - 1:] = view.argmax(axis=-1), view.max(axis=-1) - now
        out[2][window - 1:], out[3][window - 1:] = view.argmin(axis=-1), now - view.min(axis=-1)
    return tuple(out)


def cable_tension(vol: np.ndarray, since_high: np.ndarray, fall: np.ndarray) -> np.ndarray:
    """Pull in the main cable of a suspension bridge, H = q L^2 / (8 f), in logs: the load is the variance, the span the
    sessions since the high, the sag the fall from it."""
    return np.log(vol**2 * (since_high + 1) ** 2 / (8 * np.maximum(fall, vol / 4)))


def euler_load(vol: np.ndarray, since_low: np.ndarray, rise: np.ndarray) -> np.ndarray:
    """Load of a column over the load at which it buckles, pi^2 E I / L^2, as ln(1 + ratio): the load is the rise from
    the low in daily volatilities, the length the sessions it took."""
    return np.log1p(np.maximum(rise, 0) / vol * since_low**2 / np.pi**2)


def natural_frequency(path: np.ndarray, mean: int = SPRING, window: int = YEAR) -> tuple[np.ndarray, np.ndarray]:
    """Frequency of a mass on a spring, sqrt(k / m) / 2 pi, in logs, and how often the path crosses its mean (Rice
    1944). The stiffness k is how fast the price returns to its mean of 50 sessions, measured over the past year."""
    def average(x):
        return pd.DataFrame(x).rolling(window, min_periods=window // 2).mean().to_numpy()

    x = path - pd.DataFrame(path).rolling(mean).mean().to_numpy()
    before = np.vstack([np.full(path.shape[1], np.nan), x[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        stay = np.clip(average(x * before) / average(before * before), 1e-3, 0.999)
        crossed = np.where(np.isfinite(x * before), np.sign(x) != np.sign(before), np.nan)
    return np.log(np.sqrt(-np.log(stay)) / (2 * np.pi)), average(crossed)
