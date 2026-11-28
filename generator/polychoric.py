"""Полихорические корреляции: оценка корреляции латентных нормальных переменных
по таблицам сопряжённости порядковых ответов (с попарным исключением пропусков)."""
import numpy as np
from scipy.stats import norm

BIG = 8.0                                   # заменяет ±бесконечность в порогах
R_GRID = np.round(np.arange(-0.98, 0.98 + 1e-9, 0.005), 4)


def thresholds(codes):
    """Пороги латентной переменной по наблюдённым частотам (коды 0..K-1, без пропусков)."""
    k = codes.max() + 1
    cnt = np.bincount(codes, minlength=k)
    cum = np.cumsum(cnt)[:-1] / cnt.sum()
    return np.concatenate([[-BIG], norm.ppf(cum), [BIG]])


def _phi2_all(a, b):
    """Φ2(a_i, b_j; r) для всех r из R_GRID (трапеции по формуле Плакетта). Форма (G, len(a), len(b))."""
    h = a[None, :, None]
    k = b[None, None, :]
    r = R_GRID[:, None, None]
    one = 1.0 - r * r
    dens = np.exp(-(h * h - 2 * r * h * k + k * k) / (2 * one)) / (2 * np.pi * np.sqrt(one))
    i0 = int(np.argmin(np.abs(R_GRID)))      # r = 0
    step = R_GRID[1] - R_GRID[0]
    integ = np.zeros_like(dens)
    # интеграл от 0 до r: накапливаем вправо и влево от нуля
    mid = (dens[1:] + dens[:-1]) * step / 2
    integ[i0 + 1:] = np.cumsum(mid[i0:], axis=0)
    integ[:i0] = -np.cumsum(mid[:i0][::-1], axis=0)[::-1]
    base = norm.cdf(a)[None, :, None] * norm.cdf(b)[None, None, :]
    return base + integ


def polychoric(x, y):
    """x, y — коды категорий (0..K-1), пропуск = -1. Возвращает оценку ρ."""
    ok = (x >= 0) & (y >= 0)
    x, y = x[ok], y[ok]
    # убираем пустые категории
    _, x = np.unique(x, return_inverse=True)
    _, y = np.unique(y, return_inverse=True)
    if x.max() == 0 or y.max() == 0:
        return 0.0
    a, b = thresholds(x), thresholds(y)
    tab = np.zeros((len(a) - 1, len(b) - 1))
    np.add.at(tab, (x, y), 1)
    F = _phi2_all(a, b)
    p = F[:, 1:, 1:] - F[:, :-1, 1:] - F[:, 1:, :-1] + F[:, :-1, :-1]
    ll = (tab[None] * np.log(np.clip(p, 1e-12, None))).sum(axis=(1, 2))
    return float(R_GRID[int(np.argmax(ll))])


def polychoric_matrix(X, progress=None):
    p = X.shape[1]
    R = np.eye(p)
    total = p * (p - 1) // 2
    done = 0
    for i in range(p):
        for j in range(i + 1, p):
            R[i, j] = R[j, i] = polychoric(X[:, i], X[:, j])
            done += 1
        if progress:
            progress(done, total)
    return R


def nearest_pd(R, floor=0.02):
    """Делает матрицу положительно определённой (обрезка собственных чисел) и возвращает к корреляционной."""
    w, V = np.linalg.eigh((R + R.T) / 2)
    w = np.maximum(w, floor)
    S = (V * w) @ V.T
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)
