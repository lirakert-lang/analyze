"""Гауссова копула по реальным ответам.

Каждый ответ (пункт методики, пол, возраст, психиатрический диагноз, тяжесть
хронического заболевания, время прохождения) считается огрублением скрытой
нормальной переменной. Связи между скрытыми переменными оцениваются
полихорическими корреляциями, частоты ответов на каждый вопрос берутся из
реальных данных. Новый респондент — случайная точка из этого многомерного
нормального распределения, условная на заданных поле и возрасте.
"""
import hashlib
import os

import numpy as np
from scipy.stats import norm, truncnorm

from keys import METHODS, METHOD, PHQ_MALE_ITEM, NO_CHRONIC
from polychoric import polychoric_matrix, nearest_pd

MODEL_VERSION = 3
PSEUDO = 0.25          # сглаживание частот: ни разу не встретившийся ответ остаётся возможным, но редким
EIG_FLOOR = 0.02       # минимальное собственное число корреляционной матрицы

INFLUENCE = ['Никак не влияет: я живу как обычно',
             'Немного влияет: есть отдельные трудности, но я справляюсь',
             'Заметно влияет: мне трудно делать многое',
             'Заболевание полностью изменило мою жизнь']

# полный диапазон значений каждой методики
RANGE = {'CSS': range(1, 6), 'IPQ': range(1, 6), 'OHISS': range(1, 6), 'SHAI': range(0, 4),
         'PHQ': range(0, 3), 'SSD': range(0, 5), 'MOCI': range(0, 2)}


def seconds(t):
    h, m, s = map(int, str(t).split(':'))
    return h * 3600 + m * 60 + s


def item_vars():
    return [(m['code'], i) for m in METHODS for i in range(1, m['items'] + 1)]


def build_matrix(records):
    """Матрица кодов (n × p) для оценки корреляций. Пропуск = -1."""
    ages = sorted({r['anketa']['Возраст'] for r in records})
    t = np.log([seconds(r['time']) for r in records])
    t_bins = np.quantile(t, np.linspace(0, 1, 11)[1:-1])
    rows = []
    for r in records:
        a = r['anketa']
        female = a['Пол'] == 'Женский'
        infl = 0 if a['Хроническое заболевание'] == 'Нет' else 1 + INFLUENCE.index(a['Влияние заболевания'])
        row = [int(female), ages.index(a['Возраст']), int(a['Психиатрический диагноз'] != 'Нет'), infl,
               int(np.digitize(np.log(seconds(r['time'])), t_bins))]
        for code, i in item_vars():
            if code == 'PHQ' and i == PHQ_MALE_ITEM and not female:
                row.append(-1)
            else:
                row.append(r['values'][(code, i)] - RANGE[code][0])
        rows.append(row)
    return np.array(rows), ages


def _cut(counts):
    p = (np.asarray(counts, float) + PSEUDO)
    cum = np.cumsum(p)[:-1] / p.sum()
    return norm.ppf(cum)


class Model:
    names = ['sex', 'age', 'psy', 'infl', 'time']

    def __init__(self, src_path, records, cache_dir):
        self.records = records
        X, self.ages = build_matrix(records)
        self.X = X
        self.items = item_vars()
        key = hashlib.sha1(open(src_path, 'rb').read()).hexdigest()[:16]
        cache = os.path.join(cache_dir, f'model_{MODEL_VERSION}_{key}.npz')
        if os.path.exists(cache):
            self.R_raw = np.load(cache)['R']
        else:
            print('Обучение модели на реальных данных (один раз, около минуты)...')
            self.R_raw = polychoric_matrix(X, progress=_progress)
            print()
            np.savez_compressed(cache, R=self.R_raw)
        self.R = nearest_pd(self.R_raw, EIG_FLOOR)
        self._marginals()

    # ------------------------------------------------------------------ частоты
    def _marginals(self):
        X = self.X
        n_age = len(self.ages)
        self.cuts = {}
        # пол: бинарный порог по исходной выборке
        self.cuts['sex'] = norm.ppf([np.mean(X[:, 0] == 0)])
        cnt = np.bincount(X[:, 1], minlength=n_age)
        self.cuts['age'] = norm.ppf(np.cumsum(cnt)[:-1] / cnt.sum())     # без сглаживания: возраст задаётся явно
        self.cuts['psy'] = _cut(np.bincount(X[:, 2], minlength=2))
        self.cuts['infl'] = _cut(np.bincount(X[:, 3], minlength=5))
        for j, (code, i) in enumerate(self.items):
            col = X[:, 5 + j]
            col = col[col >= 0]
            self.cuts[(code, i)] = _cut(np.bincount(col, minlength=len(RANGE[code])))
        # время: сглаженное распределение логарифма времени (ядерная оценка)
        lt = np.log([seconds(r['time']) for r in self.records])
        bw = 0.9 * min(lt.std(ddof=1), (np.quantile(lt, .75) - np.quantile(lt, .25)) / 1.34) * len(lt) ** -0.2
        grid = np.linspace(lt.min() - 4 * bw, lt.max() + 4 * bw, 4000)
        cdf = norm.cdf((grid[:, None] - lt[None, :]) / bw).mean(axis=1)
        self.time_grid, self.time_cdf = grid, cdf
        # возраст по полу (для выбора возраста в заданном диапазоне)
        self.age_by_sex = {}
        for s, label in ((0, 'Мужской'), (1, 'Женский')):
            ages = [r['anketa']['Возраст'] for r in self.records if r['anketa']['Пол'] == label]
            self.age_by_sex[s] = np.array(ages)

    # ------------------------------------------------------------------ возраст
    def age_probs(self, sex, lo, hi):
        """Вероятности возрастов lo..hi для пола: сглаженные частоты реальной выборки,
        за её пределами — плавно убывающий хвост."""
        own = self.age_by_sex[sex]
        pooled = np.array([r['anketa']['Возраст'] for r in self.records])
        amin, amax = pooled.min(), pooled.max()
        ages = np.arange(lo, hi + 1)

        def smooth(a):
            # частота у своего пола + 6 «псевдонаблюдений» по общей выборке (у мужчин наблюдений мало)
            return (own == a).sum() + 6.0 * (pooled == a).mean() + 0.3

        p = []
        for a in ages:
            if amin <= a <= amax:
                v = smooth(a)
            else:
                edge = amin if a < amin else amax
                near = [smooth(e) for e in range(edge - 2, edge + 3) if amin <= e <= amax]
                v = np.mean(near) * 0.88 ** abs(a - edge)
            p.append(v)
        p = np.array(p, float)
        return ages, p / p.sum()

    def _age_cell(self, age):
        """Интервал скрытой переменной возраста. Возраст вне реального диапазона — как крайний."""
        k = int(np.clip(np.searchsorted(self.ages, age), 0, len(self.ages) - 1))
        if age > self.ages[-1]:
            k = len(self.ages) - 1
        c = np.concatenate([[-np.inf], self.cuts['age'], [np.inf]])
        return c[k], c[k + 1]

    # ------------------------------------------------------------------ генерация
    def sample(self, sexes, ages, rng):
        """sexes: массив 0/1 (0 — мужчина), ages: целые. Возвращает скрытые z (n × p)."""
        R = self.R
        n, p = len(sexes), R.shape[0]
        Z = np.zeros((n, p))
        # 1) пол: усечённая нормальная
        c = self.cuts['sex'][0]
        for k, s in enumerate(sexes):
            lo, hi = (-np.inf, c) if s == 0 else (c, np.inf)
            Z[k, 0] = truncnorm.rvs(lo, hi, random_state=rng)
        # 2) возраст | пол
        r01 = R[0, 1]
        sd = np.sqrt(1 - r01 ** 2)
        for k, a in enumerate(ages):
            mu = r01 * Z[k, 0]
            lo, hi = self._age_cell(a)
            Z[k, 1] = truncnorm.rvs((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd, random_state=rng)
        # 3) всё остальное | пол, возраст
        c_idx, r_idx = [0, 1], list(range(2, p))
        Scc = R[np.ix_(c_idx, c_idx)]
        Src = R[np.ix_(r_idx, c_idx)]
        B = Src @ np.linalg.inv(Scc)
        S = R[np.ix_(r_idx, r_idx)] - B @ Src.T
        L = np.linalg.cholesky(S + 1e-9 * np.eye(len(r_idx)))
        Z[:, 2:] = Z[:, :2] @ B.T + rng.standard_normal((n, len(r_idx))) @ L.T
        return Z

    def decode(self, Z, rng):
        """Скрытые значения → коды ответов, время в секундах."""
        out = []
        for z in Z:
            d = {'female': int(z[0] > self.cuts['sex'][0]),
                 'psy': int(np.searchsorted(self.cuts['psy'], z[2])),
                 'infl': int(np.searchsorted(self.cuts['infl'], z[3]))}
            u = norm.cdf(z[4])
            d['seconds'] = int(round(np.exp(np.interp(u, self.time_cdf, self.time_grid))))
            for j, (code, i) in enumerate(self.items):
                d[(code, i)] = RANGE[code][int(np.searchsorted(self.cuts[(code, i)], z[5 + j]))]
            out.append(d)
        return out


def _progress(done, total):
    print(f'\r  {100 * done // total:3d}%', end='', flush=True)
