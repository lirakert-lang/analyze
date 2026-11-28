"""Заполнение анкеты по согласованным правилам.

Скрытая «тяжесть хронического заболевания» из копулы (0 — нет заболевания,
1–4 — степень влияния на жизнь) определяет ответы о заболевании, давности и
влиянии. Частоты мелких «огрехов» заполнения (например, «Нет» заболевания, но
«Никак не влияет» вместо «У меня нет хронических заболеваний») берутся из
реальной выборки.
"""
import collections

import numpy as np

from keys import NO_CHRONIC
from model import INFLUENCE

# Названия заболеваний в стиле реальных ответов (свободный ввод).
# female — только для женщин, psy — только при психиатрическом диагнозе.
DISEASES = [
    # (название, вес, ограничение)
    ('Гастрит', 4, None), ('Хронический гастрит', 2, None), ('Желудочно-кишечное', 3, None),
    ('ЖКТ', 2, None), ('Гастродуоденит', 1, None), ('Рефлюкс', 1, None), ('ГЭРБ', 1, None),
    ('Гастрит и рефлюкс', 1, None), ('Панкреатит', 1, None), ('Холецистит', 1, None),
    ('Синдром раздраженного кишечника', 1, None), ('СРК', 1, None), ('Дискинезия желчевыводящих путей', 1, None),
    ('Эндокринное', 3, None), ('Гипотиреоз', 2, None), ('Аутоиммунный тиреоидит', 1, None),
    ('Сахарный диабет 1 типа', 1, None), ('Инсулинорезистентность', 1, None),
    ('Гипертония', 2, None), ('Гипертоническая болезнь', 1, None), ('Сердечно-сосудистое', 2, None),
    ('Вегето-сосудистая дистония', 1, None), ('ВСД', 1, None), ('Тахикардия', 1, None),
    ('Пролапс митрального клапана', 1, None), ('Аритмия', 1, None),
    ('Анемия', 1, None), ('Железодефицитная анемия', 1, None),
    ('Пиелонефрит', 1, None), ('Хронический цистит', 1, None), ('Почки', 1, None),
    ('Мочевыделительная система', 1, None), ('Камни в почках', 1, None),
    ('Бронхиальная астма', 2, None), ('Аллергия', 2, None), ('Аллергический ринит', 1, None),
    ('Атопический дерматит', 1, None), ('Псориаз', 1, None), ('Экзема', 1, None), ('Акне', 1, None),
    ('Хронический тонзиллит', 1, None), ('Гайморит', 1, None), ('ЛОР', 1, None),
    ('Сколиоз', 1, None), ('Остеохондроз', 1, None), ('Ортопедия', 1, None), ('Плоскостопие', 1, None),
    ('Мигрень', 2, None), ('Близорукость', 1, None), ('Герпес', 1, None),
    ('СПКЯ', 1, 'female'), ('Синдром поликистозных яичников', 1, 'female'), ('Эндометриоз', 1, 'female'),
    ('Гинекологическое', 1, 'female'),
    ('Депрессия', 1, 'psy'), ('Тревожное расстройство', 1, 'psy'), ('БАР', 1, 'psy'),
    ('ПРЛ и депрессия', 1, 'psy'), ('СДВГ', 1, 'psy'), ('ОКР', 1, 'psy'), ('РПП', 1, 'psy'),
]
COMBOS = 0.08      # доля ответов с несколькими заболеваниями через запятую
LOWER = 0.17       # доля ответов с маленькой буквы (как в реальных)


def _fit_probs(records):
    """Частоты из реальной выборки, нужные для анкеты."""
    A = [r['anketa'] for r in records]
    no = [a for a in A if a['Хроническое заболевание'] == 'Нет']
    yes = [a for a in A if a['Хроническое заболевание'] == 'Да']
    f = {}
    f['dur'] = collections.Counter(a['Давность диагноза'] for a in yes)
    f['no_infl_slip'] = collections.Counter(a['Влияние заболевания'] for a in no
                                            if a['Влияние заболевания'] != NO_CHRONIC)
    f['p_no_infl_slip'] = len([a for a in no if a['Влияние заболевания'] != NO_CHRONIC]) / max(len(no), 1)
    f['p_yes_blank'] = len([a for a in yes if not str(a['Заболевание']).strip()]) / max(len(yes), 1)
    f['p_no_named'] = len([a for a in no if str(a['Заболевание']).strip()]) / max(len(no), 1)
    psy = collections.defaultdict(collections.Counter)
    for a in A:
        if a['Психиатрический диагноз'] != 'Нет':
            psy[a['Пол']][a['Психиатрический диагноз']] += 1
    f['psy'] = psy
    return f


def _pick(counter, rng, extra=0.5):
    keys = list(counter)
    p = np.array([counter[k] + extra for k in keys], float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _disease(female, psy, rng):
    allowed = [(n, w) for n, w, lim in DISEASES
               if lim is None or (lim == 'female' and female) or (lim == 'psy' and psy)]
    w = np.array([x[1] for x in allowed], float)

    def one():
        return allowed[rng.choice(len(allowed), p=w / w.sum())][0]

    name = one()
    if rng.random() < COMBOS:
        second = one()
        if second != name:
            name = f'{name}, {second[0].lower() + second[1:] if not second.isupper() else second}'
    if rng.random() < LOWER and not name.split(',')[0].isupper():
        name = name[0].lower() + name[1:]
    return name


class Anketa:
    def __init__(self, records):
        self.f = _fit_probs(records)

    def fill(self, sex_female, age, d, rng):
        f = self.f
        sex = 'Женский' if sex_female else 'Мужской'
        # психиатрический диагноз
        if d['psy']:
            pooled = f['psy']['Женский'] + f['psy']['Мужской']
            own = f['psy'][sex]
            mix = collections.Counter({k: own[k] + 2 * pooled[k] / max(sum(pooled.values()), 1) for k in pooled})
            psy = _pick(mix, rng, extra=0.3)
        else:
            psy = 'Нет'
        # хроническое заболевание
        if d['infl'] == 0:
            chronic, dur = 'Нет', NO_CHRONIC
            infl = NO_CHRONIC
            if rng.random() < f['p_no_infl_slip']:
                infl = _pick(f['no_infl_slip'], rng, extra=0.3)
            name = ''
            if rng.random() < f['p_no_named']:
                name = rng.choice(['Нет', 'нет', 'Не болею', '-']) if rng.random() < 0.45 else _disease(sex_female, psy != 'Нет', rng)
        else:
            chronic = 'Да'
            dur = _pick(f['dur'], rng)
            infl = INFLUENCE[d['infl'] - 1]
            name = '' if rng.random() < f['p_yes_blank'] else _disease(sex_female, psy != 'Нет', rng)
        return {'Пол': sex, 'Возраст': int(age), 'Психиатрический диагноз': psy,
                'Хроническое заболевание': chronic, 'Давность диагноза': dur,
                'Заболевание': name, 'Влияние заболевания': infl}
