"""Проверка ключей: пересчитывает баллы всех шкал и сравнивает с баллами в source.xlsx."""
import sys

from data import load_source
from keys import METHODS, score

src = load_source(sys.argv[1] if len(sys.argv) > 1 else 'source.xlsx')
bad = 0
for rec in src['records']:
    for m in METHODS:
        vals = {i: rec['values'][(m['code'], i)] for i in range(1, m['items'] + 1)}
        sc = score(m['code'], vals)
        for s in m['score_cols']:
            if sc[s] != rec['scores'][s]:
                bad += 1
                print(f'строка #{rec["#"]}: {s}: в таблице {rec["scores"][s]}, по ключу {sc[s]}')
print(f'Респондентов: {len(src["records"])}; расхождений: {bad}')
