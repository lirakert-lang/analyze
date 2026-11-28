"""Чтение source.xlsx в удобную структуру."""
import openpyxl

from keys import ANKETA, METHODS, item_value


def column_layout(top, hdr):
    """Сопоставляет столбцы таблицы с полями: ('#'), ('time'), ('anketa', поле), ('score', код, шкала), ('item', код, №)."""
    layout = []
    j = 0
    layout.append(('#',))
    layout.append(('time',))
    for f in ANKETA:
        layout.append(('anketa', f))
    j = 2 + len(ANKETA)
    for m in METHODS:
        if not str(top[j] or '').strip().startswith(m['title'].strip()[:20]):
            raise ValueError(f'Ожидался блок «{m["title"]}» в столбце {j + 1}, найдено «{top[j]}»')
        for s in m['score_cols']:
            if str(hdr[j]).strip() != s:
                raise ValueError(f'Столбец {j + 1}: ожидалось «{s}», найдено «{hdr[j]}»')
            layout.append(('score', m['code'], s))
            j += 1
        for i in range(1, m['items'] + 1):
            if str(hdr[j]).strip() != f'Вопрос № {i}':
                raise ValueError(f'Столбец {j + 1}: ожидалось «Вопрос № {i}», найдено «{hdr[j]}»')
            layout.append(('item', m['code'], i))
            j += 1
    if j != len(hdr):
        raise ValueError(f'Лишние столбцы: {len(hdr) - j}')
    return layout


def load_source(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    top, hdr = rows[0], rows[1]
    layout = column_layout(top, hdr)
    records = []
    for r in rows[2:]:
        if r[0] is None and all(v in (None, '') for v in r):
            continue
        rec = {'answers': {}, 'values': {}, 'scores': {}, 'anketa': {}}
        for key, v in zip(layout, r):
            if key[0] == '#':
                rec['#'] = v
            elif key[0] == 'time':
                rec['time'] = v
            elif key[0] == 'anketa':
                rec['anketa'][key[1]] = '' if v is None else v
            elif key[0] == 'score':
                rec['scores'][key[2]] = v
            else:
                rec['answers'][(key[1], key[2])] = v
                rec['values'][(key[1], key[2])] = item_value(key[1], key[2], v)
        records.append(rec)
    return dict(top=top, hdr=hdr, layout=layout, records=records, workbook=wb)
