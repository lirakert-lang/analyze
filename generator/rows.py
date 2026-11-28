"""Сборка строки таблицы (в порядке столбцов source.xlsx) из ответов."""
from keys import METHOD, SHAI_OPTIONS, CSS_LEVELS, IPQ_LEVELS, OHISS_LEVELS, SSD_LEVELS, MOCI_LEVELS, \
    PHQ_PREFIX, PHQ_MALE_ITEM, PHQ_MALE_ANSWER, score

_LEVEL_TEXT = {code: {v: k for k, v in lv.items()} for code, lv in
               (('CSS', CSS_LEVELS), ('IPQ', IPQ_LEVELS), ('OHISS', OHISS_LEVELS),
                ('SSD', SSD_LEVELS), ('MOCI', MOCI_LEVELS))}


class AnswerText:
    """Текст ответа по значению. Для PHQ-15 окончание («беспокоила/беспокоил/…») берётся из реальных ответов."""

    def __init__(self, records):
        self.seen = {}
        for r in records:
            for key, text in r['answers'].items():
                self.seen.setdefault(key, {}).setdefault(r['values'][key], text)

    def __call__(self, code, item, value, female=True):
        if code == 'PHQ' and item == PHQ_MALE_ITEM and (not female or value == 0):
            return PHQ_MALE_ANSWER
        if (code, item) in self.seen and value in self.seen[(code, item)]:
            return self.seen[(code, item)][value]
        if code == 'SHAI':
            return SHAI_OPTIONS[item][value]
        if code == 'PHQ':
            some = next(iter(self.seen[(code, item)].values()))
            ending = some.split()[-1]
            prefix = [p for p, v in PHQ_PREFIX.items() if v == value][0]
            return f'{prefix} {ending}'
        return _LEVEL_TEXT[code][value]


def scores_of(values):
    """values: {(код, №): значение} → {шкала: балл} по всем методикам."""
    out = {}
    for code, m in METHOD.items():
        out.update(score(code, {i: values[(code, i)] for i in range(1, m['items'] + 1)}))
    return out


def make_row(layout, number, time_str, anketa, values, text, female):
    sc = scores_of(values)
    row = []
    for key in layout:
        if key[0] == '#':
            row.append(number)
        elif key[0] == 'time':
            row.append(time_str)
        elif key[0] == 'anketa':
            row.append(anketa[key[1]])
        elif key[0] == 'score':
            row.append(sc[key[2]])
        else:
            row.append(text(key[1], key[2], values[(key[1], key[2])], female))
    return row, sc
