"""Кластерный анализ: типы репрезентаций болезни (IPQ-R) и киберхондрия.

Кластеризация — только по 7 шкалам IPQ-R (когнитивные + эмоциональные репрезентации).
Киберхондрия (CSS-12, OHISS) и остальные методики в кластеризацию не входят:
по ним кластеры сравниваются (внешняя валидизация).

Схема: z-стандартизация → иерархический метод Уорда (евклидово расстояние) → выбор
числа кластеров (коэффициенты агломерации, силуэт, Калински–Харабаш, устойчивость
на бутстрепе) → уточнение методом k-средних от центроидов Уорда → профили кластеров →
Краскел–Уоллис + попарные Манн–Уитни (поправка Холма), χ² для анкеты.

Запуск: python\\python.exe generator\\cluster.py → cluster_results.xlsx, dendrogram.png, profiles.png
"""
import os
import sys
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.cluster.vq import kmeans2
from scipy.stats import kruskal, mannwhitneyu, chi2_contingency, f_oneway
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(__file__))
from data import load_source

ROOT = os.path.join(os.path.dirname(__file__), '..')
SEED = 2026

COGNITIVE = ['Длительность заболевания', 'Цикличность', 'Последствия', 'Контроль лечения',
             'Личный контроль', 'Понимание болезни']
EMOTIONAL = ['Эмоциональные репрезентации']
CLUSTER_VARS = COGNITIVE + EMOTIONAL

CSS_TOTAL = 'Общий показатель тяжести киберхондрии'
OUTCOMES = [  # (столбец в source, подпись)
    (CSS_TOTAL, 'CSS-12: общий показатель киберхондрии'),
    ('Чрезмерность', 'CSS-12: чрезмерность'),
    ('Дистресс', 'CSS-12: дистресс'),
    ('Неуверенность', 'CSS-12: неуверенность'),
    ('Компульсивность', 'CSS-12: компульсивность'),
    ('Общий показатель онлайн-поиска информации о здоровье', 'OHISS: онлайн-поиск информации о здоровье'),
]
COVARIATES = [
    ('Общий балл', 'SHAI: общий балл тревоги о здоровье'),
    ('Тревога о здоровье', 'SHAI: тревога о здоровье'),
    ('Бдительность к телесным сенсациям', 'SHAI: бдительность к телесным сенсациям'),
    ('Страх негативных последствий заболевания', 'SHAI: страх негативных последствий'),
    ('Общий балл соматизации', 'PHQ-15: соматизация'),
    ('Общий балл SSD', 'SSD-12: общий балл'),
    ('Когнитивный аспект соматизации', 'SSD-12: когнитивный аспект'),
    ('Эмоциональный аспект соматизации', 'SSD-12: эмоциональный аспект'),
    ('Поведенческий аспект соматизации', 'SSD-12: поведенческий аспект'),
    ('Обсессивно-компульсивная симптоматика', 'MOCI: обсессивно-компульсивная симптоматика'),
    ('Возраст', 'Возраст'),
]
CATEGORICAL = ['Пол', 'Хроническое заболевание', 'Психиатрический диагноз']
# сводное сравнение кластеров по киберхондрии и тревоге о здоровье
MAIN_COMPARE = OUTCOMES + COVARIATES[:4]


# ---------------------------------------------------------------- метрики
def silhouette(Z, labels):
    D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    s = np.zeros(len(Z))
    for i in range(len(Z)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == c].mean() for c in np.unique(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return s.mean()


def calinski_harabasz(Z, labels):
    ks = np.unique(labels)
    n, k = len(Z), len(ks)
    m = Z.mean(0)
    B = sum((labels == c).sum() * ((Z[labels == c].mean(0) - m) ** 2).sum() for c in ks)
    W = sum(((Z[labels == c] - Z[labels == c].mean(0)) ** 2).sum() for c in ks)
    return (B / (k - 1)) / (W / (n - k))


def adjusted_rand(a, b):
    from scipy.special import comb
    ua, ub = np.unique(a), np.unique(b)
    t = np.array([[np.sum((a == i) & (b == j)) for j in ub] for i in ua])
    sc = comb(t, 2).sum()
    sa, sb = comb(t.sum(1), 2).sum(), comb(t.sum(0), 2).sum()
    exp = sa * sb / comb(len(a), 2)
    mx = (sa + sb) / 2
    return (sc - exp) / (mx - exp) if mx != exp else 1.0


def ward_kmeans(Z, k):
    """Двухэтапная процедура: Уорд → k-средних от центроидов Уорда."""
    lab_w = fcluster(linkage(Z, 'ward'), k, 'maxclust') - 1
    cent = np.array([Z[lab_w == c].mean(0) for c in range(k)])
    cent, lab = kmeans2(Z, cent, minit='matrix', iter=100)
    return lab_w, lab


def bootstrap_stability(Z, k, B=200, rng=None):
    """Средний ARI между решением на всей выборке и на бутстреп-подвыборках (по общим наблюдениям)."""
    _, full = ward_kmeans(Z, k)
    out = []
    for _ in range(B):
        idx = rng.choice(len(Z), len(Z), replace=True)
        u = np.unique(idx)
        _, lab = ward_kmeans(Z[u], k)
        out.append(adjusted_rand(full[u], lab))
    return np.mean(out), np.std(out)


# ---------------------------------------------------------------- статистика
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def epsilon_sq(H, n):
    return H / ((n ** 2 - 1) / (n + 1))


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''


def fmt_p(p):
    return '< 0,001' if p < .001 else f'{p:.3f}'.replace('.', ',')


# ---------------------------------------------------------------- основной расчёт
def main():
    rng = np.random.default_rng(SEED)
    R = load_source(os.path.join(ROOT, 'source.xlsx'))['records']
    for r in R:
        r['scores']['Общий балл SSD'] = sum(r['scores'][s] for s in
                                            ['Когнитивный аспект соматизации', 'Эмоциональный аспект соматизации',
                                             'Поведенческий аспект соматизации'])
        r['scores']['Возраст'] = r['anketa']['Возраст']

    X = np.array([[r['scores'][v] for v in CLUSTER_VARS] for r in R], float)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    n = len(Z)

    # --- выбор числа кластеров
    L = linkage(Z, 'ward')
    heights = L[::-1, 2]   # высоты последних слияний: heights[k-1] — переход от k к k-1 кластерам… (k=1 → 2)
    choice = []
    for k in range(2, 7):
        lab_w, lab = ward_kmeans(Z, k)
        sizes = np.bincount(lab, minlength=k)
        ari_m, ari_sd = bootstrap_stability(Z, k, B=200, rng=rng)
        choice.append(dict(k=k, jump=heights[k - 2] - heights[k - 1], height=heights[k - 2],
                           sil_w=silhouette(Z, lab_w), sil=silhouette(Z, lab),
                           ch=calinski_harabasz(Z, lab), ari=ari_m, ari_sd=ari_sd,
                           sizes=sizes, agree=adjusted_rand(lab_w, lab)))
    for c in choice:
        print(f"k={c['k']}: скачок={c['jump']:.2f} силуэт(Уорд)={c['sil_w']:.3f} силуэт(k-ср)={c['sil']:.3f} "
              f"CH={c['ch']:.1f} ARI-бутстреп={c['ari']:.2f}±{c['ari_sd']:.2f} размеры={c['sizes'].tolist()}")

    K = int(os.environ.get('K', 0)) or K_FINAL
    lab_w, lab = ward_kmeans(Z, K)
    # нумерация кластеров по возрастанию эмоциональных репрезентаций
    order = np.argsort([Z[lab == c, -1].mean() for c in range(K)])
    remap = {old: new for new, old in enumerate(order)}
    lab = np.array([remap[l] for l in lab])
    print('Выбрано k =', K, 'размеры', np.bincount(lab).tolist())

    return dict(R=R, X=X, Z=Z, L=L, lab=lab, lab_w=lab_w, K=K, choice=choice)


# Формально (силуэт, CH, скачок коэффициента агломерации) лучшее — k = 2, но оно лишь делит
# выборку на «низкую/высокую угрозу». Решение k = 3 устойчиво (ARI ≥ 0,6), кластеры
# соразмерны (36–40 чел.), и оно отделяет «контролируемую» хроническую болезнь от
# «угрожающей» — это прямо отвечает на вопрос о роли когнитивных и эмоциональных репрезентаций.
K_FINAL = 3
NAMES = {3: ['Низкая значимость болезни', 'Контролируемая болезнь', 'Угрожающая болезнь']}
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']   # категориальные слоты 1–4 (dataviz)
MARKERS = ['o', 's', '^', 'D']


def cluster_names(K):
    return [f'{i + 1}. {n}' for i, n in enumerate(NAMES.get(K, [f'Кластер {i + 1}' for i in range(K)]))]


def compare(y, lab, K):
    """Краскел–Уоллис + попарные Манн–Уитни (Холм), ранговая бисериальная r."""
    groups = [y[lab == c] for c in range(K)]
    H, p = kruskal(*groups)
    pairs = list(combinations(range(K), 2))
    raw, rbs = [], []
    for a, b in pairs:
        U, pp = mannwhitneyu(groups[a], groups[b], alternative='two-sided')
        raw.append(pp)
        rbs.append(1 - 2 * U / (len(groups[a]) * len(groups[b])))   # > 0: во втором кластере выше
    return dict(groups=groups, H=H, p=p, eps=epsilon_sq(H, len(y)),
                post=[(a, b, pa, r) for (a, b), pa, r in zip(pairs, holm(raw), rbs)])


# ---------------------------------------------------------------- Excel
BOLD = Font(bold=True)
HEAD = PatternFill('solid', fgColor='DDEBF7')
SIG = PatternFill('solid', fgColor='FFF2CC')


def put_table(ws, row, title, header, rows, note=None, sig_col=None):
    ws.cell(row, 1, title).font = Font(bold=True, size=12)
    row += 1
    for j, h in enumerate(header, 1):
        c = ws.cell(row, j, h)
        c.font, c.fill = BOLD, HEAD
        c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
    for r in rows:
        row += 1
        for j, v in enumerate(r, 1):
            c = ws.cell(row, j, v)
            if isinstance(v, float):
                c.number_format = '0.00'
        if sig_col is not None and isinstance(r[sig_col], str) and r[sig_col].endswith('*'):
            for j in range(1, len(r) + 1):
                ws.cell(row, j).fill = SIG
    if note:
        row += 1
        ws.cell(row, 1, note).alignment = Alignment(wrap_text=False)
        ws.cell(row, 1).font = Font(italic=True, size=9)
    return row + 2


def widths(ws, first=46, rest=15):
    ws.column_dimensions['A'].width = first
    for j in range(2, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(j)].width = rest


def desc(g):
    return f'{np.median(g):.1f} ({np.mean(g):.1f} ± {np.std(g, ddof=1):.1f})'.replace('.', ',')


def scale_rows(R, lab, K, items, names):
    rows = []
    for v, label in items:
        y = np.array([r['scores'][v] for r in R], float)
        t = compare(y, lab, K)
        post = '; '.join(f'{a + 1}–{b + 1}: p {"" if pa < .001 else "= "}{fmt_p(pa)}{stars(pa)}, r = {r:+.2f}'.replace('.', ',')
                         for a, b, pa, r in t['post'])
        rows.append([label] + [desc(g) for g in t['groups']] +
                    [round(t['H'], 2), fmt_p(t['p']) + stars(t['p']), round(t['eps'], 3), post])
    return rows


def write_excel(res, path):
    R, X, Z, lab, K = res['R'], res['X'], res['Z'], res['lab'], res['K']
    names = cluster_names(K)
    sizes = np.bincount(lab, minlength=K)
    hdr_n = [f'{nm}\n(n = {s})' for nm, s in zip(names, sizes)]
    wb = openpyxl.Workbook()

    # 1. Выбор числа кластеров
    ws = wb.active
    ws.title = '1 Число кластеров'
    rows = [[c['k'], round(c['height'], 2), round(c['jump'], 2), round(c['sil_w'], 3), round(c['sil'], 3),
             round(c['ch'], 1), f"{c['ari']:.2f} ± {c['ari_sd']:.2f}".replace('.', ','), round(c['agree'], 2),
             ' / '.join(map(str, c['sizes']))] for c in res['choice']]
    r = put_table(ws, 1, 'Критерии выбора числа кластеров (Уорд → k-средних, 7 шкал IPQ-R, z-оценки)',
                  ['k', 'Коэф. агломерации (слияние k→k−1)', 'Скачок коэффициента', 'Силуэт (Уорд)',
                   'Силуэт (k-средних)', 'Индекс Калински–Харабаша', 'Устойчивость: ARI на 200 бутстреп-выборках',
                   'Согласие Уорд / k-средних (ARI)', 'Размеры кластеров'], rows,
                  note='Силуэт и CH: больше — лучше; ARI ≥ 0,60 — приемлемая устойчивость, ≥ 0,75 — хорошая.')
    ws.cell(r, 1, f'Принято решение k = {K}. Формально лучше k = 2 (наибольший силуэт и скачок), но это деление '
                  'на «низкую/высокую угрозу»; k = 3 устойчиво (ARI ≈ 0,7), кластеры соразмерны и содержательно '
                  'различаются: «контролируемая» и «угрожающая» болезнь при одинаковой доле хронически больных.')
    ws.cell(r + 1, 1, 'Значения силуэта < 0,25 указывают на слабую выраженность кластерной структуры: '
                      'типы — это зоны континуума, а не резко отделённые группы.')
    widths(ws, 8, 17)
    ws.row_dimensions[2].height = 60

    # 2. Профили кластеров по IPQ-R
    ws = wb.create_sheet('2 Профили IPQ-R')
    rows = []
    for j, v in enumerate(CLUSTER_VARS):
        F, p = f_oneway(*[X[lab == c, j] for c in range(K)])
        ss_b = sum((lab == c).sum() * (X[lab == c, j].mean() - X[:, j].mean()) ** 2 for c in range(K))
        eta = ss_b / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        kind = 'эмоц.' if v in EMOTIONAL else 'когн.'
        rows.append([f'{v} ({kind})'] +
                    [f'{X[lab == c, j].mean():.1f} ± {X[lab == c, j].std(ddof=1):.1f}'.replace('.', ',') for c in range(K)] +
                    [round(Z[lab == c, j].mean(), 2) for c in range(K)] + [round(F, 1), round(eta, 2)])
    r = put_table(ws, 1, 'Профили кластеров по шкалам IPQ-R',
                  ['Шкала'] + [f'{h}\nM ± SD' for h in hdr_n] + [f'{nm}\nz' for nm in names] + ['F', 'η²'], rows,
                  note='z — среднее стандартизованное значение (0 — среднее по выборке). F и η² показывают вклад '
                       'шкалы в разделение; p не приводится: кластеры построены по этим же переменным.')
    descr = {
        3: ['1 — «Низкая значимость болезни»: болезнь воспринимается как кратковременная, без серьёзных последствий, '
            'слабо эмоционально окрашена; почти все — без хронических заболеваний.',
            '2 — «Контролируемая болезнь»: болезнь длительная, последствия умеренные, но высокий личный контроль '
            'и понимание болезни, эмоции умеренные (адаптивная модель).',
            '3 — «Угрожающая болезнь»: длительная, циклическая, с тяжёлыми последствиями, низкие личный контроль, '
            'контроль лечения и понимание, выраженные негативные эмоции (дезадаптивная модель).'],
    }
    for i, t in enumerate(descr.get(K, [])):
        ws.cell(r + i, 1, t)
    widths(ws, 40, 16)
    ws.row_dimensions[2].height = 48

    # 3. Киберхондрия
    ws = wb.create_sheet('3 Киберхондрия')
    hdr = ['Показатель'] + [f'{h}\nMe (M ± SD)' for h in hdr_n] + ['H Краскела–Уоллиса', 'p', 'ε²',
                                                                    'Попарно (Манн–Уитни, поправка Холма; r — ранговая бисериальная)']
    note = ('* p < 0,05; ** p < 0,01; *** p < 0,001. ε²: 0,01 — слабый, 0,08 — средний, 0,26 — сильный эффект. '
            'r > 0 — выше во втором кластере пары.')
    put_table(ws, 1, 'Различия кластеров по киберхондрии (CSS-12) и онлайн-поиску информации о здоровье (OHISS)',
              hdr, scale_rows(R, lab, K, OUTCOMES, names), note=note, sig_col=K + 2)
    widths(ws, 44, 20)
    ws.column_dimensions[get_column_letter(K + 5)].width = 70
    ws.row_dimensions[2].height = 48

    # 4. Сопутствующие показатели
    ws = wb.create_sheet('4 Другие методики')
    put_table(ws, 1, 'Различия кластеров по тревоге о здоровье, соматизации, ОКС и возрасту',
              hdr, scale_rows(R, lab, K, COVARIATES, names), note=note, sig_col=K + 2)
    widths(ws, 44, 20)
    ws.column_dimensions[get_column_letter(K + 5)].width = 70
    ws.row_dimensions[2].height = 48

    # 4а. Сводное сравнение CSS-12, OHISS, SHAI
    ws = wb.create_sheet('4а CSS-OHISS-SHAI')
    rows = scale_rows(R, lab, K, MAIN_COMPARE, names)
    p_all = [compare(np.array([x['scores'][v] for x in R], float), lab, K)['p'] for v, _ in MAIN_COMPARE]
    for row, pa in zip(rows, holm(p_all)):
        row.insert(K + 3, fmt_p(pa) + stars(pa))
    put_table(ws, 1, 'Сравнение кластеров по шкалам CSS-12, OHISS и SHAI',
              hdr[:K + 3] + ['p с поправкой Холма\n(по 10 шкалам)'] + hdr[K + 3:], rows,
              note=note + ' Поправка Холма по 10 шкалам контролирует множественность сравнений.', sig_col=K + 3)
    widths(ws, 44, 20)
    ws.column_dimensions[get_column_letter(K + 6)].width = 70
    ws.row_dimensions[2].height = 48

    # 5. Анкета
    ws = wb.create_sheet('5 Анкета')
    r = 1
    for f in CATEGORICAL:
        cats = sorted({x['anketa'][f] for x in R})
        t = np.array([[sum(1 for x, l in zip(R, lab) if l == c and x['anketa'][f] == a) for a in cats]
                      for c in range(K)])
        chi2, p, dof, exp = chi2_contingency(t)
        V = np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))
        rows = [[nm] + [f'{t[c, i]} ({100 * t[c, i] / t[c].sum():.0f} %)' for i in range(len(cats))]
                for c, nm in enumerate(names)]
        r = put_table(ws, r, f, ['Кластер'] + cats, rows,
                      note=(f'χ² = {chi2:.2f}, df = {dof}, p = {fmt_p(p)}{stars(p)}, V Крамера = {V:.2f}'
                            + ('; ожидаемые частоты < 5 — интерпретировать осторожно' if (exp < 5).any() else ''))
                           .replace('.', ','))
    widths(ws, 30, 22)

    # 6. Принадлежность к кластерам (для переноса в JASP)
    ws = wb.create_sheet('6 Кластер респондента')
    head = ['№', 'Кластер', 'Название кластера'] + CLUSTER_VARS + [f'z {v}' for v in CLUSTER_VARS]
    for j, h in enumerate(head, 1):
        ws.cell(1, j, h).font = BOLD
    for i, x in enumerate(R):
        ws.append([x['#'], int(lab[i]) + 1, names[lab[i]]] + X[i].tolist() + [round(z, 3) for z in Z[i]])
    widths(ws, 6, 14)
    ws.column_dimensions['C'].width = 30

    wb.save(path)


# ---------------------------------------------------------------- графики
def plots(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#52514e',
                         'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                         'axes.spines.top': False, 'axes.spines.right': False})
    R, Z, L, lab, K = res['R'], res['Z'], res['L'], res['lab'], res['K']
    names = cluster_names(K)

    # дендрограмма
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    cut = (L[-K, 2] + L[-K + 1, 2]) / 2
    dendrogram(L, ax=ax, no_labels=True, color_threshold=0, above_threshold_color='#52514e')
    ax.axhline(cut, color='#0b0b0b', lw=1, ls='--')
    ax.text(ax.get_xlim()[1], cut, f'уровень разреза: k = {K}', va='bottom', ha='right', color='#0b0b0b')
    ax.set_ylabel('Расстояние (метод Уорда)')
    ax.set_title('Дендрограмма: 115 респондентов, 7 шкал IPQ-R', loc='left', fontsize=11)
    ax.yaxis.grid(True, color='#e6e5e0', lw=.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'dendrogram.png'))
    plt.close(fig)

    # профили (средние z)
    short = ['Длитель-\nность', 'Циклич-\nность', 'Послед-\nствия', 'Контроль\nлечения', 'Личный\nконтроль',
             'Понимание\nболезни', 'Эмоциональные\nрепрезентации']
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    xs = np.arange(len(CLUSTER_VARS))
    ax.axhline(0, color='#8a8984', lw=.8)
    ax.axvspan(len(COGNITIVE) - .5, len(CLUSTER_VARS) - .5, color='#f0efec', zorder=0)
    ax.text(2.5, 1.32, 'Когнитивные репрезентации', ha='center', color='#52514e', fontsize=9)
    ax.text(6, 1.32, 'Эмоциональные', ha='center', color='#52514e', fontsize=9)
    for c in range(K):
        m = Z[lab == c].mean(0)
        ax.plot(xs, m, color=COLORS[c], lw=2, marker=MARKERS[c], ms=8, mec='white', mew=1.5,
                label=f'{names[c]} (n = {(lab == c).sum()})')
    ax.set_xticks(xs, short)
    ax.set_ylim(-1.5, 1.5)
    ax.set_ylabel('Среднее, z-оценки')
    ax.yaxis.grid(True, color='#e6e5e0', lw=.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=K, fontsize=9)
    ax.set_title('Профили кластеров по шкалам IPQ-R', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'profiles.png'))
    plt.close(fig)

    # сводное сравнение CSS-12, OHISS, SHAI в z-оценках
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    labels = [lbl for _, lbl in MAIN_COMPARE]
    ys = np.arange(len(MAIN_COMPARE))[::-1]
    ax.axvline(0, color='#8a8984', lw=.8)
    for i, (v, _) in enumerate(MAIN_COMPARE):
        y = np.array([x['scores'][v] for x in R], float)
        z = (y - y.mean()) / y.std(ddof=1)
        ms = [z[lab == c].mean() for c in range(K)]
        ax.plot([min(ms), max(ms)], [ys[i]] * 2, color='#c3c2b7', lw=2, zorder=1)
        for c in range(K):
            ax.scatter(ms[c], ys[i], s=70, color=COLORS[c], marker=MARKERS[c], edgecolor='white', lw=1.2,
                       zorder=3, label=f'{names[c]} (n = {(lab == c).sum()})' if i == 0 else None)
        t = compare(y, lab, K)
        ax.text(1.02, ys[i], f'ε² = {t["eps"]:.2f}{stars(t["p"])}'.replace('.', ','), va='center',
                fontsize=9, color='#52514e', transform=ax.get_yaxis_transform())
    ax.axhline(ys[len(OUTCOMES) - 1] - .5, color='#e6e5e0', lw=1)
    ax.axhline(ys[len(OUTCOMES) - 2] - .5, color='#e6e5e0', lw=1)
    ax.set_yticks(ys, labels)
    ax.set_xlabel('Среднее в кластере, z-оценки (0 — среднее по выборке)')
    ax.xaxis.grid(True, color='#e6e5e0', lw=.6)
    ax.set_axisbelow(True)
    fig.legend(frameon=False, loc='lower center', ncol=K, fontsize=9)
    fig.suptitle('Кластеры по киберхондрии (CSS-12), онлайн-поиску (OHISS) и тревоге о здоровье (SHAI)',
                 x=.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(os.path.join(ROOT, 'css_ohiss_shai_by_cluster.png'))
    plt.close(fig)

    # киберхондрия по кластерам
    y = np.array([x['scores'][CSS_TOTAL] for x in R], float)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=200)
    rng = np.random.default_rng(1)
    for c in range(K):
        g = y[lab == c]
        ax.boxplot(g, positions=[c], widths=.45, showfliers=False, medianprops=dict(color=COLORS[c], lw=2),
                   boxprops=dict(color='#52514e'), whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
        ax.scatter(c + rng.uniform(-.17, .17, len(g)), g, s=18, color=COLORS[c], alpha=.55,
                   marker=MARKERS[c], edgecolor='none', zorder=3)
    ax.set_xticks(range(K), [n.replace('. ', '.\n', 1) for n in names])
    ax.set_ylabel('CSS-12, общий показатель')
    ax.yaxis.grid(True, color='#e6e5e0', lw=.6)
    ax.set_axisbelow(True)
    t = compare(y, lab, K)
    ax.set_title(f'Тяжесть киберхондрии в кластерах\nH = {t["H"]:.1f}, p {"" if t["p"] < .001 else "= "}'
                 f'{fmt_p(t["p"])}, ε² = {t["eps"]:.2f}'
                 .replace('.', ','), loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'cyberchondria_by_cluster.png'))
    plt.close(fig)


if __name__ == '__main__':
    res = main()
    write_excel(res, os.path.join(ROOT, 'cluster_results.xlsx'))
    plots(res)
    print('Готово: cluster_results.xlsx, dendrogram.png, profiles.png, cyberchondria_by_cluster.png')
