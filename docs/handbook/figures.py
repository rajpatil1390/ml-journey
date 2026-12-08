"""Figures drawn from the committed data, models and model cards.

The numbers come straight from the repo, so a figure cannot drift away from its module.
"""

import importlib
import json
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from components import dot, dumbbells, label, line, mark, ring, scaler, square, svg

ROOT = Path(__file__).resolve().parents[2]


def card(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


NLP = card("06-nlp/models/radar_card.json")
MOODS = card("05-clustering/models/mood_card.json")
FAIR = card("09-real-world/models/fairness_metrics.json")


@contextmanager
def module(folder):
    """Import from one module's `src` package. Every module has its own, so forget it afterwards."""
    sys.path.insert(0, str(ROOT / folder))
    try:
        yield lambda name: importlib.import_module(f"src.{name}")
    finally:
        sys.path.remove(str(ROOT / folder))
        for name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
            del sys.modules[name]


def baseline(w, h):
    return line([(0, h), (w, h)], "var(--navy)", 1.5)


# ---- 02: predicted against actual price on the held-out 20% ----


@cache
def held_out_prices():
    with module("02-regression") as src:
        data, models = src("data"), src("models")
        prices = data.clean_price_data(data.load_raw())
        train, test = models.split_price_data(prices)
        numeric, categorical = models.PRICE_FEATURE_SETS["DayOfYear + Variety + City + Package"]
        columns = [*numeric, *categorical]
        fit = models.build_price_model(numeric, categorical, 2, models.category_lists(prices, categorical))
        predicted = fit.fit(train[columns], train["Price"]).predict(test[columns])
        error = models.regression_metrics(test["Price"], predicted)["MAE"]
    assert round(error, 2) == 1.49, error  # the README's value
    return test["Price"].to_numpy(), np.asarray(predicted)


def price_scatter(w, h, r=5, ticks=()):
    actual, predicted = held_out_prices()
    both = np.concatenate([actual, predicted])
    left = 44 if ticks else 0
    x, y = scaler(both, left + 12, w - 12), scaler(both, h - 10, 8)
    ends = np.array([both.min(), both.max()])
    body = line(list(zip(x(ends), y(ends), strict=True)), "var(--pale)", 2)
    body += "".join(dot(a, b, r, width=r / 4) for a, b in zip(x(actual), y(predicted), strict=True))
    body += line([(left, h), (w, h)], "var(--navy)", 1.5)
    for t in ticks:
        body += label(x(t), h + 28, t, anchor="middle", fill="var(--ink2)", kind="axis")
        body += label(left - 10, y(t) + 8, t, anchor="end", fill="var(--ink2)", kind="axis")
    if ticks:
        body += line([(left, 0), (left, h)], "var(--navy)", 1.5)
        h += 32
    return svg(w, h, body, label="Pumpkin prices: predicted against actual on held-out rows")


# ---- 03: two of the seven inputs for three of the 22 crops ----


def crop_scatter(w, h, r=4.5, every=3, names=False):
    crops = pd.read_csv(ROOT / "03-web-app/data/Crop_recommendation.csv")
    kinds = {"rice": 0, "coffee": 1, "maize": 2}
    crops = crops[crops["label"].isin(list(kinds))]
    right = 110 if names else 10
    x, y = scaler(crops["N"], 14, w - right), scaler(crops["rainfall"], h - 12, 34 if names else 8)
    body = "".join(
        mark(kinds[c.label], float(x(c.N)), float(y(c.rainfall)), r) for c in crops.iloc[::every].itertuples()
    )
    body += baseline(w, h)
    if names:
        body += line([(0, 30), (0, h)], "var(--navy)", 1.5) + label(0, 18, "Rainfall", fill="var(--ink2)")
        body += label(w, h + 28, "Soil nitrogen", anchor="end", fill="var(--ink2)")
        for crop in kinds:
            rows = crops[crops["label"] == crop]
            body += label(float(x(rows["N"].max())) + 16, float(y(rows["rainfall"].mean())) + 8, crop.capitalize(), 600)
        h += 32
    return svg(w, h, body, label="Soil nitrogen and rainfall for rice, coffee and maize rows")


# ---- 04: the six cuisine models (README, Results) ----

CUISINE = [  # model; accuracy, macro F1 and Indian F1 without the leak; macro F1 the lesson's way
    ("Logistic regression", 0.786, 0.761, 0.937, 0.808),
    ("Random forest", 0.778, 0.752, 0.926, 0.828),
    ("RBF SVC", 0.770, 0.745, 0.920, 0.815),
    ("Linear SVC", 0.747, 0.717, 0.927, 0.785),
    ("AdaBoost", 0.682, 0.658, 0.865, 0.660),
    ("KNN", 0.657, 0.639, 0.845, 0.726),
]


def small_bars(w, h):
    body = "".join(
        f'<rect x="0" y="{6 + i * 23}" width="{row[2] * w:.1f}" height="12" fill="var(--c)" opacity="{1 if i == 0 else 0.42}"/>'
        for i, row in enumerate(CUISINE)
    )
    return svg(w, h, body + line([(0, 0), (0, h)], "var(--navy)", 1.5), label="Macro F1 of six cuisine models")


# ---- 05: the PCA map of the 176 songs, from the saved scaler, model and PCA ----

MOOD_LOOK = [  # fill, outline, outline width; in the order of the cluster numbers
    ("var(--c)", "var(--cream)", 1),
    ("var(--cream)", "var(--c)", 2.5),
    ("#B9A0C6", "var(--cream)", 1),
    ("var(--navy)", "var(--cream)", 1),
    ("var(--cream)", "var(--navy)", 2.5),
]


def song_map(w, h, r):
    with module("05-clustering") as src:
        songs, features = src("data").load_lata(), src("features")
        models = ROOT / "05-clustering/models"
        scaled = features.scale(songs, joblib.load(models / "scaler.joblib"))
        labels = joblib.load(models / "kmeans.joblib").predict(scaled)
        points = np.asarray(joblib.load(models / "pca.joblib").transform(scaled))
    assert np.bincount(labels).tolist() == [MOODS["moods"][str(k)]["songs"] for k in range(5)]
    x, y = scaler(points[:, 0], 6, w - 6), scaler(points[:, 1], h - 8, 6)
    body = "".join(dot(x(p[0]), y(p[1]), r, *MOOD_LOOK[k]) for p, k in zip(points, labels, strict=True))
    return svg(w, h, body + baseline(w, h), label="Map of 176 songs in five groups")


def mood_legend():
    rows = "".join(
        f'<p style="display:flex;gap:12px;align-items:center;margin:5px 0"><svg width="22" height="22" style="flex:none">{dot(11, 11, 8, *MOOD_LOOK[k])}</svg>'
        f"<span>{MOODS['moods'][str(k)]['name'].replace('&', 'and')}: {MOODS['moods'][str(k)]['songs']}</span></p>"
        for k in range(5)
    )
    return f'<div style="font-size:22px">{rows}</div>'


# ---- 06 and 09: pairs of values ----


def f1_rows():
    total = NLP["n_reviews"]
    vader, ours = NLP["cv_scores"]["VADER (word list)"], NLP["cv_scores"]["Linear SVC"]
    return [
        (n.capitalize(), f"{NLP['class_counts'][n] / total:.1%} of reviews", vader[f"f1_{n}_mean"], ours[f"f1_{n}_mean"])
        for n in ("negative", "neutral", "positive")
    ]


def area_rows():
    before, after = (
        FAIR["audits"]["strict"]["Property_Area"][k]["groups"] for k in ("with_sensitive", "threshold_dp")
    )
    return [(a, "", before[a]["selection_rate"], after[a]["selection_rate"]) for a in ("Rural", "Urban", "Semiurban")]


def area_chart(w=520, label_w=136, row=48):
    alt = "Approval rate by property area, before and after the repair"
    return dumbbells(area_rows(), ("Before", "After"), w, label_w, row, 0.4, 0.95, (0.5, 0.7, 0.9), alt=alt)


def small_pairs(rows, w, h, low, alt):
    def x(v):
        return 10 + (v - low) / (1 - low) * (w - 20)

    body = ""
    for i, (_, _, first, then) in enumerate(rows):
        y = 28 + i * 45
        body += line([(0, y), (w, y)], "var(--hair)", 1.5) + line([(x(first), y), (x(then), y)], "var(--c)", 3)
        body += ring(x(first), y, 6.5) + dot(x(then), y, 7.5)
    return svg(w, h, body + baseline(w, h), label=alt)


# ---- 07: All India, 25 March to 30 June 2020 ----


def lockdown(w, h, names=False):
    """Actual demand, and the model's estimate without the lockdown."""
    daily = pd.read_csv(ROOT / "07-timeseries/models/lockdown_daily.csv", parse_dates=["date"])
    daily = daily[daily["state"] == "All India"].reset_index(drop=True)
    left = 74 if names else 0
    x = scaler(daily.index, left, w, 0)
    y = scaler(daily[["actual", "counterfactual"]].to_numpy(), h - 10, 36 if names else 8)
    top, low = (list(zip(x(daily.index), y(daily[c]), strict=True)) for c in ("counterfactual", "actual"))
    area = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in [*top, *low[::-1]]) + "z"
    body = ""
    if names:
        for t in (2500, 3000, 3500, 4000):
            body += line([(left, y(t)), (w, y(t))], "var(--hair)", 1.5)
            body += label(0, y(t) + 8, f"{t:,}", fill="var(--ink2)", kind="axis")
    body += f'<path d="{area}" fill="var(--c)" opacity=".14"/>'
    body += line(top, "var(--navy)", 2) + line(low, "var(--c)", 3) + line([(left, h), (w, h)], "var(--navy)", 1.5)
    if names:
        body += label(left + 6, 18, "Expected without the lockdown (estimate)", 600)
        body += label(x(5), y(daily["actual"][5]) - 26, "Actual", 600)
        for name, day in (("April", "2020-04-01"), ("May", "2020-05-01"), ("June", "2020-06-01")):
            at = float(x(int(daily.index[daily["date"] == day][0])))
            body += line([(at, h), (at, h + 10)], "var(--navy)", 1.5) + label(at + 8, h + 28, name, fill="var(--ink2)")
        h += 32
    return svg(w, h, body, label="India's electricity demand in the 2020 lockdown, actual and expected")


# ---- 08: the Mumbai grid with the learned routes ----


@cache
def mumbai():
    with module("08-reinforcement") as src:
        env, learning = src("dabbawala_env"), src("qlearning")
        tables = learning.load_q_tables(ROOT / "08-reinforcement/models/q_tables.npz")
        routes = {p: learning.greedy_route(tables[p][0]).path for p in (0.0, 0.3)}
        return env.MUMBAI_MAP[:-1], routes  # the last row of the map is a solid wall


def cells(grid):
    return [(r, c, tile) for r, row in enumerate(grid) for c, tile in enumerate(row)]


def small_map(w, h):
    """The cover version: a plain grid with the start, the jams and the learned route (dry)."""
    grid, routes = mumbai()
    sx, sy = w / len(grid[0]), h / len(grid)
    body = "".join(
        f'<rect x="{c * sx:.1f}" y="{r * sy:.1f}" width="{sx:.1f}" height="{sy:.1f}" fill="{"var(--hair)" if tile == "#" else "none"}" stroke="var(--rule)"/>'
        for r, c, tile in cells(grid)
    )
    body += "".join(square((c + 0.5) * sx, (r + 0.5) * sy, 6) for r, c, tile in cells(grid) if tile == "J")
    route = [((c + 0.5) * sx, (r + 0.5) * sy) for r, c in routes[0.0]]
    body += line(route, "var(--c)", 5) + ring(*route[0], 7) + dot(*route[-1], 8)
    return svg(w, h, body, label="The Mumbai grid: start, traffic jams and the learned route")


def pothole(x, y):
    return dot(x, y, 8, "var(--cream)", "var(--navy)", 3)


def big_map():
    """The map with both learned routes; streets and symbols are named on the right."""
    grid, routes = mumbai()
    s, t, left = 50, 35, 530

    def at(r, c):
        return (c + 0.5) * s, (r + 0.5) * t

    body = "".join(
        f'<rect x="{c * s}" y="{r * t}" width="{s + 0.5}" height="{t + 0.5}" fill="var(--hair)"/>'
        for r, c, tile in cells(grid)
        if tile == "#"
    )
    body += line([at(*cell) for cell in routes[0.3]], "var(--navy)", 4, "1 10")
    body += line([at(*cell) for cell in routes[0.0]], "var(--c)", 5)
    body += "".join(square(*at(r, c), 10) for r, c, tile in cells(grid) if tile == "J")
    body += "".join(pothole(*at(r, c)) for r, c, tile in cells(grid) if tile == "P")
    body += ring(*at(5, 0), 12) + dot(*at(5, 9), 13)
    y = [(r + 0.5) * t for r in range(len(grid))]
    body += label(left, y[0] + 8, "Sea-face road: 19 moves, clear", 600)
    body += line([(left, y[1] + 8), (left + 44, y[1] + 8)], "var(--navy)", 4, "1 10")
    body += label(left + 60, y[1] + 16, "learned in heavy rain")
    body += line([(left, y[2] + 8), (left + 44, y[2] + 8)], "var(--c)", 5) + label(left + 60, y[2] + 16, "learned when dry")
    body += ring(left + 14, y[3] + 8, 10) + label(left + 34, y[3] + 16, "station")
    body += dot(left + 154, y[3] + 8, 11) + label(left + 174, y[3] + 16, "office")
    body += label(left, y[5] + 8, "Main road: 9 moves, three jams", 600)
    body += square(left + 14, y[6] + 6, 9) + label(left + 34, y[6] + 14, "jam")
    body += pothole(left + 154, y[6] + 6) + label(left + 174, y[6] + 14, "pothole")
    body += label(left, y[8] + 8, "Pothole lane: 15 moves", 600)
    return svg(936, t * len(grid), body, label="Three streets from the station to the office, and the learned routes")


def cover_plots():
    w, h = 210, 146
    return {
        "02": price_scatter(w, h, 3.6),
        "03": crop_scatter(w, h),
        "04": small_bars(w, h),
        "05": song_map(w, h, 4.2),
        "06": small_pairs(f1_rows(), w, h, 0, "F1 per class, word list and trained model"),
        "07": lockdown(w, h),
        "08": small_map(w, h),
        "09": small_pairs(area_rows(), w, h, 0.4, "Approval rates before and after the repair"),
    }
