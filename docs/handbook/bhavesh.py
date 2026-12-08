"""Bhavesh's chapters: 03 web app, 05 clustering, 07 time series, 09 responsible AI."""

import numpy as np
import pandas as pd
from components import (
    Flow,
    bars,
    brackets,
    chapter,
    columns,
    cross,
    dot,
    equation,
    facts,
    figure,
    frac,
    frame,
    group,
    hero,
    label,
    line,
    live_line,
    mark,
    mi,
    mn,
    mo,
    note,
    plain,
    ring,
    scaler,
    sub,
    sup,
    svg,
    table,
    title,
    total,
    trend,
    var,
)
from figures import FAIR, MOODS, ROOT, area_chart, crop_scatter

# ---- Chapter 3: Fasal Salah ----


def concept_03():
    tree = (
        Flow(936, 258)
        .node("a", 300, 0, 260, 60, "Rain above 180?")
        .node("b", 546, 98, 260, 60, "Rain above 110?")
        .node("rice", 80, 98, 200, 60, "<b>Rice</b>", "solid")
        .node("coffee", 426, 198, 200, 58, "<b>Coffee</b>", "solid")
        .node("maize", 726, 198, 200, 58, "<b>Maize</b>", "solid")
        .edge("a", "rice", "lt", via=((180, 30),), label="yes", at=(240, 22))
        .edge("a", "b", "rt", via=((676, 30),), label="no", at=(618, 22))
        .edge("b", "coffee", "lt", via=((526, 128),), label="yes", at=(496, 150))
        .edge("b", "maize", "rt", via=((826, 128),), label="no", at=(850, 150))
    )
    t = mi("T")
    blocks = [
        title("Many trees, one vote", "A decision tree asks yes or no questions until it reaches an answer. A random forest asks many different trees and combines them."),
        f'<div data-n="made-up">{figure("Figure 3.1", tree.svg("A small decision tree for three crops"), "Illustrative. A tiny tree with made-up cut points for three crops.")}</div>',
        columns(
            equation("3.1", mi("G"), mo("="), mn(1), mo("−"), total(mi("c")), f"<msubsup>{mi('p')}{mi('c')}{mn(2)}</msubsup>"),
            f"<p><b>Gini impurity</b> picks the questions. {var('p', 'c')} is the share of crop {var('c')} in a group. A pure group has G = 0. "
            '<span data-n="made-up">Made-up: 8 rice, 2 maize: 1 − (0.8² + 0.2²) = 0.32.</span></p>'.replace("G = 0", '<span data-n="label">G = 0</span>'),
            "440px 1fr", rule=True, align="center",
        ),
        columns(
            equation("3.2", mi("P"), brackets(mi("c")), mo("="), frac(mn(1), t), total(group(mi("t"), mo("="), mn(1)), t), sub(mi("P"), mi("t")), brackets(mi("c"))),
            f"<p><b>The forest</b> averages the probabilities of its {var('T')} trees. Each tree sees a random sample of the rows and only some of the "
            "inputs at each question. So their mistakes differ, and the average is steadier.</p>",
            "440px 1fr", rule=True, align="center",
        ),
        columns(
            note("In our project", "300 trees and 22 crops. The app shows the three most likely crops, because many fields suit several."),
            note("Common mistake", "Scaling inputs for a tree. It only asks “above or below?”, so the scale does not matter. KNN does need it."),
        ),
    ]  # fmt: skip
    return chapter("03", "concept", blocks, "03-web-app/README.md; Breiman (2001) for random forests")


def project_03():
    flow = (
        Flow(936, 282)
        .node("data", 0, 0, 280, 96, "<b>Crop dataset</b><br>2,200 rows, 22 crops")
        .node("cv", 328, 0, 280, 96, "<b>Compare three models</b><br>5-fold CV on 80%")
        .node("test", 656, 0, 280, 96, "<b>Random forest wins</b><br>checked on 440 rows")
        .node("save", 656, 178, 280, 96, "<b>Refit and save</b><br>model + version card")
        .node("apps", 328, 178, 280, 96, "<b>Two web apps</b><br>Streamlit and Flask")
        .node("out", 0, 178, 280, 96, "<b>Top three crops</b><br>Rice / चावल", "solid")
        .edge("data", "cv")
        .edge("cv", "test")
        .edge("test", "save", "bt")
        .edge("save", "apps", "lr")
        .edge("apps", "out", "lr")
    )
    blocks = [
        title("How Fasal Salah works", "Choosing the crop is one of the biggest decisions a farmer makes each season. <i>Fasal salah</i> means “crop advice”."),
        figure("Figure 3.2", flow.svg("Pipeline of the crop recommender"), "From a table of fields to a web app in English and Hindi."),
        facts((
            ("Data", "Crop Recommendation Dataset by Atharva Ingle, on Kaggle"),
            ("Inputs", "N, P, K, temperature, humidity, pH and rainfall"),
            ("Size", "100 rows for each of the 22 crops, nothing missing"),
            ("Licence", "Apache 2.0, so the file is in the repo with credit"),
        )),
        plain("The hand-over is the hard part", "The lesson’s real topic is the web app. The app must build its input row exactly as in training: the same columns, the same order, the same encoding. The same saved model runs in Flask, as in the lesson, and in Streamlit."),
        note("A bug our version card caught", "The first training run silently used scikit-learn 1.9.0 instead of the pinned 1.9.1. We noticed because the saved model card lists the version."),
        live_line("03"),
    ]  # fmt: skip
    return chapter("03", "project", blocks, "03-web-app/README.md, Dataset and Highlights")


def results_03():
    rows = [
        ("Logistic regression", "5-fold CV", "0.968 ± 0.007", "0.968"),
        ("KNN, k = 5", "5-fold CV", "0.965 ± 0.012", "0.965"),
        ("Random forest, 300 trees", "5-fold CV", "0.994 ± 0.006", "0.994"),
        ("Final: random forest", "440 test rows", "0.993", "0.993"),
    ]
    blocks = [
        title("Why 99% is not a triumph", size=50),
        table("Table 3.1", "22 balanced crops. Pure guessing would get 4.5%.", ("Model", "Scored on", "Accuracy", "Macro-F1"), rows, best=(3,), numeric=(2, 3)),
        columns(
            figure("Figure 3.3", crop_scatter(500, 270, 6, 1, names=True), "Every row of three crops, on two of the seven inputs."),
            plain("How to read it", "Each crop fills its own neat block, because the rows were generated and not measured. Real fields are messier. So the score says how well the model separates this dataset."),
            "500px 1fr", rule=True,
        ),
        plain("Limitations", "The N, P and K values have no clear unit, so farmers cannot type in their Soil Health Card. The model ignores season, irrigation, region and market prices. It is a learning project, not farm advice."),
        note("Interview angle", "<b>“0.993. Is that too good to be true?”</b> For real farms, yes. The test rows come from the same synthetic dataset as the training rows. To know how it does on a new field, we would need real soil tests and real harvest results."),
    ]  # fmt: skip
    return chapter("03", "results", blocks, "03-web-app/README.md and data/Crop_recommendation.csv")


# ---- Chapter 5: Lata Sur Sangam ----


def toy_clusters():
    """Made-up points in three overlapping groups, and a full K-Means run from a poor start."""
    rng = np.random.default_rng(4)
    middles = ((1.5, 1.4), (4.5, 1.2), (3.1, 3.4))
    points = np.vstack([rng.normal(m, (0.62, 0.55), (11, 2)) for m in middles])
    start = np.array([[0.6, 3.2], [3.0, 0.9], [5.2, 2.9]])

    def nearest(centres):
        return np.linalg.norm(points[:, None] - centres, axis=2).argmin(axis=1)

    centres = start
    while True:
        labels = nearest(centres)
        moved = np.array([points[labels == k].mean(axis=0) for k in range(3)])
        if np.allclose(moved, centres):
            return points, start, nearest(start), centres, labels
        centres = moved


POINTS, START, FIRST, CENTRES, LABELS = toy_clusters()


def kmeans_steps():
    w, h, gap = 290, 210, 33
    everything = np.vstack([POINTS, START])
    fx, fy = scaler(everything[:, 0], 14, w - 14), scaler(everything[:, 1], h - 14, 14)

    def at(p):
        return float(fx(p[0])), float(fy(p[1]))

    centres = "".join(cross(*at(c)) for c in START)
    panels = (
        "".join(dot(*at(p), 6, "var(--pale)") for p in POINTS) + centres,
        "".join(line([at(p), at(START[k])], "var(--rule)", 1.5) for p, k in zip(POINTS, FIRST, strict=True))
        + "".join(mark(k, *at(p)) for p, k in zip(POINTS, FIRST, strict=True))
        + centres,
        "".join(mark(k, *at(p)) for p, k in zip(POINTS, LABELS, strict=True))
        + "".join(line([at(a), at(b)], "var(--navy)", 2, "2 7") for a, b in zip(START, CENTRES, strict=True))
        + "".join(cross(*at(c)) for c in CENTRES),
    )
    body = "".join(f'<g transform="translate({i * (w + gap)} 0)">{frame(w, h)}{p}</g>' for i, p in enumerate(panels))
    return svg(936, h, body, label="K-Means in three steps")


def silhouette_example():
    """One made-up point with its distances: (drawing, a, b, s). The shown digits give the shown s."""
    gaps = np.linalg.norm(POINTS[:, None] - POINTS, axis=2)
    scores = {}
    for i in np.flatnonzero(LABELS == 0):
        a = gaps[i][(LABELS == 0) & (np.arange(len(POINTS)) != i)].mean()
        near = min((1, 2), key=lambda k: gaps[i][LABELS == k].mean())
        b = gaps[i][LABELS == near].mean()
        scores[i] = (a, b, (b - a) / max(a, b), near)
    pick = min(scores, key=lambda i: abs(scores[i][2] - 0.55))
    a, b, s, near = scores[pick]
    a, b = round(a, 3), round(b, 3)
    assert round((b - a) / max(a, b), 3) == round(s, 3)
    w, h = 430, 232
    fx, fy = scaler(POINTS[:, 0], 16, w - 16), scaler(POINTS[:, 1], h - 16, 16)

    def at(p):
        return float(fx(p[0])), float(fy(p[1]))

    here, body = at(POINTS[pick]), frame(w, h)
    for p, k in zip(POINTS, LABELS, strict=True):
        if k == near:
            body += line([here, at(p)], "var(--navy)", 1.5, "3 6")
        elif k == 0:
            body += line([here, at(p)], "var(--c)", 2.5)
    body += "".join(mark(k, *at(p), faded=k not in (0, near)) for p, k in zip(POINTS, LABELS, strict=True))
    body += dot(*here, 11, "var(--c)", "var(--navy)", 4)
    return svg(w, h, body, label="Distances from one point to its own and to the nearest other cluster"), a, b, s


def concept_05():
    drawing, a, b, s = silhouette_example()
    inertia = equation(
        "5.1", mi("J"), mo("="), total(group(mi("j"), mo("="), mn(1)), mi("k")),
        total(group(sub(mi("x"), mi("i")), mo("∈"), sub(mi("C"), mi("j")))),
        sup(group(mo("‖"), sub(mi("x"), mi("i")), mo("−"), sub(mi("μ"), mi("j")), mo("‖")), mn(2)),
    )  # fmt: skip
    silhouette = equation("5.2", mi("s"), mo("="), frac(group(mi("b"), mo("−"), mi("a")), group(mi("max"), brackets(mi("a"), mo(","), mi("b")))), size=38)
    steps = (
        "<b>1. Start.</b> Place k centres (here k = 3).",
        "<b>2. Assign.</b> Each point joins its nearest centre.",
        "<b>3. Move</b> each centre to the mean of its points. Repeat.",
    )
    blocks = [
        title(
            "K-Means and the silhouette",
            "Clustering groups similar things when nobody has labelled them. K-Means finds the groups. "
            "The silhouette score says how clearly they are separated.",
        ),
        '<div class="fig">' + kmeans_steps()
        + f'<div class="steps" data-n="label">{"".join(f"<p>{t}</p>" for t in steps)}</div>'
        + '<p class="cap"><b data-n="label">Figure 5.1.</b> Illustrative, made-up points. The last panel shows the final groups.</p></div>',
        columns(
            inertia,
            f"<p>{var('J')} is the <b>inertia</b>: the total squared distance to the centres. Each step lowers it or stops. "
            "A bad start can end badly, so we run it 20 times and keep the best.</p>",
            "456px 1fr", rule=True, align="center",
        ),
        columns(
            figure("Figure 5.2", drawing, "Illustrative, made-up points. One point, its cluster (solid lines) and the nearest other (dotted)."),
            silhouette
            + f'<p style="margin-top:8px">{var("a")}: mean distance to its own cluster<br>{var("b")}: same, for the nearest other cluster</p>'
            + f'<p style="margin-top:6px" data-n="made-up">Here {var("a")} = {a:.3f} and {var("b")} = {b:.3f},<br>so {var("s")} = {s:.3f}.</p>'
            + '<p style="margin-top:6px" data-n="label"><b>Near 1:</b> well inside. <b>Near 0:</b> on a border. <b>Below 0:</b> probably in the wrong cluster.</p>',
            "430px 1fr", rule=True,
        ),
        columns(
            note("In our project", f"{MOODS['songs']} songs, k = {MOODS['k']}, mean silhouette {MOODS['silhouette']:.3f}. Low, because the moods overlap."),
            note("Common mistake", "Not scaling. Tempo (70 to 200) would drown features that run 0 to 1. We use StandardScaler."),
        ),
    ]  # fmt: skip
    return chapter("05", "concept", blocks, "05-clustering/README.md; Lloyd (1982); Rousseeuw (1987)")


def project_05():
    flow = (
        Flow(936, 282)
        .node("songs", 0, 0, 280, 96, "<b>176 songs</b><br>Spotify audio features")
        .node("scale", 328, 0, 280, 96, "<b>Pick five, then scale</b><br>so all count equally")
        .node("k", 656, 0, 280, 96, "<b>Choose k</b><br>three signals")
        .node("means", 656, 178, 280, 96, "<b>K-Means, k = 5</b><br>five groups of songs")
        .node("name", 328, 178, 280, 96, "<b>Name each mood</b><br>from its averages")
        .node("out", 0, 178, 280, 96, "<b>App</b><br>mood + similar songs", "solid")
        .edge("songs", "scale")
        .edge("scale", "k")
        .edge("k", "means", "bt")
        .edge("means", "name", "lr")
        .edge("name", "out", "lr")
    )
    blocks = [
        title("How Lata Sur Sangam works", "Lata Mangeshkar sang for Hindi films for over seven decades. Pick a song you love, and the app finds five that sound like it."),
        figure("Figure 5.3", flow.svg("Pipeline of the song moods"), "The five features: danceability, energy, valence, acousticness and tempo."),
        facts((
            ("Data", "Lata Mangeshkar Songs on Spotify, by Rahil Parikh on Kaggle"),
            ("Size", "176 songs with 16 columns, nothing missing"),
            ("Labels", "None. Nobody has marked the mood of these songs"),
            ("Licence", "CC0. The data is in the repo, without the lyrics"),
        )),
        plain("Why we removed the lyrics", "The file also had the full words of every song. Lyrics belong to their writers and music labels. A CC0 tag on Kaggle cannot give that right away, and clustering does not need them."),
        note("A trap in the dates", "The “release date” belongs to the Spotify album, not to the song. <i>Lag Ja Gale</i> (1964) is dated 2018. So songs dated 1990 or later share one bucket, “mostly re-issues”. Otherwise we would have shown a late-career boom that never happened."),
        live_line("05"),
    ]  # fmt: skip
    return chapter("05", "project", blocks, "05-clustering/README.md, Dataset and Approach")


def results_05():
    scan = [(2, 706.2, 0.194, 0.71), (3, 594.2, 0.193, 0.58), (4, 502.3, 0.213, 0.64), (5, 425.5, 0.225, 0.94), (6, 381.6, 0.210, 0.80), (7, 346.9, 0.221, 0.84), (8, 324.2, 0.204, 0.56), (9, 311.4, 0.202, 0.62), (10, 294.0, 0.191, 0.53)]  # fmt: skip
    ks, inertia, silhouette, stability = zip(*scan, strict=True)
    charts = (
        trend("Inertia (elbow)", ks, inertia, 5, "425.5", (2, 5, 10), h=215, right=True),
        trend("Silhouette", ks, silhouette, 5, "0.225", (2, 5, 10), h=215),
        trend("Stability", ks, stability, 5, "0.94", (2, 5, 10), h=215),
    )
    moods = [
        ("Soulful and melancholic", "39", "lowest energy and valence"),
        ("Slow romantic", "43", "slowest tempo, full sound"),
        ("Upbeat and playful", "43", "most danceable, happiest"),
        ("Modern studio sound", "14", "least acoustic: production, not mood"),
        ("Lilting and swaying", "37", "fast tempo, often in 3/4 time"),
    ]
    blocks = [
        title("Five moods that overlap", size=50),
        figure("Figure 5.4", f'<div class="steps">{"".join(f"<div>{c}</div>" for c in charts)}</div>', "Three signals for k = 2 to 10. All three favour k = 5."),
        plain("How to read it", "Inertia always falls, so look for the bend. The silhouette is highest at 5. Stability compares ten random starts: at k = 5 they find almost the same groups. At k = 3 and 4 the groups depend on luck (0.58 and 0.64)."),
        table("Table 5.1", "The five groups. The names are our interpretation.", ("Mood", "Songs", "What defines it"), moods, numeric=()),
        plain("Limitations", "A second method (agglomerative clustering) agrees only partly: 0.256 on a scale where 1 is identical. The features are Spotify’s own estimates."),
        note("Interview angle", "<b>“A silhouette of 0.225 is low. Is your clustering bad?”</b> It is honest. Moods flow into each other, and 0.2 to 0.3 is typical for such data. The lesson’s unscaled run scores 0.547, but only because one wide column decides everything."),
    ]  # fmt: skip
    return chapter("05", "results", blocks, "05-clustering/README.md, Results and Limitations")


# ---- Chapter 7: Urja Drishti ----


def weeks():
    """All India demand in eight calm weeks, and the change from the day before."""
    power = pd.read_csv(ROOT / "07-timeseries/data/india_energy_met_2017_2021.csv", parse_dates=["date"])
    power = power[power["state"] == "All India"].set_index("date")["energy_met_mu"]["2020-01-05":"2020-02-29"]
    change = power.diff().iloc[1:]
    w, h, gap = 450, 190, 36
    body = ""
    for i, (name, values) in enumerate((("Demand per day", power), ("Change from the day before", change))):
        fx, fy = scaler(range(len(values)), 10, w - 10, 0), scaler(values, h - 12, 44)
        points = list(zip(fx(range(len(values))), fy(values), strict=True))
        panel = label(0, 18, name, 600)
        if i:
            panel += line([(0, fy(0)), (w, fy(0))], "var(--rule)", 1.5)
        panel += line(points, "var(--c)", 3) + line([(0, h), (w, h)], "var(--navy)", 1.5)
        panel += "".join(dot(*p, 5, "var(--navy)") for p, day in zip(points, values.index, strict=True) if day.dayofweek == 6)
        body += f'<g transform="translate({i * (w + gap)} 0)">{panel}</g>'
    return svg(936, h, body, label="Eight weeks of demand, and the daily change")


def concept_07():
    def y(i):
        return sub(mi("w"), group(mi("t"), mo("−"), mn(i)))

    def e(i):
        return sub(mi("e"), group(mi("t"), mo("−"), mn(i)))

    phi, theta = mi("φ"), mi("θ")
    blocks = [
        title("Forecasting from the past", "A time series is a list of values in time order. Never shuffle it: the test period must come after the training period."),
        figure("Figure 7.1", weeks(), "All India, January and February 2020. Dots are Sundays, when demand dips."),
        columns(
            equation("7.1", sub(mi("w"), mi("t")), mo("="), sub(mi("y"), mi("t")), mo("−"), sub(mi("y"), group(mi("t"), mo("−"), mn(1)))),
            "<p><b>Differencing.</b> Use the change from yesterday, not the value. The trend disappears, and the pattern stays.</p>",
            "440px 1fr", rule=True, align="center",
        ),
        equation("7.2", sub(mi("w"), mi("t")), mo("≈"), sub(phi, mn(1)), y(1), mo("+"), sub(phi, mn(2)), y(2), mo("+"), sub(phi, mn(7)), y(7), mo("+"), sub(theta, mn(1)), e(1), mo("+"), sub(theta, mn(7)), e(7), size=35)
        + f'<p style="margin-top:10px" data-n="label"><b>SARIMA</b> forecasts a change from recent changes {var("w")}, recent forecast errors {var("e")}, and the same weekday last week (lag 7). Cross terms are left out.</p>',
        columns(
            equation("7.3", mi("MAPE"), mo("="), frac(mn("100%"), mi("n")), total(mi("t")), "<mrow><mo>|</mo>", frac(group(sub(mi("y"), mi("t")), mo("−"), f"<msub><mover>{mi('y')}<mo>^</mo></mover>{mi('t')}</msub>"), sub(mi("y"), mi("t"))), "<mo>|</mo></mrow>"),
            "<p><b>MAPE</b> is the average miss in percent. It lets us compare a big state with a small one.</p>",
            "500px 1fr", rule=True, align="center",
        ),
        columns(
            note("In our project", "SARIMA(2,1,1)(1,0,1,7) on the logarithm of demand, one model per state."),
            note("Common mistake", "No baseline. “Next Monday = last Monday” is free, and hard to beat."),
        ),
    ]  # fmt: skip
    return chapter("07", "concept", blocks, "07-timeseries/README.md and data/india_energy_met_2017_2021.csv")


def project_07():
    flow = (
        Flow(936, 282)
        .node("kaggle", 0, 0, 280, 96, "<b>Kaggle file</b><br>3 of 503 dates correct")
        .node("grid", 328, 0, 280, 96, "<b>Grid-India reports</b><br>2017 to 2021, 34 states")
        .node("fore", 656, 0, 280, 96, "<b>Forecast track</b><br>four models, 14 days")
        .node("lock", 328, 178, 280, 96, "<b>Lockdown track</b><br>train to 14 March 2020")
        .node("test", 0, 178, 280, 96, "<b>Placebo test</b><br>24 windows in 2019")
        .node("out", 656, 178, 280, 96, "<b>App</b><br>forecast and impact", "solid")
        .edge("kaggle", "grid", label="", dash="6 6")
        .edge("grid", "fore")
        .edge("grid", "lock", "bt")
        .edge("test", "lock")
        .edge("fore", "out", "bt")
        .edge("lock", "out")
    )
    blocks = [
        title("How Urja Drishti works", "The grid must match supply and demand every day, state by state. And what did the 2020 lockdown change?"),
        figure("Figure 7.2", flow.svg("Pipeline of the electricity project"), "We dropped the Kaggle file (dashed) after checking its dates."),
        facts((
            ("Data", "Grid-India daily reports, collated by Robbie Andrew"),
            ("Size", "63,841 rows: 34 states and the All India total, 1,826 days"),
            ("Target", "Energy met per day in MU (million units, 1 MU = 1 GWh)"),
            ("Licence", "None stated. We commit a small slice and cite the source"),
        )),
        plain("The numbers were real, the dates were not", "Our first dataset had weeks labelled 2019 with lockdown-level demand. We compared it with the official reports. 502 of 503 days match a real day exactly, but only 3 date labels are right. The weeks had been shuffled."),
        note("A placebo test", "Before we trusted the lockdown estimate, we ran the method on 24 windows in 2019, when nothing special happened. It over-forecast by 2.4%. We corrected for that, and built the interval from its misses."),
        live_line("07"),
    ]  # fmt: skip
    return chapter("07", "project", blocks, "07-timeseries/README.md, Dataset, Approach and Limitations")


def results_07():
    rows = [
        ("Naive (tomorrow = today)", "2.71%", "5.37%", "8"),
        ("Seasonal naive (same weekday)", "2.69%", "5.66%", "1"),
        ("SARIMA (in the app)", "2.66%", "5.27%", "16"),
        ("SVR", "3.78%", "5.22%", "9"),
    ]
    months = [("25–31 March", -26.1), ("April", -24.0), ("May", -13.8), ("June", -7.5)]
    blocks = [
        title("A near tie, and a 16% drop", size=50),
        table("Table 7.1", "Forecasts 14 days ahead, January and February 2020. MAPE: lower is better.", ("Model", "All India", "Median state", "States won"), rows, best=(2,), numeric=(1, 2, 3)),
        plain("How to read it", "For All India, SARIMA is at most 0.05 points ahead of the free baselines. We still use it: it is best in 16 of 34 states, and its 90% intervals held 95% of the actual days."),
        columns(
            figure("Figure 7.3", bars(months, 520, 166, 40, (0, 1, 2, 3), shown="−{:.1f}%", alt="Estimated drop by month").replace("−-", "−"), "Estimated change in demand, All India, 2020."),
            plain("The lockdown", "Over the whole period, India used an estimated 15.8% less electricity than expected. The 90% interval is −19.3% to −8.3%. Factory areas fell most."),
            "520px 1fr", rule=True,
        ),
        plain("Limitations", "The impact is a model estimate, not a measurement. There is no weather data. In 12 states the interval includes 0%. A simpler method (last year × growth) gives −19.5%, just outside our interval."),
        note("Interview angle", "<b>“How can you measure a 2020 without a lockdown?”</b> We cannot, we can only estimate it. Train on the years before, forecast the lockdown months, and compare with what happened. Always give the interval with the number."),
    ]  # fmt: skip
    return chapter("07", "results", blocks, "07-timeseries/README.md, Results and Limitations")


# ---- Chapter 9: Nyay Lens ----

# Made-up scores of ten people per group; True = the past lender approved them.
GROUP_A = [(0.35, 0), (0.45, 0), (0.60, 0), (0.72, 1), (0.76, 0), (0.80, 1), (0.84, 1), (0.88, 1), (0.92, 1), (0.96, 1)]
GROUP_B = [(0.30, 0), (0.38, 0), (0.46, 1), (0.53, 0), (0.60, 1), (0.66, 0), (0.74, 1), (0.81, 1), (0.87, 1), (0.94, 0)]


def rates(people, cut=0.70):
    """Approval rate, TPR and FPR of one group."""
    yes = [bool(past) for _, past in people]
    ok = [score >= cut for score, _ in people]
    approved = [o for o, y in zip(ok, yes, strict=True) if y]
    rejected = [o for o, y in zip(ok, yes, strict=True) if not y]
    return sum(ok) / len(ok), sum(approved) / len(approved), sum(rejected) / len(rejected)


def cut_off():
    def x(score):
        return 130 + (score - 0.25) / 0.75 * 630

    body = line([(x(0.70), 4), (x(0.70), 148)], "var(--navy)", 2.5) + label(x(0.70), 176, "cut-off 0.70", anchor="middle")
    for name, people, y in (("Group 1", GROUP_A, 44), ("Group 2", GROUP_B, 112)):
        body += label(0, y + 8, name, 600) + line([(130, y), (756, y)], "var(--hair)", 2)
        body += "".join((dot(x(s), y, 11) if past else ring(x(s), y, 10)) for s, past in people)
        body += label(936, y + 8, f"{rates(people)[0]:.0%} approved", anchor="end")
    return svg(936, 184, body, label="Two groups, one cut-off, different approval rates")


def concept_09():
    (rate1, tpr1, fpr1), (rate2, tpr2, fpr2) = rates(GROUP_A), rates(GROUP_B)
    dp, eo = abs(rate1 - rate2), max(abs(tpr1 - tpr2), abs(fpr1 - fpr2))

    def spread(letter):
        return group(mi("max"), "<mspace width='.1em'></mspace>", mi(letter), mo("−"), mi("min"), "<mspace width='.1em'></mspace>", mi(letter))

    blocks = [
        title("Two ways to be fair", "A model gives every applicant a score. A cut-off turns the score into yes or no. Then we compare groups of people."),
        f'<div data-n="made-up">{figure("Figure 9.1", cut_off(), "Illustrative, made-up people. Filled: the past lender said yes. Open: no.")}</div>',
        columns(
            equation("9.1", mi("DP gap"), mo("="), spread("approval rate")).replace("<mi>approval rate</mi>", "<mi>SR</mi>"),
            "<p><b>Demographic parity:</b> every group has the same approval rate (selection rate, SR). "
            f'<span data-n="made-up">Here: {rate1:.1f} − {rate2:.1f} = {dp:.1f}.</span></p>',
            "480px 1fr", rule=True, align="center",
        ),
        columns(
            equation("9.2", mi("EO gap"), mo("="), mi("max"), brackets(mi("ΔTPR"), mo(","), mi("ΔFPR")), size=34),
            "<p><b>Equalized odds:</b> every group has the same error rates. TPR: share approved among people the lender approved. FPR: "
            f'among the rejected. <span data-n="made-up">Here: max({abs(tpr1 - tpr2):.1f}, {abs(fpr1 - fpr2):.2f}) = {eo:.1f}.</span></p>',
            "480px 1fr", rule=True, align="center",
        ),
        plain("They can pull apart", "We saw it for property area at cut-off 0.50. Repairing the approval gap (0.038 → 0.010) widened the error-rate gap (0.105 → 0.150). Repairing error rates did the opposite. When past approval rates differ, no useful model can satisfy both. People must choose."),
        columns(
            note("In our project", "We audit by gender, marital status and property area, at two cut-offs: 0.50 and 0.70."),
            note("Common mistake", "Looking only at accuracy. Ours was 80.5%, and it hid who was left out."),
        ),
    ]  # fmt: skip
    return chapter("09", "concept", blocks, "09-real-world/README.md, Approach, Results and lessons")


def project_09():
    flow = (
        Flow(936, 282)
        .node("data", 0, 0, 280, 96, "<b>614 applications</b><br>stay on our machine")
        .node("models", 328, 0, 280, 96, "<b>Three models</b><br>A, B and C")
        .node("audit", 656, 0, 280, 96, "<b>Audit per group</b><br>at 0.50 and 0.70")
        .node("fix", 656, 178, 280, 96, "<b>Repair the gap</b><br>with fairlearn")
        .node("again", 328, 178, 280, 96, "<b>Audit again</b><br>who gains, who pays?")
        .node("out", 0, 178, 280, 96, "<b>App</b><br>group averages only", "solid")
        .edge("data", "models")
        .edge("models", "audit")
        .edge("audit", "fix", "bt")
        .edge("fix", "again", "lr")
        .edge("again", "out", "lr")
    )
    blocks = [
        title("How Nyay Lens works", "A lender wants a model that says yes or no to home loans. If the past was unfair, the model can repeat it. <i>Nyay</i> (न्याय) means justice."),
        figure("Figure 9.2", flow.svg("Pipeline of the fairness audit"), "A sees gender, marriage and area. B does not. C also merges incomes."),
        facts((
            ("Data", "Loan Prediction Problem Dataset, on Kaggle"),
            ("Size", "614 rows with 13 columns. 69% were approved"),
            ("Licence", "Unknown, like the origin, so the file is not in the repo"),
            ("In the repo", "Two models and group averages, never an applicant"),
        )),
        plain("Why audit at 0.70?", "At 0.70, model A approves 69% of applicants, the same share as the lender did. At 0.50 it approves 85%, the credit record decides nearly everything, and the gaps stay hidden. But 0.70 is our choice, so we always show both."),
        note("A missing credit record is its own category", "Filling it with “good” invents a clean record. Filling it with “bad” punishes people for an empty file. So we call it “Unknown”. The data agrees: 74% of them were approved, against 80% with a good record and 8% with a bad one."),
        live_line("09"),
    ]  # fmt: skip
    return chapter("09", "project", blocks, "09-real-world/README.md, Dataset and Approach")


def results_09():
    area, gender = (FAIR["audits"]["strict"][k] for k in ("Property_Area", "Gender"))
    before, after = area["with_sensitive"], area["threshold_dp"]
    with_column, without, merged = (gender[k]["dp_difference"] for k in ("with_sensitive", "without_sensitive", "household_income"))
    side = FAIR["side_effects"]["strict"]["Property_Area"]["threshold_dp"]["Gender"]
    semiurban = [m["groups"]["Semiurban"]["selection_rate"] for m in (before, after)]
    methods = {
        "with_sensitive": "Before: one cut-off for everybody",
        "threshold_dp": "ThresholdOptimizer, equal approval rates",
        "threshold_eo": "ThresholdOptimizer, equal error rates",
        "expgrad_dp": "ExponentiatedGradient, equal approval rates",
        "expgrad_eo": "ExponentiatedGradient, equal error rates",
    }
    rows = [
        (words, *(f"{v:.3f}" for v in (area[key]["overall"]["accuracy"], area[key]["dp_difference"], area[key]["eo_difference"])))
        for key, words in methods.items()
    ]
    blocks = [
        title("Closing the approval gap, and who pays", size=46),
        hero(108, f"{before['dp_difference']:.3f}", f"{after['dp_difference']:.3f}")
        + '<p style="margin-top:4px"><b>Approval gap between property areas</b> at cut-off 0.70. '
        + f"Accuracy {before['overall']['accuracy']:.3f} → {after['overall']['accuracy']:.3f}.</p>",
        columns(
            figure("Figure 9.3", area_chart(), "Approval rate by property area."),
            plain("What happened", "The model leaned on the area, and that bought no accuracy. ThresholdOptimizer gives each area its own cut-off. "
                  f"Semiurban applicants pay: their approval rate falls from {semiurban[0]:.2f} to {semiurban[1]:.2f}."),
            "520px 1fr", rule=True,
        ),
        table("Table 9.1", "Repairs for property area at cut-off 0.70. Gaps: 0 is equal.", ("Method and goal", "Accuracy", "Approval gap", "Error-rate gap"), rows, best=(1,), numeric=(1, 2, 3)),
        note(
            "Deleting the gender column did not help",
            f"The gender gap went from {with_column:.2f} to {without:.2f}. The reason is a <b>proxy</b>: a column that gives the deleted one away. "
            '<span class="nb">Co-applicant</span> income is one: 61% of men have it, but only 32% of women. '
            f"One merged household income cut the gap to {merged:.2f}.",
        ),
        plain("Limitations", "614 applications, only 112 from women: the gender gaps are rough. “Accurate” means agreeing with the past lender. Group cut-offs raise legal questions."),
        note(
            "Interview angle",
            f"<b>“Accuracy did not drop. Is fairness free?”</b> No. Semiurban applicants lost approvals, and the gender gap grew from {with_column:.2f} "
            f"to {side:.2f}, as we repaired one attribute only. Which gap to close is a choice for people.",
        ),
    ]  # fmt: skip
    return chapter("09", "results", [f'<div class="dense">{b}</div>' for b in blocks], "09-real-world/README.md and models/fairness_metrics.json")


PAGES = {
    "03-concept": concept_03,
    "03-project": project_03,
    "03-results": results_03,
    "05-concept": concept_05,
    "05-project": project_05,
    "05-results": results_05,
    "07-concept": concept_07,
    "07-project": project_07,
    "07-results": results_07,
    "09-concept": concept_09,
    "09-project": project_09,
    "09-results": results_09,
}
