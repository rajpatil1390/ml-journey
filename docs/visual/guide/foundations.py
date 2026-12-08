"""Foundations: cover, contents, the ML map, the workflow, concept pages, metrics and engineering.

Numbers come from docs/ML_JOURNEY_GUIDE.md and the module READMEs. Drawings without real data
are sketches or toy examples, and their captions say so.
"""

import math
import random

from kit import (
    PROJECTS,
    REPO,
    TYPES,
    Flow,
    arrow,
    box,
    fig,
    head,
    icon_at,
    line,
    lines,
    note,
    page,
    short_url,
    svg,
    text,
)

ALL = [k for k, _ in TYPES]
DASH = 'stroke-dasharray="7 5"'


# ---- Cover, contents, big picture ----


def cover():
    tiles = ""
    for i, (module, (name, key, *_)) in enumerate(PROJECTS.items()):
        x, y = (i % 4) * 176, (i // 4) * 206
        tiles += f'<g class="t-{key}"><rect x="{x}" y="{y}" width="164" height="194" rx="22" fill="var(--c)" stroke="var(--ink)" stroke-width="2.5"/>'
        tiles += (
            icon_at(module, x + 39, y + 22, 86)
            + note(x + 6, y + 116, 152, 70, f"<b>{name}</b>", 16, "var(--on)", "")
            + "</g>"
        )
    body = (
        '<div style="height:14px;margin:-44px -50px 0;background:var(--saffron)"></div>'
        '<p class="kicker" style="margin-top:84px;font-size:17px">ML Journey</p>'
        '<h1 style="font-size:72px;line-height:1.02">The visual<br>guide</h1>'
        '<p class="lead" style="font-size:23px;margin:20px 0 48px;max-width:600px">Machine learning in pictures, and the eight live apps we built with it.</p>'
        + svg(692, 402, tiles, label="The eight projects")
        + '<p style="margin-top:46px;font-size:23px;font-weight:800">Raj Patil and Bhavesh Patil</p>'
        f'<p style="font-size:17px;margin-top:4px;color:var(--ink2)"><a href="{REPO}">{short_url(REPO)}</a></p>'
    )
    return page(body, ALL, saffron=True, cls="t-nav")


def contents(entries):
    rows = ""
    for group, items in entries:
        if not items:
            continue
        rows += f'<h2 style="margin:12px 0 3px">{group}</h2>'
        for title, number, key in items:
            rows += (
                f'<div class="t-{key}" style="display:flex;align-items:center;gap:10px;padding:1px 0;font-size:15.5px">'
                '<i style="width:14px;height:14px;border-radius:4px;background:var(--c);border:1.5px solid var(--ink)"></i>'
                f'<span>{title}</span><span style="flex:1;border-bottom:2px dotted var(--line)"></span><b>{number}</b></div>'
            )
    credit = (
        '<p style="margin-top:14px;font-size:12px;line-height:1.4;color:var(--ink2)"><b>Credits.</b> Curriculum and lesson data: Microsoft ML-For-Beginners (MIT License). '
        "India-track data: Atharva Ingle (03), Neha Prabhavalkar (04), Rahil Parikh (05), mansithummar67 (06), Grid-India daily reports "
        "collated by Robbie Andrew (07), altruistdelhite04 (09). Sources and licences are in each module README. "
        "Fonts: Inter and Noto Sans Devanagari (SIL Open Font License).</p>"
    )
    return page(head("Start here", "Contents") + rows + credit, ALL, saffron=True, cls="t-nav")


def ml_map():
    f = Flow(692, 746, size=14)
    pitch, h = 94, 78
    rows = ["02", "03", "04", "09", "05", "08", "06", "07"]
    y = {m: 4 + i * pitch for i, m in enumerate(rows)}
    f.node("ml", 0, y["04"] - 30, 92, 110, "<b>Machine learning</b>", "app", 15)
    f.node(
        "sup",
        130,
        y["02"],
        126,
        3 * pitch + h,
        "<b>Supervised</b><br><small>learns from examples with answers</small>",
        "line",
    )
    f.node(
        "uns",
        130,
        y["05"],
        126,
        h,
        "<b>Unsupervised</b><br><small>finds groups, no answers given</small>",
        "line",
        13.5,
    )
    f.node(
        "rew",
        130,
        y["08"],
        126,
        h,
        "<b>Trial and error</b><br><small>learns from rewards</small>",
        "line",
    )
    f.node(
        "data",
        130,
        y["06"],
        126,
        pitch + h,
        "<b>Special kinds of data</b><br><small>text, and values in time order</small>",
        "grey",
    )
    f.edge("ml", "sup", shift=(0, f.port("ml", "r")[1] - f.port("sup", "l")[1]))
    f.edge("ml", "uns", "bl", via=[(46, y["05"] + h / 2)]).edge(
        "ml", "rew", "bl", via=[(46, y["08"] + h / 2)]
    )
    kinds = {
        "reg": ("02", h, "<b>Regression</b><br><small>the answer is a number</small>", "sup"),
        "cls": (
            "03",
            pitch + h,
            "<b>Classification</b><br><small>the answer is a category</small>",
            "sup",
        ),
        "rai": ("09", h, "<b>Responsible AI</b><br><small>is the model fair?</small>", "sup"),
        "clu": ("05", h, "<b>Clustering</b><br><small>similar things together</small>", "uns"),
        "rl": ("08", h, "<b>Reinforcement learning</b>", "rew"),
        "nlp": ("06", h, "<b>NLP</b><br><small>human language</small>", "data"),
        "ts": ("07", h, "<b>Time series</b><br><small>what comes next?</small>", "data"),
    }
    for key, (first, height, label, parent) in kinds.items():
        f.node(key, 298, y[first], 152, height, label, "solid", 14.5, f"t-{key}")
        cy = y[first] + height / 2
        f.edge(parent, key, shift=(cy - f.port(parent, "r")[1], 0))
    for m in rows:
        name, key, *_ = PROJECTS[m]
        f.node(
            m,
            490,
            y[m],
            200,
            h,
            f'<div style="padding-left:56px;text-align:left"><b>{m}</b><br>{name}</div>',
            "soft",
            14.5,
            f"t-{key}",
        )
        f.add(
            f'<g class="t-{key}">{icon_at(m, 502, y[m] + 16, 46, "var(--ink)", "var(--soft)")}</g>'
        )
        f.back.append(f'<g class="t-{key}">{arrow([(450, y[m] + h / 2), (486, y[m] + h / 2)])}</g>')
    body = head(
        "The big picture",
        "ML in one picture",
        "How a computer can learn, and which of our eight projects learns that way.",
    )
    body += (
        '<div style="margin-top:18px">'
        + f.svg("Map from machine learning to the eight projects")
        + "</div>"
    )
    body += (
        '<p style="margin-top:16px;font-size:16px">NLP and time series are kinds of <b>data</b>, not separate ways of learning. '
        "Review Radar is classification on text. Urja Drishti predicts numbers in time order.</p>"
    )
    return page(body, ALL, cls="t-nav")


def workflow():
    steps = [
        (
            "Problem",
            "rl",
            "What price will this box fetch?",
            "08: the reward we wrote was not exactly the goal we meant",
        ),
        ("Data", "ts", "Past sales from the mandi", "07: a public dataset had its weeks shuffled"),
        ("Clean", "cls", "Fix units, gaps, duplicates", "04: 365 ingredient spellings became 190"),
        (
            "Features",
            "rai",
            "Variety, date, city, box size",
            "09: one merged income column did more than deleting three columns",
        ),
        (
            "Split",
            "cls",
            "Hide some sales from the model",
            "04: balancing before the split gave inflated scores",
        ),
        (
            "Train",
            "cls",
            "Learn from the training part",
            "03: three models, chosen by cross-validation",
        ),
        (
            "Evaluate",
            "nlp",
            "Check on the hidden sales",
            "06: accuracy and macro F1 rank the models differently",
        ),
        (
            "Deploy",
            "cls",
            "A web app for the seller",
            "03: the app must build its input exactly as in training",
        ),
    ]
    f = Flow(692, 812, size=15)
    pitch, h = 104, 76
    for i, (name, key, mango, ours) in enumerate(steps):
        y = 4 + i * pitch
        f.node(
            name,
            84,
            y,
            170,
            h,
            f'<b style="font-size:19px">{i + 1} {name}</b>',
            "solid",
            15,
            f"t-{key}",
        )
        f.add(
            note(
                276,
                y,
                412,
                h,
                f'<b style="font-size:17px">{mango}</b><br><span style="font-size:14.5px">{ours}</span>',
            )
        )
        if i:
            f.edge(steps[i - 1][0], name, "bt")
    ys = {s[0]: 4 + i * pitch + h / 2 for i, s in enumerate(steps)}
    f.edge(
        "Evaluate",
        "Features",
        "ll",
        via=[(52, ys["Evaluate"]), (52, ys["Features"] + 8)],
        shift=(0, 8),
        dash="8 6",
    )
    f.edge("Deploy", "Data", "ll", via=[(20, ys["Deploy"]), (20, ys["Data"])], dash="8 6")
    mid = (ys["Evaluate"] + ys["Features"]) / 2
    f.add(
        text(
            43,
            mid,
            "not good enough",
            13,
            600,
            "middle",
            "var(--navy)",
            f'transform="rotate(-90 43 {mid})"',
        )
    )
    f.add(
        text(
            11,
            mid,
            "new data, new season",
            13,
            600,
            "middle",
            "var(--navy)",
            f'transform="rotate(-90 11 {mid})"',
        )
    )
    body = head(
        "The big picture",
        "The ML workflow",
        "A mango seller in Ratnagiri wants to know what price a box will fetch. Under each step: where it mattered most for us.",
    )
    return page(
        body
        + '<div style="margin:18px 0 0">'
        + f.svg("The eight steps of an ML project")
        + "</div>",
        ["cls", "nlp", "ts", "rl", "rai"],
        cls="t-nav",
    )


# ---- Concepts ----


def cell(x, y, w, h, test, r=8):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="var(--{"card" if test else "c"})" stroke="var(--ink)" stroke-width="2.5" {DASH if test else ""}/>'


def split_and_cv():
    body = "".join(cell(i * 66 + 2, 28, 58, 56, i >= 8, 10) for i in range(10))
    body += text(262, 16, "Training data: 80% of the rows", 15, 800, "middle") + text(
        591, 16, "Test: 20%", 15, 800, "middle"
    )
    body += (
        arrow([(262, 90), (262, 116)])
        + arrow([(591, 90), (591, 116)])
        + arrow([(372, 142), (497, 142)])
    )
    body += box(152, 120, 220, 44, "<b>The model learns</b>", "solid", 15) + box(
        501, 120, 152, 44, "<b>One honest score</b>", "line", 14.5
    )
    split = head("Key idea", "Train/test split") + fig(
        svg(654, 168, body, label="Train/test split")
    )
    split += lines(
        [
            "You practise with old question papers. The board exam has new questions.",
            "Marks on papers you already solved prove nothing, so we hide some rows.",
            "Time series are different: the test period always comes <b>after</b> the training period.",
        ]
    )
    cv = text(273, 14, "The training data, cut into five folds", 14.5, 800, "middle")
    for r in range(5):
        y = 26 + r * 36
        cv += text(62, y + 20, f"Round {r + 1}", 14, 600, "end")
        cv += "".join(cell(72 + c * 82, y, 74, 28, r == c) for c in range(5))
        cv += text(109 + r * 82, y + 19, "test", 13.5, 800, "middle") + arrow(
            [(482, y + 14), (514, 112 + (r - 2) * 11)], width=2.5, head=9
        )
    cv += box(518, 76, 134, 72, "<b>Average</b><br><small>of five scores</small>", "soft", 16)
    cross = head("Key idea", "Cross-validation") + fig(
        svg(654, 202, cv, label="Five-fold cross-validation")
    )
    cross += lines(
        [
            "Do not select a batter after one innings on their home pitch. Watch five pitches.",
            "Each fold is the test once. One split can be lucky; five are harder to fool.",
            "<b>Module 02:</b> with date + variety + city, the polynomial model won on the test split (RMSE 3.734 against 4.033) but lost in cross-validation (3.946 against 3.511).",
        ]
    )
    return page(f'<div class="half">{split}</div><div class="half">{cross}</div>', ["reg"])


def smooth(points):
    """A smooth curve through the points (Catmull-Rom)."""
    d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    p = [points[0], *points, points[-1]]
    for i in range(1, len(p) - 2):
        a = (p[i][0] + (p[i + 1][0] - p[i - 1][0]) / 6, p[i][1] + (p[i + 1][1] - p[i - 1][1]) / 6)
        b = (p[i + 1][0] - (p[i + 2][0] - p[i][0]) / 6, p[i + 1][1] - (p[i + 2][1] - p[i][1]) / 6)
        d += f"C{a[0]:.1f} {a[1]:.1f} {b[0]:.1f} {b[1]:.1f} {p[i + 1][0]:.1f} {p[i + 1][1]:.1f}"
    return f'<path d="{d}" fill="none" stroke="var(--c)" stroke-width="4" stroke-linecap="round"/>'


def fitting():
    rng = random.Random(4)

    def truth(x):
        return 122 - 92 * math.sin((x - 8) / 180 * math.pi * 0.95)

    pts = [
        (14 + i * 21, truth(14 + i * 21) + rng.choice((-1, 1)) * rng.uniform(8, 18))
        for i in range(9)
    ]
    fits = [
        ("Underfitting", "too simple", line([(8, 88), (186, 62)], "var(--c)", 4)),
        ("Good fit", "learns the pattern", smooth([(x, truth(x)) for x in range(8, 190, 10)])),
        ("Overfitting", "learns the noise", smooth(pts)),
    ]
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="var(--navy)" stroke="var(--card)" stroke-width="1.5"/>'
        for x, y in pts
    )
    body = ""
    for i, (name, sub, curve) in enumerate(fits):
        body += f'<g transform="translate({i * 226})"><rect width="202" height="156" rx="14" fill="var(--soft)" stroke="var(--c)" stroke-width="2"/><g transform="translate(4 4)">{curve}{dots}</g>'
        body += (
            text(101, 180, name, 17, 800, "middle")
            + text(101, 200, sub, 14, 400, "middle")
            + "</g>"
        )
    train = [(60 + t * 5.4, 60 + 176 * (1 - math.exp(-t / 26))) for t in range(0, 101, 4)]
    new = [
        (60 + t * 5.4, 48 + 150 * (1 - math.exp(-t / 17)) - 0.021 * max(0, t - 30) ** 2)
        for t in range(0, 101, 4)
    ]
    best = max(new, key=lambda p: p[1])
    chart = (
        line([(40, 10), (40, 250), (640, 250)], "var(--navy)", 2)
        + line(train, "var(--c)", 4)
        + line(new, "var(--c)", 4, "10 8")
    )
    chart += (
        line([(best[0], best[1]), (best[0], 66)], "var(--navy)", 2)
        + f'<circle cx="{best[0]:.0f}" cy="{best[1]:.0f}" r="8" fill="var(--c)" stroke="var(--card)" stroke-width="2"/>'
    )
    chart += text(best[0], 56, "stop here", 16, 800, "middle") + text(
        340, 274, "simple model → complex model", 14.5, 600, "middle"
    )
    chart += text(606, 218, "error on training data", 14.5, 600, "end") + text(
        520, 100, "error on new data", 14.5, 600, "end"
    )
    chart += text(28, 130, "error", 14.5, 600, "middle", extra='transform="rotate(-90 28 130)"')
    html = head("Key idea", "Overfitting and underfitting")
    html += fig(
        svg(654, 204, body, label="Three fits")
        + '<div style="height:22px"></div>'
        + svg(654, 280, chart, label="Error against model complexity"),
        "A sketch of the idea, not our data.",
    )
    html += lines(
        [
            "One student reads only the chapter titles: <b>underfitting</b>.",
            "Another learns the guide book by heart and fails when a question changes: <b>overfitting</b>.",
            "A good student understands the idea.",
        ]
    )
    html += '<div class="ours"><b>Module 02 saw both.</b> The date alone underfits (R² 0.03). The polynomial model overfits with the middle feature sets, and only cross-validation showed it.</div>'
    return page(html, ["reg"])


def leakage():
    f = Flow(654, 506, size=14)
    f.add(text(0, 18, "✗ Wrong order: balance first, then split", 18, 800))
    f.node("a1", 0, 74, 108, 72, "<b>All recipes</b>", "line").node(
        "a2", 144, 74, 138, 72, "<b>SMOTE</b><br><small>mixes similar recipes</small>", "soft"
    )
    f.node("a3", 318, 74, 84, 72, "<b>Split</b>", "line").node(
        "a4",
        446,
        36,
        208,
        66,
        "<b>Training part</b><br><small>has mixtures of test recipes</small>",
        "solid",
    )
    f.node("a5", 446, 146, 208, 48, "<b>Test part</b>", "dash")
    f.edge("a1", "a2").edge("a2", "a3").edge("a3", "a4", via=[(424, 110), (424, 69)]).edge(
        "a3", "a5", via=[(424, 110), (424, 170)]
    )
    f.back.append(arrow([(520, 146), (520, 106)], "var(--navy)", 4, 13, "7 6"))
    f.add(text(534, 130, "the leak", 15, 800))
    f.add(text(0, 246, "✓ Right order: split first, then balance", 18, 800))
    f.node("b1", 0, 300, 108, 72, "<b>All recipes</b>", "line").node(
        "b2", 144, 300, 84, 72, "<b>Split</b>", "line"
    )
    f.node("b3", 268, 264, 140, 60, "<b>Training part</b>", "soft").node(
        "b4", 446, 264, 208, 60, "<b>SMOTE</b><br><small>on the training part only</small>", "solid"
    )
    f.node("b5", 268, 350, 386, 48, "<b>Test part: real recipes, untouched</b>", "dash")
    f.edge("b1", "b2").edge("b2", "b3", via=[(248, 336), (248, 294)]).edge("b3", "b4").edge(
        "b2", "b5", via=[(248, 336), (248, 374)]
    )
    f.add(line([(0, 418), (654, 418)], "var(--line)", 2))
    f.node(
        "c1",
        0,
        438,
        190,
        64,
        "<b>The star rating</b><br><small>gives the label</small>",
        "line",
        cls="t-nlp",
    )
    f.node(
        "c2",
        232,
        438,
        190,
        64,
        "<b>A stock title</b><br><small>picked from the stars</small>",
        "solid",
        cls="t-nlp",
    )
    f.node(
        "c3",
        464,
        438,
        190,
        64,
        "<b>96.6% right</b><br><small>from the title alone</small>",
        "soft",
        cls="t-nlp",
    )
    f.back.append(
        f'<g class="t-nlp">{arrow([(190, 470), (228, 470)])}{arrow([(422, 470), (460, 470)])}</g>'
    )
    html = head(
        "Key idea",
        "Data leakage",
        "The exam paper leaks the night before. Everybody scores high, and the marks mean nothing.",
    ) + fig(f.svg("What leaks"))
    html += '<ul class="lines"><li class="t-nav">Leakage: the model sees information it will not have in real life.</li>'
    html += "<li><b>Module 04:</b> the leak inflated macro F1 by 0.05 to 0.09 for every model except AdaBoost, and changed the winner.</li>"
    html += '<li class="t-nlp"><b>Module 06:</b> the title column looked like review text. Using it would give a great score and a useless model, so we left it out.</li></ul>'
    return page(html, ["cls", "nlp"], cls="t-cls")


def imbalance():
    body = ""
    for i in range(255):
        rare = i >= 226
        body += f'<circle cx="{(i % 17) * 23 + 11}" cy="{(i // 17) * 23 + 11}" r="9" fill="var(--{"c" if rare else "soft"})" stroke="var(--{"ink" if rare else "c"})" stroke-width="1.5"/>'
    body += note(
        414,
        0,
        240,
        64,
        '<b style="font-size:17px">226 vegetarian</b> (light)<br><b style="font-size:17px">29 non-veg</b> (dark)',
        15,
    )
    body += box(
        414, 82, 240, 60, "<b>The lazy model:</b><br>“always vegetarian”", "line", 15
    ) + arrow([(534, 142), (534, 164)])
    body += box(
        414,
        168,
        240,
        78,
        '<span style="font-size:26px;font-weight:800">0.886</span><br>accuracy: looks great',
        "soft",
        14.5,
    )
    body += box(
        414,
        262,
        240,
        78,
        '<span style="font-size:26px;font-weight:800">0.470</span><br>macro F1: learned nothing',
        "solid",
        14.5,
    )
    html = head(
        "Key idea",
        "Class imbalance",
        "In a Mumbai local, most coaches are second class. Always guess “second class” and you are usually right, but you never find the first-class coach.",
    )
    html += fig(
        svg(654, 346, body, label="255 dishes"),
        "Each dot is one of the 255 dishes behind module 04’s veg model.",
    )
    html += lines(
        [
            "One class has many more examples than the other.",
            "Accuracy rewards guessing the big class. <b>Macro F1</b> gives every class an equal vote.",
            "Fixes we used: class weights, SMOTE, and judging by macro F1.",
        ]
    )
    html += '<div class="ours"><b>Module 04:</b> a one-line rule (“is there meat, fish or egg?”) scores 0.958 macro F1. Our trained model scores 0.966. The gap is within noise, and the app says so.</div>'
    return page(html, ["cls"])


def confusion():
    f = Flow(654, 432, size=15)
    f.add(
        text(224, 18, "Model says white", 16, 800, "middle")
        + text(416, 18, "Model says orange", 16, 800, "middle")
    )
    f.add(
        note(0, 32, 118, 140, '<b style="font-size:16px">Really white</b>')
        + note(0, 184, 118, 140, '<b style="font-size:16px">Really orange</b>')
    )
    cells = [
        ("tp", 132, 32, "23", "true positives", "solid"),
        ("fn", 324, 32, "8", "missed (false negatives)", "dash"),
        ("fp", 132, 184, "3", "false alarms (false positives)", "dash"),
        ("tn", 324, 184, "165", "true negatives", "solid"),
    ]
    for key, x, y, n, label, style in cells:
        f.node(
            key,
            x,
            y,
            184,
            144,
            f'<span style="font-size:46px;font-weight:800;line-height:1.1">{n}</span><br>{label}',
            style,
            14.5,
        )
    f.add(
        arrow([(512, 104), (544, 104)], "var(--navy)", 4, 13)
        + note(
            550,
            44,
            104,
            120,
            '<b style="font-size:17px">Recall</b><br>23 of 31<br><b style="font-size:20px">0.742</b>',
            15,
        )
    )
    f.add(
        arrow([(224, 332), (224, 364)], "var(--navy)", 4, 13)
        + note(
            132,
            370,
            330,
            58,
            '<b style="font-size:17px">Precision</b>: 23 of 26 = <b style="font-size:20px">0.885</b>',
            15,
        )
    )
    html = head(
        "Judging a model",
        "The confusion matrix",
        "The four kinds of answers a yes/no model can give. These are the real test results of module 02’s colour model.",
    )
    html += fig(
        f.svg("Confusion matrix"),
        "Filled = right answers. Dashed = mistakes. Read recall along the row and precision down the column.",
    )
    html += lines(
        [
            "<b>Recall:</b> of the real white pumpkins, how many did we find? Use it when a miss is costly.",
            "<b>Precision:</b> of our “white” calls, how many were right? Use it when a false alarm is costly.",
            "<b>F1</b> is one score for both, high only if both are high. Here it is 0.807.",
            "With balanced class weights, recall rises to 97% and precision falls to 64%. You trade one for the other.",
        ]
    )
    return page(html, ["cls"])


def roc():
    x0, y0, s = 84, 326, 306
    curve = [(x0 + s * (t / 40) ** 2.6, y0 - s * (1 - (1 - t / 40) ** 2.6)) for t in range(41)]
    body = (
        f'<path d="M{x0} {y0}'
        + "".join(f"L{x:.1f} {y:.1f}" for x, y in curve)
        + f'L{x0 + s} {y0}z" fill="var(--soft)"/>'
    )
    body += (
        line([(x0, y0 - s), (x0, y0), (x0 + s, y0)], "var(--navy)", 2)
        + line([(x0, y0), (x0 + s, y0 - s)], "#8A8674", 3, "8 7")
        + line(curve, "var(--c)", 5)
    )
    body += text(x0 + s / 2, y0 + 26, "more false alarms →", 15, 600, "middle") + text(
        64,
        y0 - s / 2,
        "more real cases found →",
        15,
        600,
        "middle",
        extra=f'transform="rotate(-90 64 {y0 - s / 2})"',
    )
    body += text(x0 + 212, y0 - 60, "area under the", 15, 600, "middle") + text(
        x0 + 212, y0 - 40, "curve = AUC", 15, 800, "middle"
    )
    body += note(
        418,
        20,
        236,
        84,
        '<b style="font-size:17px">Solid line: a good model</b><br>finds most real cases before the false alarms start',
        14.5,
    )
    body += note(
        418, 124, 236, 62, '<b style="font-size:17px">Dashed line: guessing</b><br>AUC 0.5', 14.5
    )
    body += note(
        418,
        206,
        236,
        116,
        '<b style="font-size:17px">Every point is a cut-off</b><br>A lower cut-off says “yes” more often: more cases found, more false alarms',
        14.5,
    )

    def at(v):
        return 20 + (v - 0.5) / 0.5 * 614

    scale = line([(20, 56), (634, 56)], "var(--navy)", 3)
    for v, name, side in ((0.5, "0.5 = guessing", "start"), (1.0, "1 = perfect", "end")):
        scale += line([(at(v), 48), (at(v), 64)], "var(--navy)", 3) + text(
            at(v), 88, name, 14, 600, side
        )
    for v, name, key in (
        (0.977, "02 colour model: 0.977", "cls"),
        (0.745, "09 loan model A: 0.745", "rai"),
    ):
        scale += (
            f'<g class="t-{key}"><circle cx="{at(v):.1f}" cy="56" r="11" fill="var(--c)" stroke="var(--card)" stroke-width="3"/>'
            + text(min(at(v), 546), 32, name, 15, 800, "middle")
            + "</g>"
        )
    html = head(
        "Judging a model",
        "The ROC curve",
        "How well does the model rank, before we choose a cut-off?",
    )
    html += fig(
        svg(654, 358, body, label="ROC curve idea"),
        "A sketch of the idea, not a curve from our data.",
    ) + fig(svg(654, 96, scale, label="Our AUC scores"), "Our real ROC AUC scores.")
    html += lines(
        [
            "AUC is the chance that a random positive gets a higher score than a random negative.",
            "Use it to judge the ranking without fixing a cut-off.",
            "<b>Module 02:</b> balanced class weights moved recall a lot but the AUC hardly (0.977 and 0.974). The model was not smarter. Only the cut-off moved.",
        ]
    )
    return page(html, ["cls", "rai"], cls="t-cls")


def mark(shape, x, y, r=6.5, fill="var(--c)", stroke="var(--ink)", width=1.8):
    s = f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"'
    if shape == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {s}/>'
    if shape == 1:
        return (
            f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" rx="1.5" {s}/>'
        )
    return f'<path d="M{x:.1f} {y - r * 1.2:.1f}l{r * 1.2:.1f} {r * 2.1:.1f}h{-r * 2.4:.1f}z" {s}/>'


def kmeans_steps():
    """Three panels from a real K-Means run on made-up points."""
    rng = random.Random(11)
    pts = [
        (cx + rng.gauss(0, 15), cy + rng.gauss(0, 12))
        for cx, cy in ((48, 46), (150, 60), (90, 130))
        for _ in range(8)
    ]
    start = [(26, 96), (112, 24), (172, 132)]
    tones = ["var(--c)", "#C9A5EA", "#FFFFFF"]

    def assign(cs):
        return [min(range(3), key=lambda k: math.dist(p, cs[k])) for p in pts]

    def move(cs):
        who = assign(cs)
        groups = [[p for p, w in zip(pts, who, strict=True) if w == k] or [cs[k]] for k in range(3)]
        return [(sum(x for x, _ in g) / len(g), sum(y for _, y in g) / len(g)) for g in groups]

    second, final = move(start), start
    for _ in range(20):
        final = move(final)
    panels = [
        ("1 Assign", "each song joins its nearest centre", start, start),
        ("2 Update", "each centre moves to the middle", start, second),
        ("3 Repeat", "until nothing moves", final, final),
    ]
    out = ""
    for i, (name, sub, before, after) in enumerate(panels):
        out += f'<g transform="translate({i * 226})"><rect width="202" height="172" rx="14" fill="var(--soft)" stroke="var(--c)" stroke-width="2"/>'
        out += "".join(mark(w, *p, fill=tones[w]) for p, w in zip(pts, assign(before), strict=True))
        for k, (a, b) in enumerate(zip(before, after, strict=True)):
            if a != b:
                out += mark(k, *a, 8, "none", "var(--navy)", 2) + arrow(
                    [a, b], "var(--navy)", 2.5, 9
                )
            out += mark(k, *b, 9, "var(--navy)", "var(--card)", 2.5)
        out += (
            text(101, 196, name, 17, 800, "middle")
            + text(101, 215, sub, 13, 400, "middle")
            + "</g>"
        )
        if i < 2:
            out += arrow([(i * 226 + 205, 86), (i * 226 + 223, 86)], head=10)
    return svg(654, 220, out, label="K-Means steps")


def kscan(values, title, lo, hi, label, x=0):
    """One line chart for k = 2 to 10, with k = 5 marked."""
    px = [x + 48 + i * 31 for i in range(9)]
    py = [40 + (hi - v) / (hi - lo) * 114 for v in values]
    out = (
        text(x + 8, 14, title, 14.5, 800)
        + line([(x + 28, 28), (x + 28, 168), (x + 310, 168)], "var(--navy)", 2)
        + line(list(zip(px, py, strict=True)), "var(--c)", 3)
    )
    for k, (a, b) in enumerate(zip(px, py, strict=True), 2):
        out += f'<circle cx="{a}" cy="{b:.1f}" r="{9 if k == 5 else 5}" fill="var(--{"c" if k == 5 else "card"})" stroke="var(--ink)" stroke-width="2"/>'
        out += text(a, 186, k, 13, 800 if k == 5 else 400, "middle")
    return (
        out
        + text(px[3] + label[1], py[3] + label[2], label[0], 14, 800, "middle")
        + text(x + 20, 186, "k", 13.5, 800, "middle")
    )


def clustering():
    steps = head("Clustering", "K-Means, step by step") + fig(
        kmeans_steps(), "Made-up points. Small shapes are songs, big dark shapes are the centres."
    )
    steps += lines(
        [
            "Choose how many centres you want (k). Nobody gives the computer the right answer.",
            "Scale the features first. Tempo (70–200) would drown features that run from 0 to 1.",
        ]
    )
    charts = kscan(
        [706.2, 594.2, 502.3, 425.5, 381.6, 346.9, 324.2, 311.4, 294.0],
        "Inertia: look for the elbow",
        280,
        720,
        ("425.5", 26, -14),
    )
    charts += kscan(
        [0.194, 0.193, 0.213, 0.225, 0.210, 0.221, 0.204, 0.202, 0.191],
        "Silhouette: higher is better",
        0.185,
        0.228,
        ("0.225", 0, -14),
        340,
    )
    choose = head("Clustering", "How many groups?") + fig(
        svg(654, 192, charts, label="k scan"),
        "Real scores from module 05, 176 songs. The vertical axes do not start at zero.",
    )
    choose += lines(
        [
            "<b>Elbow:</b> inertia always falls with more groups. It falls by 77 on the way to 5, then only by 44.",
            "<b>Silhouette:</b> is a song closer to its own group than to the next one? From −1 to 1.",
            "<b>Stability</b> is the third signal: at k = 5, ten random seeds agree (worst ARI 0.94).",
        ]
    )
    return page(f'<div class="half">{steps}</div><div class="half">{choose}</div>', ["clu"])


def tfidf():
    f = Flow(654, 424, size=15)
    f.add(text(0, 16, "1  Three tiny reviews", 16, 800))
    for i, t in enumerate(("camera good", "battery good", "battery useless")):
        f.node(f"r{i}", i * 222, 30, 210, 46, f"“{t}”", "solid" if i == 2 else "line", 17)
    f.back.append(arrow([(549, 78), (549, 112)]))
    f.add(text(0, 108, "2  Score each word of the last review", 16, 800))
    rows = [
        ("battery", "1 time", "2 of 3 reviews", 1.5),
        ("useless", "1 time", "1 of 3 reviews", 3),
        ("camera", "0 times", "1 of 3 reviews", 0),
        ("good", "0 times", "2 of 3 reviews", 0),
    ]
    for x, t in ((0, "word"), (112, "in this review"), (240, "found in"), (376, "weight")):
        f.add(text(x, 140, t, 14, 600, fill="var(--ink)"))
    for i, (w, here, there, v) in enumerate(rows):
        y = 152 + i * 40
        f.add(
            line([(0, y), (654, y)], "var(--line)", 1.5)
            + text(0, y + 26, w, 17, 800)
            + text(112, y + 26, here, 15)
            + text(240, y + 26, there, 15)
        )
        if v:
            f.add(
                f'<rect x="376" y="{y + 9}" width="{v * 70}" height="22" rx="4" fill="var(--c)" stroke="var(--ink)" stroke-width="1.5"/>'
            )
        f.add(text(376 + v * 70 + (10 if v else 0), y + 26, v, 17, 800))
    f.add(text(0, 344, "3  The review is now a row of numbers", 16, 800))
    for i, (w, _, _, v) in enumerate(rows):
        f.node(
            f"n{i}",
            i * 167,
            358,
            153,
            62,
            f'<span style="font-size:22px;font-weight:800">{v}</span><br>{w}',
            "solid" if v else "dash",
            14,
        )
    html = head(
        "NLP",
        "TF-IDF: from words to numbers",
        "A model cannot read. It needs numbers, and some words should count more.",
    )
    html += f'<div data-toy="1">{fig(f.svg("TF-IDF worked example"), "A toy example with simple maths: weight = times in this review × (3 ÷ reviews with the word). The real formula uses a logarithm.")}</div>'
    html += lines(
        [
            "A word counts more if it is frequent in this review and rare in the others.",
            "Word pairs count too. “Not bad” means something different from “not” and “bad”.",
            "We kept stop words: “not”, “but” and “very” carry the opinion.",
        ]
    )
    html += '<div class="ours"><b>Module 06</b> knows 36,330 words and word pairs, each found in at least 5 reviews. Before that step, the Hinglish layer turns <b>bekar</b> into “useless” and <b>accha</b> (अच्छा) into “good”.</div>'
    return page(html, ["nlp"])


def decomposition():
    rng = random.Random(3)
    n = 107
    trend = [0.085 * t for t in range(n)]
    season = [8 * math.sin(2 * math.pi * t / 21) for t in range(n)]
    noise = [rng.uniform(-3.2, 3.2) for _ in range(n)]
    total = [sum(v) for v in zip(trend, season, noise, strict=True)]
    rows = [
        ("What we see", "demand, day by day", total, "solid"),
        ("Trend", "slowly up or down", trend, "soft"),
        ("Seasonality", "repeats: week and year", season, "soft"),
        ("Noise", "what is left over", noise, "soft"),
    ]
    body = ""
    for i, (name, sub, values, style) in enumerate(rows):
        y = i * 118
        body += box(
            0,
            y + 4,
            176,
            78,
            f'<b style="font-size:17px">{name}</b><br><small>{sub}</small>',
            style,
            15,
        )
        body += f'<rect x="194" y="{y + 4}" width="456" height="78" rx="12" fill="var(--soft)"/>'
        mid = (max(values) + min(values)) / 2
        body += line(
            [(204 + t * 4.12, y + 43 - (v - mid) * 2.2) for t, v in enumerate(values)],
            "var(--c)",
            3,
        )
        if i < 3:
            body += text(88, y + 111, "+" if i else "=", 28, 800, "middle")
    html = head(
        "Time series",
        "Trend + seasonality + noise",
        "A time series is a row of values in time order. Take it apart to understand it.",
    )
    html += fig(svg(654, 440, body, label="Decomposition"), "A sketch of the idea, not our data.")
    html += lines(
        [
            "<b>Trend:</b> the long, slow direction. <b>Seasonality:</b> a pattern that repeats.",
            "Never shuffle the rows. The test period always comes after the training period.",
            "Compare with a simple forecast first: “next Monday = last Monday”.",
        ]
    )
    html += '<div class="ours"><b>Module 07</b> uses the same idea to ask “what if there had been no lockdown?” Its model knows the trend, the yearly cycle and the weekday. The gap between forecast and reality is the estimated impact.</div>'
    return page(html, ["ts"])


def qloop():
    f = Flow(654, 420, size=15, width=4, head=14)
    f.node(
        "agent", 0, 150, 176, 104, '<b style="font-size:20px">Agent</b><br>the dabbawala', "solid"
    )
    f.node(
        "env",
        478,
        150,
        176,
        104,
        '<b style="font-size:20px">Environment</b><br>10 × 10 Mumbai grid',
        "solid",
    )
    f.node(
        "act",
        222,
        6,
        210,
        78,
        '<b style="font-size:18px">Action</b><br>up, down, left, right',
        "line",
    )
    f.node(
        "rew",
        222,
        163,
        210,
        78,
        '<b style="font-size:18px">Reward</b><br>minus the minutes',
        "soft",
    )
    f.node(
        "q",
        180,
        310,
        294,
        104,
        '<b style="font-size:20px">Q-table</b><br>how good is each move, from each place? 200 states × 4 actions',
        "line",
    )
    f.edge("agent", "act", "tl", via=[(88, 45)]).edge("act", "env", "rt", via=[(566, 45)]).edge(
        "env", "rew", "lr"
    )
    f.edge("env", "q", "br", via=[(566, 362)]).edge("rew", "q", "bt").edge(
        "q", "agent", "lb", via=[(88, 362)]
    )
    f.add(text(578, 300, "new place", 14.5, 600)).add(text(340, 282, "update", 14.5, 600)).add(
        text(76, 300, "best move", 14.5, 600, "end")
    )
    rule = box(
        0,
        0,
        654,
        62,
        "<b>new value = old value + α × (what I just learned − old value)</b>",
        "soft",
        17,
    )
    html = head(
        "Reinforcement learning",
        "The Q-learning loop",
        "Like learning to ride a cycle: fall, adjust, try again.",
    )
    html += fig(
        f.svg("The Q-learning loop")
        + '<div style="height:16px"></div>'
        + svg(654, 64, rule, label="The update rule")
    )
    html += lines(
        [
            "Nobody gives him the answer. He tries, and every move costs or earns something.",
            "<b>ε (explore):</b> the chance of a random street. It goes from 1 down to 0.05.",
            "<b>α (learning rate):</b> how much one trip changes the table. <b>γ (discount):</b> how much later minutes count.",
            "After 2,000 practice trips the table holds the route.",
        ]
    )
    html += '<div class="ours"><b>Watch out:</b> the agent maximises the reward you wrote, not the goal you meant.</div>'
    return page(html, ["rl"])


def fairness():
    groups = [("Rural", 0.51, 0.70), ("Semiurban", 0.86, 0.73), ("Urban", 0.66, 0.74)]
    body = ""
    for i, (name, before, after) in enumerate(groups):
        x = 66 + i * 200
        for j, (v, fill) in enumerate(((before, "soft"), (after, "c"))):
            top = 290 - v * 270
            body += f'<path d="M{x + j * 64} 290V{top + 5:.1f}q0-5 5-5h48q5 0 5 5V290z" fill="var(--{fill})" stroke="var(--ink)" stroke-width="2"/>'
            body += text(x + j * 64 + 29, round(top - 9), f"{v:.2f}", 18, 800, "middle")
        body += text(x + 61, 314, name, 16, 800, "middle")
    body += line([(20, 290), (634, 290)], "var(--navy)", 2)
    for x, fill, label in ((160, "soft", "before the repair"), (346, "c", "after the repair")):
        body += (
            f'<rect x="{x}" y="334" width="18" height="18" rx="5" fill="var(--{fill})" stroke="var(--ink)" stroke-width="2"/>'
            + text(x + 26, 348, label, 14.5, 600)
        )
    html = head(
        "Responsible AI",
        "Is the model fair?",
        "Selection rate: the share of a group that gets approved. Compare it group by group.",
    )
    html += fig(
        svg(654, 358, body, label="Selection rate per group before and after the repair"),
        "Module 09, loan model A at the strict cut-off of 0.70. Repair: a separate cut-off for each group.",
    )
    html += lines(
        [
            "The gap between the highest and the lowest group fell from 0.346 to 0.036.",
            "Somebody pays: semiurban applicants are approved less often than before.",
            "<b>Demographic parity:</b> every group has the same selection rate. <b>Equalized odds:</b> every group has the same true and false positive rates.",
            "Both cannot hold in general. Choosing one is a decision for people, not for code.",
        ]
    )
    html += '<div class="ours"><b>A legal question, too.</b> Different cut-offs per group may be illegal. We only use them to measure what a repair would cost.</div>'
    return page(html, ["rai"])


# ---- Quick reference ----


def metrics():
    rows = [
        (
            "reg",
            "MAE",
            "Average size of the miss, in real units",
            "Every unit of error costs the same",
            "02: US$ 1.49 per bushel",
        ),
        (
            "reg",
            "RMSE",
            "Like MAE, but big misses count extra",
            "Big misses hurt more",
            "02: US$ 2.26",
        ),
        (
            "reg",
            "R²",
            "Share of the ups and downs explained; 1 is perfect",
            "How much do the features explain?",
            "02: 0.96",
        ),
        (
            "ts",
            "MAPE",
            "Average miss in percent",
            "Forecasts of different sizes, not near zero",
            "07: 2.66% for All India",
        ),
        (
            "cls",
            "Accuracy",
            "Share of all answers that are right",
            "Only when classes are balanced",
            "03: 0.993",
        ),
        (
            "cls",
            "Precision",
            "Of the cases we flagged, how many were right?",
            "A false alarm is costly",
            "02 colour: 0.885",
        ),
        (
            "cls",
            "Recall",
            "Of the real cases, how many did we find?",
            "A miss is costly",
            "02 colour: 0.742",
        ),
        (
            "cls",
            "F1",
            "High only if precision and recall are both high",
            "One important class, uneven data",
            "04: 0.937, Indian dishes",
        ),
        (
            "cls",
            "ROC AUC",
            "Chance that a random positive outranks a random negative",
            "Judge the ranking without a cut-off",
            "02 colour: 0.977",
        ),
        (
            "nlp",
            "Macro F1",
            "F1 for each class, then a plain average",
            "Uneven classes that all matter",
            "06: 0.709",
        ),
        (
            "clu",
            "Silhouette",
            "Closer to its own group than to the next? −1 to 1",
            "No right answer exists",
            "05: 0.225",
        ),
        (
            "rl",
            "Average result",
            "Minutes per trip, over many test trips",
            "An agent that acts; check several seeds",
            "08: 19.0 minutes in heavy rain",
        ),
        (
            "rai",
            "Selection rate gap",
            "Highest minus lowest approval rate; 0 is equal",
            "Decisions about people",
            "09: 0.346 → 0.036",
        ),
    ]
    body = '<table style="font-size:14px;margin-top:20px"><tr><th>Metric</th><th>What it means</th><th>Use it when</th><th>Our number</th></tr>'
    for key, name, meaning, when, ours in rows:
        body += f'<tr class="t-{key}"><td style="background:var(--c);color:var(--on);font-weight:800;width:118px">{name}</td><td style="background:var(--soft)">{meaning}</td><td style="width:178px">{when}</td><td style="width:148px;font-weight:600">{ours}</td></tr>'
    body += "</table>"
    body += '<p style="margin-top:18px;font-size:17px"><b>Three habits.</b> Compare with a simple baseline first. Report more than one metric. Look at every class and every group, not only the average.</p>'
    return page(
        head(
            "Cheat sheet",
            "Which metric for which problem?",
            "The colour shows the kind of problem.",
        )
        + body,
        ALL,
        cls="t-nav",
    )


def engineering():
    f = Flow(654, 352, size=14.5)
    f.node(
        "b",
        0,
        62,
        112,
        84,
        '<b style="font-size:17px">Branch</b><br><small>from an up-to-date main</small>',
        "line",
    )
    f.node("pr", 144, 62, 112, 84, '<b style="font-size:17px">Pull request</b>', "soft")
    f.node(
        "rev",
        304,
        2,
        170,
        84,
        '<b style="font-size:17px">Review</b><br><small>one approval from the partner</small>',
        "soft",
    )
    f.node(
        "ci",
        304,
        124,
        170,
        84,
        '<b style="font-size:17px">CI</b><br><small>lint + app smoke run</small>',
        "soft",
    )
    f.node(
        "m",
        522,
        62,
        130,
        84,
        '<b style="font-size:17px">Merge</b><br><small>rebase, never squash</small>',
        "app",
    )
    f.node(
        "cl",
        388,
        264,
        264,
        84,
        '<b style="font-size:17px">Streamlit Community Cloud</b><br><small>installs the pinned requirements</small>',
        "soft",
    )
    f.node(
        "live",
        144,
        264,
        190,
        84,
        '<b style="font-size:17px">Live app</b><br><small>name.streamlit.app</small>',
        "app",
    )
    f.edge("b", "pr").edge("pr", "rev", via=[(280, 104), (280, 44)]).edge(
        "pr", "ci", via=[(280, 104), (280, 166)]
    )
    f.edge("rev", "m", via=[(498, 44), (498, 104)]).edge(
        "ci", "m", via=[(498, 166), (498, 104)]
    ).edge("m", "cl", "bt", shift=(0, 67)).edge("cl", "live", "lr")
    html = head(
        "How we work",
        "From branch to live app",
        "Nobody can push to main. Every change needs one approval and green checks.",
    ) + fig(f.svg("The engineering pipeline"))
    html += '<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px">'
    for title, items in (
        (
            "What CI checks",
            [
                "Ruff lint on Python files and notebooks",
                "The module’s layout and pinned packages",
                "app.py parses, then starts without an error",
            ],
        ),
        (
            "Who does what",
            [
                "PRs are opened from Raj’s account",
                "Bhavesh approves and merges them",
                "Each commit names the person who owns the work",
            ],
        ),
        (
            "Rules that saved us trouble",
            [
                "Load the model with a path relative to app.py",
                "Train with the scikit-learn version the app installs",
                "Pin every package",
            ],
        ),
        (
            "Data licences",
            [
                "Licence allows sharing: commit the data and credit it",
                "Data about people without a clear licence: only models and totals",
                "Public on the web does not mean free to copy",
            ],
        ),
    ):
        items = "".join(f"<li>{i}</li>" for i in items)
        html += f'<div class="stat" style="background:var(--card);border-color:var(--line);padding:11px 16px"><h2 style="font-size:18px">{title}</h2><ul class="lines" style="font-size:15px;gap:4px;margin-top:6px;line-height:1.32">{items}</ul></div>'
    html += '</div><div class="ours"><b>One useful rule:</b> never copy a function between a notebook and the app. Put it in src/ and import it in both. Then training and the live app cannot drift apart.</div>'
    return page(html)


CONCEPTS = [
    ("Train/test split and cross-validation", "reg", split_and_cv),
    ("Overfitting and underfitting", "reg", fitting),
    ("Data leakage", "cls", leakage),
    ("Class imbalance", "cls", imbalance),
    ("The confusion matrix", "cls", confusion),
    ("The ROC curve", "cls", roc),
    ("K-Means, elbow and silhouette", "clu", clustering),
    ("TF-IDF: from words to numbers", "nlp", tfidf),
    ("Trend + seasonality + noise", "ts", decomposition),
    ("The Q-learning loop", "rl", qloop),
    ("Is the model fair?", "rai", fairness),
]


def assemble(spreads, revision):
    """All pages in order. `spreads` maps a module to its two pages, `revision` holds (owner, page)."""
    first = 5 + len(CONCEPTS)  # the first project spread starts on an even page
    last = first + 2 * len(spreads)
    entries = [
        ("The big picture", [("ML in one picture", 3, "nav"), ("The ML workflow", 4, "nav")]),
        ("Key ideas", [(title, 5 + i, key) for i, (title, key, _) in enumerate(CONCEPTS)]),
        (
            "The projects",
            [
                (f"{m} {PROJECTS[m][0]}", first + 2 * i, PROJECTS[m][1])
                for i, m in enumerate(spreads)
            ],
        ),
        (
            "Quick reference",
            [
                ("Which metric for which problem?", last, "nav"),
                ("From branch to live app", last + 1, "nav"),
            ]
            + [
                (f"Interview revision: {owner}", last + 2 + i, "nav")
                for i, (owner, _) in enumerate(revision)
            ],
        ),
    ]
    pages = [cover(), contents(entries), ml_map(), workflow()]
    pages += [make() for _, _, make in CONCEPTS]
    pages += [p for pair in spreads.values() for p in pair]
    return pages + [metrics(), engineering()] + [p for _, p in revision]
