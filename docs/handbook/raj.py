"""Raj's chapters: 02 regression, 04 classification, 06 NLP, 08 reinforcement learning."""

import math

import numpy as np
from components import (
    Flow,
    bars,
    brackets,
    chapter,
    columns,
    dot,
    dumbbells,
    equation,
    facts,
    figure,
    frac,
    frame,
    group,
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
    var,
)
from figures import CUISINE, big_map, price_scatter

# ---- Chapter 2: Pumpkin Price Predictor ----


def fits():
    """Illustrative: one cloud of points, a straight line and a degree-2 curve."""
    rng = np.random.default_rng(3)
    xs = np.linspace(0.4, 9.6, 15)
    ys = 2 + 1.5 * xs - 0.13 * xs**2 + rng.normal(0, 0.42, xs.size)
    w, h, gap = 450, 230, 36
    fx, fy = scaler(xs, 18, w - 18), scaler(ys, h - 20, 20)
    grid, body = np.linspace(xs.min(), xs.max(), 60), ""
    for i, degree in enumerate((1, 2)):
        fit = np.polynomial.Polynomial.fit(xs, ys, degree)
        panel = "".join(line([(fx(x), fy(y)), (fx(x), fy(fit(x)))], "var(--pale)", 3) for x, y in zip(xs, ys, strict=True))
        panel += line(list(zip(fx(grid), fy(fit(grid)), strict=True)), "var(--c)", 3.5)
        panel += "".join(dot(fx(x), fy(y), 7, "var(--navy)") for x, y in zip(xs, ys, strict=True)) + frame(w, h)
        body += f'<g transform="translate({i * (w + gap)} 0)">{panel}</g>'
    return svg(936, h, body, label="A straight line and a curve through the same points")


def concept_02():
    y_hat = "<mover><mi>y</mi><mo>^</mo></mover>"
    beta = lambda i: sub(mi("β"), i)  # noqa: E731
    blocks = [
        title("A line, then a curve", "Regression predicts a number. Linear regression gives every input a weight, and the weights add up to the prediction."),
        figure("Figure 2.1", fits(), "Illustrative, made-up points. Left: a straight line. Right: a curve with a squared term. Grey bars are the misses."),
        columns(
            equation("2.1", y_hat, mo("="), beta(mn(0)), mo("+"), total(mi("j")), beta(mi("j")), sub(mi("x"), mi("j"))),
            "<p>The prediction is a base value plus weight times input, for every input.</p>",
            "500px 1fr", rule=True, align="center",
        ),
        columns(
            equation("2.2", "<munder><mi>min</mi><mi>β</mi></munder><mspace width='.2em'></mspace>", total(mi("i")), sup(group(brackets(sub(mi("y"), mi("i")), mo("−"), f"<msub>{y_hat}<mi>i</mi></msub>")), mn(2))),
            "<p><b>Least squares</b> picks the weights that make the squared misses as small as possible.</p>",
            "500px 1fr", rule=True, align="center",
        ),
        plain(
            "Words and curves",
            "A model cannot read “Boston”, so each city becomes its own 0/1 column (<b>one-hot encoding</b>). A <b>polynomial</b> model "
            "of degree 2 adds squares and products, so it can learn “this variety in this city”.",
        ),
        columns(
            note("In our project", "The degree-2 model on date, variety, city and package had the lowest cross-validation error (RMSE 2.39)."),
            note("Common mistake", "Trusting one split. Without package, the curve won on the test split but lost in cross-validation."),
        ),
    ]  # fmt: skip
    return chapter("02", "concept", blocks, "02-regression/README.md and docs/ML_JOURNEY_GUIDE.md")


def project_02():
    flow = (
        Flow(936, 278)
        .node("raw", 0, 0, 280, 92, "<b>USDA market reports</b><br>1,757 rows")
        .node("clean", 328, 0, 280, 92, "<b>Clean</b><br>415 bushel rows")
        .node("cv", 656, 0, 280, 92, "<b>Compare</b><br>ten models, 5-fold CV")
        .node("poly", 656, 178, 280, 92, "<b>Polynomial model</b><br>predicts the price")
        .node("colour", 0, 178, 280, 92, "<b>Colour model</b><br>991 rows, two colours")
        .node("app", 328, 178, 280, 92, "<b>Streamlit app</b><br>two tabs", "solid")
        .edge("raw", "clean")
        .edge("clean", "cv")
        .edge("cv", "poly", "bt")
        .edge("poly", "app", "lr")
        .edge("raw", "colour", "bt")
        .edge("colour", "app")
    )
    blocks = [
        title("How the price predictor works", "Someone stocking a farm shop wants to know what a bushel of pumpkins will cost. It depends on when, where and what they buy."),
        figure("Figure 2.2", flow.svg("Pipeline of the pumpkin project"), "Two models from one file: a price (regression) and a colour (classification)."),
        facts((
            ("Data", "US pumpkin prices from USDA market reports, 2016 to 2017"),
            ("Size", "1,757 raw rows with 26 columns"),
            ("Target", "US$ per bushel, the average of the low and the high price"),
            ("Licence", "Public domain, so the data is in the repo"),
        )),
        plain("Cleaning decides what the model learns", "Bins and per-pound sales cannot be compared with bushels, so we keep only bushel packages. Then every price becomes a price per bushel. The encoding sits inside the model’s pipeline, so the app treats a typed-in row exactly like a training row."),
        note("No Indian twist here", "This was our first module, and it has only the lesson track. Every mandi has the same question, but our data is from US cities. The model cannot price anything in India."),
        live_line("02"),
    ]  # fmt: skip
    return chapter("02", "project", blocks, "02-regression/README.md and docs/ML_JOURNEY_GUIDE.md")


def results_02():
    rows = [
        ("Date only", "9.44", "10.66", "0.03"),
        ("+ variety", "3.37", "5.26", "0.77"),
        ("+ city", "2.57", "4.03", "0.86"),
        ("+ package", "1.91", "2.85", "0.93"),
        ("+ curved terms (final model)", "1.49", "2.26", "0.96"),
    ]
    blocks = [
        title("What the price model can do", size=50),
        table("Table 2.1", "Scores on the same held-out 20%. MAE and RMSE in US$ per bushel.", ("Inputs", "MAE", "RMSE", "R²"), rows, best=(4,), numeric=(1, 2, 3)),
        columns(
            figure("Figure 2.3", price_scatter(500, 270, 6.5, (10, 20, 30, 40)), "Actual price (across) and predicted price (up) on held-out rows."),
            plain("How to read it", "A perfect model would put every dot on the line. The final model misses by US$ 1.49 on average. RMSE is larger (2.26) because it squares the misses, so a few big ones count extra."),
            "500px 1fr", rule=True,
        ),
        plain("Limitations", "We compute the price per bushel from the package size, and package is also an input. So part of its gain (R² 0.86 → 0.93) comes from our own conversion. The data is small, US-only, and covers late August to mid December."),
        note("Interview angle", "<b>“Your R² is 0.96. How do you know it is real?”</b> It comes from rows the model never saw, and we chose the model by cross-validation on the training rows, not by the test score. The official solution prints R² on its training rows, which is an easier exam."),
    ]  # fmt: skip
    return chapter("02", "results", blocks, "02-regression/README.md, Results and Limitations")


# ---- Chapter 4: Desi Dish Detective ----


def sigmoid():
    w, h = 430, 262
    xs = np.linspace(-6, 6, 80)
    fx, fy = scaler(xs, 14, w - 14, 0), scaler([0, 1], h - 34, 22, 0)
    body = line([(0, fy(0.5)), (w, fy(0.5))], "var(--rule)", 1.5) + line([(fx(0), 10), (fx(0), h - 24)], "var(--rule)", 1.5)
    body += line(list(zip(fx(xs), fy(1 / (1 + np.exp(-xs))), strict=True)), "var(--c)", 4) + frame(w, h)
    body += label(14, fy(1) + 20, "p near 1: yes", kind="label") + label(w - 14, fy(0) + 20, "p near 0: no", anchor="end", kind="label")
    return svg(w, h, body, label="The sigmoid curve turns any score into a probability")


def smote():
    """Illustrative: a synthetic training point between a training and a test point."""
    w, h = 430, 262
    real = [(70, 70), (60, 170), (150, 200), (185, 88), (345, 195), (300, 70)]
    tests, pairs = {3, 4}, [(0, 3), (2, 4), (1, 2), (5, 4)]
    body = "".join(line([real[a], real[b]], "var(--rule)", 1.5) for a, b in pairs)
    for (a, b), share in zip(pairs, (0.6, 0.5, 0.5, 0.55), strict=True):
        x, y = (real[a][k] + share * (real[b][k] - real[a][k]) for k in (0, 1))
        body += f'<path d="M{x - 8:.1f} {y:.1f}h16M{x:.1f} {y - 8:.1f}v16" stroke="var(--navy)" stroke-width="4"/>'
    body += "".join(ring(x, y, 10) if i in tests else dot(x, y, 10) for i, (x, y) in enumerate(real))
    return svg(w, h, body + frame(w, h), label="SMOTE mixes neighbours, so training points can contain test points")


def concept_04():
    z = group(mo("−"), mi("z"))
    new, a, b = (sub(mi("x"), mi(n)) for n in ("new", "a", "b"))
    blocks = [
        title("Logistic regression, and a leak", "Despite its name, logistic regression is a classifier. It turns a weighted sum of the inputs into a probability."),
        columns(
            figure("Figure 4.1", sigmoid(), "The sigmoid curve: score across, probability up."),
            equation("4.1", mi("p"), mo("="), frac(mn(1), group(mn(1), mo("+"), sup(mi("e"), z))), size=40)
            + f'<p style="margin-top:12px">{var("z")} is the weighted sum of the inputs. Here the inputs are ingredients, each 0 or 1.</p>'.replace("each 0 or 1", '<span data-n="label">each 0 or 1</span>')
            + '<p style="margin-top:10px"><b>One-vs-rest:</b> we train one model per cuisine. The highest probability wins.</p>',
            "430px 1fr",
        ),
        columns(
            figure("Figure 4.2", smote(), "Illustrative, made-up points. Filled: training. Open: test. Plus: synthetic."),
            equation("4.2", new, mo("="), a, mo("+"), mi("λ"), brackets(b, mo("−"), a), size=34)
            + f'<p style="margin-top:12px"><b>SMOTE</b> helps small classes. It makes a new row between two real neighbours, with a random {var("λ")} from 0 to 1.</p>'.replace("from 0 to 1", '<span data-n="label">from 0 to 1</span>')
            + '<p style="margin-top:10px">If you do this before the split, a training row can be half a test row. The model has partly seen the exam.</p>',
            "430px 1fr", rule=True,
        ),
        columns(
            note("In our project", "Every macro-F1 fell once we split first, as the lesson’s order leaks. Five of the six models lost 0.05 to 0.09, and a different model won."),
            note("Common mistake", "Balancing, scaling or encoding with all rows. Split first. Then learn every step from the training part only."),
        ),
    ]  # fmt: skip
    return chapter("04", "concept", blocks, "04-classification/README.md and docs/ML_JOURNEY_GUIDE.md")


def project_04():
    flow = (
        Flow(936, 342)
        .node("in", 0, 0, 280, 96, "<b>Your ingredients</b><br>English or Hindi")
        .node("norm", 328, 0, 280, 96, "<b>One name for each</b><br>dahi → yogurt")
        .node("one", 656, 0, 280, 96, "<b>Stage 1: cuisine</b><br>trained on 2,448 recipes")
        .node("region", 0, 230, 280, 96, "<b>Stage 2: region</b><br>trained on 241 dishes")
        .node("veg", 328, 230, 280, 96, "<b>Stage 2: veg or not</b><br>trained on 255 dishes")
        .node("out", 656, 230, 280, 96, "<b>Not Indian</b><br>show the cuisine", "solid")
        .edge("in", "norm")
        .edge("norm", "one")
        .edge("one", "out", "bt")
        .edge("one", "veg", "bt", shift=(-80, 0), via=((716, 163), (468, 163)))
        .edge("one", "region", "bt", shift=(-80, 0), via=((716, 163), (140, 163)), label="if Indian", at=(300, 152))
    )
    rows = [
        ("Cuisines (lesson)", "2,448 recipes, 380 ingredient columns", "MIT-licensed course", "Data and model"),
        ("Indian Food 101", "255 dishes, 190 ingredients", "© original authors", "Models only"),
    ]
    blocks = [
        title("How Desi Dish Detective works", "“I have paneer, tomato, cream and garam masala. What am I making, and is it veg?”"),
        figure("Figure 4.3", flow.svg("Two-stage pipeline of the dish classifier"), "Two stages. Only Indian dishes get a region and a veg label."),
        table("Table 4.1", "Two datasets with different licences.", ("Dataset", "Size", "Licence", "In the repo"), rows),
        plain("The same yogurt has many names", "Curd, dahi and दही must all switch on the same column. A hand-made table maps about 500 Hindi, Devanagari and English variants to 126 names. With spelling fixes, 365 raw spellings became 190 ingredients."),
        note("The licence decided what we publish", "Indian Food 101 is marked “Data files © Original Authors”, which gives no right to share it. So the file never entered git. We train on our own machine and commit only the models, the scores and the ingredient names."),
        live_line("04"),
    ]  # fmt: skip
    return chapter("04", "project", blocks, "04-classification/README.md and docs/ML_JOURNEY_GUIDE.md")


def results_04():
    rows = [(name, f"{acc:.3f}", f"{f1:.3f}", f"{indian:.3f}") for name, acc, f1, indian, _ in CUISINE]
    rows.append(("Baseline: always Korean", "0.327", "0.098", "0.000"))
    pairs = [("Veg: our model", 0.966), ("Veg: one-line keyword rule", 0.958), ("Veg: always “veg”", 0.470), ("Region: our model", 0.439), ("Region: always “West”", 0.078)]
    blocks = [
        title("Where it works, and where it ties", size=50),
        table("Table 4.2", "Five cuisines, leak-free, 735 real test recipes.", ("Model", "Accuracy", "Macro-F1", "F1 for Indian"), rows, best=(0,), numeric=(1, 2, 3)),
        figure("Figure 4.4", bars(pairs, label_w=330, row=38, strong=(0, 3), vmax=1, shown="{:.3f}", alt="Macro F1 of the veg and region models and their baselines"), "Macro-F1 on Indian dishes, repeated cross-validation."),
        columns(
            plain("How to read it", "Indian is the easiest cuisine to spot. The veg model only ties with a rule that looks for meat, fish or egg. Region is hard: it is wrong almost half the time."),
            plain("Limitations", "Only 29 dishes are non-veg, and Central India has 3 dishes. The lesson data has no column for sugar, salt or jaggery."),
        ),
        note("Interview angle", "<b>“Your veg model ties with a one-line rule. Why deploy it?”</b> It had the highest mean, but the 0.008 gap is within noise, and the app says so. In a company I would ship the rule: it is simpler and easier to explain."),
    ]  # fmt: skip
    return chapter("04", "results", blocks, "04-classification/README.md, Results and Dataset")


# ---- Chapter 6: Review Radar ----


def tiny_weights():
    """Illustrative: TF-IDF weights (formula 6.1) of one tiny review among three."""
    reviews = ["bad phone", "good battery", "good camera not good battery"]
    words, chosen = [r.split() for r in reviews], reviews[2].split()
    rows = []
    for word in ("good", "camera", "not", "battery"):
        df = sum(word in r for r in words)
        rows.append((f"{word}", (1 + math.log(chosen.count(word))) * (math.log((1 + len(reviews)) / (1 + df)) + 1)))
    return bars(rows, w=430, label_w=110, row=44, strong=(0,), alt="TF-IDF weights of four words")


def margin():
    """Illustrative: two classes, the separating line and the widest gap."""
    w, h = 430, 214
    left = [(60, 60), (95, 120), (50, 165), (130, 50), (120, 172), (168, 112)]
    right = [(372, 48), (330, 100), (385, 130), (300, 160), (360, 180), (262, 102)]
    body = '<path d="M215 0V214" stroke="var(--navy)" stroke-width="3"/><path d="M168 0V214M262 0V214" stroke="var(--navy)" stroke-width="1.5" stroke-dasharray="3 7"/>'
    body += "".join(mark(0, x, y, 9) for x, y in left) + "".join(mark(1, x, y, 9) for x, y in right)
    return svg(w, h, body + frame(w, h), label="A line that separates two classes with the widest gap")


def concept_06():
    ln = mi("ln")
    blocks = [
        title("From words to numbers", "A model cannot read. First every review becomes a row of numbers. Then a linear model separates the classes."),
        equation("6.1", mi("weight"), mo("="), brackets(mn(1), mo("+"), ln, "<mspace width='.15em'></mspace>", mi("tf")), "<mspace width='.25em'></mspace>", "<mrow><mo>(</mo>", ln, "<mspace width='.12em'></mspace>", frac(group(mn(1), mo("+"), mi("n")), group(mn(1), mo("+"), mi("df"))), mo("+"), mn(1), "<mo>)</mo></mrow>"),
        columns(
            f'<div data-n="made-up">{figure("Figure 6.1", tiny_weights(), "Illustrative. Weights in the made-up review “good camera not good battery”.")}</div>',
            f"<p><b>TF-IDF.</b> {var('tf')} counts the word in this review. {var('n')} is the number of reviews, and {var('df')} is how many of them contain the word.</p>"
            '<p style="margin-top:10px">A word weighs more if it is rare elsewhere, so “camera” beats “battery”. “Good” appears twice. That helps, but it does not count double. Then every review is scaled to the same length.</p>',
            "430px 1fr", rule=True,
        ),
        columns(
            figure("Figure 6.2", margin(), "Illustrative, made-up points. The solid line has the widest gap to both classes."),
            equation("6.2", mi("gap"), mo("="), frac(mn(2), group(mo("‖"), mi("w"), mo("‖"))))
            + f"<p style='margin-top:8px'><b>Linear SVC</b> looks for the line with the widest gap. {var('w')} holds one learned weight per word, so we can show which words decided.</p>",
            "430px 1fr", rule=True,
        ),
        columns(
            note("In our project", "36,330 words and word pairs. Pairs matter: “not bad” is praise."),
            note("Common mistake", "Removing stop words. The usual lists contain “not” and “but”."),
        ),
    ]  # fmt: skip
    return chapter("06", "concept", blocks, "06-nlp/README.md and src/train.py; scikit-learn’s TF-IDF formula")


def project_06():
    flow = (
        Flow(936, 342)
        .node("text", 0, 0, 280, 96, "<b>Review</b><br>English, Hinglish, Hindi")
        .node("layer", 328, 0, 280, 96, "<b>Hinglish layer</b><br>bekar → useless")
        .node("tfidf", 656, 0, 280, 96, "<b>TF-IDF</b><br>36,330 features")
        .node("svc", 656, 230, 280, 96, "<b>Linear SVC</b><br>+ calibrated confidence")
        .node("split", 0, 230, 280, 96, "<b>Split into clauses</b><br>find the aspect of each")
        .node("out", 328, 230, 280, 96, "<b>Sentiment</b><br>overall and per aspect", "solid")
        .edge("text", "layer")
        .edge("layer", "tfidf")
        .edge("tfidf", "svc", "bt")
        .edge("svc", "out", "lr")
        .edge("text", "split", "bt")
        .edge("split", "layer", "tb", label="each clause", via=((140, 163), (468, 163)), at=(304, 152))
    )
    blocks = [
        title("How Review Radar works", "Is this review happy or unhappy? And is it about the battery, the camera or the courier?"),
        figure("Figure 6.3", flow.svg("Pipeline of the review app"), "The same model scores the whole review and each clause."),
        facts((
            ("Data", "Product reviews from an Indian e-commerce site, on Kaggle"),
            ("Size", "189,856 reviews after dropping 18 without a rating or text"),
            ("Labels", "From the stars: 1–2 negative, 3 neutral, 4–5 positive"),
            ("Licence", "ODbL 1.0 for the database. The texts belong to their authors"),
            ("In the repo", "Only the trained model. No review text was ever committed"),
        )),
        plain("A small layer for Hinglish", "A hand-made list of about 30 words and phrases maps “accha” to “good” and “bakwas” to “rubbish”. Hindi puts “nahi” after the word it negates, so the layer moves it in front: “bahut accha nahi” becomes “not very good”."),
        note("The column we did not use", "One column looked like review text, but it was a stock title picked from the star rating. It gives away the label 96.6% of the time. It would give a great score and a useless model."),
        live_line("06"),
    ]  # fmt: skip
    return chapter("06", "project", blocks, "06-nlp/README.md, Dataset and Approach")


def results_06():
    rows = [
        ("TextBlob (word list)", "0.811", "0.577", "0.120"),
        ("VADER (word list)", "0.817", "0.596", "0.160"),
        ("Logistic regression", "0.786", "0.670", "0.301"),
        ("Multinomial Naive Bayes", "0.842", "0.676", "0.311"),
        ("Linear SVC (final model)", "0.889", "0.709", "0.332"),
    ]
    layer = [("Our model", "", 0.40, 0.63), ("VADER", "", 0.40, 0.66), ("TextBlob", "", 0.34, 0.66)]
    blocks = [
        title("Training beats a word list", size=50),
        table("Table 6.1", "189,856 reviews, 5-fold cross-validation.", ("Model", "Accuracy", "Macro-F1", "F1 for neutral"), rows, best=(4,), numeric=(1, 2, 3)),
        columns(
            plain("How to read it", "The trained models learn from the reviews, for example that “but” and “average” often mean neutral. A fixed list cannot. Copies of long reviews stay in one fold."),
            plain("Limitations", "Neutral is hard: only 28% of 3-star reviews are recognised. Many just say “good”. Stars rate the product, not the courier, so “late delivery” alone comes out positive."),
        ),
        columns(
            figure("Figure 6.4", dumbbells(layer, ("No layer", "With layer"), 520, 136, 46, 0.2, 0.8, (0.2, 0.5, 0.8), alt="Accuracy with and without the Hinglish layer"), "Side test: accuracy on 35 reviews we wrote."),
            plain("Side test, not the headline", "Does the Hinglish layer help? On our own 35 Hinglish and Hindi reviews, yes, and it helps the word lists just as much. But 35 is a small test: one review is about 3 points."),
            "520px 1fr", rule=True,
        ),
        note("Interview angle", "<b>“Why macro-F1 and not accuracy?”</b> Because 78.1% of the reviews are positive. VADER beats logistic regression on accuracy (0.817 against 0.786) but loses on macro-F1 (0.596 against 0.670), because it almost never gets neutral right."),
    ]  # fmt: skip
    return chapter("06", "results", blocks, "06-nlp/README.md, Results")


# ---- Chapter 8: Dabbawala Q ----


def concept_08():
    flow = (
        Flow(936, 244)
        .node("agent", 0, 62, 270, 120, "<b>Agent</b><br>the dabbawala", "solid")
        .node("world", 666, 62, 270, 120, "<b>Environment</b><br>the Mumbai grid")
        .edge("agent", "world", "tt", via=((135, 34), (801, 34)), label="action: up, down, left or right", at=(468, 22))
        .edge("world", "agent", "bb", via=((801, 210), (135, 210)), label="new state and reward (minus the minutes)", at=(468, 238))
    )
    q = group(mi("Q"), brackets(mi("s"), mo(","), mi("a")))
    best = group("<mspace width='.1em'></mspace>", mi("max"), "<mspace width='.1em'></mspace>", mi("Q"), brackets(sup(mi("s"), mo("′")), mo(","), sup(mi("a"), mo("′"))))
    blocks = [
        title("Learning by trial and error", "Reinforcement learning has no labelled data. An agent acts, gets a reward, and finds out what pays off."),
        figure("Figure 8.1", flow.svg("The loop between agent and environment"), "The loop. One trip is a chain of such steps from the station to the office."),
        equation("8.1", q, mo("←"), q, mo("+"), mi("α"), "<mrow><mo>[</mo>", mi("r"), mo("+"), mi("γ"), best, mo("−"), q, "<mo>]</mo></mrow>", size=35),
        f"<p>The <b>Q-table</b> stores how good each move {var('a')} is in each place {var('s')}. After every move, <b>Q-learning</b> "
        f"corrects one entry a little. It aims at the reward {var('r')} plus the best next value.</p>",
        '<p data-n="made-up"><b>Illustrative example.</b> The old value is −5, the reward −1, and the best next value 10. '
        "New value: −5 + 0.1 × (−1 + 0.95 × 10 + 5) = −3.65.</p>",
        facts((
            ("α = 0.1", "<b>Learning rate:</b> how much one move changes the table"),
            ("γ = 0.95", "<b>Discount:</b> how much later minutes count"),
            ("ε: 1 → 0.05", "<b>Exploration:</b> the chance of a random move, high at first"),
        )),
        columns(
            note("In our project", "200 states (100 cells, with or without chai), 4 moves and 2,000 training trips."),
            note("Common mistake", "A bonus he can collect twice. He would walk in circles around the chai stall."),
        ),
    ]  # fmt: skip
    return chapter("08", "concept", blocks, "08-reinforcement/README.md, Approach")


def project_08():
    rewards = [
        ("Move onto a road tile", "1", "−1"),
        ("Drive into a traffic jam", "1 + 9", "−10"),
        ("Slip in a pothole (chance p)", "1 + 8", "−9"),
        ("First chai of the trip", "1", "−1 + 2"),
        ("Deliver within 60 minutes", "", "+20"),
        ("Miss the deadline", "", "−20"),
    ]
    blocks = [
        title("How Dabbawala Q works", "Three streets lead from Churchgate station to the office. Which one is fastest depends on the rain, and nobody tells the agent the odds."),
        figure("Figure 8.2", big_map(), "The map with both learned routes. The lane also has a chai stall."),
        table("Table 8.1", "The rewards we wrote. The reward is minus the minutes, plus bonuses.", ("Event", "Minutes", "Reward"), rewards, numeric=(1, 2)),
        facts((
            ("Data", "None: our own code simulates every trip, so no licence is needed"),
            ("In the repo", "The trained Q-tables"),
        )),
        note("The answer key", "Value iteration knows all the rules and computes the best possible route. The agent never sees it. We use it only to check what the agent learned."),
        live_line("08"),
    ]  # fmt: skip
    return chapter("08", "project", blocks, "08-reinforcement/README.md, Dataset and Approach")


def results_08():
    rows = [
        ("Random moves", "61.3", "61.3", "61.3"),
        ("Shortest path, ignores jams", "36.0", "36.0", "36.0"),
        ("Shortest path that avoids jams", "15.0", "18.2", "24.3"),
        ("Q-learning", "15.0", "18.2", "19.0"),
        ("Best possible (value iteration)", "15.0", "18.2", "19.0"),
    ]
    seeds = [("250", "90%", "20%", "20%"), ("500", "100%", "90%", "100%"), ("1,000", "100%", "80%", "100%"), ("2,000", "100%", "90%", "100%")]
    head = ("p = 0", "p = 0.1", "p = 0.3")
    blocks = [
        title("It finds the best route, usually", size=50),
        table("Table 8.2", "Average minutes over 500 test trips. p is the chance of slipping in a pothole.", ("Agent", *head), rows, best=(3,), numeric=(1, 2, 3)),
        columns(
            plain("How to read it", "Shortest is not fastest. While it is dry, a map that avoids jams is as good as learning. In heavy rain Q-learning is 5.3 minutes faster, because it has felt the potholes."),
            plain("Limitations", "It is a toy grid with hand-made rewards. The table fits this one map: move a jam, and it must be trained again."),
        ),
        table("Table 8.3", "Share of 10 random seeds that find the best route.", ("Training trips", *head), seeds, numeric=(1, 2, 3)),
        plain("The reward we wrote, not the goal we meant", "At p = 0.15 the agent still takes the pothole lane (19.5 minutes), although the sea face is faster (19.0). The chai bonus is worth more to it than half a minute."),
        note("Interview angle", "<b>“Could you solve this without reinforcement learning?”</b> Yes, if you know all the rules: value iteration gives the same routes. Q-learning is for the case where the slip chance is unknown and you can only try."),
    ]  # fmt: skip
    return chapter("08", "results", blocks, "08-reinforcement/README.md, Results and Limitations")


PAGES = {
    "02-concept": concept_02,
    "02-project": project_02,
    "02-results": results_02,
    "04-concept": concept_04,
    "04-project": project_04,
    "04-results": results_04,
    "06-concept": concept_06,
    "06-project": project_06,
    "06-results": results_06,
    "08-concept": concept_08,
    "08-project": project_08,
    "08-results": results_08,
}
