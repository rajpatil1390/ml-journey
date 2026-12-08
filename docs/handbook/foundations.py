"""Chapter 1, pages 13 to 17: the ideas that every project uses."""

from components import (
    Flow,
    columns,
    equation,
    figure,
    frac,
    group,
    label,
    mi,
    mn,
    mo,
    note,
    page,
    plain,
    svg,
    table,
    title,
    total,
)

GUIDE = "docs/ML_JOURNEY_GUIDE.md"


def foundation(i, topic, blocks, source):
    return page(f"foundations-{i}", "nav", "Chapter 1: Foundations", topic, blocks, source)


def learning():
    flow = (
        Flow(936, 330)
        .node("d1", 0, 0, 270, 64, "Data", "pale")
        .node("r1", 0, 76, 270, 64, "Rules from a person", "pale")
        .node("c1", 368, 25, 220, 90, "Computer")
        .node("a1", 686, 25, 250, 90, "Answers", "solid")
        .node("d2", 0, 188, 270, 64, "Data", "pale")
        .node("r2", 0, 264, 270, 64, "Known answers", "pale")
        .node("c2", 368, 213, 220, 90, "Computer")
        .node("a2", 686, 213, 250, 90, "Rules<br>= the model", "solid")
    )
    for n in "12":
        flow.edge(f"d{n}", f"c{n}", shift=(0, -12)).edge(f"r{n}", f"c{n}", shift=(0, 12)).edge(f"c{n}", f"a{n}")
    blocks = [
        title(
            "What is machine learning?",
            "In normal programming, a person writes the rules. In machine learning, a person gives examples, "
            "and the computer finds the rules.",
        ),
        figure("Figure 1.1", flow.svg("Normal programming and machine learning"), "Normal programming (top) and machine learning (bottom)."),
        plain(
            "An everyday example: lottery fraud by SMS",
            "With a fixed rule, you block every message that contains the word “lottery”. The fraudster writes “l0ttery” and gets "
            "through. With machine learning, you show the computer many fraud messages and many real ones. It learns what fraud "
            "looks like. When the tricks change, you give it new examples.",
        ),
        plain(
            "When is it the right tool?",
            "When the rules are hard to write down, when they keep changing, and when you have enough good examples. "
            "If a short rule already works, use the rule.",
        ),
        columns(
            note(
                "Try the simple rule first",
                "In chapter 4, a one-line rule (is there meat, fish or egg?) does as well as our trained model. In chapter 9, "
                "no model beats a one-line credit rule on accuracy.",
            ),
            note(
                "Where this comes from",
                "Module 01 of our repo holds notes on the four introduction lessons of the course. This chapter builds on them.",
            ),
        ),
    ]
    return foundation(1, "Learning from examples", blocks, f"{GUIDE}, section 2, and 01-intro/README.md")


def types():
    flow = Flow(936, 380)
    flow.node("ml", 318, 0, 300, 52, "<b>Machine learning</b>")
    kinds = (("sup", 0, 456, "Supervised<br>learns from examples with answers"), ("uns", 496, 200, "Unsupervised<br>no answers"), ("rl", 736, 200, "Reinforcement<br>only a reward"))
    for key, x, w, words in kinds:
        flow.node(key, x, 104, w, 76, words)
        flow.edge("ml", key, "bt", via=((468, 78), (x + w / 2, 78)))
    leaves = (
        (0, 206, 220, "<b>Regression</b><br>a number: 02", "reg"),
        (236, 206, 220, "<b>Classification</b><br>03, 04, 09", "cls"),
        (0, 296, 220, "<b>Time series</b><br>a number: 07", "ts"),
        (236, 296, 220, "<b>NLP</b><br>a text’s class: 06", "nlp"),
        (496, 206, 200, "<b>Clustering</b><br>groups: 05", "clu"),
        (736, 206, 200, "<b>Q-learning</b><br>a route: 08", "rl"),
    )
    for i, (x, y, w, words, colour) in enumerate(leaves):
        flow.front.append(f'<g class="t-{colour}" data-n="label">')
        flow.node(f"leaf{i}", x, y, w, 76, words, "solid")
        flow.front.append("</g>")
    rows = [
        ("Regression", "Guessing the auto fare before the ride"),
        ("Classification", "Sorting tomatoes into “good” and “for chutney”"),
        ("Clustering", "Wedding guests forming groups by themselves"),
        ("Reinforcement learning", "Learning to ride a cycle: fall, adjust, try again"),
        ("NLP", "Understanding that “ekdum mast” is praise"),
        ("Time series", "A chai stall planning milk from past days"),
    ]
    blocks = [
        title("The map of ML types", "The type depends on what you have: examples with answers, examples without, or only a reward."),
        figure("Figure 1.2", flow.svg("Types of machine learning and our projects"), "Types of machine learning, with our module numbers and chapter colours."),
        table("Table 1.1", "The same types in everyday life.", ("Type", "Everyday example"), rows),
        note(
            "NLP and time series are kinds of data",
            "They are not separate ways of learning. Review Radar is classification on text. Urja Drishti predicts numbers in time order.",
        ),
    ]
    return foundation(2, "Types of ML", blocks, f"{GUIDE}, section 2.3")


def steps():
    parts = [
        ("Problem", "what you predict, and for whom"),
        ("Data", "check the licence and the dates"),
        ("Cleaning", "fix units, gaps and spellings"),
        ("Features", "what the model may see"),
        ("Split", "hide some rows from the model"),
        ("Model", "start simple, then compare"),
        ("Evaluation", "pick a metric that fits"),
        ("Deployment", "save the model, build the app"),
    ]
    flow = Flow(936, 330)
    for i, (name, words) in enumerate(parts):
        x, y = (i % 4) * 242, 0 if i < 4 else 190
        flow.node(str(i), x, y, 210, 112, f'<b data-n="label">{i + 1}. {name}</b><br>{words}', "solid" if i == 7 else "line")
    for i in (0, 1, 2, 4, 5, 6):
        flow.edge(str(i), str(i + 1))
    flow.edge("3", "4", "bt", via=((831, 152), (105, 152)))
    rows = [
        ("Data", "07", "A public dataset had its weeks shuffled"),
        ("Cleaning", "04", "365 ingredient spellings became 190"),
        ("Features", "09", "One merged income column did more than deleting three"),
        ("Split", "04", "Balancing before the split gave inflated scores"),
        ("Evaluation", "06", "Accuracy and macro-F1 rank the models differently"),
        ("Deployment", "03", "The app must build its input exactly as in training"),
    ]
    rows = [(a, f'<span data-n="label">{m}</span>', b) for a, m, b in rows]
    blocks = [
        title("From a question to a live app", "Training the model is only one of eight steps. Many of our surprises came from the other seven."),
        figure("Figure 1.3", flow.svg("The eight steps of an ML project"), "The eight steps. If the evaluation is not good enough, go back to the features."),
        table("Table 1.2", "Where each step mattered most for us.", ("Step", "Module", "What happened"), rows),
        note(
            "Interview angle",
            "<b>“Walk me through an ML project.”</b> Use these eight steps, and give one real problem you met at two of them. "
            "Problems and fixes are more convincing than a list of tools.",
        ),
    ]
    return foundation(3, "The workflow", blocks, f"{GUIDE}, section 2.2")


def folds():
    """Five rounds of cross-validation: each part is the test set once."""
    body = ""
    for r in range(5):
        y = r * 40
        body += label(0, y + 24, f"Round {r + 1}", kind="label")
        for c in range(5):
            body += f'<rect x="{130 + c * 130}" y="{y}" width="126" height="32" fill="{"var(--navy)" if r == c else "var(--hair)"}"/>'
        body += label(800, y + 24, f"score {r + 1}", kind="label")
    return svg(936, 196, body, label="Five-fold cross-validation")


def testing():
    k = mi("k")
    average = equation("1.1", mi("CV score"), mo("="), frac(mn(1), k), total(group(mi("i"), mo("="), mn(1)), k), mi("score"), "<mspace width='.1em'></mspace>", "<msub><mi></mi><mi>i</mi></msub>")
    blocks = [
        title("Testing a model fairly", "You practise with old question papers. The board exam has new questions. Marks on papers you already solved prove nothing."),
        figure("Figure 1.4", folds(), "Cross-validation with 5 folds. Dark: test part. Light: training parts."),
        columns(average, "<p>One split can be lucky. Cross-validation tests on every part once and takes the average. We used it to choose or score the models in chapters 2, 3, 4, 6 and 9.</p>".replace("chapters 2, 3, 4, 6 and 9", '<span data-n="label">chapters 2, 3, 4, 6 and 9</span>'), "440px 1fr", rule=True, align="center"),
        columns(
            plain("Overfitting", "The model learns the noise, like a student who learns the guide book by heart. It looks great in training and worse on new data."),
            plain("Underfitting", "The model is too simple, like a student who reads only the chapter titles. It is bad on both."),
            rule=True,
        ),
        note(
            "Data leakage: the exam paper leaks the night before",
            "The model sees information it will not have in real life. In chapter 6, one column is a stock title picked from the "
            "star rating. It gives away the label 96.6% of the time, so we did not use it. In chapter 4, the lesson’s order of "
            "steps mixed test recipes into the training data.",
        ),
    ]  # fmt: skip
    return foundation(4, "Testing", blocks, f"{GUIDE}, section 2.4")


def metrics():
    rows = [
        ("<b>Really white</b>", "23 found", "8 missed"),
        ("<b>Really orange</b>", "3 false alarms", "165 correct"),
    ]
    p, r = mi("P"), mi("R")
    use = [
        ("MAE, RMSE", "How big is the average miss?", "02"),
        ("Accuracy", "How many answers are right? Only for balanced classes", "03"),
        ("Macro-F1", "Are all classes handled well, also the small ones?", "04, 06"),
        ("Silhouette", "Are the groups separate?", "05"),
        ("MAPE", "How big is the miss in percent?", "07"),
        ("Approval gap", "Are groups of people treated alike?", "09"),
    ]
    use = [(a, b, f'<span data-n="label">{m}</span>') for a, b, m in use]
    blocks = [
        title("Choosing the right metric", "A score only means something if it fits the problem."),
        table("Table 1.3", "Test results of our pumpkin colour model. We look for white pumpkins.", ("", "Model says white", "Model says orange"), rows),
        columns(
            equation("1.2", mi("P"), mo("="), frac(mn(23), group(mn(23), mo("+"), mn(3))), mo("="), mn("0.885"), size=40)
            + '<p style="margin-top:8px"><b>Precision:</b> of the “white” calls, how many were right?</p>',
            equation("1.3", mi("R"), mo("="), frac(mn(23), group(mn(23), mo("+"), mn(8))), mo("="), mn("0.742"), size=40)
            + '<p style="margin-top:8px"><b>Recall:</b> of the white pumpkins, how many did we find?</p>',
            rule=True,
        ),
        columns(
            equation("1.4", sub_f1(), mo("="), frac(group(mn(2), p, r), group(p, mo("+"), r)), mo("="), mn("0.807"), size=40),
            "<p><b>F1</b> is high only if precision and recall are both high. <b>Macro-F1</b> is the plain average of every class’s F1.</p>",
            rule=True,
            align="center",
        ),
        table("Table 1.4", "The metric we used most in each chapter.", ("Metric", "The question it answers", "Module"), use),
    ]
    return foundation(5, "Metrics", blocks, f"{GUIDE}, section 2.5")


def sub_f1():
    return f"<msub>{mi('F')}{mn(1)}</msub>"


PAGES = {
    "foundations-1": learning,
    "foundations-2": types,
    "foundations-3": steps,
    "foundations-4": testing,
    "foundations-5": metrics,
}
