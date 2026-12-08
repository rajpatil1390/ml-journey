"""The last pages: engineering, revision, sources and the live links."""

from components import MODULES, Flow, columns, figure, note, owner_line, page, plain, table, title
from kit import PROJECTS, REPO, qr, short_url

GUIDE = "docs/ML_JOURNEY_GUIDE.md"


def engineering_1():
    flow = (
        Flow(936, 330)
        .node("pr", 0, 110, 190, 96, "<b>Pull<br>request</b>")
        .node("lint", 249, 0, 270, 86, "<b>Ruff lint</b><br>code and notebooks")
        .node("find", 249, 120, 270, 76, "<b>Find changed</b><br>modules")
        .node("pins", 249, 230, 270, 96, "<b>Layout check</b><br>every package pinned")
        .node("run", 578, 230, 150, 96, "<b>Start app</b><br>run its tests")
        .node("ok", 786, 110, 150, 96, "<b>CI<br>passed</b>", "solid")
        .edge("pr", "lint", via=((219, 158), (219, 43)))
        .edge("pr", "find")
        .edge("find", "pins", "bt")
        .edge("pins", "run")
        .edge("lint", "ok", "rt", via=((861, 43),))
        .edge("run", "ok", "rb", via=((861, 278),))
    )
    blocks = [
        title("From a pull request to a live app", "Eight small apps can break in eight ways. Automatic checks catch many mistakes before anyone opens a page.", 50),
        figure("Figure 10.1", flow.svg("The automatic checks on a pull request"), "The checks on GitHub Actions. A change to the docs skips the module checks."),
        plain("What the app check does", "It installs only the packages of that module, starts the app without a browser, and fails if the app raises an error. A missing package shows up here, not in front of a user."),
        plain("Three deployment rules", "<b>Load the model with a path relative to the app file.</b> The cloud starts from the repo root. <b>Train with the same scikit-learn version that the app installs.</b> Otherwise the saved model may not load. <b>Pin every package.</b> The app should still start next month."),
        note("Interview angle", "<b>“What can go wrong between a notebook and a deployed model?”</b> The column order can differ, the labels can be decoded differently, and the library version can differ. The third one happened to us in chapter 3. The version in our model card caught it."),
    ]  # fmt: skip
    return page("engineering-1", "nav", "Chapter 10: Engineering", "Checks and deployment", blocks, f"{GUIDE}, section 4, and .github/workflows/ci.yml")


def engineering_2():
    rows = [
        ("02", "US pumpkin prices", "Public domain", "Data and models"),
        ("03", "Crop recommendation", "Apache 2.0", "Data and models"),
        ("04", "Indian Food 101", "© original authors", "Models only"),
        ("05", "Lata Mangeshkar songs", "CC0", "Data without lyrics"),
        ("06", "Product reviews", "ODbL; texts © authors", "Model only"),
        ("07", "Grid-India reports", "None stated", "A small slice, cited"),
        ("08", "None, simulated", "Not needed", "Q-tables"),
        ("09", "Loan applications", "Unknown", "Models, group averages"),
    ]
    rows = [(f'<span data-n="label">{m}</span>', *rest) for m, *rest in rows]
    blocks = [
        title("Data licences and tests", "Public on Kaggle does not mean free to copy. We check the licence before the first commit."),
        table("Table 10.1", "The main dataset of each project.", ("", "Dataset", "Licence", "In the repo"), rows),
        plain("If the licence is closed or unknown", "Git-ignore the data and train on your own machine. Commit only the models, the scores and group totals. Explain in the README how to download the file. And remember the history: a file deleted in a new commit is still in git."),
        plain("A weak spot we name", "Modules 07 and 09 both lack a clear licence. We share a slice of 07, because it holds daily totals from public reports and no people. Module 09 has one row per applicant, so it stays private."),
        columns(
            note("What we test", "Modules 02 to 09 have 177 tests for the code and the app. Most also run the app with the network blocked."),
            note("What CI runs", "Every changed module’s tests must pass before a merge. That now includes module 02."),
        ),
    ]  # fmt: skip
    return page("engineering-2", "nav", "Chapter 10: Engineering", "Licences and tests", blocks, f"{GUIDE}, sections 4.5 and 4.6")


def revision_1():
    lines = {
        "02": ("Add inputs one by one, and choose by cross-validation.", "1.49", "US$ average miss"),
        "03": ("A high score on synthetic data says little about farms.", "0.993", "test accuracy"),
        "04": ("Split first, then balance. The order changed the winner.", "0.761", "macro-F1"),
        "05": ("Pick k with several signals. A low score can be honest.", "0.225", "silhouette"),
        "06": ("Macro-F1 gives the small class an equal vote.", "0.709", "macro-F1"),
        "07": ("Check the dates first. Give the interval with the number.", "−15.8%", "demand, estimated"),
        "08": ("The agent maximises the reward you wrote.", "19.0", "minutes in the rain"),
        "09": ("Deleting a column does not delete the information.", "0.036", "approval gap, repaired"),
    }
    rows = [
        (
            f'<b class="t-{PROJECTS[m][1]}" style="color:var(--c)" data-n="label">{int(m)}</b>',
            f"<b>{PROJECTS[m][0]}</b><br>{idea}",
            f"<b>{value}</b><br>{unit}",
        )
        for m, (idea, value, unit) in lines.items()
    ]
    habits = (
        "<b>Baseline first.</b> Without one, a score means nothing. <b>Look for leaks</b> before you trust a good score. "
        "<b>Read the licence</b> and the dates of a dataset. <b>Show the spread:</b> folds, seeds or an interval. "
        "<b>Say what the model cannot do.</b>"
    )
    blocks = [
        title("Every chapter in one line", "Read this page the evening before an interview."),
        f'<div class="recap">{table("Table R1", "One idea and one number per project.", ("", "Project and idea", "Number"), rows)}</div>',
        note("Five habits worth keeping", habits),
    ]
    return page("revision-1", "nav", "Revision", "Summaries", blocks, f"{GUIDE} and 09-real-world/README.md")


QUESTIONS = [
    ("Supervised or unsupervised learning?", "Supervised learns from examples with answers (crops, chapter 3). Unsupervised finds groups without them (songs, chapter 5)."),
    ("Regression or classification?", "A number or a category. Chapter 2 does both: a price and a colour."),
    ("What is overfitting?", "The model learns noise. It looks good in training and worse on new data. Cross-validation shows it."),
    ("Why cross-validation?", "One split can be lucky. Several splits give an average and a spread."),
    ("What is data leakage?", "The model sees information it will not have in real life, such as SMOTE before the split (chapter 4)."),
    ("When is accuracy a bad metric?", "When one class is much bigger. In chapter 4, “always vegetarian” gets 0.886 and learns nothing."),
    ("Precision or recall?", "Precision when false alarms are costly, recall when misses are. In chapter 2, class weights raise recall to 97% and lower precision to 64%."),
    ("What is macro-F1?", "The plain average of each class’s F1. Small classes count as much as big ones."),
    ("Why do you need a baseline?", "Without one, a score means nothing. In chapter 9, no model beats a one-line credit rule on accuracy."),
    ("How do you choose k in K-Means?", "Use several signals: elbow, silhouette and stability. In chapter 5, all three favour k = 5."),
    ("When do you need scaling?", "When the model uses distances or margins, such as KNN, K-Means or SVM. Trees do not need it."),
    ("Random forest or logistic regression?", "Try both. Forests catch complex patterns. Logistic regression is easier to explain, and often enough (chapters 4 and 9)."),
    ("How do you validate a time series model?", "Train on the past, test on the future, and never shuffle. Chapter 7 trains on 2017 to 2019 and tests on early 2020."),
    ("Exploration or exploitation?", "Trying something new, or using what you know. You need both. In chapter 8, the share of random moves falls from 1 to 0.05."),
    ("How do you check a model for bias?", "Compare its results per group, look for proxies, and ask who pays for a repair (chapter 9)."),
]  # fmt: skip


def questions(key, first, last, heading, extra=()):
    rows = [
        f'<div class="qa"><span class="k" data-n="label">{i}</span><p><b>{q}</b><br>{a}</p></div>'
        for i, (q, a) in enumerate(QUESTIONS, 1)
        if first <= i <= last
    ]
    return page(key, "nav", "Revision", f"Questions {first} to {last}", [title(heading, size=50), *rows, *extra], f"{GUIDE}, section 5.3")


def revision_2():
    return questions("revision-2", 1, 8, "Top 15 interview questions")


def revision_3():
    tip = note(
        "How to use an answer",
        "Give the short answer first. Then add one sentence from a project you know well, with its number and its limit.",
    )
    return questions("revision-3", 9, 15, "Top 15 questions, continued", (tip,))


SOURCES = [  # pages, number, file, where in the file
    ("3", "9.44 → 1.49", "02-regression/README.md", "Results, price models"),
    ("4", "0.993", "03-web-app/README.md", "Results, crop recommender"),
    ("5", "0.761", "04-classification/README.md", "Results, cuisine models"),
    ("6", "0.225", "05-clustering/models/mood_card.json", "silhouette"),
    ("7", "0.596 → 0.709", "06-nlp/models/radar_card.json", "cv_scores, macro_f1_mean"),
    ("7", "0.18%", "06-nlp/notebooks/03_review_radar.ipynb", "saved output, “word from the lexicon”"),
    ("8", "−15.8%", "07-timeseries/README.md", "Results, lockdown impact"),
    ("9", "24.3 → 19.0, 61.3", "08-reinforcement/models/model_card.json", "results, avg_minutes"),
    ("10, 41", "0.346 → 0.036", "09-real-world/models/fairness_metrics.json", "audits, strict, Property_Area"),
    ("41", "0.10 → 0.11 → 0.03", "09-real-world/models/fairness_metrics.json", "audits, strict, Gender"),
    ("41", "0.10 → 0.13", "09-real-world/models/fairness_metrics.json", "side_effects, strict, Property_Area"),
    ("41", "61% and 32%", "09-real-world/notebooks/01_nyay_lens.ipynb", "saved output, “co-applicant income”"),
]


def sources():
    rows = [
        (f'<span data-n="label">{p}</span>', f"<b>{n}</b>", f'<span data-n="label" data-file="{path}">{path}<br><span class="by">{place}</span></span>')
        for p, n, path, place in SOURCES
    ]
    blocks = [
        title("Sources and numbers", "Where every headline number comes from. All files are in our repo.", 50),
        f'<div class="where">{table("Table S1", "Headline numbers and key claims.", ("Page", "Number", "File and place"), rows)}</div>',
        note(
            "And all the other numbers?",
            "The footer of each page names its files. The build looks up every number in them, and fails if one is missing. "
            "The full list is in <b>docs/handbook/number_sources.csv</b>.",
        ),
    ]
    return page("sources", "nav", "Appendix", "Sources", blocks, "the files in the table")


def back():
    apps = "".join(
        f'<a class="t-{colour}" href="{url}">{qr(url)}<div><b>{name}</b><br><span data-n="label">{short_url(url).replace(".streamlit", "<wbr>.streamlit")}</span></div></a>'
        for name, colour, _, url, _ in (PROJECTS[m] for m in MODULES)
    )
    raj, bhavesh = owner_line("02"), owner_line("03")
    blocks = [
        title("Try all eight apps", f'Scan or tap. A sleeping app needs one click to wake up. Code and notebooks: <a href="{REPO}"><b data-n="label">{short_url(REPO)}</b></a>'),
        f'<div class="apps">{apps}</div>',
        f'<p class="cap"><b data-n="label">02, 04, 06, 08:</b> {raj[0].lower() + raj[1:]}.<br><b data-n="label">03, 05, 07, 09:</b> {bhavesh[0].lower() + bhavesh[1:]}.<br>'
        "Course and lesson data: Microsoft ML-For-Beginners (MIT). The code is our own (MIT).</p>",
    ]  # fmt: skip
    return page("back", "nav", "ML Journey Handbook", "Raj Patil and Bhavesh Patil", blocks, "README.md")


PAGES = {
    "engineering-1": engineering_1,
    "engineering-2": engineering_2,
    "revision-1": revision_1,
    "revision-2": revision_2,
    "revision-3": revision_3,
    "sources": sources,
    "back": back,
}
