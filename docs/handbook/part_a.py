"""Part A, pages 1 to 12: the overview, made to work alone as a swipe."""

from components import (
    MODULES,
    Flow,
    bars,
    columns,
    dumbbells,
    figure,
    hero,
    live,
    note,
    number,
    page,
    plain,
    table,
    title,
)
from figures import (
    CUISINE,
    FAIR,
    MOODS,
    NLP,
    area_chart,
    big_map,
    cover_plots,
    f1_rows,
    lockdown,
    mood_legend,
    song_map,
)
from kit import PROJECTS, REPO, TYPES, qr, short_url, type_name


def cover():
    plots = cover_plots()
    strip = "".join(f'<i class="t-{k}"></i>' for k, _ in TYPES)
    plate = "".join(
        f'<div class="t-{PROJECTS[m][1]}">{plots[m]}<p data-n="label"><b>{m}</b>&ensp;{type_name(PROJECTS[m][1])}</p></div>'
        for m in MODULES
    )
    return f"""<section class="page t-nav" id="cover"><div class="strip">{strip}</div>
<div class="run"><span><b>ML Journey Handbook</b></span><span>Projects, theory and honest results</span></div>
<div class="count"><span class="d">8</span><span class="w">live ML apps</span></div>
<div class="count"><span class="d">7</span><span class="w">with an Indian twist</span></div>
<p style="margin-top:20px;font-size:26px">We followed Microsoft’s free ML-For-Beginners course and turned eight
of its topics into small working apps. <span data-n="label">Pages 1 to {number("contents")}</span> are the tour.
The rest explains the theory, the data, the results and their limits.</p>
<div class="fig" style="margin-top:24px"><div class="plate">{plate}</div>
<p class="cap"><b data-n="label">Figure A1.</b> One small plot per project, drawn from its own data or results.
In <span data-n="label">08</span>: the start (open dot), three traffic jams (squares) and the learned route.</p></div>
<a class="live" style="position:absolute;left:72px;right:72px;bottom:30px" href="{REPO}">{qr(REPO)}
<div><p class="u">Raj Patil and Bhavesh Patil</p><p style="margin-top:4px">Code, notebooks and all eight live links:</p>
<p><b data-n="label">{short_url(REPO)}</b></p></div></a></section>"""


DOES = {
    "02": "Predicts the price of a bushel of pumpkins",
    "03": "Suggests three crops for a field, in English and Hindi",
    "04": "Guesses cuisine, Indian region and veg or non-veg",
    "05": "Groups Lata Mangeshkar’s songs by musical mood",
    "06": "Reads the sentiment of English and Hinglish reviews",
    "07": "Forecasts electricity use by state",
    "08": "Learns tiffin routes around jams and potholes",
    "09": "Checks a home-loan model for fairness",
}


def glance():
    rows = []
    for m in MODULES:
        name, colour, _, url, _ = PROJECTS[m]
        rows.append(
            (
                f'<b class="t-{colour}" style="color:var(--c)" data-n="label">{m}</b>',
                f"<b>{name}</b><br>{type_name(colour)}",
                f'{DOES[m]}<br><a href="{url}" data-n="label" style="color:var(--ink2)">{short_url(url)}</a>',
            )
        )
    blocks = [
        title(
            "The eight projects at a glance",
            "Each one takes a topic from raw data to a live app. Seven of the eight work on an Indian problem. "
            "The first one, on pumpkin prices, uses the course’s US data.",
        ),
        '<div class="roomy">'
        + table("Table A1", "What we built. Every link opens a live app.", ("", "Project and ML type", "What it does"), rows)
        + "</div>",
        note(
            "And module 01?",
            "It holds our notes on the four introduction lessons. It has no app, so the projects start with module 02.",
        ),
    ]
    return page("glance", "nav", "Part A: Overview", "All projects", blocks, "README.md and 01-intro/README.md")


def overview(m, problem, value, headline, detail, drawing, words, how, source, room=8):
    name, colour, *_ = PROJECTS[m]
    blocks = [
        f'<p class="kicker">{type_name(colour)}</p><h1 style="font-size:76px">{name}</h1><p class="lead">{problem}</p>',
        f'{value}<p class="sub" style="margin-top:{room}px"><b>{headline}</b><br>{detail}</p>',
        figure(f"Figure A{int(m)}", drawing, words),
        note("How to read it", how),
        live(m),
    ]
    return page(f"A{m}", colour, "Part A: Overview", f"Module {m}", blocks, source)


def overview_02():
    steps = [("Date only", 9.44), ("+ variety", 3.37), ("+ city", 2.57), ("+ package", 1.91), ("+ curved terms", 1.49)]
    return overview(
        "02",
        "What will a bushel of pumpkins cost, given the date, the city,<br>the variety and the package?",
        hero(138, "9.44", "1.49"),
        "Average miss in US$ per bushel, from date only to all inputs",
        "Tested on a held-out 20% of 415 market reports",
        bars(steps, strong=(4,), row=40, alt="Average miss by model inputs"),
        "Average miss (MAE) as the model gets more inputs. Shorter is better.",
        "Variety helps most. Part of the gain from “package” is our own doing, because we use the package size to "
        "compute the price per bushel. The data is from US markets in 2016 and 2017. This is our one project "
        "without an Indian twist.",
        "02-regression/README.md, Results and Limitations",
    )


IMPORTANCE = [
    ("Humidity", 0.31),
    ("Nitrogen (N)", 0.21),
    ("Rainfall", 0.17),
    ("Potassium (K)", 0.16),
    ("Phosphorus (P)", 0.12),
    ("pH", 0.01),
    ("Temperature", 0.005),
]


def overview_03():
    return overview(
        "03",
        "Which crop suits this field? The app takes seven soil and<br>weather values and suggests three crops.",
        hero(138, "0.993"),
        "Test accuracy on a synthetic dataset, not on real farms",
        "Random forest, 22 crops, 3 of 440 held-out rows wrong",
        bars(IMPORTANCE, row=33, shown="{:g}", alt="Permutation importance of the seven inputs"),
        "Accuracy lost when one input is shuffled. Humidity matters most.",
        "The dataset was built by augmenting public climate and fertiliser data, so its crops are neatly separated. "
        "The score says nothing about a new field. For that we would need real soil tests and real harvests.",
        "03-web-app/README.md, Results and Limitations",
    )


def overview_04():
    rows = [(name, "", lesson, clean) for name, _, clean, _, lesson in CUISINE]
    return overview(
        "04",
        "You have paneer, tomato and cream. Which cuisine is it?<br>If it is Indian: which region, and is it veg?",
        hero(138, "0.761"),
        "Macro-F1 for five cuisines, after we removed a leak",
        "Tested on 735 real recipes. Always guessing Korean: 0.098",
        dumbbells(
            rows, ("The lesson’s way", "Leak-free"), row=35, low=0.6, high=0.85, ticks=(0.6, 0.7, 0.8), digits=3,
            alt="Macro F1 of six models under two protocols",
        ),
        "Macro-F1 of six models. Without the leak, a different model wins.",
        "The lesson first adds synthetic recipes (SMOTE) and then splits the data. So some training rows are mixtures "
        "of test rows. We split first. The scores fell, and logistic regression won instead of random forest.",
        "04-classification/README.md, Results",
    )


def overview_05():
    return overview(
        "05",
        "Can we sort Lata Mangeshkar’s songs by mood, using only<br>numbers measured from the recordings?",
        hero(138, f"{MOODS['silhouette']:.3f}"),
        "Silhouette score of our five moods: they overlap",
        f"{MOODS['songs']} songs, K-Means. The best score for k = 2 to 10",
        columns(song_map(540, 216, 6.5), mood_legend(), "540px 1fr", align="center"),
        "Each dot is a song. The map keeps 55% of the spread in the data.",
        "The score runs from −1 to 1. Near 0, many songs sit between two groups. So the moods are regions of one "
        "cloud, not separate islands. K-Means returns only numbers; the mood names are ours. Nothing here reads the lyrics.",
        "05-clustering/README.md and models/mood_card.json",
    )


def overview_06():
    scores = [f"{NLP['cv_scores'][m]['macro_f1_mean']:.3f}" for m in ("VADER (word list)", "Linear SVC")]
    return overview(
        "06",
        "Indian shoppers write reviews in English, Hinglish and Hindi.<br>"
        "Can a model tell if a review is positive, neutral or negative?",
        hero(138, *scores),
        "Macro-F1, from a fixed word list (VADER) to our trained model",
        f"{NLP['n_reviews']:,} product reviews, 5-fold cross-validation",
        dumbbells(f1_rows(), ("VADER word list", "Our Linear SVC"), row=58, alt="F1 score for each class"),
        "F1 score for each class. Neutral doubles but stays the weak spot.",
        "F1 balances false alarms and misses. Macro-F1 averages it over the three classes, so rare neutral reviews "
        "count as much as common positive ones. Labels are star ratings, which are noisy. Only 0.18% of the reviews "
        "contain a word from our Hinglish list, so Hinglish is tested separately in Part B.",
        "06-nlp/README.md and models/radar_card.json",
    )


def overview_07():
    return overview(
        "07",
        "How much electricity did India not use in the 2020 lockdown?<br>"
        "Nobody can measure a 2020 without it, so we estimate one.",
        hero(138, "−15.8%", spacing=-0.015),
        "Estimated change in India’s electricity use in the lockdown",
        "25 March to 30 June 2020. 90% interval: −19.3% to −8.3%",
        lockdown(936, 196, names=True),
        "All India, million units per day. The shaded gap is the estimate.",
        "The model learned the trend, the seasons and the weekdays from 2017 to <span class=\"nb\">mid-March</span> 2020. We tested it first on "
        "24 windows in 2019, when nothing special happened. It has no weather data, so a cool spring would also look "
        "like “lockdown”.",
        "07-timeseries/README.md and models/lockdown_daily.csv",
        room=26,  # with less, copying text from the PDF splits the headline number
    )


def overview_08():
    return overview(
        "08",
        "A dabbawala brings a tiffin from Churchgate to an office.<br>Which street is fastest in the rain? He can only try.",
        hero(138, "24.3", "19.0"),
        "Minutes in heavy rain, from a jam-aware map to Q-learning",
        "500 simulated trips each. 19.0 is also the best possible time",
        big_map(),
        "Our toy map of Mumbai streets, with the two learned routes.",
        "Random moves take 61.3 minutes: the deadline stops almost every trip. The shortest path takes 36.0, through "
        "three jams. When it is dry, a map that avoids jams is as fast as Q-learning (15.0). Learning pays off in the rain.",
        "08-reinforcement/README.md, Results",
    )


def overview_09():
    before, after = (FAIR["audits"]["strict"]["Property_Area"][k] for k in ("with_sensitive", "threshold_dp"))
    return overview(
        "09",
        "A loan model learns from a lender’s past decisions. Does it<br>treat rural, semiurban and urban applicants alike?",
        hero(138, f"{before['dp_difference']:.3f}", f"{after['dp_difference']:.3f}"),
        "Approval gap between property areas, before and after a repair",
        f"Strict cut-off 0.70. Accuracy hardly moves: {before['overall']['accuracy']:.3f} → {after['overall']['accuracy']:.3f}",
        area_chart(936, 250, 50),
        "Share of applicants approved. Semiurban applicants pay for the repair.",
        "The gap is the highest approval rate minus the lowest; 0 is equal. The repair gives each area its own cut-off. "
        "That raises legal questions, so we use it only to measure. The data is 614 practice applications of unknown origin.",
        "09-real-world/README.md and models/fairness_metrics.json",
    )


def workflow():
    flow = (
        Flow(936, 320)
        .node("branch", 0, 23, 270, 92, "<b>Branch</b><br>from a fresh main")
        .node("pr", 333, 23, 270, 92, "<b>Pull request</b><br>small, clear commits")
        .node("review", 666, 0, 270, 62, "<b>Review:</b> one approval")
        .node("ci", 666, 76, 270, 62, "<b>CI:</b> lint and app run")
        .node("merge", 666, 220, 270, 92, "<b>Rebase and merge</b><br>to a protected main")
        .node("cloud", 333, 220, 270, 92, "<b>Streamlit Cloud</b><br>installs and starts it")
        .node("live", 0, 220, 270, 92, "<b>Live app</b><br>with its own link", "solid")
        .edge("branch", "pr")
        .edge("pr", "review", shift=(-16, 0), via=((634, 53), (634, 31)))
        .edge("pr", "ci", shift=(16, 0), via=((634, 85), (634, 107)))
        .edge("ci", "merge", "bt")
        .edge("merge", "cloud", "lr")
        .edge("cloud", "live", "lr")
    )
    owns = [
        (
            f'<b class="nb">{owner}</b>',
            ", ".join(f'{PROJECTS[m][0]} (<span data-n="label">{m}</span>)' for m in MODULES if PROJECTS[m][2] == owner),
        )
        for owner in ("Raj Patil", "Bhavesh Patil")
    ]
    blocks = [
        title("How we built it together", "Two people, one repository, and the same path for every change."),
        figure("Figure A10", flow.svg("From a branch to a live app"), "No change reaches main without a review and green checks."),
        table("Table A2", "Each module was built by its owner and pair-programmed with the partner.", ("Owner", "Modules"), owns),
        columns(
            plain(
                "Why rebase and merge?",
                "Every commit lands on main as it is, with its author’s name. Squashing would melt a whole pull request into one commit.",
            ),
            plain(
                "Who does what on GitHub?",
                "Pull requests are opened from Raj’s account. Bhavesh approves and merges them. Each commit carries the name of the module’s owner.",
            ),
        ),
        note(
            "The rule that helped most",
            "Never copy a function between a notebook and an app. Put it in one shared file and import it in both. "
            "Then training and the live app cannot drift apart.",
        ),
    ]
    return page("workflow", "nav", "Part A: Overview", "Teamwork", blocks, "README.md and docs/ML_JOURNEY_GUIDE.md, section 4")


IDEAS = {
    "02": "lines, curves and least squares",
    "03": "decision trees and random forests",
    "04": "logistic regression and the SMOTE leak",
    "05": "K-Means and the silhouette",
    "06": "TF-IDF and Linear SVC",
    "07": "SARIMA and a counterfactual",
    "08": "Q-learning",
    "09": "measuring and repairing unfairness",
}


def contents():
    def entry(colour, key, words, first, last=None):
        pages = f"{number(first)} to {number(last)}" if last else f"{number(first)}"
        return f'<a class="t-{colour}" href="#{first}"><span class="k">{key}</span><span>{words}</span><span class="p">{pages}</span></a>'

    rows = entry("nav", "1", "<b>Foundations:</b> learning, types, testing, metrics", "foundations-1", "foundations-5")
    for m in MODULES:
        name, colour, *_ = PROJECTS[m]
        rows += entry(colour, int(m), f"<b>{name}:</b> {IDEAS[m]}", f"{m}-concept", f"{m}-results")
    rows += entry("nav", "10", "<b>Engineering:</b> checks, deployment, tests, licences", "engineering-1", "engineering-2")
    rows += entry("nav", "", "<b>Revision:</b> summaries and 15 interview questions", "revision-1", "revision-3")
    rows += entry("nav", "", "<b>Sources and numbers</b>", "sources") + entry("nav", "", "<b>All live links</b>", "back")
    blocks = [
        title(
            "Read on for the deep dive",
            "Part B explains how each project works and what its results really say. It is written for students "
            "who are learning ML or preparing for interviews.",
        ),
        f'<div class="toc" data-n="label">{rows}</div>',
        note(
            "Every project chapter has three pages",
            "First the <b>concept</b>, with a figure and a formula. Then the <b>project</b>: its pipeline, its data and the "
            "licence. Last the <b>results</b>, with limitations and one interview question.",
        ),
    ]
    return page("contents", "nav", "Part A: Overview", "Contents of Part B", blocks, "the chapters themselves")


PAGES = {
    "cover": cover,
    "glance": glance,
    "A02": overview_02,
    "A03": overview_03,
    "A04": overview_04,
    "A05": overview_05,
    "A06": overview_06,
    "A07": overview_07,
    "A08": overview_08,
    "A09": overview_09,
    "workflow": workflow,
    "contents": contents,
}
