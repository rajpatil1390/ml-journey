"""Bhavesh's project spreads (03, 05, 07, 09) and interview page. Numbers come from the module READMEs."""

from kit import Flow, hbars, revision, spread, table


def flow_03():
    f = Flow(654, 404, size=15)
    f.node(
        "data", 0, 2, 190, 72, "<b>Crop dataset</b><br><small>2,200 rows, 22 crops</small>", "line"
    )
    f.node(
        "split",
        232,
        2,
        190,
        72,
        "<b>80/20 split</b><br><small>same mix of crops in both parts</small>",
        "soft",
    )
    f.node(
        "cv",
        464,
        2,
        190,
        72,
        "<b>Compare 3 models</b><br><small>5-fold cross-validation</small>",
        "soft",
    )
    f.node(
        "rf",
        464,
        118,
        190,
        72,
        "<b>Random forest wins</b><br><small>300 trees vote</small>",
        "solid",
    )
    f.node(
        "test",
        232,
        118,
        190,
        72,
        "<b>One final check</b><br><small>on 440 test rows</small>",
        "soft",
    )
    f.node(
        "save",
        0,
        118,
        190,
        72,
        "<b>Save the model</b><br><small>+ label encoder + model card</small>",
        "solid",
    )
    f.node("fl", 0, 236, 300, 58, "<b>Flask app</b><br><small>on our own machine</small>", "line")
    f.node(
        "st", 354, 236, 300, 58, "<b>Streamlit app</b><br><small>live, for everybody</small>", "app"
    )
    f.node(
        "out",
        118,
        336,
        536,
        64,
        '<b>Top 3 crops</b> in English and Hindi<br><span style="font-size:18px">Rice / चावल (धान)</span>',
        "saffron",
        16,
    )
    f.edge("data", "split").edge("split", "cv").edge("cv", "rf", "bt").edge(
        "rf", "test", "lr"
    ).edge("test", "save", "lr")
    f.edge("save", "fl", "bt", shift=(-40, -95)).edge(
        "save", "st", "bt", via=[(140, 213), (504, 213)], shift=(45, 0)
    ).edge("st", "out", "bt", shift=(0, 118))
    return f.svg("Fasal Salah: from the crop dataset to the app")


def flow_05():
    f = Flow(654, 404, size=15)
    f.node(
        "songs",
        0,
        2,
        190,
        84,
        "<b>176 songs</b><br><small>audio features measured by Spotify</small>",
        "saffron",
    )
    f.node(
        "feat",
        232,
        2,
        190,
        84,
        "<b>5 mood features</b><br><small>danceability, energy, valence, acousticness, tempo</small>",
        "soft",
    )
    f.node(
        "scale",
        464,
        2,
        190,
        84,
        "<b>Scale</b><br><small>every feature counts equally</small>",
        "soft",
    )
    f.node(
        "k",
        232,
        132,
        190,
        76,
        "<b>Choose k</b><br><small>elbow + silhouette + stability</small>",
        "soft",
    )
    f.node("km", 0, 132, 190, 76, "<b>K-Means</b><br><small>k = 5 groups</small>", "solid")
    f.node(
        "nn",
        464,
        132,
        190,
        178,
        "<b>Nearest neighbours</b><br><small>find the five songs that sound most alike</small>",
        "solid",
    )
    f.node(
        "name",
        0,
        250,
        190,
        60,
        "<b>Name the moods</b><br><small>by looking at each group</small>",
        "soft",
    )
    f.node(
        "map", 232, 250, 190, 60, "<b>PCA map</b><br><small>a picture of all songs</small>", "soft"
    )
    f.node(
        "app",
        0,
        352,
        654,
        48,
        "<b>Streamlit app</b>: pick a song, see its mood and five similar songs",
        "app",
    )
    f.edge("songs", "feat").edge("feat", "scale").edge("scale", "nn", "bt", shift=(40, 40)).edge(
        "scale", "k", "bt", via=[(519, 109), (327, 109)], shift=(-40, 0)
    ).edge("k", "km", "lr")
    f.edge("km", "name", "bt", shift=(-30, -30)).edge(
        "km", "map", "bt", via=[(145, 229), (327, 229)], shift=(50, 0)
    )
    f.edge("name", "app", "bt", shift=(0, -232)).edge("map", "app", "bt").edge(
        "nn", "app", "bt", shift=(0, 232)
    )
    return f.svg("Lata Sur Sangam: from songs to the app")


def flow_07():
    f = Flow(654, 424, size=15)
    f.node("kag", 0, 2, 190, 72, "<b>A public dataset</b><br><small>looked fine</small>", "line")
    f.node("q", 232, 2, 190, 72, "<b>Do the dates make sense?</b>", "soft")
    f.node(
        "no",
        464,
        2,
        190,
        72,
        "<b>No!</b><br><small>only 3 of 503 labels are right</small>",
        "solid",
    )
    f.node(
        "grid",
        0,
        118,
        654,
        56,
        "<b>Switch to Grid-India’s daily reports</b><br><small>2017 to 2021, 34 states and union territories</small>",
        "saffron",
        16,
    )
    f.node(
        "f1",
        0,
        216,
        300,
        62,
        "<b>Forecast</b><br><small>4 models, tested before the lockdown</small>",
        "soft",
    )
    f.node(
        "f2",
        0,
        308,
        300,
        62,
        "<b>SARIMA chosen</b><br><small>best in 16 of 34 states</small>",
        "solid",
    )
    f.node(
        "l1",
        354,
        216,
        300,
        62,
        "<b>Lockdown: test the method first</b><br><small>24 windows in 2019, when nothing happened</small>",
        "soft",
    )
    f.node(
        "l2",
        354,
        308,
        300,
        62,
        "<b>Actual minus expected</b><br><small>= estimated impact</small>",
        "solid",
    )
    f.node("app", 170, 382, 314, 40, "<b>Streamlit app</b>: pick a state", "app")
    f.edge("kag", "q").edge("q", "no").edge("no", "grid", "bt", shift=(0, 232)).edge(
        "grid", "f1", "bt", shift=(-177, 0)
    ).edge("grid", "l1", "bt", shift=(177, 0))
    f.edge("f1", "f2", "bt").edge("l1", "l2", "bt").edge(
        "f2", "app", "bl", via=[(90, 402)], shift=(-60, 0)
    ).edge("l2", "app", "br", via=[(564, 402)], shift=(60, 0))
    return f.svg("Urja Drishti: from a broken dataset to the app")


def flow_09():
    f = Flow(654, 412, size=15)
    f.node(
        "data",
        0,
        2,
        190,
        76,
        "<b>614 loan applications</b><br><small>stay on our machine</small>",
        "line",
    )
    f.node(
        "clean",
        232,
        2,
        190,
        76,
        "<b>Clean</b><br><small>missing credit record = “Unknown”</small>",
        "soft",
    )
    f.node(
        "fit",
        464,
        2,
        190,
        76,
        "<b>Train three models</b><br><small>logistic regression</small>",
        "soft",
    )
    f.node(
        "a",
        0,
        122,
        204,
        76,
        "<b>Model A</b><br><small>sees gender, marital status and area</small>",
        "soft",
    )
    f.node(
        "b",
        225,
        122,
        204,
        76,
        "<b>Model B</b><br><small>those three columns deleted</small>",
        "soft",
    )
    f.node(
        "c", 450, 122, 204, 76, "<b>Model C</b><br><small>B + one household income</small>", "soft"
    )
    f.node(
        "aud",
        0,
        242,
        190,
        72,
        "<b>Audit per group</b><br><small>at cut-offs 0.50 and 0.70</small>",
        "solid",
    )
    f.node(
        "rep",
        232,
        242,
        190,
        72,
        "<b>A gap? Repair it</b><br><small>with Fairlearn</small>",
        "solid",
    )
    f.node(
        "who",
        464,
        242,
        190,
        72,
        "<b>Audit again</b><br><small>who gains, who pays?</small>",
        "solid",
    )
    f.node(
        "app",
        0,
        356,
        654,
        52,
        "<b>Streamlit app</b>: models and group averages only, never an applicant",
        "app",
    )
    f.edge("data", "clean").edge("clean", "fit")
    for m in "abc":
        x = f.port(m, "t")[0]
        f.edge(
            "fit",
            m,
            "bt",
            via=[(559, 100), (x, 100)] if m != "c" else [],
            shift=(0, 0) if m != "c" else (0, 7),
        )
        f.edge(m, "aud", "bt", via=[(f.port(m, "b")[0], 220), (95, 220)])
    f.edge("aud", "rep").edge("rep", "who").edge("who", "app", "bt", shift=(0, 232))
    return f.svg("Nyay Lens: from loan applications to the app")


SPREADS = {
    "03": spread(
        "03",
        "फ़सल सलाह",
        "Which crop suits this field? The farmer knows the soil nutrients (N, P, K), the pH, the temperature, the humidity and the rainfall. The app suggests the three best crops.",
        "Choosing the crop is one of the biggest decisions a farmer makes each season. Soil test values are increasingly available through Soil Health Cards.",
        flow_03(),
        "The real topic is the <b>web app</b>: how to save a trained model and serve it through a form. A <b>random forest</b> is like asking many experienced farmers instead of one.",
        [
            ("0.993", "test accuracy on 22 balanced crops"),
            ("3 of 440", "test rows wrong"),
            ("4.5%", "what guessing would give"),
        ],
        table(
            ["Model", "Scored on", "Accuracy", "Macro F1"],
            [
                ["Logistic regression (baseline)", "5-fold CV", "0.968", "0.968"],
                ["KNN, k = 5", "5-fold CV", "0.965", "0.965"],
                ["Random forest, 300 trees", "5-fold CV", "0.994", "0.994"],
            ],
            best=[2],
            numeric=[2, 3],
        ),
        "What matters? Drop in accuracy when one column is shuffled",
        hbars(
            [
                ("Humidity", 0.31, "0.31"),
                ("Nitrogen (N)", 0.21, "0.21"),
                ("Rainfall", 0.17, "0.17"),
                ("Potassium (K)", 0.16, "0.16"),
                ("Phosphorus (P)", 0.12, "0.12"),
                ("pH", 0.01, "0.01"),
                ("Temperature", 0.005, "0.005"),
            ],
            label_w=136,
            bar=16,
            gap=9,
        ),
        [
            "The hand-over is the hard part: same columns, same order, same encoding.",
            "High accuracy can hide problems. 99% says more about a tidy dataset than about farms.",
            "A saved model must load in the same scikit-learn version. Our model card caught a wrong one.",
        ],
        "the dataset is synthetic. Nobody measured real fields. It is a learning project, not farm advice.",
    ),
    "05": spread(
        "05",
        "लता सुर संगम",
        "Can we sort Lata Mangeshkar’s songs by mood, using only numbers measured from the recordings? Nobody has labelled the songs, so there is no right answer to learn from. That makes it <b>clustering</b>.",
        "She sang for Hindi films for over seven decades. Pick a song you love, and the app finds five songs that sound like it.",
        flow_05(),
        "<b>Scaling</b> matters: tempo runs from 70 to 200, the other features from 0 to 1. Without scaling, tempo would decide everything. The dataset’s lyrics column is not in our repo: lyrics belong to their writers and labels.",
        [
            ("k = 5", "groups. Elbow, silhouette and stability all agree"),
            ("0.225", "silhouette: the moods overlap, like one cloud"),
            ("0.94", "worst agreement (ARI) across ten random seeds"),
        ],
        table(
            ["Mood (our name)", "What defines it"],
            [
                ["Soulful &amp; melancholic", "lowest energy (0.30) and valence (0.48)"],
                ["Slow romantic", "slowest tempo (89.4 BPM)"],
                ["Upbeat &amp; playful", "most danceable (0.57), happiest (valence 0.81)"],
                ["Modern studio sound", "least acoustic (0.46)"],
                ["Lilting &amp; swaying", "fastest measured tempo (152.8 BPM)"],
            ],
        ),
        "Songs per mood (176 in all)",
        hbars(
            [
                ("Soulful &amp; melancholic", 39, "39"),
                ("Slow romantic", 43, "43"),
                ("Upbeat &amp; playful", 43, "43"),
                ("Modern studio sound", 14, "14"),
                ("Lilting &amp; swaying", 37, "37"),
            ],
            label_w=190,
            bar=16,
            gap=9,
        ),
        [
            "A higher score is not always better. The lesson’s 0.547 came from one unscaled column.",
            "Pick k with more than one signal.",
            "Read the fine print: <i>Lag Ja Gale</i> (1964) is dated 2018, because the date belongs to the album.",
        ],
        "the mood names are our interpretation. Nothing here reads the lyrics.",
    ),
    "07": spread(
        "07",
        "",
        "How much electricity will a state need in the next 7 or 14 days? And how much did the COVID-19 lockdown cut demand? <i>Urja Drishti</i> means “a view of energy”.",
        "The grid operator must match supply and demand every day, state by state. In spring 2020, factories, offices and shops closed almost overnight.",
        flow_07(),
        "A <b>counterfactual</b> asks “what would have happened without the lockdown?” It is an estimate, never a measurement. So the method was tested first on a time when nothing happened.",
        [
            ("−15.8%", "estimated change for All India, 25 March to 30 June 2020"),
            ("−19.3 to −8.3%", "the 90% interval. Always give it with the number"),
            ("3 of 503", "date labels were right in the first dataset"),
        ],
        table(
            ["14 days ahead, before the lockdown", "All India MAPE", "Best in"],
            [
                ["Naive: tomorrow = today", "2.71%", "8 states"],
                ["Seasonal naive: next Monday = last Monday", "2.69%", "1 state"],
                ["SARIMA (used in the app)", "2.66%", "16 states"],
                ["SVR", "3.78%", "9 states"],
            ],
            best=[2],
            numeric=[1, 2],
        ),
        "Estimated change in demand, All India, 2020",
        hbars(
            [
                ("25–31 March", 26.1, "−26.1%"),
                ("April", 24.0, "−24.0%"),
                ("May", 13.8, "−13.8%"),
                ("June", 7.5, "−7.5%"),
            ],
            label_w=120,
        ),
        [
            "Check the dates before anything else. In a time series, the dates are the data.",
            "A forecast needs a baseline next to it. In calm times, simple ones are hard to beat.",
            "Test a “what if” method on quiet periods first. Ours over-forecast by about 2.4%.",
        ],
        "there is no weather data. A cooler spring would also lower demand and count as “lockdown”.",
    ),
    "09": spread(
        "09",
        "न्याय",
        "A bank wants a model that says yes or no to home loans. The model learns from past decisions. If the past was unfair to some people, the model can repeat that and hide it behind a good accuracy score. <i>Nyay</i> (न्याय) means justice.",
        "A wrong answer here is not a bad number but a family without a home. The origin of this practice data is unknown, so nothing here describes a real Indian bank.",
        flow_09(),
        "The <b>cut-off</b> turns a probability into yes or no. A <b>proxy</b> is a column that gives a deleted one away. Here it is co-applicant income: 61% of men have one, but only 32% of women.",
        [
            ("0.10 → 0.11", "gender gap after deleting the gender column (cut-off 0.70)"),
            ("0.03", "gender gap with one household income instead"),
            ("35 points", "gap between semiurban and rural applicants, model A at 0.70"),
        ],
        table(
            ["Cut-off 0.50", "Accuracy", "ROC AUC"],
            [
                ["One-line rule: approve unless the credit record is bad", "0.809", "0.705"],
                ["Model A, with the sensitive columns", "0.805", "0.745"],
                ["Model B, without them (the app’s default)", "0.808", "0.714"],
                ["Model C, with one household income", "0.809", "0.695"],
            ],
            numeric=[1, 2],
        ),
        "Approval gap, men minus women (0 is equal)",
        hbars(
            [
                ("Past decisions", 0.02, "0.02"),
                ("Model A at 0.70", 0.10, "0.10"),
                ("Model B: gender deleted", 0.11, "0.11"),
                ("Model C: one income", 0.03, "0.03"),
            ],
            label_w=196,
            highlight=[3],
        ),
        [
            "Deleting a column does not delete the information.",
            "The cut-off is a fairness decision, not only a technical setting.",
            "Accuracy can hide who is paying for it. No model beats the one-line rule on accuracy.",
        ],
        "small data (614 rows, 112 of them women), and the label is a past decision, not the truth.",
    ),
}

REVISION = revision(
    "Bhavesh Patil",
    "With my partner Raj, I built ML Journey: eight live machine learning apps in one GitHub repo. I built four of them, and I review and merge our pull requests. I like to check the data first.",
    [
        (
            "03",
            "Remember: 0.993, on a synthetic dataset",
            [
                (
                    "Is 0.993 too good to be true?",
                    "For real farms, yes. The test rows come from the same augmented dataset, so the crops are neatly separated.",
                ),
                (
                    "What can go wrong after the notebook?",
                    "Column order, label numbers and library version. The third one happened to us.",
                ),
                (
                    "Why show three crops?",
                    "Many fields suit several crops, and the farmer knows prices and water. One answer looks like an order.",
                ),
            ],
        ),
        (
            "05",
            "Remember: k = 5, silhouette 0.225",
            [
                (
                    "How did you choose k?",
                    "Three signals: the elbow, the best silhouette from k = 2 to 10, and stability (worst ARI 0.94).",
                ),
                (
                    "Is 0.225 bad?",
                    "It is honest. Moods flow into each other. 0.2 to 0.3 is typical for data like this.",
                ),
                (
                    "The lesson got 0.547. Better?",
                    "No. It did not scale the data, so popularity decided the clusters alone.",
                ),
            ],
        ),
        (
            "07",
            "Remember: −15.8%, 90% interval −19.3% to −8.3%",
            [
                (
                    "How did you prove the dates were wrong?",
                    "We compared every day with the official reports: 502 of 503 days are real, only 3 labels are right.",
                ),
                (
                    "Why trust the estimate?",
                    "We tested the method on 24 windows in 2019, then corrected the result with those misses.",
                ),
                (
                    "Why no random split?",
                    "It would put tomorrow into training and today into the test.",
                ),
            ],
        ),
        (
            "09",
            "Remember: gender gap 0.10 → 0.11 → 0.03",
            [
                (
                    "Gender was removed. Why still unfair?",
                    "Co-applicant income gave it away. With one household income, the gap fell to 0.03.",
                ),
                (
                    "Does fairness cost accuracy?",
                    "Here, not much: between −2 and +3 points at 0.70. But semiurban approvals fell from 0.86 to 0.73.",
                ),
                (
                    "No model beats a one-line rule. So what?",
                    "The point is the audit. Only the numbers per group showed who was left out.",
                ),
            ],
        ),
    ],
)
