"""Raj's project spreads (02, 04, 06, 08) and interview page. Numbers come from the module READMEs."""

from kit import Flow, hbars, icon_at, revision, spread, table, text


def flow_02():
    f = Flow(654, 404, size=15)
    f.node("raw", 170, 2, 314, 58, "<b>USDA market reports</b><br>1,757 rows", "line")
    f.node("clean", 0, 98, 310, 58, "<b>Clean</b>: bushel packages only, price per bushel", "soft")
    f.node("rows", 0, 186, 310, 58, "<b>415 rows</b><br>date, variety, city, package", "soft")
    f.node("poly", 0, 274, 310, 58, "<b>Polynomial model</b><br>best of ten in 5-fold CV", "solid")
    f.node("full", 344, 98, 310, 58, "<b>991 rows</b> with every field", "soft", cls="t-cls")
    f.node(
        "log",
        344,
        274,
        310,
        58,
        "<b>Logistic regression</b><br>white or orange?",
        "solid",
        cls="t-cls",
    )
    f.node("app", 208, 360, 238, 42, "<b>Streamlit app</b>, two tabs", "app")
    f.edge("raw", "clean", "bt", shift=(-110, 62)).edge("raw", "full", "bt", shift=(110, -62))
    f.edge("clean", "rows", "bt").edge("rows", "poly", "bt").edge("full", "log", "bt")
    f.edge("poly", "app", "bl", via=[(155, 381)]).edge("log", "app", "br", via=[(499, 381)])
    return f.svg("Pumpkin Price Predictor: from market reports to the app")


def flow_04():
    f = Flow(654, 408, size=15)
    f.node(
        "in",
        0,
        2,
        190,
        72,
        "<b>Your ingredients</b><br><small>dahi, दही, curd, jeera</small>",
        "saffron",
    )
    f.node(
        "norm",
        232,
        2,
        190,
        72,
        "<b>Normalise</b><br><small>dahi → yogurt<br>haldi → turmeric</small>",
        "soft",
    )
    f.node(
        "s1",
        464,
        2,
        190,
        72,
        "<b>Stage 1: cuisine</b><br><small>ONNX model, trained on 2,448 recipes</small>",
        "solid",
    )
    f.node("no", 0, 148, 190, 62, "<b>Not Indian</b><br><small>show the cuisine</small>", "line")
    f.node(
        "s2",
        296,
        148,
        358,
        62,
        "<b>Indian → Stage 2</b><br><small>two more models</small>",
        "saffron",
    )
    f.node(
        "reg",
        200,
        250,
        216,
        64,
        "<b>Region</b><br><small>logistic regression, 241 dishes</small>",
        "solid",
    )
    f.node(
        "veg",
        438,
        250,
        216,
        64,
        "<b>Veg or non-veg</b><br><small>random forest + flag, 255 dishes</small>",
        "solid",
    )
    f.node("app", 128, 354, 526, 50, "<b>Streamlit app</b>: the answer, and why", "app")
    f.edge("in", "norm").edge("norm", "s1").edge("s1", "s2", "bt", shift=(0, 84)).edge(
        "s1", "no", "bt", via=[(530, 112), (95, 112)], shift=(-29, 0)
    )
    f.edge("s2", "reg", "bt", shift=(-110, 57)).edge("s2", "veg", "bt", shift=(71, 0)).edge(
        "reg", "app", "bt", shift=(0, -83)
    ).edge("veg", "app", "bt", shift=(0, 155))
    f.edge("no", "app", "bt", via=[(95, 330), (160, 330)], shift=(0, -231))
    return f.svg("Desi Dish Detective: from ingredients to the app")


def flow_06():
    f = Flow(654, 410, size=15)
    f.node(
        "in",
        0,
        2,
        654,
        54,
        "<b>“Camera bahut accha hai lekin battery bekar hai”</b>",
        "saffron",
        18,
    )
    f.node(
        "hin",
        0,
        96,
        300,
        66,
        "<b>Hinglish layer</b><br><small>bekar → useless, accha → good</small>",
        "saffron",
    )
    f.node(
        "tf", 0, 192, 300, 58, "<b>TF-IDF</b><br><small>36,330 words and word pairs</small>", "soft"
    )
    f.node(
        "svc",
        0,
        280,
        300,
        58,
        "<b>Linear SVC</b><br><small>calibrated, so it can show a confidence</small>",
        "solid",
    )
    f.node(
        "cut",
        354,
        96,
        300,
        66,
        "<b>Split into clauses</b><br><small>at commas, but, lekin</small>",
        "soft",
    )
    f.node(
        "asp",
        354,
        192,
        300,
        58,
        "<b>Find the aspects</b><br><small>battery, camera, delivery and more</small>",
        "soft",
    )
    f.node(
        "sent",
        354,
        280,
        300,
        58,
        "<b>Sentiment per aspect</b><br><small>same model, one clause at a time</small>",
        "solid",
    )
    f.node(
        "app",
        0,
        366,
        654,
        42,
        "<b>Streamlit app</b>: positive, neutral or negative, and the words that decided",
        "app",
    )
    f.edge("in", "hin", "bt", shift=(-177, 0)).edge("in", "cut", "bt", shift=(177, 0)).edge(
        "hin", "tf", "bt"
    ).edge("tf", "svc", "bt")
    f.edge("cut", "asp", "bt").edge("asp", "sent", "bt").edge("svc", "sent").edge(
        "svc", "app", "bt", shift=(0, -177)
    ).edge("sent", "app", "bt", shift=(0, 177))
    return f.svg("Review Radar: from a review to the app")


def flow_08():
    """The three streets, drawn as lanes, then the learning loop."""
    f = Flow(654, 420, size=15)
    f.node("st", 0, 60, 112, 110, "<b>Churchgate station</b>", "app").node(
        "of", 542, 60, 112, 110, "<b>Office</b>", "app"
    )
    f.add(icon_at("08", 34, 2, 46, "var(--ink)", "var(--soft)"))
    f.node(
        "main",
        168,
        2,
        318,
        62,
        "<b>Main road: 9 moves</b><br><small>three traffic jams</small>",
        "line",
    )
    f.node(
        "lane",
        168,
        84,
        318,
        62,
        "<b>Pothole lane: 15 moves</b><br><small>four potholes and a chai tapri</small>",
        "soft",
    )
    f.node(
        "sea",
        168,
        166,
        318,
        62,
        "<b>Sea-face road: 19 moves</b><br><small>long, but always clear</small>",
        "solid",
    )
    for key, y, shift in (("main", 33, -30), ("lane", 115, 0), ("sea", 197, 30)):
        f.edge("st", key, via=[(140, 115 + shift), (140, y)], shift=(shift, 0)).edge(
            key, "of", via=[(514, y), (514, 115 + shift)], shift=(0, shift)
        )
    f.node(
        "go",
        0,
        276,
        190,
        70,
        "<b>Try a route</b><br><small>2,000 training trips</small>",
        "saffron",
    )
    f.node("rw", 232, 276, 190, 70, "<b>Reward</b><br><small>minus the minutes</small>", "soft")
    f.node(
        "q", 464, 276, 190, 70, "<b>Q-table</b><br><small>200 states × 4 actions</small>", "solid"
    )
    f.node(
        "app", 232, 376, 422, 42, "<b>Streamlit app</b>: change the rain, watch him learn", "app"
    )
    f.edge("go", "rw").edge("rw", "q").edge("q", "app", "bt", shift=(0, 116)).edge(
        "q", "go", "tt", via=[(559, 250), (95, 250)]
    )
    f.add(text(326, 264, "repeat", 13.5, 600, "middle"))
    return f.svg("Dabbawala Q: three streets and the learning loop")


SPREADS = {
    "02": spread(
        "02",
        "",
        "What will a bushel of pumpkins cost? It depends on when, where and what you buy. The answer is a number, so this is <b>regression</b>. A second tab guesses white or orange.",
        "Every mandi asks the same question: what will a crate fetch? But our data is from US city markets, so the model cannot price anything in India.",
        flow_02(),
        "<b>One-hot encoding</b> turns a word like “Boston” into 0/1 columns. A <b>pipeline</b> keeps encoding and model together, so the app treats a typed-in row exactly like a training row.",
        [
            ("US$ 1.49", "average miss per bushel, on rows the model had not seen"),
            ("0.96", "R²: share of the price differences explained"),
            ("0.977", "ROC AUC of the white-or-orange model"),
        ],
        table(
            ["Price model (US$ per bushel)", "MAE", "RMSE", "R²"],
            [
                ["Date only, all varieties", "9.44", "10.66", "0.03"],
                ["Date + variety + city + package, linear", "1.91", "2.85", "0.93"],
                ["Final: all four, polynomial (degree 2)", "1.49", "2.26", "0.96"],
            ],
            best=[2],
            numeric=[1, 2, 3],
        ),
        "R² grows as the model sees more (test rows)",
        hbars(
            [
                ("Date only", 0.03, "0.03"),
                ("+ variety", 0.77, "0.77"),
                ("+ city", 0.86, "0.86"),
                ("+ package", 0.93, "0.93"),
                ("+ polynomial", 0.96, "0.96"),
            ],
            label_w=130,
            vmax=1,
            highlight=[4],
        ),
        [
            "One lucky test split can mislead. I choose models by cross-validation.",
            "Variety is the biggest single driver. The date alone explains only 3%.",
            "The real gain from polynomial features is cross terms, such as “this variety in this city”.",
        ],
        "package is both an input and part of the price calculation, so part of its effect is our own conversion.",
        extra=["cls"],
    ),
    "04": spread(
        "04",
        "",
        "You have paneer, tomato, cream and garam masala. What are you making, and is it veg? The app guesses the cuisine. For an Indian dish, it also guesses the region and if it is veg.",
        "Veg or non-veg is a daily question here. And the same yogurt is “curd”, “dahi” or “दही”. A useful Indian app must understand all of them.",
        flow_04(),
        "A synonym table maps about 500 Hindi, Devanagari and English variants to 126 names. <b>ONNX</b> is a common file format for models: the app runs the 21 KB file without the training library.",
        [
            ("0.937", "F1 for Indian dishes, on real recipes"),
            ("0.966", "macro F1, veg or non-veg. A one-line rule gets 0.958"),
            ("0.439", "macro F1 for the region. Still wrong almost half the time"),
        ],
        table(
            ["Task", "Final model", "Baseline", "Macro F1"],
            [
                ["Cuisine (5)", "Logistic regression", "always Korean: 0.098", "0.761"],
                [
                    "Veg or non-veg",
                    "Random forest + non-veg flag",
                    "always vegetarian: 0.470",
                    "0.966",
                ],
                ["Region (6)", "Logistic regression", "always West: 0.078", "0.439"],
            ],
            numeric=[3],
        ),
        "The leak changed the winner (macro F1, cuisine)",
        hbars(
            [
                ("Random forest, with the leak", 0.828, "0.828"),
                ("Logistic regression, with the leak", 0.808, "0.808"),
                ("Logistic regression, leak-free", 0.761, "0.761 wins"),
                ("Random forest, leak-free", 0.752, "0.752"),
            ],
            label_w=256,
            vmax=1,
            highlight=[2],
        ),
        [
            "Order matters: split first, then balance only the training part.",
            "Domain knowledge beats a small dataset. With 29 non-veg dishes, the model learned mustard oil instead of meat.",
            "Vocabulary is half the work: 365 spellings became 190 ingredients.",
        ],
        "the veg model only ties with the one-line rule, and it never gets the Central region right (3 dishes).",
    ),
    "06": spread(
        "06",
        "रिव्यू रडार",
        "Is this review happy or unhappy? And what is it about: the battery, the camera or the courier? The app answers both.",
        "Shoppers write in English, in Hinglish (“battery backup bekar hai”) and sometimes in Hindi. Tools made for English miss many Hinglish words.",
        flow_06(),
        "The model learned from 189,856 product reviews from an Indian e-commerce site, labelled by their stars: 1–2 negative, 3 neutral, 4–5 positive. No review from the dataset is published.",
        [
            ("0.709", "macro F1 over three sentiments. The best word list gets 0.596"),
            (
                "0.40 → 0.63",
                "accuracy on our 35 Hinglish and Hindi reviews, with the Hinglish layer",
            ),
            ("96.6%", "how often a leaky title column gives away the label. Not used"),
        ],
        table(
            ["F1 per class", "Negative", "Neutral", "Positive"],
            [
                ["Best word list (VADER)", "0.718", "0.160", "0.911"],
                ["Linear SVC", "0.850", "0.332", "0.946"],
            ],
            best=[1],
            numeric=[1, 2, 3],
        ),
        "Macro F1, 5-fold cross-validation",
        hbars(
            [
                ("TextBlob (word list)", 0.577, "0.577"),
                ("VADER (word list)", 0.596, "0.596"),
                ("Logistic regression", 0.670, "0.670"),
                ("Naive Bayes", 0.676, "0.676"),
                ("Linear SVC", 0.709, "0.709"),
            ],
            label_w=180,
            vmax=1,
            highlight=[4],
        ),
        [
            "A model beats a word list once it can read pairs: “not bad” is praise.",
            "Check what a column really is before you use it.",
            "For Hinglish, the vocabulary is the bottleneck. About 30 words and phrases helped every method.",
        ],
        "neutral is hard (only 28% of 3-star reviews are recognised), and sarcasm is not understood.",
    ),
    "08": spread(
        "08",
        "",
        "A dabbawala brings a tiffin from Churchgate station to an office. Three streets lead there. Which one is fastest depends on the rain, and nobody tells him the odds.",
        "Mumbai’s dabbawalas deliver some 200,000 home-cooked lunches a day. The shortest way on the map is often not the fastest way.",
        flow_08(),
        "There is no dataset: all experience is simulated. The state is his place on the map plus one bit: has he had his chai yet? Without it, he would learn to walk in circles around the tapri.",
        [
            ("19.0 min", "average delivery in heavy rain, the best possible"),
            ("36.0 min", "the shortest path on the map, straight through three jams"),
            ("9 of 10", "random seeds find the best route at p = 0.1"),
        ],
        table(
            ["Average minutes (p = chance of a slip)", "Dry, p = 0", "p = 0.1", "p = 0.3"],
            [
                ["Shortest path, avoiding jams", "15.0", "18.2", "24.3"],
                ["Q-learning", "15.0", "18.2", "19.0"],
                ["Best possible (knows the rules)", "15.0", "18.2", "19.0"],
            ],
            best=[1],
            numeric=[1, 2, 3],
        ),
        "Delivery time in heavy rain (p = 0.3), minutes: shorter is better",
        hbars(
            [
                ("Random moves", 61.3, "61.3"),
                ("Shortest path", 36.0, "36.0"),
                ("Shortest, avoiding jams", 24.3, "24.3"),
                ("Q-learning", 19.0, "19.0"),
            ],
            label_w=190,
            highlight=[3],
        ),
        [
            "The agent does what you reward, not what you mean. At p = 0.15 he takes a route that is half a minute slower, for the chai.",
            "Nobody told him how heavy the rain is. He slipped often enough to change his route.",
            "Report several seeds: the same CartPole code scored 183.3, 500.0 and 500.0.",
        ],
        "a toy grid with hand-made rewards. Move one jam and it must be trained again.",
    ),
}

REVISION = revision(
    "Raj Patil",
    "With my partner Bhavesh, I built ML Journey: eight live machine learning apps in one GitHub repo. I built four of them. My favourite lesson: check for leakage before you trust a score.",
    [
        (
            "02",
            "Remember: US$ 1.49 average miss, R² 0.96",
            [
                (
                    "Is R² 0.96 real?",
                    "It comes from test rows the model never saw. The model was chosen by 5-fold CV, not by the test score.",
                ),
                (
                    "Any leakage?",
                    "Package is an input and part of the price calculation. Without it, the linear R² is 0.86. We say so in the README.",
                ),
                (
                    "Why is RMSE larger than MAE?",
                    "Squaring makes a few big misses count extra: 2.26 against 1.49.",
                ),
            ],
        ),
        (
            "04",
            "Remember: 0.966 against a one-line rule with 0.958",
            [
                (
                    "Why not SMOTE before the split?",
                    "Some training rows become mixtures of test rows. With the split first, the winner changed.",
                ),
                (
                    "“Always vegetarian” gets 0.886. Good?",
                    "No. 226 of 255 dishes are vegetarian, so the number is free. Macro F1 is 0.470.",
                ),
                (
                    "The licence was not open. What did you do?",
                    "We train on our own machine and commit only models, scores and ingredient names.",
                ),
            ],
        ),
        (
            "06",
            "Remember: macro F1 0.709; Hinglish 0.40 → 0.63",
            [
                (
                    "Why macro F1?",
                    "78.1% of reviews are positive. Accuracy rewards guessing the big class.",
                ),
                (
                    "Did the Hinglish layer really help?",
                    "It fixed 9 of 35 reviews and broke 1. A small test: the effect is clear, its exact size is not.",
                ),
                ("Why keep stop words?", "“Not”, “but” and “very” carry the opinion."),
            ],
        ),
        (
            "08",
            "Remember: 19.0 minutes against 36.0",
            [
                (
                    "Shortest or fastest?",
                    "The main road has 9 moves but needs 36.0 minutes. The lane has 15 moves and takes 15.0 when it is dry.",
                ),
                (
                    "Could you solve it without RL?",
                    "Yes, if you know all the rules. Value iteration was our answer key.",
                ),
                (
                    "Same result with every seed?",
                    "No. CartPole seed 0 scored 183.3 and missed the threshold of 195.",
                ),
            ],
        ),
    ],
)
