# 📘 The ML Journey Guide

> Every machine learning idea we used, and what each of our eight projects does. In simple English, with pictures.

[Back to the main README](../README.md)

## Table of contents

- [1. Intro](#1-intro)
  - [All eight projects](#all-eight-projects)
- [2. ML foundations](#2-ml-foundations)
  - [2.1 What is machine learning?](#21-what-is-machine-learning)
  - [2.2 The ML workflow, end to end](#22-the-ml-workflow-end-to-end)
  - [2.3 The map of ML types](#23-the-map-of-ml-types)
  - [2.4 Key ideas](#24-key-ideas)
  - [2.5 Metrics cheat sheet](#25-metrics-cheat-sheet)
- [3. The eight projects](#3-the-eight-projects)
  - [Module 02: Pumpkin Price Predictor](#module-02-pumpkin-price-predictor)
  - [Module 03: Fasal Salah](#module-03-fasal-salah)
  - [Module 04: Desi Dish Detective](#module-04-desi-dish-detective)
  - [Module 05: Lata Sur Sangam](#module-05-lata-sur-sangam)
  - [Module 06: Review Radar](#module-06-review-radar)
  - [Module 07: Urja Drishti](#module-07-urja-drishti)
  - [Module 08: Dabbawala Q](#module-08-dabbawala-q)
  - [Module 09: Nyay Lens](#module-09-nyay-lens)
- [4. Engineering and collaboration](#4-engineering-and-collaboration)
  - [4.1 Repo structure](#41-repo-structure)
  - [4.2 From branch to main](#42-from-branch-to-main)
  - [4.3 CI checks](#43-ci-checks)
  - [4.4 Deployment on Streamlit Community Cloud](#44-deployment-on-streamlit-community-cloud)
  - [4.5 Data licences: commit the data, or only the model?](#45-data-licences-commit-the-data-or-only-the-model)
  - [4.6 Testing with AppTest](#46-testing-with-apptest)
- [5. Interview cheat sheet](#5-interview-cheat-sheet)
  - [5.1 Sixty-second pitch: Raj](#51-sixty-second-pitch-raj)
  - [5.2 Sixty-second pitch: Bhavesh](#52-sixty-second-pitch-bhavesh)
  - [5.3 Top 15 general ML questions](#53-top-15-general-ml-questions)
  - [5.4 Concept to project lookup](#54-concept-to-project-lookup)
- [6. Glossary](#6-glossary)

---

## 1. Intro

**Who we are.** We are [Raj Patil](https://github.com/rajpatil1390) and [Bhavesh Patil](https://github.com/bhaveshvinodpatil20). We learn machine learning by building with it.

**What ML Journey is.** We work through Microsoft's free [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) curriculum. Each module becomes a small project with a live app. From module 03 on, every module has two tracks:

- **Lesson track:** we redo the official lesson with our own code, then compare our result with the official solution.
- **India track:** we use the same idea on an Indian problem. The live app is built on this track (in module 04, the lesson's model is also stage 1 of the app).

Module 02 was our first project. It has only the lesson track, with US pumpkin prices.

**How to use this guide.** New to ML? Start with [section 2](#2-ml-foundations). Preparing for an interview? Read the project sections and their questions. Every number here comes from the module's README, notebooks or model card.

### All eight projects

| Module | Project | ML type | What it does in one line | Live app | Owner |
|---|---|---|---|---|---|
| [02](../02-regression/) | Pumpkin Price Predictor | Regression (+ a small classifier) | Predicts the price of a bushel of pumpkins, and guesses white or orange | [Open](https://ml-journey-pumpkin.streamlit.app/) | Raj |
| [03](../03-web-app/) | Fasal Salah | Classification in a web app | Suggests three crops for a field from its soil and weather, in English and Hindi | [Open](https://fasal-salah.streamlit.app/) | Bhavesh |
| [04](../04-classification/) | Desi Dish Detective | Classification | Guesses the cuisine from ingredients, then the Indian region and veg or non-veg | [Open](https://desi-dish-detective.streamlit.app/) | Raj |
| [05](../05-clustering/) | Lata Sur Sangam | Clustering | Groups Lata Mangeshkar's songs by musical mood and finds similar songs | [Open](https://lata-sur-sangam.streamlit.app/) | Bhavesh |
| [06](../06-nlp/) | Review Radar | NLP (text classification) | Reads English, Hinglish and Hindi product reviews and finds the sentiment | [Open](https://review-radar-india.streamlit.app/) | Raj |
| [07](../07-timeseries/) | Urja Drishti | Time series forecasting | Forecasts electricity demand per state and estimates the lockdown's impact | [Open](https://urja-drishti.streamlit.app/) | Bhavesh |
| [08](../08-reinforcement/) | Dabbawala Q | Reinforcement learning | A Mumbai dabbawala learns the fastest tiffin route by trial and error | [Open](https://dabbawala-q.streamlit.app/) | Raj |
| [09](../09-real-world/) | Nyay Lens | Responsible AI (classification + fairness audit) | Checks if a home-loan model treats groups of people alike | [Open](https://nyay-lens.streamlit.app/) | Bhavesh |

Module [01](../01-intro/) holds our notes on the four introduction lessons. It has no app, so it has no chapter here.

---

## 2. ML foundations

### 2.1 What is machine learning?

In normal programming, a person writes the rules. In machine learning, a person gives examples, and the computer finds the rules.

**Everyday example: lottery SMS fraud.** Your phone gets "Congratulations, you have won a lottery!"

- **Normal program:** you write "if the SMS has the word *lottery*, block it". The fraudster writes "l0ttery" and gets through.
- **Machine learning:** you show the computer many fraud messages and many real ones. It learns what fraud looks like. When the tricks change, you give it new examples.

```mermaid
flowchart LR
    subgraph NP["Normal programming"]
        direction LR
        A1["Data"] --> B1["Computer"]
        A2["Rules written by a person"] --> B1
        B1 --> C1["Answers"]
    end
    subgraph ML["Machine learning"]
        direction LR
        D1["Data"] --> E1["Computer"]
        D2["Known answers"] --> E1
        E1 --> F1["Rules = the model"]
    end
    NP ~~~ ML
```

**ML is not always the right tool.** In module 04, a one-line rule ("is there meat, fish or egg?") does as well as our trained model. In module 09, no model beats a one-line credit rule on accuracy. Always try the simple rule first.

### 2.2 The ML workflow, end to end

**Everyday example: a mango seller in Ratnagiri** wants to know what price a box will fetch.

```mermaid
flowchart LR
    P["1 Problem<br/>What price will this box fetch?"] --> D["2 Data<br/>Past sales from the mandi"]
    D --> C["3 Cleaning<br/>Fix units, gaps, duplicates"]
    C --> F["4 Features<br/>Variety, date, city, box size"]
    F --> S["5 Train/test split<br/>Hide some sales from the model"]
    S --> M["6 Model<br/>Learn from the training part"]
    M --> E["7 Evaluation<br/>Check on the hidden sales"]
    E -->|good enough| X["8 Deployment<br/>A web app for the seller"]
    E -->|not good enough| F
    X -->|new data, new season| D
```

| Step | What you do | Where it mattered most for us |
|---|---|---|
| Problem | Say what you predict and for whom | 08: the reward we wrote was not exactly the goal we meant |
| Data | Find it, and check the licence and the dates | 07: a public dataset had its weeks shuffled |
| Cleaning | Fix units, gaps and spellings | 04: 365 ingredient spellings became 190 |
| Features | Choose what the model may see | 09: one merged income column did more than deleting three columns |
| Split | Keep some data hidden | 04: balancing before the split gave inflated scores |
| Model | Start simple, then compare | 03: three models, chosen by cross-validation |
| Evaluation | Use a metric that fits the problem | 06: accuracy and macro F1 rank the models differently |
| Deployment | Save the model and build an app | 03: the app must build its input exactly as in training |

### 2.3 The map of ML types

```mermaid
flowchart TD
    ML["Machine learning"] --> SUP["Supervised<br/>learns from examples with answers"]
    ML --> UNS["Unsupervised<br/>finds groups, no answers given"]
    ML --> RL["Reinforcement learning<br/>learns by trial, error and reward"]
    SUP --> REG["Regression<br/>the answer is a number"]
    SUP --> CLS["Classification<br/>the answer is a category"]
    UNS --> CLU["Clustering<br/>similar things together"]
    REG --> P02["02 Pumpkin Price Predictor"]
    CLS --> P03["03 Fasal Salah"]
    CLS --> P04["04 Desi Dish Detective"]
    CLS --> P09["09 Nyay Lens<br/>plus a fairness audit"]
    CLU --> P05["05 Lata Sur Sangam"]
    RL --> P08["08 Dabbawala Q"]
    DT["Special kinds of data"] --> TXT["Text: NLP"]
    DT --> TS["Values in time order: time series"]
    TXT --> P06["06 Review Radar"]
    TS --> P07["07 Urja Drishti"]
    CLS -.->|method used| P06
    REG -.->|method used| P07
```

| Type | Everyday Indian example | Our project |
|---|---|---|
| Regression | Guessing the auto fare before the ride | 02 |
| Classification | A vegetable seller sorting tomatoes into "good" and "for chutney" | 03, 04, 09 |
| Clustering | Guests at a wedding forming groups by themselves: cousins, office friends, neighbours | 05 |
| Reinforcement learning | Learning to ride a cycle: fall, adjust, try again | 08 |
| NLP | Understanding that "ekdum mast" is praise | 06 |
| Time series | A chai stall owner planning milk from past days and the season | 07 |

NLP and time series are not separate ways of learning. They are kinds of **data** that need special care. Review Radar is classification on text. Urja Drishti predicts numbers in time order.

### 2.4 Key ideas

**Features and labels.** Features are what you know. The label is what you want to know. When you buy a watermelon, the sound of the tap, the colour and the weight are features. "Sweet or not" is the label. In module 03, soil and weather values are the features and the crop is the label.

**Train/test split.** You practise with old question papers (training data). The board exam has new questions (test data). Marks on papers you already solved prove nothing. In module 02 we train on 80% of the rows and test on the other 20%.

**Overfitting and underfitting.** One student learns the guide book by heart and fails when a question changes: **overfitting**. Another reads only the chapter titles: **underfitting**. A good student understands the idea.

```mermaid
flowchart LR
    U["Underfitting<br/>too simple<br/>bad on training, bad on test"] --> G["Good fit<br/>learns the pattern<br/>good on both"] --> O["Overfitting<br/>learns the noise<br/>great on training, worse on new data"]
```

In module 02 we saw both. The date alone underfits (R² 0.03). The polynomial model overfits with the middle feature sets, and only cross-validation showed it.

**Cross-validation (CV).** Do not select a batter after one innings on their home pitch. Watch them on five different pitches and take the average. In 5-fold CV the training data is cut into five parts, and each part is the test once.

**Baselines.** Before you praise a weather app, compare it with "tomorrow will be like today". If the app cannot beat that, it is not useful. In module 07, "next Monday = last Monday" was almost as good as our SARIMA model in a calm period.

**Data leakage.** The exam paper leaks the night before. Everybody scores high, and the marks mean nothing. In ML, leakage means the model sees information it will not have in real life.

| Module | What leaked, or could leak | What we did |
|---|---|---|
| 02 | Package size is used to compute the price *and* is a model input | Kept it, and wrote it down as a limitation |
| 04 | SMOTE before the split puts synthetic copies of test recipes into training | Split first, then balance only the training part |
| 06 | The `Review` column is a stock title picked from the stars; it gives the label 96.6% of the time | Did not use that column |
| 06 | The same long review appears under several product variants | Kept copies in the same CV fold |

**Class imbalance.** In a Mumbai local, most coaches are second class. If you always guess "second class", you are usually right, but you never find the first-class coach. In module 04, 226 of 255 dishes are vegetarian. "Always vegetarian" gets 0.886 accuracy and learns nothing. Fixes we used: class weights, SMOTE, and judging by macro F1.

**Scaling.** You cannot simply add marks out of a hundred to a grade out of ten. The bigger scale wins. Scaling puts every feature on the same footing. In module 05, tempo (70–200) would drown features that run from 0 to 1.

**Hyperparameters.** The number of whistles on a pressure cooker. You choose it before cooking; the dal does not choose it for you. Examples: *k* in K-Means (05), C in the Linear SVC (06), α, γ and ε in Q-learning (08).

### 2.5 Metrics cheat sheet

First, the four kinds of answers a yes/no model can give. These are the real test results of module 02's colour model, where "white" is the class we look for:

| | Model says white | Model says orange |
|---|---|---|
| **Really white** | 23 (true positives) | 8 missed (false negatives) |
| **Really orange** | 3 false alarms (false positives) | 165 (true negatives) |

So precision is 23 / 26 = 0.885, and recall is 23 / 31 = 0.742.

| Metric | What it means | When to use it | Where we used it |
|---|---|---|---|
| **MAE** | Average size of the miss, in real units | Numbers, when every unit of error costs the same | 02: US$ 1.49 per bushel |
| **RMSE** | Like MAE, but big misses count extra | Numbers, when big misses hurt more | 02: US$ 2.26; 07: 121 MU for All India |
| **R²** | Share of the ups and downs the model explains; 1 is perfect | Numbers, to see how much the features explain | 02: 0.96 on test rows |
| **Accuracy** | Share of all answers that are right | Only when the classes are balanced | 03: 0.993 on 22 balanced crops |
| **Precision** | Of the cases we flagged, how many were right? | When a false alarm is costly | 02: 0.885 for white; 06: 0.98 for finding aspects |
| **Recall** | Of the real cases, how many did we find? | When a missed case is costly | 02: 0.742 for white; 06: 1.00 for finding aspects |
| **F1** | One score for precision and recall; high only if both are high | One important class, uneven data | 02: 0.807 for white; 04: 0.937 for Indian dishes |
| **Macro F1** | F1 for each class, then a plain average; small classes count equally | Uneven classes that all matter | 06: 0.709 over three sentiments; 04: 0.439 over six regions |
| **ROC AUC** | Chance that a random positive gets a higher score than a random negative; 0.5 is guessing | To judge the ranking, without fixing a cut-off | 02: 0.977; 09: 0.745 for model A |
| **Silhouette** | Are points closer to their own cluster than to the next one? From −1 to 1 | Clustering, where no right answer exists | 05: 0.225 |
| **MAPE** | Average miss in percent | Forecasts of different sizes; not for values near zero | 07: 2.66% for All India, 14 days ahead |

---

## 3. The eight projects

Every project section has the same parts: problem, concepts, how it works, what we did, results, lessons, interview questions, links.

### Module 02: Pumpkin Price Predictor

*Regression · Owner: Raj · Built with Bhavesh Patil (pair programming)*

#### The problem

Someone stocking a farm shop wants to know what a bushel of pumpkins will cost. It depends on when, where and what they buy. The answer is a number, so this is **regression**.

**Why it matters in India:** every mandi has the same question. What will a crate fetch, given the variety, the market, the packing and the date? But be clear about this: our data is from US city markets, so the model cannot price anything in India.

#### Concepts used

- **Linear regression:** draws the best straight line through the data. Each feature adds or removes some money.
- **Polynomial regression (degree 2):** also uses squares and products of features. It can learn "this variety in this city".
- **One-hot encoding:** a model cannot read "Boston". Each city becomes its own 0/1 column.
- **Ordinal encoding:** for words with an order, such as sizes from small to extra jumbo.
- **Pipeline:** encoding and model in one object, so the app treats a typed-in row exactly like a training row.
- **Logistic regression:** despite its name, it is a classifier. It gives the probability that a pumpkin is white.
- **Class weights:** make each rare example count more during training.

#### How it works

```mermaid
flowchart LR
    A["USDA market reports<br/>1,757 rows"] --> B["Clean: bushel packages only<br/>price per bushel"]
    B --> C["415 rows<br/>date, variety, city, package"]
    C --> D["Ten models compared<br/>5-fold CV"]
    D --> E["Polynomial model<br/>lowest CV RMSE"]
    A --> F["991 rows<br/>with every field"]
    F --> G["Logistic regression<br/>white or orange"]
    E --> H["joblib bundles"]
    G --> H
    H --> I["Streamlit app<br/>two tabs"]
```

#### What we did

| Lesson track | India track |
|---|---|
| Lessons 1–4: clean the prices, start with the date only, add variety, city and package step by step, then classify the colour. We compared everything with the official solution. | None. This was our first module. The two-track idea starts with module 03. |

#### Results

Price models, all scored on held-out test rows (MAE and RMSE in US$ per bushel):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline: date only, pie pumpkins (144 rows) | 2.19 | 2.76 | 0.10 |
| Date only, all varieties | 9.44 | 10.66 | 0.03 |
| Date + variety, linear | 3.37 | 5.26 | 0.77 |
| Date + variety + city, linear | 2.57 | 4.03 | 0.86 |
| Date + variety + city + package, linear | 1.91 | 2.85 | 0.93 |
| **Final: all four, polynomial (degree 2)** | **1.49** | **2.26** | **0.96** |

Colour models:

| Model | Accuracy | White F1 | ROC AUC |
|---|---|---|---|
| **Logistic regression (used in the app)** | **0.945** | **0.807** | **0.977** |
| With `class_weight="balanced"` | 0.910 | 0.769 | 0.974 |

#### What we learned and honest limitations

- The date alone explains only 3% of the price variance. Variety is the biggest single driver.
- One lucky test split can mislead. We choose models by cross-validation.
- **Package is both an input and part of the price calculation.** So part of its effect comes from our own conversion, not from what buyers pay.
- The data is small, US-only, from 2016–2017, and covers late August to mid December.

#### Interview questions

**Q1. Your R² is 0.96. How do you know it is real?**
It comes from test rows the model never saw. The model was chosen by 5-fold cross-validation on the training rows, not by the test score. The official solution prints R² on its training rows (0.97), which is an easier exam.

**Q2. Did you check for data leakage? (tricky)**
Yes, in two places. First, the encoders sit inside the pipeline and are fitted on training rows only. Second, we found a softer problem. We compute the price per bushel from the package size: divide by 1.111 for 1 1/9 bushel cartons, multiply by 2 for half-bushels. Package is also a model input. The buyer knows the package in advance, so it is not classic leakage. But part of the R² gain when we add it (0.86 → 0.93 for the linear model) comes from our conversion. We say so in the README. The number without Package is 0.86.

**Q3. The polynomial model won on the test split, but you rejected it for some feature sets. Why?**
With date + variety + city, its test RMSE was better (3.734 against 4.033), but its CV RMSE was worse (3.946 against 3.511). One split can be lucky; five folds are harder to fool. With Package added, the polynomial model won on both, so we kept that one.

**Q4. Why did polynomial features not help when variety was the only input?**
Variety is one-hot encoded, so every value is 0 or 1. Squaring 0 or 1 changes nothing, and a pumpkin cannot be two varieties at once. There is nothing new to learn. The gain comes from cross terms, such as variety × city.

**Q5. Why is RMSE larger than MAE?**
RMSE squares the misses before averaging, so a few big misses pull it up. Ours is 2.26 against an MAE of 1.49, which tells you some predictions are clearly worse than the average one.

**Q6. Is logistic regression a regression?**
It predicts a probability, which is a number, and then a cut-off turns that into a class. We use it to classify white or orange. The name is historical.

**Q7. `class_weight="balanced"` finds 97% of the white pumpkins. Why not use it?**
Because only 64% of its "white" calls are right, and accuracy and F1 both drop. The AUC hardly moves (0.977 and 0.974), so the model is not smarter. It only moves the cut-off. If missing a white pumpkin were very costly, we would choose the balanced one.

#### Links

[Live demo](https://ml-journey-pumpkin.streamlit.app/) · [Folder and README](../02-regression/)

---

### Module 03: Fasal Salah

*Classification in a web app · Owner: Bhavesh · Built with Raj Patil (pair programming)*

#### The problem

Which crop suits this field? The farmer knows the soil nutrients (N, P, K), the pH, the temperature, the humidity and the rainfall. The app suggests the three best crops, in English and Hindi (Rice / चावल). *Fasal salah* means "crop advice".

**Why it matters in India:** choosing the crop is one of the biggest decisions a farmer makes each season. Soil test values are increasingly available through Soil Health Cards.

The lesson's real topic is the **web app**: how to save a trained model and serve it through a form.

#### Concepts used

- **Multi-class classification:** one answer out of 22 crops.
- **Random forest:** many decision trees vote. Like asking many experienced farmers instead of one.
- **KNN:** look at the five most similar fields and copy their crop.
- **Label encoder:** turns crop names into numbers, and back again.
- **Permutation importance:** shuffle one column and see how much the accuracy drops. A big drop means the column matters.
- **Pickle / joblib:** saves a trained model to a file.
- **Flask and Streamlit:** two ways to build a web app in Python. Flask gives full control; Streamlit is faster to build.

#### How it works

```mermaid
flowchart LR
    D["Crop dataset<br/>2,200 rows, 22 crops"] --> S["Stratified 80/20 split"]
    S --> CV["5-fold CV:<br/>logistic regression, KNN, random forest"]
    CV --> B["Random forest wins"]
    B --> T["One check on 440 test rows"]
    T --> R["Refit on all rows"]
    R --> J["crop_model.joblib<br/>+ label encoder + model card"]
    J --> ST["Streamlit app, deployed"]
    J --> FL["Flask app, local"]
    ST --> O["Top 3 crops<br/>English + Hindi"]
```

#### What we did

| Lesson track | India track |
|---|---|
| Clean the UFO sightings data, train a logistic regression that guesses the country, pickle it, reload it and test it. | The same pattern (notebook → saved model → web app) for a crop recommender. Built twice: once in Flask, as in the lesson, and once in Streamlit, which is deployed. |

#### Results

**India track**, 22 balanced crops (guessing would give 4.5%):

| Model | Scored on | Accuracy | Macro F1 |
|---|---|---|---|
| Baseline: logistic regression | 5-fold CV | 0.968 ± 0.007 | 0.968 |
| KNN, k = 5 | 5-fold CV | 0.965 ± 0.012 | 0.965 |
| Random forest, 300 trees | 5-fold CV | **0.994 ± 0.006** | **0.994** |
| **Final: random forest** | 440 test rows | **0.993** | **0.993** |

**Lesson track**, UFO country:

| Model | Test accuracy | Macro F1 | Canada recall |
|---|---|---|---|
| Baseline: always "us" | 0.917 | – | – |
| Official solution | 0.951 | 0.60 | 0.02 |
| **Ours** | **0.970** | **0.92** | 0.46 |

#### What we learned and honest limitations

- **The hand-over is the hard part.** The app must build the input row exactly as in training: same columns, same order, same encoding.
- **99% says more about the dataset than about farms.** The data is synthetic: public rainfall, climate and fertiliser data, augmented. Nobody measured real fields.
- The N, P and K values have no clear unit. Farmers cannot simply type in their Soil Health Card.
- The model ignores season, irrigation, region and market prices. It is a learning project, not farm advice.

#### Interview questions

**Q1. A test accuracy of 0.993. Is that too good to be true? (tricky)**
For real farms, yes. The test rows come from the same augmented dataset as the training rows, so the crops are neatly separated. The score says the model separates *this* dataset well. It says nothing about a new field. To know that, we would need real soil tests and real harvest results.

**Q2. Your UFO model has 97% accuracy. Is it good?**
Better than it was, but the number flatters it. Always answering "us" already gets 0.917. Canada's recall is only 0.46, so it misses about half of the Canadian sightings. That is why we also report macro F1.

**Q3. Why is your UFO model better than the official one?**
Not because of a better idea. It is still logistic regression. The newer scikit-learn solver trains all classes together, while the old one trained one class against the rest. We say that in the README instead of claiming a clever improvement.

**Q4. What can go wrong between a notebook and a deployed model? (tricky)**
Three things. The column order can differ. The label numbers can be decoded differently. And the library version can differ. The third one happened to us: the notebook silently used scikit-learn 1.9.0 from the system Python instead of 1.9.1 from our environment. The version field in our model card caught it.

**Q5. Why scale the data for KNN but not for the random forest?**
KNN measures distances, so a feature with big numbers would dominate. A tree only asks "is this value above or below a cut?", so the scale does not matter.

**Q6. Which features matter most, and how do you know?**
We shuffled each column and measured the drop in accuracy. Humidity 0.31, N 0.21, rainfall 0.17, K 0.16 and P 0.12 matter. pH (0.01) and temperature (0.005) hardly do, in this dataset.

**Q7. Why show three crops and not one?**
Many fields suit several crops, and the farmer knows things the model does not, such as prices and water. Three options with probabilities support a decision. One answer looks like an order.

#### Links

[Live demo](https://fasal-salah.streamlit.app/) · [Folder and README](../03-web-app/)

---

### Module 04: Desi Dish Detective

*Classification · Owner: Raj · Built with Bhavesh Patil (pair programming)*

#### The problem

You have paneer, tomato, cream and garam masala. What are you making, and is it veg? The app guesses the cuisine: Indian, Chinese, Japanese, Korean or Thai. If the dish is Indian, it also guesses the region and veg or non-veg, and shows which ingredients pushed each guess.

**Why it matters in India:** veg or non-veg is a daily question here. And the same yogurt is "curd", "dahi" or "दही". A useful Indian app must understand all of them.

#### Concepts used

- **Multi-class classification:** more than two possible answers (five cuisines, six regions).
- **Multi-hot encoding:** one 0/1 column per ingredient. A dish switches on all of its ingredients.
- **Text normalisation:** bring every spelling to one name (dahi → yogurt, jeera → cumin).
- **SMOTE:** creates synthetic examples of small classes by mixing similar real ones.
- **Data leakage:** here, balancing the data *before* the split.
- **Repeated stratified k-fold CV:** many different splits, each with the same class mix. Good for small data.
- **ONNX:** a common file format for models. The app runs it without the training library.
- **Feature importance and coefficients:** ways to see which ingredients decided.

#### How it works

```mermaid
flowchart TD
    U["Your ingredients<br/>English, Hindi or Devanagari"] --> N["Normalise<br/>dahi to yogurt, haldi to turmeric"]
    N --> S1["Stage 1: cuisine model, ONNX<br/>trained on 2,448 lesson recipes"]
    S1 -->|not Indian| R1["Show the cuisine"]
    S1 -->|Indian| S2["Stage 2: two models<br/>trained on 241 and 255 dishes"]
    S2 --> REG["Region<br/>logistic regression"]
    S2 --> VEG["Veg or non-veg<br/>random forest + meat, fish, egg flag"]
    REG --> W["Why this prediction?<br/>read from the models"]
    VEG --> W
```

#### What we did

| Lesson track | India track |
|---|---|
| Clean the cuisine data, balance it with SMOTE, compare six classifiers, export the best one to ONNX. We ran it twice: the lesson's way, and a leak-free way. | Two more classifiers on the Indian Food 101 dataset: veg or non-veg, and region. A synonym table maps about 500 Hindi, Devanagari and English variants to 126 names. |

#### Results

**Cuisine, five classes.** Accuracy / macro F1:

| Model | Lesson protocol | Leak-free | Leak-free Indian F1 |
|---|---|---|---|
| Baseline: always Korean | – | 0.327 / 0.098 | 0.000 |
| **Logistic regression (chosen)** | 0.808 / 0.808 | **0.786 / 0.761** | **0.937** |
| Random forest | 0.827 / 0.828 | 0.778 / 0.752 | 0.926 |
| SVC (RBF) | 0.815 / 0.815 | 0.770 / 0.745 | 0.920 |
| Linear SVC | 0.785 / 0.785 | 0.747 / 0.717 | 0.927 |
| AdaBoost | 0.654 / 0.660 | 0.682 / 0.658 | 0.865 |
| KNN (k = 10) | 0.725 / 0.726 | 0.657 / 0.639 | 0.845 |

**Veg or non-veg**, 255 dishes:

| Model | Macro F1 | Accuracy |
|---|---|---|
| Baseline: always vegetarian | 0.470 ± 0.002 | 0.886 |
| Baseline: keyword rule (meat, fish or egg present) | 0.958 ± 0.045 | 0.984 |
| Bernoulli Naive Bayes | 0.563 ± 0.098 | 0.899 |
| Logistic regression | 0.835 ± 0.071 | 0.935 |
| Random forest | 0.828 ± 0.084 | 0.942 |
| Logistic regression + non-veg flag | 0.960 ± 0.030 | 0.984 |
| **Final: random forest + non-veg flag** | **0.966 ± 0.034** | **0.986** |

**Region**, 241 dishes:

| Model | Macro F1 | Accuracy |
|---|---|---|
| Baseline: always West | 0.078 ± 0.001 | 0.307 |
| Bernoulli Naive Bayes | 0.350 ± 0.030 | 0.523 |
| KNN (k = 5, cosine) | 0.374 ± 0.039 | 0.495 |
| Random forest | 0.431 ± 0.034 | 0.534 |
| **Final: logistic regression** | **0.439 ± 0.033** | **0.542** |

#### What we learned and honest limitations

- **SMOTE before the split leaks.** It inflated macro F1 by 0.05 to 0.09 for every model except AdaBoost, and it changed the winner.
- **The veg model only ties with a one-line rule.** The gap of 0.008 is within noise. The app says so.
- **Region is hard.** The model is still wrong almost half the time, and it never gets Central right (only 3 dishes). The app calls the result a hint.
- The lesson data has no column for 52 of the 190 Indian ingredients, including sugar, salt and jaggery.
- Shared ingredients confuse the model. A Kerala fish curry comes out Thai 58%, Indian 31%.

#### Interview questions

**Q1. The dataset's licence was not open. What did you do? (tricky)**
Its Kaggle page says "Data files © Original Authors". That gives no right to share the data. So the CSV is git-ignored and was never committed. We train on our own machine and commit only the models, the scores and the ingredient names. The notebook shows totals, never a row. An earlier version of the branch had a small dish lookup table. We removed it from the branch *and* its history, because deleting a file in a new commit still leaves it in git.

**Q2. What is wrong with applying SMOTE before the train/test split? (tricky)**
SMOTE builds new rows by mixing real neighbours. If you do it first, some training rows are mixtures of test rows. The model has partly seen the exam. With the split first, the winner changed from random forest to logistic regression. So the leak did not only inflate the scores; it would have made us ship a different model.

**Q3. "Always vegetarian" gets an accuracy of 0.886. Is that good?**
No. 226 of 255 dishes are vegetarian, so this number is free. Its macro F1 is 0.470, because it finds no non-veg dish at all. That is why we rank by macro F1.

**Q4. Your model only ties with a keyword rule. Why deploy it?**
It had the highest mean score (0.966 against 0.958), but the difference is within noise, and we say that openly. In a company I would be happy to ship the rule: it is simpler and easier to explain. The real lesson is that domain knowledge beats a small dataset. With only 29 non-veg dishes, the plain models learned signals like mustard oil instead of meat.

**Q5. Why does the region model use 3 folds and not 5?**
Central has only 3 dishes. Stratified CV needs at least one per fold, so 3 is the maximum. We repeat it 10 times to get a steadier average.

**Q6. Why ONNX, and how do you know the export is correct?**
ONNX lets the app run the model with a small runtime. The file is 21 KB. Converting is one call, but we did not trust it blindly. We compared both versions on all 2,448 recipes: 100% identical labels, and the largest probability gap was 9.3e-7.

**Q7. How does the app explain a prediction?**
For the region, it reads the logistic regression coefficients of your ingredients. For veg or non-veg, it uses the forest's feature importances. Importances have no direction, so we leave each ingredient out and see how the probability changes.

#### Links

[Live demo](https://desi-dish-detective.streamlit.app/) · [Folder and README](../04-classification/)

---

### Module 05: Lata Sur Sangam

*Clustering · Owner: Bhavesh · Built with Raj Patil (pair programming)*

#### The problem

Can we sort Lata Mangeshkar's songs by mood, using only numbers measured from the recordings? Nobody has labelled the songs, so there is no right answer to learn from. That makes it **clustering**.

**Why it matters in India:** she sang for Hindi films for over seven decades. Pick a song you love, and the app finds five songs that sound like it. Or set four sliders and find songs for your mood.

#### Concepts used

- **K-Means:** choose *k* centres, give each song to its nearest centre, move each centre to the middle of its songs, repeat.
- **Scaling:** tempo runs from 70 to 200, the other features from 0 to 1. Without scaling, tempo would decide everything.
- **Inertia and the elbow:** inertia is the total squared distance to the centres. It always falls with more clusters. Look for the bend.
- **Silhouette:** is a song closer to its own group than to the next one? From −1 to 1.
- **Davies-Bouldin index:** spread of the clusters against the distance between them. Lower is better.
- **Adjusted Rand index (ARI):** how much two groupings agree. 1 is identical, 0 is chance.
- **Agglomerative clustering:** start with single songs and keep merging the closest groups. Our second opinion.
- **PCA:** squeezes five features into two, so we can draw a map.

#### How it works

```mermaid
flowchart LR
    D["176 songs<br/>Spotify audio features"] --> F["Five mood features<br/>danceability, energy, valence,<br/>acousticness, tempo"]
    F --> S["Scale"]
    S --> K["Choose k:<br/>elbow + silhouette + stability"]
    K --> M["K-Means, k = 5"]
    M --> N["Look at each group<br/>and name the mood"]
    S --> NN["Nearest neighbours<br/>= similar songs"]
    M --> P["PCA map"]
    N --> A["Streamlit app"]
    NN --> A
    P --> A
```

#### What we did

| Lesson track | India track |
|---|---|
| 530 Nigerian songs (286 after the lesson's filtering). K-Means as in the lesson, then our version: scaled, and without the genre as an input. | 176 Lata Mangeshkar songs. Choose *k* with three signals, name the moods, get a second opinion, and follow the moods across her career. |

#### Results

**Choosing k** (the full table up to k = 10 is in the README):

| k | Inertia | Silhouette | Stability (worst ARI, 10 seeds) |
|---|---|---|---|
| 2 | 706.2 | 0.194 | 0.71 |
| 3 | 594.2 | 0.193 | 0.58 |
| 4 | 502.3 | 0.213 | 0.64 |
| **5** | **425.5** | **0.225** | **0.94** |
| 6 | 381.6 | 0.210 | 0.80 |
| 7 | 346.9 | 0.221 | 0.84 |

**K-Means and a second method**, both with k = 5:

| Model | Silhouette (higher is better) | Davies-Bouldin (lower is better) |
|---|---|---|
| Agglomerative (Ward) | 0.183 | 1.370 |
| **K-Means** | **0.225** | **1.224** |

**The five moods:**

| Mood (our name) | Songs | What defines it |
|---|---|---|
| 🌙 Soulful & melancholic | 39 | lowest energy (0.30) and valence (0.48) |
| 🌹 Slow romantic | 43 | slowest tempo (89.4 BPM), energy 0.59 |
| 🎉 Upbeat & playful | 43 | most danceable (0.57), happiest (valence 0.81) |
| 🎛️ Modern studio sound | 14 | least acoustic (0.46) |
| 🌊 Lilting & swaying | 37 | fastest measured tempo (152.8 BPM), least danceable (0.36) |

**Lesson track:** the lesson's unscaled run has a silhouette of 0.547. Our scaled version has 0.223.

#### What we learned and honest limitations

- **Scaling changes the answer, not just the numbers.** Without it, popularity alone decided the lesson's clusters.
- **The moods overlap.** A silhouette of 0.225 means the songs are one continuous cloud, not five boxes.
- **The names are ours.** "Modern studio sound" is about production, not feeling. We named it that way on purpose.
- **Release dates were a trap.** *Lag Ja Gale* (1964) is dated 2018, because the date belongs to the Spotify album.
- The sample is small: 176 songs from a singer who recorded thousands.

#### Interview questions

**Q1. How did you choose k = 5? (tricky)**
Three signals agree. The elbow: inertia falls by 77 on the way to 5, then only by 44. The silhouette: 0.225 is the highest from k = 2 to 10. And stability: with ten random seeds, the worst agreement at k = 5 is 0.94. At k = 3 and 4 it is only 0.58 and 0.64. There the groups depend on luck, so mood names would mean nothing.

**Q2. A silhouette of 0.225 is low. Is your clustering bad? (tricky)**
It is honest. Moods flow into each other, so many songs sit between two groups. For data like this, 0.2 to 0.3 is typical. The groups are useful regions of one cloud, not separate islands. If someone needs clean, separate groups, I would tell them this data does not have them.

**Q3. The lesson got 0.547. So the lesson's model is better?**
No. It did not scale the data. Popularity runs from 0 to 73, a much wider range than the other inputs, so it decided the clusters alone. One wide column gives a pretty score. After scaling, every feature counts, and the score falls to 0.223. A higher score on a worse question is not a better model.

**Q4. How do you know the mood names are right?**
We do not, in a strict sense. K-Means gives numbers, not names. We read the average features of each group and chose a name. Nothing here reads the lyrics. The app and the README say the names are our interpretation.

**Q5. The dataset is CC0. Why did you remove the lyrics column?**
Lyrics belong to their writers and music labels. A person who uploads them to Kaggle with a CC0 tag cannot give that right away. Clustering uses only audio features, so we committed the CSV without the lyrics.

**Q6. Why a second clustering method?**
To see if the groups depend on the method. They partly do: the ARI between the two is 0.256. Mostly the modern-sound group carries over. That is one more sign that the moods overlap, and we report it.

**Q7. Two moods overlap on your PCA map. Is that a mistake?**
No. The map has two axes and keeps 55% of the spread. Tempo hardly shows on it. K-Means works in all five dimensions, where the slow romantic and the lilting songs are apart. The map is only for drawing.

#### Links

[Live demo](https://lata-sur-sangam.streamlit.app/) · [Folder and README](../05-clustering/)

---

### Module 06: Review Radar

*Natural Language Processing · Owner: Raj · Built with Bhavesh Patil (pair programming)*

#### The problem

Is this review happy or unhappy? And what is it about: the battery, the camera or the courier? The app answers both.

**Why it matters in India:** shoppers write in English, in Hinglish ("battery backup bekar hai") and sometimes in Hindi. Tools made for English miss many Hinglish words.

#### Concepts used

- **Tokenisation:** cutting text into words.
- **TF-IDF:** turns text into numbers. A word counts more if it is frequent in this review and rare in the others.
- **N-grams:** word pairs. "not bad" means something different from "not" and "bad".
- **Word-list sentiment (TextBlob, VADER):** every word has a fixed score. No training.
- **Linear SVC:** finds the line that separates the classes with the widest gap.
- **Calibration:** turns the model's raw scores into probabilities, so the app can show a confidence.
- **Aspect-based sentiment:** one sentiment per topic in the review.
- **Grouped CV:** copies of the same long review stay in one fold.

#### How it works

```mermaid
flowchart TD
    R["Review text<br/>English, Hinglish or Hindi"] --> P["Clean: lower case,<br/>no URLs or punctuation"]
    P --> H["Hinglish layer<br/>accha to good, bekar to useless<br/>moves nahi in front"]
    H --> T["TF-IDF<br/>36,330 words and word pairs"]
    T --> M["Linear SVC, calibrated"]
    M --> S["Positive, neutral or negative<br/>+ the words that decided"]
    R --> C["Split into clauses<br/>at commas, but, lekin"]
    C --> A["Find aspects<br/>battery, camera, delivery and more"]
    A -->|each clause| H
    M --> AS["Sentiment per aspect"]
```

#### What we did

| Lesson track | India track |
|---|---|
| A small chat bot called Gappu, tokenisation, part-of-speech tags and TextBlob on our own sentences. Then 515,738 European hotel reviews, with VADER on a random 50,000. | 189,856 product reviews from an Indian e-commerce site, labelled by their stars (1–2 negative, 3 neutral, 4–5 positive). Two word lists against three trained models, a Hinglish layer, and eight aspects. |

#### Results

**Sentiment, three classes**, 5-fold cross-validation:

| Model | Macro F1 | Accuracy | F1 negative / neutral / positive |
|---|---|---|---|
| Baseline: TextBlob (word list) | 0.577 ± 0.004 | 0.811 | 0.703 / 0.120 / 0.908 |
| Baseline: VADER (word list) | 0.596 ± 0.002 | 0.817 | 0.718 / 0.160 / 0.911 |
| Logistic regression | 0.670 ± 0.005 | 0.786 | 0.838 / 0.301 / 0.872 |
| Multinomial Naive Bayes | 0.676 ± 0.004 | 0.842 | 0.800 / 0.311 / 0.916 |
| **Final: Linear SVC** | **0.709 ± 0.004** | **0.889** | **0.850 / 0.332 / 0.946** |

**Does the Hinglish layer help?** Accuracy on 52 reviews we wrote ourselves:

| Method | Hinglish + Devanagari (35) | English (17) |
|---|---|---|
| Model, no Hinglish layer | 0.40 | 0.71 |
| **Model + Hinglish layer** | **0.63** | 0.71 |
| VADER / VADER + layer | 0.40 / 0.66 | 0.65 / 0.65 |
| TextBlob / TextBlob + layer | 0.34 / 0.66 | 0.59 / 0.59 |

**Aspects**, on our own reviews: precision 0.98, recall 1.00. The aspect's sentiment matches ours 78% of the time.

**Lesson track:** VADER follows the hotel reviewers' scores only moderately (Spearman correlation 0.398).

#### What we learned and honest limitations

- A trained model beats the word lists: macro F1 0.709 against VADER's 0.596. About half of that gap comes from the neutral class (F1 0.332 against 0.160).
- **Neutral is the hard class.** Only 28% of 3-star reviews are recognised; 52% are called positive. Many 3-star reviews just say "good".
- **Star labels are noisy.** Stars rate the product, not the courier. "Late delivery" on its own comes out positive. The app shows this openly as a known limitation.
- The Hinglish list has about 30 words and phrases. Sarcasm is not understood.

#### Interview questions

**Q1. Why macro F1 and not accuracy? (tricky)**
Because 78.1% of the reviews are positive. Look at two rows of our table. VADER has better accuracy than logistic regression (0.817 against 0.786). But its macro F1 is worse (0.596 against 0.670), because it almost never gets neutral right. Accuracy rewards guessing the big class. Macro F1 gives negative, neutral and positive an equal vote.

**Q2. Who owns the review text, and what do you publish? (tricky)**
The database has an open licence (ODbL 1.0), but the review texts belong to the people who wrote them. So the CSV is git-ignored, and no review from it appears in any notebook output. We publish the trained model, its scores and its vocabulary: single words and word pairs, each found in at least 5 reviews. The README carries the notice the ODbL asks for. The test reviews in the repo are our own.

**Q3. The dataset has a `Review` column. Why did you not use it?**
It looked like review text, but it is a stock title picked from the star rating. Guessing the label from the title alone is right 96.6% of the time. Training on it would give a great score and a useless model. We use the `Summary` column, which holds the real text.

**Q4. How did you handle duplicate reviews in cross-validation?**
14% of reviews with 5 or more words appear twice, usually under several product variants. If one copy is in training and one in the test, that is leakage. So copies stay in the same fold. We do not group short texts like "nice product", because thousands of people write them independently. Grouping them made the scores jump around.

**Q5. Why did you keep stop words?**
Standard lists contain "not", "but" and "very". Those words carry the opinion. In the hotel lesson, removing stop words halved one correlation with the reviewer's score (0.23 → 0.11).

**Q6. Did the Hinglish layer really help, or was it luck?**
It fixed 9 of the 35 Hinglish reviews and broke 1. We wrote the reviews before testing and did not change the word list afterwards. But 35 reviews is a small test: one review is about 3 percentage points. So the effect is clear, but its exact size is not.

**Q7. Why does neutral have an F1 of only 0.332?**
Partly the model, partly the labels. People write "good" and give 3 stars. No model can see from the word "good" alone that the stars were 3. Human sentiment labels would be the real fix.

#### Links

[Live demo](https://review-radar-india.streamlit.app/) · [Folder and README](../06-nlp/)

---

### Module 07: Urja Drishti

*Time series forecasting · Owner: Bhavesh · Built with Raj Patil (pair programming)*

#### The problem

Two questions. How much electricity will a state need in the next 7 or 14 days? And how much did the COVID-19 lockdown cut demand? *Urja Drishti* means "a view of energy".

**Why it matters in India:** the grid operator must match supply and demand every day, state by state. In spring 2020, factories, offices and shops closed almost overnight. Nobody can measure a 2020 without the lockdown, so we have to estimate it.

#### Concepts used

- **Time series:** values in time order. Never shuffle them. The test always comes *after* the training period.
- **Stationary:** the average and the spread stay the same over time. Most forecasting models need this.
- **Differencing:** use the change from yesterday, not the value itself.
- **SARIMA:** forecasts from past values, past errors and a repeating season (here, a week).
- **SVR:** learns a smooth function from inputs to a number. We give it the last days and the calendar.
- **Naive forecasts:** "tomorrow = today" and "next Monday = last Monday". Every model has to beat them.
- **Walk-forward validation:** stand at a past date, forecast, check, step forward, repeat.
- **Counterfactual:** "what would have happened without the lockdown?" An estimate, never a measurement.
- **Placebo test:** run the method on a time when nothing happened. It should find no effect.
- **Prediction interval:** a range that should contain the true value most of the time (90% here).

#### How it works

```mermaid
flowchart TD
    K["Kaggle file<br/>looked fine"] --> Q{"Do the dates<br/>make sense?"}
    Q -->|"No: 3 of 503 labels correct"| G["Switch to Grid-India daily reports<br/>2017 to 2021, 34 states and UTs"]
    G --> F["Forecast track<br/>4 models, test on Jan and Feb 2020"]
    G --> L["Lockdown track<br/>train up to 14 March 2020"]
    F --> S["SARIMA chosen"]
    L --> P["Placebo test<br/>24 windows in 2019"]
    P --> C["Counterfactual<br/>25 March to 30 June 2020"]
    C --> D["Actual minus expected<br/>= estimated impact"]
    S --> A["Streamlit app"]
    D --> A
```

#### What we did

| Lesson track | India track |
|---|---|
| Hourly electricity load, 2012–2014. SARIMA with walk-forward validation and SVR with a sliding window. We added a naive baseline, which the lesson does not have. | Daily demand of 34 states and union territories, 2017–2021. Check the data source, compare four forecasting models, then estimate the lockdown's impact. |

#### Results

**Lesson track** (our numbers match the official solution):

| Model | Scored on | MAPE | Official |
|---|---|---|---|
| Naive | 1 hour ahead | 3.43% | – |
| **SARIMA, walk-forward** | 1 hour ahead | **0.56%** | 0.56% |
| Naive | 1–3 hours ahead | 6.46% | – |
| **SARIMA, walk-forward** | 1–3 hours ahead | **1.14%** | 1.15% |
| Naive | test, 44 hours | 3.56% | – |
| **SVR, sliding window** | test, 44 hours | **1.26%** | 1.26% |

**India track, 14 days ahead** (January–February 2020, before the lockdown):

| Model | All India MAPE | All India RMSE (MU) | Median MAPE, 34 states | States where best |
|---|---|---|---|---|
| Naive | 2.71% | 132 | 5.37% | 8 |
| Seasonal naive (7-day) | 2.69% | 123 | 5.66% | 1 |
| **SARIMA (used in the app)** | **2.66%** | **121** | 5.27% | **16** |
| SVR | 3.78% | 166 | **5.22%** | 9 |

**Lockdown impact, All India, 25 March – 30 June 2020** (estimate):

| | Value |
|---|---|
| Actual demand | 313,231 MU |
| Expected without the lockdown | 371,789 MU |
| **Estimated change** | **−15.8%** |
| 90% interval | −19.3% to −8.3% |
| 25–31 March, April, May, June | −26.1%, −24.0%, −13.8%, −7.5% |

The biggest drop was in Dadra & Nagar Haveli (−63.1%), where factories use most of the power. Among the large states, it was Delhi (−31.6%), Haryana (−24.0%) and Gujarat (−21.4%).

#### What we learned and honest limitations

- **Check the dates before anything else.** In a time series, the dates are the data.
- **In calm times, simple baselines are hard to beat.** SARIMA and both naive forecasts are within 0.05 points for All India.
- **The impact is a model estimate.** There is no weather data. A cooler spring would also lower demand and would be counted as "lockdown".
- For 12 states the interval includes 0%. There we cannot separate the lockdown from normal ups and downs.
- The history is short: just over three years before the lockdown.

#### Interview questions

**Q1. What was wrong with the Kaggle dataset? (tricky)**
Its weeks are real, but in shuffled order, with new date labels written over them. The first hints: dates up to December 2020 in a file that should end in May, and weeks labelled 2019 with lockdown-level demand. For example, the week labelled 30 January to 6 February 2019 is really 29 March to 4 April 2020.

**Q2. How did you prove it?**
We compared every day with Grid-India's official daily reports, using the values of all 33 states together. 502 of 503 days match a real day exactly. Only 3 of 503 date labels are correct. So the numbers are real and the dates are wrong.

**Q3. Why not just sort the weeks back into order?**
Because we would have to guess the order from the numbers, and a February 2019 week looks much like a February 2020 week. The official reports have correct dates and more years. We keep the Kaggle file only so that anyone can repeat the check.

**Q4. How can you measure something that never happened, like 2020 without a lockdown? (tricky)**
We cannot measure it, only estimate it. We train on data up to 14 March 2020 and forecast 25 March to 30 June. The model knows the trend, the yearly cycle and the weekday. The gap between forecast and reality is the estimated impact: −15.8%, with a 90% interval from −19.3% to −8.3%. I always give the interval with the number.

**Q5. Why should anyone trust that estimate?**
We tested the method first on 24 windows in 2019, when nothing special happened. It should have found no effect. It over-forecast by about 2.4%. We used those misses to correct the result and to build the interval. A second, simpler method (last year × growth) gives a bigger drop, −19.5%, just outside the interval. But both methods rank the states in a similar way (correlation 0.84).

**Q6. SARIMA beats the naive forecast by only 0.05 points. Why use it?**
For All India it is nearly a tie, and we say so. But SARIMA is best in 16 of 34 states, and it gives prediction intervals. Those held 95% of the actual days. A planner needs the range, not just one number.

**Q7. Why can you not use a normal random train/test split here?**
A random split would put tomorrow into training and today into the test. The model would know the future. That is leakage. We always test on a period after the training period.

#### Links

[Live demo](https://urja-drishti.streamlit.app/) · [Folder and README](../07-timeseries/)

---

### Module 08: Dabbawala Q

*Reinforcement Learning · Owner: Raj · Built with Bhavesh Patil (pair programming)*

#### The problem

A dabbawala has to bring a tiffin from Churchgate station to an office. There are three streets: a short main road with traffic jams, a lane with potholes, and a long but clear sea-face road. Which one is fastest depends on the rain, and nobody tells him the odds.

**Why it matters in India:** Mumbai's dabbawalas deliver some 200,000 home-cooked lunches a day. Minutes are lost in jams and on flooded roads. The shortest way on the map is often not the fastest way.

#### Concepts used

- **Agent, environment, state, action, reward:** the dabbawala, the map, where he is, where he moves, and what it costs him.
- **Q-table:** a big table. For every place and move it stores how good that move is in the long run.
- **Q-learning:** after each move, correct the table a little with what really happened.
- **Exploration and exploitation (ε):** sometimes try a random street, sometimes use the best known one.
- **Learning rate (α) and discount (γ):** how fast to change your mind, and how much the future counts.
- **BFS:** finds the path with the fewest moves. It does not know about traffic.
- **Value iteration:** computes the best answer when all the rules are known. We use it only to check the agent.

#### How it works

```mermaid
flowchart LR
    AG["Agent<br/>the dabbawala"] -->|"action: up, down, left, right"| EN["Environment<br/>10 × 10 Mumbai grid"]
    EN -->|"new state: cell + had chai or not"| AG
    EN -->|"reward: minus the minutes"| AG
    AG --> Q["Q-table<br/>200 states × 4 actions"]
    Q -->|"2,000 training trips"| AG
    Q --> APP["Streamlit app<br/>loads or trains the table live,<br/>shows the learned route"]
```

The update rule, in words: *new value = old value + α × (what I just learned − old value)*.

#### What we did

| Lesson track | India track |
|---|---|
| Peter and the wolf: a board game, a random walk, then Q-learning. CartPole: balance a pole by cutting continuous values into bins. | Our own grid with jams, potholes and a chai tapri. Q-learning against a shortest-path agent, a jam-avoiding agent, random moves and the exact optimum, at three rain levels. There is no dataset: all experience is simulated. |

#### Results

**Average delivery time in minutes** (500 test trips per agent; p is the chance of slipping in a pothole):

| Agent | p = 0 (dry) | p = 0.1 | p = 0.3 (heavy rain) |
|---|---|---|---|
| Baseline: random moves | 61.3 | 61.3 | 61.3 |
| Baseline: BFS shortest path (ignores jams) | 36.0 | 36.0 | 36.0 |
| BFS avoiding jams | 15.0 | 18.2 | 24.3 |
| **Q-learning** | **15.0** | **18.2** | **19.0** |
| Value iteration (best possible) | 15.0 | 18.2 | 19.0 |

**Share of 10 seeds that find the best route:**

| Training trips | p = 0 | p = 0.1 | p = 0.3 |
|---|---|---|---|
| 250 | 90% | 20% | 20% |
| 500 | 100% | 90% | 100% |
| 1,000 | 100% | 80% | 100% |
| 2,000 | 100% | 90% | 100% |

**Lesson track:**

| Model | Result |
|---|---|
| Peter, random walk | finds the apple in 86% of walks, 19.9 steps, eaten 9 times in 100 walks |
| Peter, Q-table (strict) | finds it in 99%, 2.6 steps, never eaten |
| CartPole, random pushes | average reward 23.7 |
| CartPole, our bins, seeds 0 / 1 / 2 | 183.3 / 500.0 / 500.0 (solved means 195, so **seed 0 is not solved**) |

#### What we learned and honest limitations

- **The agent maximises the reward we wrote, not the goal we meant.** At p = 0.15 he takes a route that is half a minute slower, because it has chai.
- Nobody told the agent how heavy the rain is. It felt the slips on average, and changed the route by itself.
- It is a toy grid with hand-made rewards. Real traffic changes by the minute.
- The Q-table is for this exact map. Move one jam and it must be trained again.

#### Interview questions

**Q1. Shortest path and fastest path: what is the difference here? (tricky)**
BFS counts moves. The main road has the fewest moves (9), so BFS takes it, straight through three jams, and needs 36.0 minutes. The pothole lane has 15 moves but takes 15.0 minutes when it is dry. More moves, less time. If you give BFS the jams, it is as good as Q-learning at p = 0 and p = 0.1. In heavy rain it loses by 5.3 minutes, because it still knows nothing about the potholes.

**Q2. Could you solve this without reinforcement learning?**
Yes, if you know all the rules. Value iteration does, and gives the same answer. Q-learning is for the case where the slip chance is unknown and you can only try. We used value iteration as the answer key.

**Q3. Do you get the same result with every random seed? (tricky)**
No. At p = 0.1 with 2,000 trips, 9 of 10 seeds find the best route. The lane (18.2 minutes) and the sea-face road (19 minutes) are close, so a few unlucky slips can tip the choice. CartPole shows it more strongly: the same code scored 183.3, 500.0 and 500.0 with three seeds. Seed 0 missed the threshold of 195. If we had reported only seed 1, we would have claimed "solved". In RL, always report several seeds.

**Q4. Why did CartPole seed 0 fail?**
Our bins look at the pole's angle and angular velocity, and ignore the cart's position. The pole stays up, but the cart drifts off the track. Longer training did not fix it: 1,000 and 2,000 episodes gave 112 and 134. The state was missing information, so more practice could not help.

**Q5. Why does the state include "had chai or not"?**
The chai tapri gives a bonus on the first visit. Without that one bit, the bonus would look repeatable, and the agent would learn to walk in circles around the tapri. This is called reward hacking.

**Q6. What do α, γ and ε do? What happens with bad values?**
α is how much one trip changes the table. With 0.01 he learned nothing in time (0% on time). γ is how much later minutes count. With 0.5 he is short-sighted (27.2 minutes, 80% on time). ε is the chance of a random move. We start at 1 and go down to 0.05.

**Q7. Why did ε = 0.05 from the start still work?**
The table starts at 0, and every real move costs at least −1. So an untried move always looks better than a tried one, and he tries it. This is called optimistic initialisation.

#### Links

[Live demo](https://dabbawala-q.streamlit.app/) · [Folder and README](../08-reinforcement/)

---

### Module 09: Nyay Lens

*Responsible AI · Owner: Bhavesh · Built with Raj Patil (pair programming)*

#### The problem

A bank wants a model that says yes or no to home loans. The model learns from past decisions. If the past was unfair to some people, the model can repeat that and hide it behind a good accuracy score. *Nyay* means justice.

**Why it matters in India:** here a wrong answer is not a bad number but a family without a home. We ask if the model treats women and men, married and unmarried people, and rural, semiurban and urban applicants alike. One caution: we do not know where this practice data comes from, so nothing here describes a real Indian bank.

#### Concepts used

- **Cut-off (threshold):** the model gives a probability. The cut-off turns it into yes or no.
- **Selection rate:** the share of a group that gets approved.
- **TPR and FPR:** of the people the lender approved (or rejected), the share the model approves.
- **Demographic parity (DP):** every group has the same selection rate.
- **Equalized odds (EO):** every group has the same TPR and the same FPR.
- **Fairness through unawareness:** delete the sensitive columns and hope for the best.
- **Proxy:** a column that gives the deleted one away.
- **ThresholdOptimizer:** repairs a gap by giving each group its own cut-off.
- **ExponentiatedGradient:** retrains the model under a fairness rule.

#### How it works

```mermaid
flowchart TD
    D["614 loan applications<br/>stay on our machine"] --> C["Clean<br/>missing credit record = Unknown"]
    C --> M["Models<br/>A: with sensitive columns<br/>B: without them<br/>C: B + one household income"]
    M --> AU["Audit per group<br/>at cut-offs 0.50 and 0.70"]
    AU --> G{"Is there a gap?"}
    G -->|yes| MI["Repair with fairlearn"]
    MI --> AG["Audit again:<br/>who gains, who pays?"]
    G -->|no| PUB["Publish models and<br/>group averages only"]
    AG --> PUB
    PUB --> APP["Streamlit app"]
```

#### What we did

| Lesson track | India track |
|---|---|
| Both lessons are reading lessons. We wrote notes in our own words: where ML is used, with Indian examples, and the Responsible AI tools, simply explained. | Train a loan model, audit it by gender, marital status and property area, remove the sensitive columns, repair the gaps, and look at the model in Microsoft's Responsible AI dashboard. |

#### Results

**Models**, cut-off 0.50:

| Model | Accuracy | Balanced accuracy | ROC AUC |
|---|---|---|---|
| Baseline: approve everybody | 0.687 | 0.500 | 0.500 |
| Baseline: approve unless the credit record is bad | 0.809 | 0.705 | 0.705 |
| **A:** logistic regression, with sensitive columns | 0.805 | 0.702 | 0.745 |
| **B:** without them (the app's default) | 0.808 | 0.704 | 0.714 |
| **C:** B with one household income | 0.809 | 0.705 | 0.695 |

**Approval gap** in favour of the first group (0 is equal, 0.10 is 10 points):

| Gap | Past decisions | A at 0.50 | A at 0.70 | B at 0.70 | C at 0.70 |
|---|---|---|---|---|---|
| Male − Female | 0.02 | 0.02 | **0.10** | **0.11** | 0.03 |
| Married − Not married | 0.09 | 0.02 | **0.24** | 0.04 | 0.00 |
| Semiurban − Rural | 0.15 | 0.03 | **0.35** | 0.04 | 0.03 |

**Who gains and who pays** (model A at 0.70, before → after `ThresholdOptimizer` with the DP goal):

| Group | Selection rate | Accuracy |
|---|---|---|
| Rural | 0.51 → 0.70 | 0.59 → 0.68 |
| Semiurban | 0.86 → 0.73 | 0.85 → 0.76 |
| Urban | 0.66 → 0.74 | 0.71 → 0.76 |

#### What we learned and honest limitations

- **No model beats the one-line credit rule on accuracy.**
- **Deleting a column does not delete the information.** Without the gender column, the gender gap stayed.
- **The cut-off is a fairness decision.** Moving it from 0.50 to 0.70 opens a 35-point gap between areas.
- **The label is a past decision, not the truth.** We cannot see who would have repaid.
- The data is small: 614 rows, 112 of them women. Its origin and licence are unknown.

#### Interview questions

**Q1. You removed the gender column. Why was the model still unfair? (tricky)**
Another column gave gender away. 61% of men have a co-applicant with an income, but only 32% of women, and the model rewards it. That is a proxy. The gender gap at 0.70 went from 0.10 to 0.11, so nothing improved. When we merged both incomes into one household income, it fell to 0.03.

**Q2. Does fairness cost accuracy? (tricky)**
Here, not much. At the strict cut-off, accuracy moved between −2 and +3 points. At 0.50 the repair cost 0 to 2 points. But somebody still pays. After the area repair, rural approvals rose from 0.51 to 0.70, and semiurban approvals fell from 0.86 to 0.73. The average looks fine; the groups feel it.

**Q3. Can a model satisfy both demographic parity and equalized odds?**
Not in general, when the groups' past approval rates differ. We saw it. For property area at 0.50, the DP goal shrank the DP gap (0.038 → 0.010) but widened the EO gap (0.105 → 0.150). The EO goal did the opposite. Choosing between them is a decision for people, not for code.

**Q4. Why did you audit at 0.70 and not only at 0.50?**
At 0.70 model A approves 69% of applicants, the same share as the lender did. At 0.50 it approves 85%. A bad loan also usually costs a bank more than a missed customer. And 0.50 hides the gaps, because the credit record decides nearly everything there. But 0.70 is our choice, so we always show both, and the app has a slider.

**Q5. Is it legal to use different cut-offs for women and men?**
That is a question for law and policy, not for code. Two people with the same score could get different answers because of their group. A real lender must check this with its compliance team and the applicable rules, for example RBI guidelines. We use it only to measure what a repair would cost. The app never judges an applicant with it.

**Q6. If no model beats a one-line rule, what is the point?**
The point is the audit. Accuracy said "80%, fine". Only the numbers per group showed who was left out. The rule is also a useful warning: on this data, a complex model is not needed.

**Q7. How did you treat a missing credit history?**
As its own category, "Unknown". Filling it with "good" invents a clean record. Filling it with "bad" punishes people for an empty file. The data agrees: 74% of the unknowns were approved, against 80% with a good record and 8% with a bad one.

#### Links

[Live demo](https://nyay-lens.streamlit.app/) · [Folder and README](../09-real-world/)

---

## 4. Engineering and collaboration

### 4.1 Repo structure

This is a **monorepo**: one repository, many small projects. Every module folder has the same shape, so you always know where to look.

```text
ml-journey/
├── 01-intro/ … 09-real-world/
│   ├── app.py             # the Streamlit app
│   ├── requirements.txt   # pinned packages for this module only
│   ├── README.md          # problem, data, approach, results, limitations
│   ├── notebooks/         # exploration and training
│   ├── data/              # small data we are allowed to share
│   ├── src/               # code shared by the notebooks and the app
│   ├── models/            # trained models and model cards
│   └── tests/             # modules 02 to 09
├── docs/                  # README template and this guide
├── .github/               # CI workflow, PR and issue templates
└── CONTRIBUTING.md        # our working rules
```

The most useful rule is: **never copy a function between a notebook and the app**. Put it in `src/` and import it in both. Then training and the live app cannot drift apart.

### 4.2 From branch to main

`main` is protected. Nobody can push to it directly. A pull request needs one approval and a green CI before it can be merged.

```mermaid
sequenceDiagram
    participant A as Author
    participant B as Branch
    participant P as Pull request
    participant C as CI
    participant R as Reviewer
    participant M as main
    A->>B: create branch from up-to-date main
    A->>B: small commits (feat, fix, docs, chore)
    A->>P: open PR, request a review
    P->>C: start the checks
    C-->>P: passed or failed
    R->>P: read the change, comment
    A->>B: push fixes
    R->>P: approve
    R->>M: rebase and merge
    M-->>A: pull main, start the next branch
```

- **Who does what on GitHub:** PRs are opened from Raj's account. Bhavesh approves and merges them. Each commit carries the name of the person who owns the work.
- **Why rebase and merge?** Every commit lands on `main` as it is. The history stays in one straight line, and you can see who did what. Squash would melt a whole PR into one commit.
- **Commit messages** follow Conventional Commits, for example `docs(04-classification): add results table`.

### 4.3 CI checks

CI (continuous integration) runs on every pull request, on GitHub Actions.

```mermaid
flowchart LR
    PR["Pull request"] --> DET["Find the changed modules"]
    PR --> LINT["Ruff lint<br/>Python files and notebooks"]
    DET --> LAY["Check the layout<br/>and pinned requirements"]
    LAY --> INS["Install this module's packages"]
    INS --> PAR["Parse app.py"]
    PAR --> SMK["Smoke-run the app with AppTest,<br/>then run the module's tests"]
    LINT --> OK["CI passed"]
    SMK --> OK
    OK --> MER["Merge is allowed<br/>after one approval"]
```

A docs-only PR skips the module checks, but the lint still runs.

### 4.4 Deployment on Streamlit Community Cloud

```mermaid
flowchart LR
    NB["Train on our machine"] --> MOD["Save to models/<br/>+ model card with versions"]
    MOD --> PR["Pull request, CI, review"]
    PR --> MAIN["main on GitHub"]
    MAIN --> CLOUD["Streamlit Community Cloud<br/>Python 3.12"]
    CLOUD --> REQ["Installs the requirements.txt<br/>next to app.py"]
    REQ --> LIVE["Live app<br/>name.streamlit.app"]
```

Three rules that saved us trouble:

1. **Load the model with a path relative to `app.py`.** The cloud starts from the repo root, so a plain `models/model.joblib` breaks there.
2. **Train with the same scikit-learn version that the app installs.** Otherwise the saved model may not load.
3. **Pin every package** (`package==1.2.3`). The app should still start next month.

### 4.5 Data licences: commit the data, or only the model?

Public on Kaggle does not mean free to copy. We check the licence first. Very big files stay out of git too, even with an open licence.

```mermaid
flowchart TD
    S["New dataset"] --> L{"Does the licence<br/>allow sharing?"}
    L -->|"yes: CC0, Apache 2.0, public domain"| T{"Does a part of it belong<br/>to someone else?"}
    T -->|no| C1["Commit the data<br/>and credit the source"]
    T -->|"yes, e.g. song lyrics"| C2["Remove that part,<br/>commit the rest"]
    L -->|"no, or unknown"| N["Git-ignore the data"]
    N --> N1["Train on our machine"]
    N1 --> N2["Commit only models, scores<br/>and group totals"]
    N2 --> N3["README explains how to<br/>download the data yourself"]
```

| Module | Dataset | Licence | In the repo? |
|---|---|---|---|
| 02 | US pumpkin prices (USDA) | Public domain | Data and models |
| 03 | Crop Recommendation Dataset | Apache 2.0 | Data and models |
| 03 | UFO sightings (lesson) | Comes with the MIT-licensed lessons | Not committed (14 MB); the notebook loads it from the source |
| 04 | Cuisines (lesson) | Comes with the MIT-licensed lessons | Data and model |
| 04 | Indian Food 101 | "Data files © Original Authors" | **Models only** |
| 05 | Nigerian songs (lesson) | Comes with the MIT-licensed lessons | Data |
| 05 | Lata Mangeshkar Songs on Spotify | CC0 | Data **without the lyrics**, and models |
| 06 | Indian product reviews | ODbL 1.0 for the database; texts © their authors | **Model only** |
| 06 | 515K European hotel reviews (lesson) | CC0 | Not committed (about 230 MB) |
| 07 | Hourly load, GEFCom2014 (lesson) | Comes with the MIT-licensed lessons | Data |
| 07 | Grid-India daily reports, collated by Robbie Andrew | No licence stated | A small slice with three columns, with the suggested citation |
| 07 | Kaggle power data | CC0 | Data, only to repeat the date check |
| 08 | None | – | Simulated experience; Q-tables |
| 09 | Loan Prediction Problem Dataset | Unknown | **Models and group averages only** |

**A fair question:** modules 07 and 09 both lack a clear licence. Why is one committed and not the other? Module 07 is a small slice of daily totals from the grid operator's public reports, with no people in it. Module 09 has one row per loan applicant. Still, "no licence stated" is a weak spot, and the module 07 README says it openly.

### 4.6 Testing with AppTest

`AppTest` is Streamlit's test tool. It runs the app without a browser, moves the sliders, and lets us check what the page shows. This is the idea, shortened from module 08's tests:

```python
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, "08-reinforcement")  # so that `from src import ...` works
at = AppTest.from_file("08-reinforcement/app.py", default_timeout=120).run()
at.slider(key="monsoon").set_value(0.3)
at.run()
assert not at.exception
assert at.subheader[0].value == "The sea-face road"
```

- **What the tests check:** the 177 tests in the `tests/` folders (modules 02 to 09) check predictions, texts and edge cases. Modules 02 and 04 to 09 also run the app with all remote connections blocked, to prove it needs no network.
- **In CI:** every changed module's app must start without an error, and then all its tests must pass. One failing test fails the pull request, so it cannot be merged.
- **On our machine:** the same files run as plain scripts from the repo root, for example `python 02-regression/tests/test_app.py`.

---

## 5. Interview cheat sheet

### 5.1 Sixty-second pitch: Raj

> Hi, I'm Raj. With my partner Bhavesh, I built ML Journey: eight live machine learning apps in one GitHub repo. We follow Microsoft's ML-For-Beginners and add an Indian project to almost every topic.
>
> I built four of them: a price predictor, a dish classifier that understands Hindi ingredient names, a sentiment app for English and Hinglish reviews, and a dabbawala who learns his route with reinforcement learning.
>
> My favourite lesson came from the dish classifier. The tutorial balanced the data before splitting it. That leaked test information into training. When I fixed the order, the scores dropped and a different model won. Since then, I check for leakage before I trust a score.
>
> Every app went through a pull request, automatic checks and a review. Every README lists what the model cannot do. I'd be happy to open any of the apps and show you.

### 5.2 Sixty-second pitch: Bhavesh

> Hi, I'm Bhavesh. With my partner Raj, I built ML Journey: eight live machine learning apps in one GitHub repo, most of them about an Indian problem.
>
> I built four of them: a crop recommender in English and Hindi, a mood map of Lata Mangeshkar's songs, an electricity forecast for Indian states, and a fairness audit of a home-loan model.
>
> My favourite story is the electricity project. I started with a popular public dataset, and some weeks looked strange. I compared it with the official grid reports. The numbers were real, but only 3 of 503 dates were correct. I changed the source, and then estimated that the lockdown cut demand by about 16 percent, with an honest range around it.
>
> That is how I like to work: check the data first, compare with a simple baseline, and say clearly what the model cannot know. I also review and merge our pull requests.

### 5.3 Top 15 general ML questions

| # | Question | Short answer | Our example |
|---|---|---|---|
| 1 | What is the difference between supervised and unsupervised learning? | Supervised learns from examples with answers. Unsupervised finds groups without answers. | 03 has crop labels; 05 has no mood labels |
| 2 | Regression or classification? | Number or category. | 02 does both: price (number) and colour (category) |
| 3 | What is overfitting, and how do you spot it? | The model learns noise. It looks good on one set and worse on new data. Cross-validation shows it. | 02: the polynomial model with the middle feature sets |
| 4 | Why cross-validation? | One split can be lucky. Several splits give an average and a spread. | 02, 03, 04, 06 and 09 choose or score models with it |
| 5 | What is data leakage? | The model sees information it will not have in real life. | 04: SMOTE before the split; 06: the title column |
| 6 | When is accuracy a bad metric? | When one class is much bigger. | 04: "always vegetarian" gets 0.886 |
| 7 | Precision or recall? | Precision when false alarms are costly, recall when misses are costly. | 02: class weights raise recall to 97% and lower precision to 64% |
| 8 | What is macro F1? | The plain average of each class's F1. Small classes count as much as big ones. | 06: chosen because neutral is only 8.3% of reviews |
| 9 | Why do you need a baseline? | Without one, a score means nothing. | 07: naive forecasts; 09: the one-line credit rule |
| 10 | How do you choose k in K-Means? | Use several signals: elbow, silhouette and stability. | 05: all three point to k = 5 |
| 11 | When do you need scaling? | When the model uses distances or margins, such as KNN, K-Means or SVM. Trees do not need it. | 05: without scaling, one wide column decided the clusters |
| 12 | Random forest or logistic regression? | Try both. Forests catch complex patterns; logistic regression is easier to explain and often enough. | 03: the forest wins; 04 and 09: logistic regression is as good or better |
| 13 | How do you validate a time series model? | Train on the past, test on the future. Never shuffle. | 07: trained on 2017–2019, tested on early 2020 |
| 14 | What are exploration and exploitation? | Trying something new, or using what you know. You need both. | 08: ε goes from 1 to 0.05 |
| 15 | How do you check a model for bias? | Compare its results per group, look for proxies, and ask who pays for a repair. | 09: the whole project |

### 5.4 Concept to project lookup

| Concept | Where to find it |
|---|---|
| Aspect-based sentiment | [06](#module-06-review-radar) |
| Baselines | All; strongest in [04](#module-04-desi-dish-detective), [07](#module-07-urja-drishti) and [09](#module-09-nyay-lens) |
| Calibration | [06](#module-06-review-radar) |
| Class imbalance | [02](#module-02-pumpkin-price-predictor) (colour), [04](#module-04-desi-dish-detective), [06](#module-06-review-radar) |
| Counterfactual and placebo test | [07](#module-07-urja-drishti) |
| Cross-validation | [02](#module-02-pumpkin-price-predictor), [03](#module-03-fasal-salah), [04](#module-04-desi-dish-detective), [06](#module-06-review-radar), [09](#module-09-nyay-lens) |
| Data leakage | [02](#module-02-pumpkin-price-predictor), [04](#module-04-desi-dish-detective), [06](#module-06-review-radar) |
| Data licences | [4.5](#45-data-licences-commit-the-data-or-only-the-model) |
| Data quality check | [07](#module-07-urja-drishti) (dates), [05](#module-05-lata-sur-sangam) (release dates) |
| Explaining a prediction | [04](#module-04-desi-dish-detective), [06](#module-06-review-radar), [09](#module-09-nyay-lens) |
| Fairness metrics and repair | [09](#module-09-nyay-lens) |
| Flask and Streamlit | [03](#module-03-fasal-salah) |
| K-Means, silhouette, PCA | [05](#module-05-lata-sur-sangam) |
| Linear and polynomial regression | [02](#module-02-pumpkin-price-predictor) |
| Logistic regression | [02](#module-02-pumpkin-price-predictor), [03](#module-03-fasal-salah), [04](#module-04-desi-dish-detective), [06](#module-06-review-radar), [09](#module-09-nyay-lens) |
| ONNX export | [04](#module-04-desi-dish-detective) |
| Prediction intervals | [07](#module-07-urja-drishti) |
| Q-learning, rewards, random seeds | [08](#module-08-dabbawala-q) |
| Random forest | [03](#module-03-fasal-salah), [04](#module-04-desi-dish-detective), [09](#module-09-nyay-lens) |
| SARIMA and SVR | [07](#module-07-urja-drishti) |
| SMOTE | [04](#module-04-desi-dish-detective) |
| Testing and CI | [4.3](#43-ci-checks), [4.6](#46-testing-with-apptest) |
| TF-IDF and n-grams | [06](#module-06-review-radar) |

---

## 6. Glossary

| Term | In one line |
|---|---|
| Accuracy | Share of all predictions that are right |
| AdaBoost | Many small models in a row; each one focuses on the mistakes of the one before |
| Agent | The learner that acts in reinforcement learning |
| Agglomerative clustering | Start with single points and keep merging the closest groups |
| AppTest | Streamlit's tool to test an app without a browser |
| Adjusted Rand index (ARI) | How much two groupings agree; 1 is identical, 0 is chance |
| Aspect-based sentiment | One sentiment for each topic in a text |
| Balanced accuracy | Average of the recall of each class |
| Baseline | A simple method that a real model has to beat |
| BFS | Breadth-first search; finds the path with the fewest moves |
| Branch | A separate line of work in git |
| Calibration | Turning raw model scores into usable probabilities |
| CartPole | A classic practice task: balance a pole on a moving cart |
| CI (continuous integration) | Automatic checks on every pull request |
| Class imbalance | One class has many more examples than another |
| Class weights | Make examples of a rare class count more in training |
| Classification | Predicting a category |
| Clustering | Grouping similar things without given answers |
| Coefficient | The weight a linear model gives to a feature |
| Conventional Commits | A fixed style for commit messages (feat, fix, docs) |
| Correlation | How strongly two things move together, from −1 to 1 |
| Counterfactual | An estimate of "what would have happened if..." |
| Cross-validation (CV) | Testing on several splits in turn and taking the average |
| Cut-off (threshold) | The probability from which the answer becomes "yes" |
| Data leakage | The model sees information it will not have in real life |
| Davies-Bouldin index | Cluster spread against cluster distance; lower is better |
| Demographic parity (DP) | Every group gets the same approval rate |
| Deployment | Putting a model or app online for people to use |
| Differencing | Using the change from one step to the next instead of the value |
| Discount (γ) | How much future rewards count |
| Elbow method | Choose k where adding clusters stops helping much |
| Environment | The world the agent acts in |
| Epsilon (ε) | The chance of a random move while learning |
| Equalized odds (EO) | Every group has the same TPR and the same FPR |
| Exploration and exploitation | Trying new things, and using what already works |
| ExponentiatedGradient | A fairlearn method that retrains a model under a fairness rule |
| F1 | One score that is high only if precision and recall are both high |
| Fairlearn | A Python library to measure and repair unfairness |
| Fairness through unawareness | Hiding the sensitive columns from the model; often not enough |
| False negative | A real case the model missed |
| False positive | A false alarm |
| Feature | An input the model uses |
| Feature importance | How much a model relies on each input |
| Flask | A small Python web framework |
| Fold | One of the equal parts in cross-validation |
| FPR | False positive rate: share of real "no" cases that get a "yes" |
| Git-ignore | Telling git never to track a file |
| Grouped CV | Keeps related rows, such as copies, in the same fold |
| Hinglish | Hindi written in English letters, often mixed with English |
| Hyperparameter | A setting you choose before training |
| Inertia | Total squared distance from points to their cluster centres |
| joblib | A Python tool that saves and loads trained models |
| K-Means | Clustering with k centres that move to the middle of their points |
| KNN | Looks at the k most similar examples and copies their answer |
| Label (target) | The answer the model should predict |
| Label encoder | Turns category names into numbers and back |
| Learning rate (α) | How much one new experience changes what was learned |
| Linear regression | Fits a straight line to predict a number |
| Linear SVC | A classifier that separates classes with the widest possible gap |
| Lint | An automatic check of code style and simple mistakes |
| Logistic regression | A classifier that gives probabilities, despite its name |
| Macro F1 | Plain average of the F1 of every class |
| MAE | Mean absolute error: average size of the miss |
| MAPE | Mean absolute percentage error: average miss in percent |
| Model | The rules a computer learned from data |
| Model card | A small file with a model's scores, settings and versions |
| Monorepo | One repository that holds many projects |
| MU | Million units of electricity; 1 MU = 1 GWh |
| Multi-class | More than two possible categories |
| Multi-hot encoding | One 0/1 column per item; several can be 1 |
| N-gram | A short run of words, such as a word pair |
| Naive Bayes | A fast classifier that treats every feature as independent |
| Naive forecast | "Tomorrow will be like today" |
| Nearest neighbours | The most similar points by distance |
| NLP | Natural language processing: working with human language |
| Normalisation (text) | Bringing different spellings to one form |
| One-hot encoding | One 0/1 column per category; exactly one is 1 |
| ONNX | An open file format for trained models |
| Optimistic initialisation | Starting values so good that untried moves get tried |
| Ordinal encoding | Numbers for categories that have an order |
| Overfitting | Learning the noise, so new data goes badly |
| PCA | Squeezes many features into a few new ones |
| Permutation importance | The drop in score when one column is shuffled |
| Pickle | Python's way to save an object to a file |
| Pinned requirement | A package fixed to one exact version |
| Pipeline | Preparation steps and model in one object |
| Placebo test | Running a method where nothing happened, to see its error |
| Polynomial regression | Linear regression with squares and products of features |
| Precision | Of the cases flagged, the share that is right |
| Prediction interval | A range that should contain the true value most of the time |
| Proxy | A column that gives away another, hidden one |
| Pull request (PR) | A request to review and merge a branch |
| Q-learning | Learning the long-term value of each move by trial and error |
| Q-table | The table of those values |
| R² | Share of the variation a model explains; 1 is perfect |
| Random forest | Many decision trees that vote |
| Random seed | The number that fixes the "random" choices of a run |
| Rebase and merge | Puts each commit of a PR on main, in a straight line |
| Recall | Of the real cases, the share that was found |
| Regression | Predicting a number |
| Reinforcement learning (RL) | Learning by acting and getting rewards |
| Responsible AI dashboard | Microsoft's tool to find a model's errors and unfairness |
| Reward | The points an agent gets or loses for an action |
| Reward hacking | Collecting reward in a way nobody intended |
| RMSE | Root mean squared error: big misses count extra |
| ROC AUC | Chance that a random positive scores higher than a random negative |
| SARIMA | A forecasting model from past values, past errors and a season |
| Scaling | Putting features on the same range |
| Selection rate | Share of a group that gets a "yes" |
| Silhouette | How well points fit their own cluster, from −1 to 1 |
| Sliding window | The last few values, used as inputs for the next one |
| Smoke test | A quick check that the app starts at all |
| SMOTE | Creates synthetic examples of small classes |
| Spearman correlation | Correlation of rankings instead of values |
| State | The situation the agent is in |
| Stationary | The average and the spread do not change over time |
| Stop words | Very common words such as "the", "is" or "not" |
| Stratified split | A split that keeps the same class mix in every part |
| Streamlit | A Python tool to build data apps quickly |
| Supervised learning | Learning from examples with answers |
| SVC / SVR / SVM | Support vector machines, for classification (SVC) and regression (SVR) |
| TextBlob, VADER | Ready-made word lists that score sentiment |
| TF-IDF | Weights a word by how frequent it is here and how rare elsewhere |
| ThresholdOptimizer | A fairlearn method that gives each group its own cut-off |
| Time series | Values in time order |
| Tokenisation | Cutting text into words |
| TPR | True positive rate, the same as recall |
| Train/test split | Keeping some data hidden to check the model |
| Underfitting | A model too simple to learn the pattern |
| Unsupervised learning | Finding structure without answers |
| Value iteration | Computes the best policy when all rules are known |
| Walk-forward validation | Forecast, check, step forward in time, repeat |

---

Curriculum: [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License). Each module README credits its datasets. Found a mistake? Please [open an issue](https://github.com/rajpatil1390/ml-journey/issues).
