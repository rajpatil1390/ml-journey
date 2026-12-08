# Where machine learning is used, with Indian examples

Our summary of ML-For-Beginners [lesson 9.1](https://github.com/microsoft/ML-For-Beginners/tree/main/9-Real-World/1-Applications), in our own words. The lesson walks through eight fields where classic machine learning (no deep learning needed) does useful work. We add one Indian example to each application.

**In use** means we found a public source and link it. **Idea** means we think the method would fit; we do not know of a real system.

## 💰 Finance

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Card fraud detection | Groups normal payments into clusters. A payment far from every cluster looks suspicious. | 05 | **In use:** Fraudsters, on UPI and elsewhere, move stolen money through other people's "mule" accounts. The Reserve Bank Innovation Hub built [MuleHunter.AI](https://indiaai.gov.in/article/rbi-s-ai-initiative-mulehunter-ai-ai-solution-to-tackle-digital-fraud-in-india) to help banks spot such accounts. |
| Wealth management | Regression shows how a fund moves with its benchmark, and whether the extra return is skill or luck. | 02 | **Idea:** regress an Indian equity fund's monthly returns on the Nifty 50. The slope is the fund's risk; the part left over is what the manager added. |

## 🎓 Education

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Predicting student behaviour | Regression links early signals, such as course ratings, to dropping out. | 02 | **In use:** Andhra Pradesh worked with Microsoft on a model that [flags school students at risk of dropping out](https://indiaai.gov.in/case-study/ai-is-being-used-to-identify-potential-school-dropout-rate-in-andhra-pradesh), so that teachers can step in. Reporters also raised [privacy concerns](https://thewire.in/politics/aadhaar-in-andhra-chandrababu-naidu-microsoft-have-a-plan-for-curbing-school-dropouts) about it. |
| Reducing bias in language tools | Finds and removes gender assumptions in text suggestions. | 06 | **Idea:** Hindi verbs carry gender. A keyboard that always suggests "karta hoon" (male) and never "karti hoon" (female) is biased, and can be tested for it. |

## 👜 Retail

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Personal search results | Understands what a search means, not just its letters. | 06 | **Idea:** a shopping app that knows "shaadi ke liye kurta under 1000" is an occasion, a product and a price limit. |
| Stock planning | Predicts what will sell, where and when. | 07 | **Idea:** a kirana supplier forecasts sweets, oil and diyas for each town in the weeks before Diwali. |

## 🏥 Health care

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Clinical trials | A classifier learns which drug candidates look likely to be toxic. | 04 | **Idea:** an Indian drug maker ranks new compounds by risk before any human trial. |
| Hospital readmission | Clusters patients who come back, to find a shared cause. | 05 | **Idea:** a district hospital groups returning heart patients and finds that many stopped their tablets because of the cost. |
| Tracking disease | Time-series models predict the spread of an illness. | 07 | **Idea:** a city forecasts dengue cases per ward from rainfall and last year's cases, and sprays before the peak. |

## 🌲 Ecology and green tech

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Forest management | Reinforcement learning models how a wildfire spreads. | 08 | **Idea:** simulate fires in Uttarakhand's pine forests to decide where to cut fire lines before summer. |
| Watching animals | A classifier reads sensors or photos. | 04 | **In use:** in India's tiger census, AI [sorts millions of camera-trap photos by species](https://ntca.gov.in/a/monitoring-tigers/). |
| Energy management | Clustering, regression and forecasting on smart-meter data. | 07 | **Built by us:** [Urja Drishti](../../07-timeseries/) forecasts electricity demand for Indian states. |

## 💼 Insurance

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Managing risk | Predicts ups and downs, so that the insurer sets the right price and keeps enough money. | 04, 07 | **In use:** under PMFBY crop insurance, [YES-TECH](https://pib.gov.in/PressReleasePage.aspx?PRID=2037650) estimates village yields for paddy and wheat with technology such as satellite images, so that farmers' claims can be settled faster. |

## 🎨 Arts, culture and literature

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Fake news detection | Combines text features with several classifiers. | 06 | **Idea:** flag WhatsApp forwards in Hindi and Marathi that resemble already debunked rumours. |
| Museums | Links old documents and predicts visitor numbers. | 02, 06 | **Idea:** forecast visitors at Ajanta and Ellora by weekday and holiday, to plan buses and guides. |

## 🏷 Marketing

| Application | What the model does | Module | Indian example |
|---|---|---|---|
| Customer segmentation | Clusters customers who behave alike. | 05 | **Idea:** a telecom company groups prepaid users by recharge habits and offers each group a different pack. |

## 🚀 The lesson's challenge: name another field

| Field | What the model does | Module | Indian example |
|---|---|---|---|
| Transport | Learns the demand between every pair of stations. | 07 | **In use:** Indian Railways' [Ideal Train Profile](https://indiaai.gov.in/news/indian-railway-introduces-ai-program-to-tackle-long-waiting-lists) learns from past bookings how many berths to keep for which stretch, so that waiting lists shrink. |
| Credit for new borrowers | Scores people who have no loan history, for example from regular bill payments. | 04 | **Idea, and the theme of this module:** a first-time borrower has an *empty* file, not a *bad* one. [Nyay Lens](../README.md) keeps the two apart and checks who gets left out. |

## What we take away

- The methods from modules 02 to 08 cover nearly every row. The hard part is the problem and the data, not the algorithm.
- The examples that decide about **people** (dropouts, insurance claims, credit) need more than accuracy. Who is wrongly flagged? Can they object? That is lesson 9.2, in [02_rai_concepts.md](02_rai_concepts.md).
