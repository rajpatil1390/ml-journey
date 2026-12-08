# Responsible AI: the dashboard's tools, simply explained

Our notes on ML-For-Beginners [lesson 9.2](https://github.com/microsoft/ML-For-Beginners/tree/main/9-Real-World/2-Debugging-ML-Models), in our own words. The lesson covers the first four tools below. Counterfactuals and causal analysis are part of the same dashboard, so we add them.

**The main idea:** "80% accurate" is an average. The model can be right 86% of the time for one group and 74% for another, and the average hides it. Each tool answers one question about what the average hides.

| Tool | The question it answers |
|---|---|
| Error analysis | **Where** is the model wrong? |
| Model overview and fairness | **For whom** is it wrong? |
| Data analysis | Is the **data** the reason? |
| Feature importance | **Why** does it decide like this? |
| Counterfactuals | **What would have to change** for another answer? |
| Causal analysis | What **really causes** the outcome? |

## 1. Error analysis

A teacher who only sees "class average 80%" does not know that everybody failed the same chapter. Error analysis finds the chapter. It grows a small decision tree that splits people into groups with many errors and groups with few. A heat map does the same for one or two columns you pick.

**In this module:** notebook 02 grows the tree, with at least 20 people per branch so that no branch describes one person ([picture](../images/rai_error_tree.png)).

## 2. Model overview and fairness

This tool puts the same metrics side by side for each group (a "cohort"). Two kinds of gap matter:

- **Performance gap:** the model makes more mistakes for one group.
- **Selection gap:** one group gets the good outcome, here a loan, more often.

The fairness words, with 100 loan applicants in mind:

| Word | Meaning |
|---|---|
| Selection rate | Of 100 applicants in a group, how many does the model approve? |
| TPR (true positive rate) | Of 100 people the lender approved, how many does the model approve? |
| FPR (false positive rate) | Of 100 people the lender rejected, how many does the model approve? |
| Demographic parity | Every group has the same selection rate |
| Equalized odds | Every group has the same TPR and the same FPR |

Demographic parity and equalized odds usually cannot both hold when the groups' past approval rates differ. Choosing between them is a decision about values, not about maths.

**In this module:** this is the heart of Nyay Lens. Notebook 01 does it with fairlearn's `MetricFrame` by gender, marital status and property area, and the app's "Fairness audit" tab shows it. The dashboard's own version is in notebook 02 ([picture](../images/rai_model_overview.png)).

## 3. Data analysis

A model that sees few people of a group learns little about them. This tool counts: who is in the data, who is missing, and how do outcomes differ?

**In this module:** notebook 01 prints group sizes and past approval rates first. There are 489 men and only 112 women, so every number about women is less certain. We show 95% intervals for that reason.

## 4. Feature importance

Which columns push the decisions?

- **Global:** over everybody. "The credit record matters most."
- **Local:** for one person. "Your credit record helped you; having no co-applicant hurt."

It is also a fairness check: is the model leaning on a sensitive column, or on a **proxy**, a column that gives the sensitive one away?

**In this module:** notebook 02 shows the global view ([picture](../images/rai_feature_importance.png)). The app shows the local view for the applicant you type in. The audit found a proxy: co-applicant income stands in for gender.

## 5. Counterfactuals

"You were rejected" helps nobody. "With a loan of ₹110 thousand instead of ₹150 thousand you would have been approved" does. A counterfactual is the smallest change that flips the decision. A good one is **actionable**: "become a man" or "get married" is not advice.

**In this module:** notebook 02 lets the dashboard search for them, and the app has its own simple search. There is no picture: the dashboard draws one dot per applicant, and we publish no individual rows. Both may change only the credit record, the incomes, the loan amount and the term.

## 6. Causal analysis

Umbrellas and wet streets go together, but umbrellas do not make streets wet. Feature importance only finds what goes together. Causal analysis tries to estimate what happens if we *act*: if this person's income really rose, would the lender say yes more often?

That only works if everything that influences both the cause and the outcome was measured.

**In this module:** explained, but **not run on purpose**. We do not know who collected the data or what the lender looked at (property value, existing loans, job history). A causal number from this data would look exact and mean nothing.

## The harms to watch for

| Harm | In a loan model |
|---|---|
| Allocation | One group gets fewer loans |
| Quality of service | The model is less accurate for one group |
| Stereotyping | "Women without a co-applicant are risky" |
| Denigration | An insulting or labelling rejection text |
| Over- or under-representation | 489 men and 112 women in the training data |

## How to use the tools together

1. **Error analysis** finds a weak spot.
2. **Model overview** shows which group it hits.
3. **Data analysis** tells you if too little data is the cause.
4. **Feature importance** tells you if a column is the cause.
5. **Mitigate**, then measure again: did another group get worse?
6. **Counterfactuals** give the person an answer they can use.
