"""Nyay Lens: Streamlit app for module 09 (ML in the Real World).

A fairness audit of a home-loan approval model. Check one application, compare how the model
treats groups before and after mitigation, and move the cut-off to see accuracy and fairness
change together.

The app reads only models/: two trained models and aggregate group metrics. It never needs the
loan CSV, which is not in this repo.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 09-real-world/app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from src import charts
from src.data import CATEGORICAL, SENSITIVE
from src.model import approval_probability, contributions, counterfactuals

MODELS_DIR = Path(__file__).resolve().parent / "models"
FIELD_LABELS = {
    "Credit_History": "Credit record", "Dependents": "Dependents", "Education": "Education",
    "Self_Employed": "Self-employed", "ApplicantIncome": "Applicant income",
    "CoapplicantIncome": "Co-applicant income", "LoanAmount": "Loan amount",
    "Loan_Amount_Term": "Loan term", "Gender": "Gender", "Married": "Marital status",
    "Property_Area": "Property area",
}
MODEL_LABELS = {"without_sensitive": "B: without sensitive fields",
                "with_sensitive": "A: with sensitive fields"}
CHECKLIST = [
    ("Who is affected?",
     "People asking for a home loan. A wrong rejection can cost a family its home."),
    ("Is the data good enough?",
     "No. 614 rows of unknown origin, with past decisions as the 'truth'."),
    ("Did we check every group?",
     "We checked gender, marital status and area one by one. Combinations, such as unmarried "
     "rural women, are too few to check."),
    ("Which fairness did we choose?",
     "We show demographic parity and equalized odds, because they can disagree. People must "
     "choose between them, not the model."),
    ("Can we explain a decision?",
     "Yes: how far each field pushed, and what would change the result."),
    ("Can people appeal?", "A real lender must offer a human review. This demo has none."),
    ("Is it safe to use for real loans?", "No. It is a learning project."),
]


@st.cache_resource
def load_models() -> dict:
    """Both models, loaded once per server process."""
    return {key: joblib.load(MODELS_DIR / f"model_{key}.joblib") for key in MODEL_LABELS}


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((MODELS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def points(value: float) -> str:
    """0.346 -> '34.6 pts': a gap between two percentages is measured in percentage points."""
    return f"{100 * value:.1f} pts"


def describe_change(field: str, new: float | str, applicant: dict) -> str:
    old = applicant[field]
    if field == "Credit_History":
        return "build a **good credit record** (this takes time: pay every EMI and card bill)"
    if field == "Loan_Amount_Term":
        return f"change the **loan term** from {old} to {new} months"
    verb = "lower" if new < old else "raise"
    unit = " thousand" if field == "LoanAmount" else " a month"
    return f"{verb} the **{FIELD_LABELS[field].lower()}** from ₹{old:,.0f} to ₹{new:,.0f}{unit}"


st.set_page_config(page_title="Nyay Lens", page_icon="⚖️", layout="wide")
st.title("⚖️ Nyay Lens · न्याय")
st.caption("Is a home-loan approval model fair to every group of applicants? "
           "ML Journey · Module 09: ML in the Real World")

models = load_models()
fairness = load_json("fairness_metrics")
card = load_json("model_card")
grid = load_json("threshold_grid")
policies, methods = fairness["policies"], fairness["methods"]

trained_with = card["versions"]["scikit-learn"]
if trained_with != sklearn.__version__:
    st.warning(f"The models were trained with scikit-learn {trained_with}, but "
               f"{sklearn.__version__} is installed. Results may differ.")

with st.sidebar:
    st.header("About")
    st.markdown(
        "*Nyay* (न्याय) means justice. A model that learns from past loan decisions can repeat "
        "the unfairness in them. This app looks at one such model through a fairness lens.")
    st.markdown(
        f"**Data:** {card['rows']} past applications from a public practice dataset of unknown "
        "origin. The app holds no applicant's record, only the models and group averages.")
    st.markdown("**A learning demo, not lending advice.** What you type is not saved.")
    st.markdown("Dataset: [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/"
                "altruistdelhite04/loan-prediction-problem-dataset) (Kaggle, licence unknown)")

tab_check, tab_audit, tab_cutoff, tab_list = st.tabs(
    [":material/person_search: Applicant check", ":material/balance: Fairness audit",
     ":material/tune: Cut-off slider", ":material/checklist: Responsible AI checklist"])

# ------------------------------------------------------------------ applicant check
with tab_check:
    left, right = st.columns([2, 3], gap="large")
    with left:
        model_key = st.segmented_control(
            "Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
            default="without_sensitive", required=True, key="check_model",
            help="Model A also asks for gender, marital status and area. Switch to it to see how "
                 "much they move the result.")
        with st.form("application"):
            applicant = {
                "Credit_History": st.selectbox(
                    "Credit record", ["Good", "Bad", "Unknown"], key="credit",
                    help="Unknown: no repayment record on file, for example new to credit."),
                "ApplicantIncome": st.number_input(
                    "Applicant income (₹ a month)", 500, 80_000, 4_000, 250, key="income"),
                "CoapplicantIncome": st.number_input(
                    "Co-applicant income (₹ a month)", 0, 40_000, 0, 250, key="partner_income"),
                "LoanAmount": st.number_input(
                    "Loan amount (₹ thousand)", 10, 700, 130, 5, key="loan"),
                "Loan_Amount_Term": st.selectbox(
                    "Loan term (months)", [120, 180, 240, 300, 360, 480], index=4, key="term"),
                "Dependents": st.selectbox(
                    "Dependents", CATEGORICAL["Dependents"], key="dependents"),
                "Education": st.selectbox("Education", CATEGORICAL["Education"], key="education"),
                "Self_Employed": st.selectbox(
                    "Self-employed", CATEGORICAL["Self_Employed"], key="self_employed"),
            }
            if model_key == "with_sensitive":
                for field, options in SENSITIVE.items():
                    applicant[field] = st.selectbox(FIELD_LABELS[field], options,
                                                    key=f"applicant_{field}")
            policy_key = st.segmented_control(
                "Cut-off", list(policies), format_func=lambda key: policies[key]["label"],
                default="standard", required=True, key="check_policy",
                help="The approval probability needed for a yes.")
            st.form_submit_button("Check application", type="primary", width="stretch")
        st.caption("The amounts in the data are small by today's standards, and it does not state "
                   "a currency; we read them as rupees. Far from the defaults, the result is a "
                   "guess.")

    with right:
        model, threshold = models[model_key], policies[policy_key]["threshold"]
        probability = approval_probability(model, applicant)
        approved = probability >= threshold
        cells = st.columns(2)
        cells[0].metric("Approval probability", f"{probability:.0%}", border=True)
        cells[1].metric("Model's decision", "Approve" if approved else "Reject", border=True,
                        help=f"The model says approve from {threshold:.0%} upwards.")

        st.subheader("What moved the result")
        push = contributions(model, card["feature_means"][model_key], applicant)
        st.altair_chart(charts.contribution_chart(push.rename(index=FIELD_LABELS).head(6)),
                        alt="The six fields that pushed the result most, towards approval or "
                            "rejection")

        st.subheader("What would change the decision")
        if approved:
            with_bad_record = approval_probability(model, {**applicant, "Credit_History": "Bad"})
            message = "Approved as it is."
            if with_bad_record < threshold:
                message += (" With a bad credit record it would be rejected: the probability "
                            f"would be {with_bad_record:.0%}.")
            st.success(message, icon=":material/check_circle:")
        else:
            options = counterfactuals(model, applicant, threshold)
            if options:
                st.markdown("Any **one** of these would be enough:" if len(options) > 1
                            else "This would be enough:")
                st.markdown("\n".join(
                    "- To reach " + f"{option['probability']:.0%}: " + " **and** ".join(
                        describe_change(field, value, applicant)
                        for field, value in option["changes"].items())
                    for option in options))
            else:
                st.warning("No realistic change we tried reaches the cut-off.",
                           icon=":material/block:")
            st.caption("Only things a person can act on are suggested, never a different gender, "
                       "marital status or area. This describes the model, not a real bank.")

# ------------------------------------------------------------------ fairness audit
with tab_audit:
    controls = st.columns([4, 3, 4])
    attribute = controls[0].segmented_control(
        "Compare groups by", list(SENSITIVE), format_func=FIELD_LABELS.get,
        default="Property_Area", required=True, key="audit_attribute")
    audit_policy = controls[1].segmented_control(
        "Cut-off", list(policies), format_func=lambda key: policies[key]["label"],
        default="strict", required=True, key="audit_policy")
    after_labels = {"without_sensitive": "Drop the three sensitive fields (model B)",
                    "household_income": "Drop them and merge the two incomes", **methods}
    after_key = controls[2].selectbox("After: what we changed", list(after_labels), index=2,
                                      format_func=after_labels.get, key="audit_method")

    results = fairness["audits"][audit_policy][attribute]
    before, after = results["with_sensitive"], results[after_key]
    cells = st.columns(3)
    for cell, label, gap, note in (
            (cells[0], "Approval gap", "dp_difference",
             "Demographic parity difference: highest minus lowest approval rate."),
            (cells[1], "Error-rate gap", "eo_difference",
             "Equalized odds difference: the larger of the TPR gap and the FPR gap.")):
        cell.metric(label, points(after[gap]), f"{100 * (after[gap] - before[gap]):+.1f} pts",
                    delta_color="inverse", border=True, help=note)
    change = after["overall"]["accuracy"] - before["overall"]["accuracy"]
    cells[2].metric("Accuracy", f"{after['overall']['accuracy']:.1%}", f"{100 * change:+.1f} pts",
                    border=True, help="Agreement with the lender's past decisions.")
    st.caption("Big number: after. Small number: the change from before, which is model A (with "
               "the sensitive fields) and one cut-off for everybody. For the two gaps, lower is "
               "fairer.")

    st.altair_chart(charts.before_after_chart(before, after), width="content",
                    alt=f"Group metrics by {FIELD_LABELS[attribute].lower()}, before and after")
    past_gap = fairness["history"][attribute]["dp_difference"]
    st.info(f"In the past decisions themselves the approval gap was {points(past_gap)}. Model A "
            f"has {points(before['dp_difference'])} at this cut-off.", icon=":material/history:")
    if after_key in methods:
        others = fairness["side_effects"][audit_policy][attribute][after_key]
        st.warning("Fixing one attribute does not fix the others. Approval gaps after this "
                   "change: " + ", ".join(f"{FIELD_LABELS[name].lower()} {points(value)}"
                                          for name, value in others.items()) + ".",
                   icon=":material/warning:")
    with st.expander("The numbers behind the chart"):
        numbers = pd.concat({label: pd.DataFrame(result["groups"]).T
                             for label, result in (("Before", before), ("After", after))},
                            names=["Model", "Group"]).reset_index()
        numbers["n"] = numbers["n"].astype(int)
        st.dataframe(numbers.rename(columns={"n": "Applicants", **charts.METRIC_LABELS}).round(3),
                     hide_index=True)
        st.caption("Small groups make noisy numbers: with 112 women, a few different decisions "
                   "move their rates by several points.")

# ------------------------------------------------------------------ cut-off slider
with tab_cutoff:
    controls = st.columns(2)
    slider_model = controls[0].segmented_control(
        "Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, default="with_sensitive",
        required=True, key="slider_model")
    slider_attribute = controls[1].segmented_control(
        "Compare groups by", list(SENSITIVE), format_func=FIELD_LABELS.get,
        default="Property_Area", required=True, key="slider_attribute")
    thresholds = grid["thresholds"]
    cutoff = st.slider("Cut-off: the approval probability needed for a yes", thresholds[0],
                       thresholds[-1], 0.50, 0.01, key="cutoff")
    step = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - cutoff))
    table = grid["models"][slider_model]
    by_group = table["attributes"][slider_attribute]

    cells = st.columns(4)
    cells[0].metric("Accuracy at this cut-off", f"{table['accuracy'][step]:.1%}", border=True)
    cells[1].metric("Applicants approved", f"{table['approval_rate'][step]:.1%}", border=True)
    cells[2].metric("Approval gap at this cut-off", points(by_group["dp_difference"][step]),
                    border=True)
    cells[3].metric("Error-rate gap at this cut-off", points(by_group["eo_difference"][step]),
                    border=True)

    left, right = st.columns([3, 2], gap="large")
    left.altair_chart(charts.threshold_chart(thresholds, table["accuracy"],
                                             by_group["dp_difference"], thresholds[step]),
                      alt="Accuracy and the approval gap at every cut-off")
    right.markdown(f"**Approved at {thresholds[step]:.2f}, by "
                   f"{FIELD_LABELS[slider_attribute].lower()}**")
    right.altair_chart(charts.approval_chart(
        {group: rates["selection_rate"][step] for group, rates in by_group["groups"].items()}),
        alt="Approval rate of each group at the chosen cut-off")
    right.caption("Around 0.50 the credit record decides nearly everything, so the groups look "
                  "alike. At higher cut-offs the smaller fields decide, and the gap opens.")

# ------------------------------------------------------------------ checklist
with tab_list, st.container(border=True):
    st.subheader("Responsible AI checklist")
    for question, answer in CHECKLIST:
        st.markdown(f"**{question}** {answer}")
