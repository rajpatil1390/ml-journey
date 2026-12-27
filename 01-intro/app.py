"""Streamlit page for module 01 (Introduction to ML): the ideas of the four lessons.

This module has no model and no deployed app. The projects start with module 02.

    streamlit run 01-intro/app.py
"""

import streamlit as st

LESSONS = {
    "Introduction to machine learning": "Instead of writing the rules, we give examples and the computer finds the rules.",
    "History of machine learning": "Many of the methods are decades old; more data and faster computers made them useful.",
    "Fairness and machine learning": "A model can repeat the unfairness in its data, so check its results per group.",
    "Techniques of machine learning": "Question, data, features, training, evaluation, tuning, prediction.",
}

st.set_page_config(page_title="Introduction to ML", page_icon="🧭", layout="centered")
st.title("🧭 Introduction to ML")
st.caption("ML Journey · Module 01: notes on the four introduction lessons")

for lesson, idea in LESSONS.items():
    st.subheader(lesson)
    st.write(idea)
