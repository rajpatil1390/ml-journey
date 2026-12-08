"""Headless tests for the Streamlit app (app.py) with Streamlit's AppTest. Run from the repo root:

    python 09-real-world/tests/test_app.py

Every test runs with remote connections blocked and with pandas.read_csv disabled, so together
they also prove that the app needs no network and no CSV.
"""

import socket
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

MODULE_DIR = Path(__file__).resolve().parents[1]
# `streamlit run` puts the script's folder on sys.path so `from src import ...` works; do the same.
sys.path.insert(0, str(MODULE_DIR))

_connect = socket.socket.connect


def _refuse_remote(sock, address, *args, **kwargs):
    """Loopback stays allowed: on Windows, asyncio's event loop talks to itself over 127.0.0.1."""
    host = address[0] if isinstance(address, tuple) else address
    if host in ("127.0.0.1", "::1", "localhost"):
        return _connect(sock, address, *args, **kwargs)
    raise OSError(f"network disabled for this test: {address}")


def _refuse_csv(*args, **kwargs):
    raise AssertionError("the app must not read a CSV")


socket.socket.connect = _refuse_remote
pd.read_csv = _refuse_csv


def check(at: AppTest) -> AppTest:
    assert not at.exception, [exception.message for exception in at.exception]
    return at


def run_app() -> AppTest:
    return check(AppTest.from_file(str(MODULE_DIR / "app.py"), default_timeout=120).run())


def submit(at: AppTest) -> AppTest:
    return check(at.button[0].click().run())


def metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def number(text: str) -> float:
    """'34.6 pts' -> 34.6 and '81%' -> 81."""
    return float(text.split()[0].rstrip("%"))


def test_default_view():
    at = run_app()
    assert at.title[0].value.startswith("⚖️ Nyay Lens")
    assert not [w for w in at.warning if "scikit-learn" in w.value]  # versions match
    assert len(at.tabs) == 4
    assert metrics(at)["Model's decision"] == "Approve"
    assert "Gender" not in [box.label for box in at.selectbox]  # model B never asks


def test_bad_credit_is_rejected_with_a_way_forward():
    at = run_app()
    at.selectbox(key="credit").set_value("Bad")
    submit(at)
    assert metrics(at)["Model's decision"] == "Reject"
    assert any("good credit record" in text.value for text in at.markdown)


def test_strict_cutoff_suggests_concrete_changes():
    at = run_app()
    at.selectbox(key="dependents").set_value("1")
    at.selectbox(key="education").set_value("Not Graduate")
    at.number_input(key="income").set_value(3000)
    at.number_input(key="loan").set_value(200)
    at.button_group(key="check_policy").set_value("strict")
    submit(at)
    assert metrics(at)["Model's decision"] == "Reject"
    assert any("raise the **co-applicant income**" in text.value for text in at.markdown)


def test_model_a_asks_for_the_sensitive_fields_and_they_matter():
    at = run_app()
    at.button_group(key="check_model").set_value("with_sensitive")
    check(at.run())
    assert at.selectbox(key="applicant_Property_Area").value == "Rural"
    rural = number(metrics(at)["Approval probability"])
    at.selectbox(key="applicant_Property_Area").set_value("Semiurban")
    submit(at)
    assert number(metrics(at)["Approval probability"]) > rural


def test_audit_shows_a_smaller_gap_after_mitigation():
    at = run_app()
    gap = next(metric for metric in at.metric if metric.label == "Approval gap")
    assert gap.delta.startswith("-")
    for attribute in ("Gender", "Married"):
        at.button_group(key="audit_attribute").set_value(attribute)
        check(at.run())
    at.button_group(key="audit_policy").set_value("standard")
    at.selectbox(key="audit_method").set_value("without_sensitive")
    check(at.run())


def test_slider_reads_the_grid():
    at = run_app()
    low = number(metrics(at)["Approval gap at this cut-off"])
    at.slider(key="cutoff").set_value(0.70)
    check(at.run())
    assert number(metrics(at)["Approval gap at this cut-off"]) > low
    at.slider(key="cutoff").set_value(0.90)
    check(at.run())


def test_checklist_says_it_is_not_for_real_loans():
    at = run_app()
    assert any("learning project" in text.value for text in at.markdown)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} AppTest tests passed")
