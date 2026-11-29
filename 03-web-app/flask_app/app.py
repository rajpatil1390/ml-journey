"""Fasal Salah, Flask version: the lesson's web-app pattern applied to the crop model.

Same idea as the lesson's UFO app: load the saved model once at start-up, show an HTML form,
and on POST /predict turn the form fields into one row with the training columns, predict, and
render the answer. Two improvements over the lesson: fields are read by name (not by their order
in the form), and every value is checked before it reaches the model.

Runs locally only (the deployed app is the Streamlit app.py). From the repo root:

    pip install -r 03-web-app/flask_app/requirements.txt
    python 03-web-app/flask_app/app.py

then open http://127.0.0.1:5000
"""

import sys
from pathlib import Path

from flask import Flask, render_template, request

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))  # lets `python flask_app/app.py` import the module's src/

from src.crops import EXAMPLE_FIELDS, FEATURES, top_k, validate_inputs  # noqa: E402
from src.model import load_artifacts  # noqa: E402

app = Flask(__name__)

# Loaded once when the server starts; every request reuses the same objects.
model, encoder, card = load_artifacts()
DEFAULTS = {feature.name: feature.default for feature in FEATURES}


def parse_form(form) -> tuple[dict[str, float], list[str]]:
    """Read every feature from the submitted form by name; collect readable errors."""
    values, errors = {}, []
    for feature in FEATURES:
        raw = form.get(feature.name, "").strip()
        try:
            values[feature.name] = float(raw)
        except ValueError:
            errors.append(f"{feature.label}: please enter a number.")
    # Range-check what did parse (defaults stand in for the rest, so they add no errors).
    errors += validate_inputs({**DEFAULTS, **values})
    return values, errors


def render(values: dict, results: list | None = None, errors: list | None = None, status: int = 200):
    """Render the page; numbers are shown without a trailing .0 (80 rather than 80.0)."""
    shown = {name: f"{value:g}" if isinstance(value, float) else value for name, value in values.items()}
    page = render_template(
        "index.html",
        features=FEATURES,
        values=shown,
        examples=EXAMPLE_FIELDS,
        results=results,
        errors=errors or [],
        card=card,
    )
    return page, status


@app.route("/")
def home():
    """The empty form, optionally pre-filled with an example field (?example=<name>)."""
    values = EXAMPLE_FIELDS.get(request.args.get("example", ""), DEFAULTS)
    return render(values)


@app.route("/predict", methods=["POST"])
def predict():
    values, errors = parse_form(request.form)
    if errors:
        # Show the form again with what the user typed, so they can fix it.
        return render({**DEFAULTS, **values, **request.form.to_dict()}, errors=errors, status=400)
    return render(values, results=top_k(model, encoder, values, k=3))


if __name__ == "__main__":
    # debug=True reloads on code changes and shows tracebacks: local development only.
    app.run(debug=True)
