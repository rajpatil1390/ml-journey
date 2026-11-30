"""Lesson track: the cuisine data, the lesson's six classifiers, SMOTE, and ONNX export.

Used by notebooks/01_cuisine_classifiers.ipynb and src/train.py. The app only needs
`load_cuisine_card` (it runs the exported ONNX model with onnxruntime).
"""

import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.features import COMMON_INGREDIENTS

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_DIR / "data"
MODELS_DIR = MODULE_DIR / "models"
CUISINES_CSV = DATA_DIR / "cuisines.csv"
LESSON_CLEANED_CSV = DATA_DIR / "cleaned_cuisines.csv"
ONNX_PATH = MODELS_DIR / "cuisine_model.onnx"
CARD_PATH = MODELS_DIR / "cuisine_card.json"

CUISINES = ["chinese", "indian", "japanese", "korean", "thai"]
RANDOM_STATE = 42
TEST_SIZE = 0.3  # as in the lesson
ONNX_INPUT = "float_input"


def load_cuisines(path: Path = CUISINES_CSV) -> pd.DataFrame:
    """The raw lesson data: one row per recipe, a `cuisine` label and 0/1 ingredient columns."""
    return pd.read_csv(path)


def clean_cuisines(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Lesson 1 cleaning: drop the old index column and the three ingredients every cuisine
    uses (rice, garlic, ginger). Returns (features, labels)."""
    X = df.drop(columns=["Unnamed: 0", "cuisine", *COMMON_INGREDIENTS])
    return X, df["cuisine"]


def balance(X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE):
    """SMOTE: create synthetic recipes for the smaller cuisines until every class has as many
    rows as the biggest one. Each new row interpolates between a real recipe and one of its
    nearest neighbours of the same cuisine."""
    from imblearn.over_sampling import SMOTE  # training-time only

    return SMOTE(random_state=random_state).fit_resample(X, y)


def lesson_classifiers(random_state: int = RANDOM_STATE) -> dict:
    """The six classifiers from lessons 2 and 3, with the lesson's settings.

    The lesson's `LogisticRegression(multi_class='ovr', solver='liblinear')` no longer runs:
    scikit-learn removed `multi_class`. `OneVsRestClassifier` gives the same one-vs-rest scheme.
    The lesson's "Linear SVC" is `SVC(kernel='linear')`, and its KNN is `KNeighborsClassifier(C)`
    with C = 10, so k = 10. The RBF SVC gets `probability=True` so that it can report
    probabilities too.
    """
    C = 10
    return {
        "Logistic Regression": OneVsRestClassifier(LogisticRegression(solver="liblinear")),
        "Linear SVC": SVC(kernel="linear", C=C, probability=True, random_state=0),
        "KNN (k=10)": KNeighborsClassifier(n_neighbors=C),
        "SVC (RBF)": SVC(probability=True, random_state=0),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=random_state),
    }


@contextmanager
def lesson_svc_warnings_silenced():
    """scikit-learn 1.9 deprecated `SVC(probability=True)` (removal planned for 1.11) in favour
    of `CalibratedClassifierCV(SVC(), ensemble=False)`. We keep the lesson's setting and hide
    only that one FutureWarning, so the outputs stay readable."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The `probability` parameter",
                                category=FutureWarning)
        yield


def split(X, y, random_state: int = RANDOM_STATE):
    """Stratified 70/30 split: both parts keep the same mix of cuisines."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=random_state)


def evaluate(models: dict, X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, dict]:
    """Fit every model, score it on the test set. Returns (results table, {name: predictions})."""
    rows, predictions = [], {}
    for name, model in models.items():
        start = time.perf_counter()
        with lesson_svc_warnings_silenced():
            model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        per_class = f1_score(y_test, y_pred, average=None, labels=CUISINES)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Macro F1": f1_score(y_test, y_pred, average="macro"),
                "Indian F1": per_class[CUISINES.index("indian")],
                "Fit seconds": seconds,
            }
        )
    table = pd.DataFrame(rows).sort_values("Macro F1", ascending=False, ignore_index=True)
    return table, predictions


def lesson_protocol(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict, tuple]:
    """As in the lesson: SMOTE on all rows first, then split. Synthetic rows built from test
    recipes end up in training (and the other way round), so the test score is optimistic."""
    X_bal, y_bal = balance(X, y)
    X_train, X_test, y_train, y_test = split(X_bal, y_bal)
    table, predictions = evaluate(lesson_classifiers(), X_train, y_train, X_test, y_test)
    return table, predictions, (X_test, y_test)


def leak_free_protocol(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict, tuple]:
    """Split the real recipes first, SMOTE the training part only, test on untouched real rows."""
    X_train, X_test, y_train, y_test = split(X, y)
    X_bal, y_bal = balance(X_train, y_train)
    table, predictions = evaluate(lesson_classifiers(), X_bal, y_bal, X_test, y_test)
    return table, predictions, (X_test, y_test)


def fit_final(name: str, X: pd.DataFrame, y: pd.Series):
    """Refit the chosen classifier on all real recipes, balanced with SMOTE."""
    model = lesson_classifiers()[name]
    X_bal, y_bal = balance(X, y)
    # numpy input, so the fitted model (and its ONNX copy) does not expect column names.
    with lesson_svc_warnings_silenced():
        model.fit(X_bal.to_numpy(dtype=np.float32), np.asarray(y_bal))
    return model


def export_onnx(model, n_features: int, path: Path = ONNX_PATH) -> Path:
    """Convert a fitted scikit-learn classifier to ONNX (lesson 4).

    `zipmap=False` returns probabilities as a plain matrix instead of a list of dicts. Unlike
    the lesson we keep the class names in the file (no `nocl`), so the label output is the
    cuisine name.
    """
    import onnx
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [(ONNX_INPUT, FloatTensorType([None, n_features]))]
    onx = convert_sklearn(model, initial_types=initial_type, options={id(model): {"zipmap": False}})
    onnx.checker.check_model(onx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(onx.SerializeToString())
    return path


def onnx_session(path: Path = ONNX_PATH):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def onnx_predict(session, X) -> tuple[np.ndarray, np.ndarray]:
    """(labels, probabilities) from the ONNX model; probability columns follow `CUISINES`."""
    labels, probabilities = session.run(None, {ONNX_INPUT: np.asarray(X, dtype=np.float32)})
    return np.asarray(labels), np.asarray(probabilities)


def verify_onnx(model, X, path: Path = ONNX_PATH) -> dict:
    """Compare ONNX and scikit-learn on the same rows: labels and probabilities."""
    X32 = np.asarray(X, dtype=np.float32)
    labels, probabilities = onnx_predict(onnx_session(path), X32)
    sk_labels = model.predict(X32)
    sk_probabilities = model.predict_proba(X32)
    return {
        "rows": int(len(X32)),
        "label_agreement": float(np.mean(labels == sk_labels)),
        "max_probability_difference": float(np.max(np.abs(probabilities - sk_probabilities))),
        "file_mb": round(path.stat().st_size / 1e6, 2),
    }


def make_card(name: str, X: pd.DataFrame, y: pd.Series, lesson_table: pd.DataFrame,
              leak_free_table: pd.DataFrame, onnx_check: dict) -> dict:
    """Everything the app and the README need to know about the exported model."""
    import onnxruntime
    import skl2onnx
    import sklearn

    def records(table: pd.DataFrame) -> list[dict]:
        return table.round(4).to_dict(orient="records")

    return {
        "model": name,
        "chosen_by": "macro F1 on real test recipes, SMOTE on the training split only",
        "sklearn_version": sklearn.__version__,
        "skl2onnx_version": skl2onnx.__version__,
        "onnxruntime_version": onnxruntime.__version__,
        "onnx_input": ONNX_INPUT,
        "classes": CUISINES,
        "features": list(X.columns),
        "dropped_common_ingredients": list(COMMON_INGREDIENTS),
        "rows": int(len(X)),
        "rows_per_cuisine": {k: int(v) for k, v in y.value_counts().sort_index().items()},
        "test_size": TEST_SIZE,
        "lesson_protocol": records(lesson_table),
        "leak_free_protocol": records(leak_free_table),
        "onnx_check": onnx_check,
        "note": "Test scores come from models fitted on the 70% training split; the exported "
        "model was then refitted on all recipes (balanced with SMOTE).",
    }


def save_card(card: dict, path: Path = CARD_PATH) -> None:
    path.write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_cuisine_card(path: Path = CARD_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
