"""Turn ingredient lists into model features.

* `MultiHotEncoder` makes one 0/1 column per known ingredient ("multi-hot": a dish can switch on
  many columns at once, unlike one-hot where exactly one is on). Used for Indian Food 101.
* `cuisine_vector` maps canonical names onto the 380 fixed ingredient columns of the lesson's
  cuisine data, and reports which names it could not place.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.ingredients import normalize_ingredient


class MultiHotEncoder(TransformerMixin, BaseEstimator):
    """Lists of canonical ingredient names -> 0/1 matrix, one column per ingredient.

    Ingredients seen in fewer than `min_count` training dishes are left out, and names never
    seen in training are ignored at predict time (they have no column).
    """

    def __init__(self, min_count: int = 1):
        self.min_count = min_count

    def fit(self, X: Iterable[Sequence[str]], y=None):
        counts = Counter(name for names in X for name in set(names))
        self.vocabulary_ = sorted(name for name, n in counts.items() if n >= self.min_count)
        self.index_ = {name: i for i, name in enumerate(self.vocabulary_)}
        return self

    def transform(self, X: Iterable[Sequence[str]]) -> np.ndarray:
        rows = list(X)
        matrix = np.zeros((len(rows), len(self.vocabulary_)), dtype=np.float32)
        for row, names in enumerate(rows):
            for name in names:
                column = self.index_.get(name)
                if column is not None:
                    matrix[row, column] = 1.0
        return matrix

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.vocabulary_, dtype=object)


# The lesson drops these three from the cuisine data: nearly every cuisine uses them.
COMMON_INGREDIENTS = ("rice", "garlic", "ginger")

# Canonical names that have no column of their own in the cuisine data, mapped to the closest
# columns. Spice blends switch on the spices they are made of.
GARAM_MASALA = ["cardamom", "clove", "cinnamon", "cumin", "coriander", "black_pepper"]
CUISINE_EXTRA_COLUMNS = {
    "ghee": ["butter"],
    "bay leaf": ["bay"],
    "green chilli": ["cayenne"],
    "red chilli": ["cayenne"],
    "chilli": ["cayenne"],
    "gram flour": ["chickpea"],
    "chana dal": ["chickpea"],
    "whole wheat flour": ["wheat"],
    "all purpose flour": ["wheat"],
    "semolina": ["wheat"],
    "urad dal": ["lentil"],
    "toor dal": ["lentil"],
    "masoor dal": ["lentil"],
    "coconut milk": ["coconut"],
    "fenugreek leaf": ["fenugreek"],
    "black cardamom": ["cardamom"],
    "black cumin": ["cumin"],
    "chhena": ["cottage_cheese"],
    "khoa": ["milk"],
    "condensed milk": ["milk"],
    "milk powder": ["milk"],
    "bombay duck": ["fish"],
    "dry mango powder": ["mango"],
    "garam masala": GARAM_MASALA,
    "biryani masala": GARAM_MASALA,
    "tandoori masala": [*GARAM_MASALA, "cayenne"],
    "pav bhaji masala": [*GARAM_MASALA, "cayenne"],
    "kala masala": GARAM_MASALA,
    "malvani masala": [*GARAM_MASALA, "cayenne"],
    "panch phoran masala": ["cumin", "fennel", "fenugreek", "mustard"],
    "curry powder": ["turmeric", "cumin", "coriander", "fenugreek", "cayenne"],
    "sambar powder": ["coriander", "cumin", "fenugreek", "cayenne", "black_pepper"],
}


def cuisine_column_index(columns: Iterable[str]) -> dict[str, list[str]]:
    """Canonical name -> cuisine columns with that name ("cilantro" and "coriander" both land
    on coriander, "shrimp" and "prawn" on prawn)."""
    index: dict[str, list[str]] = {}
    for column in columns:
        index.setdefault(normalize_ingredient(column), []).append(column)
    return index


def cuisine_columns_for(canonical: str, index: dict[str, list[str]]) -> list[str]:
    """Columns for one canonical name: exact name, the extra table, then its last or first word
    ("rice vinegar" -> vinegar, "mustard oil" -> mustard)."""
    if canonical in index:
        return index[canonical]
    if canonical in CUISINE_EXTRA_COLUMNS:
        return CUISINE_EXTRA_COLUMNS[canonical]
    words = canonical.split()
    if len(words) > 1:
        for word in (words[-1], words[0]):
            candidate = normalize_ingredient(word)
            if candidate in index:
                return index[candidate]
    return []


def cuisine_vector(ingredients: Iterable[str], columns: Sequence[str]):
    """One row of cuisine features for canonical ingredient names.

    Returns (vector of shape (1, len(columns)) as float32, {name: columns used},
    [names dropped as too common], [names with no column]).
    """
    index = cuisine_column_index(columns)
    position = {column: i for i, column in enumerate(columns)}
    vector = np.zeros((1, len(columns)), dtype=np.float32)
    matched: dict[str, list[str]] = {}
    common: list[str] = []
    unknown: list[str] = []
    for name in ingredients:
        if name in COMMON_INGREDIENTS:
            common.append(name)
            continue
        used = [column for column in cuisine_columns_for(name, index) if column in position]
        if not used:
            unknown.append(name)
            continue
        matched[name] = used
        for column in used:
            vector[0, position[column]] = 1.0
    return vector, matched, common, unknown
