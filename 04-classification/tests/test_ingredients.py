"""Tests for ingredient normalisation (src/ingredients.py) and the cuisine feature mapping.

Plain functions with asserts, no Streamlit. Run from the repo root:

    python 04-classification/tests/test_ingredients.py

The test functions also run under pytest, if you have it.
"""

import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.features import cuisine_vector  # noqa: E402
from src.ingredients import (  # noqa: E402
    display_name,
    normalize_ingredient,
    normalize_list,
    singular,
    split_ingredients,
)


def test_hindi_names_map_to_english():
    pairs = {
        "dahi": "yogurt", "jeera": "cumin", "haldi": "turmeric", "adrak": "ginger",
        "lehsun": "garlic", "pyaz": "onion", "aloo": "potato", "palak": "spinach",
        "besan": "gram flour", "maida": "all purpose flour", "atta": "whole wheat flour",
        "hing": "asafoetida", "kasuri methi": "fenugreek leaf", "murgh": "chicken",
    }
    for hindi, english in pairs.items():
        assert normalize_ingredient(hindi) == english, hindi


def test_devanagari_names_map_to_english():
    assert normalize_ingredient("दही") == "yogurt"
    assert normalize_ingredient("जीरा") == "cumin"
    assert normalize_ingredient("प्याज़") == "onion"
    assert normalize_ingredient("गुड़") == "jaggery"


def test_english_variants_merge():
    for name in ["Curd", "yoghurt", "Greek yogurt", "YOGURT"]:
        assert normalize_ingredient(name) == "yogurt", name
    for name in ["green chillies", "Green chilies", "green chili", "hari mirch"]:
        assert normalize_ingredient(name) == "green chilli", name


def test_plurals_become_singular():
    assert singular("tomatoes") == "tomato"
    assert singular("berries") == "berry"
    assert singular("leaves") == "leaf"
    assert singular("molasses") == "molasses"
    assert normalize_ingredient("curry leaves") == "curry leaf"
    assert normalize_ingredient("cashews") == "cashew"


def test_descriptions_and_forms_are_dropped_but_not_compounds():
    assert normalize_ingredient("2 chopped tomatoes") == "tomato"
    assert normalize_ingredient("a pinch of hing") == "asafoetida"
    assert normalize_ingredient("jeera powder") == "cumin"
    assert normalize_ingredient("baking powder") == "baking powder"
    assert normalize_ingredient("milk powder") == "milk powder"
    assert normalize_ingredient("orange juice") == "orange juice"


def test_free_text_is_split_and_deduplicated():
    assert split_ingredients("dahi, jeera and haldi; adrak aur pyaz") == [
        "dahi", "jeera", "haldi", "adrak", "pyaz",
    ]
    assert normalize_list(["Dahi, curd", "jeera", "water", ""]) == ["yogurt", "cumin"]


def test_display_name_shows_the_hindi_name():
    assert display_name("cumin") == "cumin (jeera · जीरा)"
    assert display_name("soy sauce") == "soy sauce"


def test_cuisine_vector_reports_common_and_unknown_names():
    columns = ["butter", "cayenne", "coriander", "cilantro", "soy_sauce", "cumin"]
    names = ["ghee", "green chilli", "coriander", "garlic", "sugar", "soy sauce"]
    vector, matched, common, unknown = cuisine_vector(names, columns)
    assert vector.tolist() == [[1, 1, 1, 1, 1, 0]]
    assert matched["coriander"] == ["coriander", "cilantro"]
    assert common == ["garlic"]
    assert unknown == ["sugar"]


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} ingredient tests passed")
