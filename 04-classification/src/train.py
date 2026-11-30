"""Retrain every model from the command line. The notebooks run the same steps, with
explanations and plots; this script is the quick way to rebuild models/ after a change.

Run from the module folder, with the virtual environment active:

    cd 04-classification
    python -m src.train            # both tracks
    python -m src.train cuisine    # lesson track only: models/cuisine_model.onnx
    python -m src.train indian     # India track only: veg_model.joblib, region_model.joblib,
                                   #   and indian_card.json in models/

The India track needs data/indian_food.csv, downloaded from Kaggle (see the README).
"""

import argparse

import pandas as pd

from src import cuisine, indian


def train_cuisine() -> dict:
    X, y = cuisine.clean_cuisines(cuisine.load_cuisines())
    lesson_table, _, _ = cuisine.lesson_protocol(X, y)
    leak_free_table, _, _ = cuisine.leak_free_protocol(X, y)
    best = str(leak_free_table.iloc[0]["Model"])
    model = cuisine.fit_final(best, X, y)
    cuisine.export_onnx(model, X.shape[1])
    check = cuisine.verify_onnx(model, X)
    card = cuisine.make_card(best, X, y, lesson_table, leak_free_table, check)
    cuisine.save_card(card)
    print("Lesson protocol (SMOTE before split):\n", lesson_table.round(3).to_string(index=False))
    print("Leak-free protocol (SMOTE on train only):\n", leak_free_table.round(3).to_string(index=False))
    print(f"Exported {best} to {cuisine.ONNX_PATH.name}: {check}")
    return card


def train_indian() -> dict:
    df = indian.prepare(indian.load_indian_food())
    X_veg, y_veg = indian.veg_data(df)
    X_region, y_region = indian.region_data(df)
    veg_table = indian.cv_compare(indian.veg_candidates(), X_veg, y_veg)
    region_table = indian.cv_compare(indian.region_candidates(), X_region, y_region)
    region_best = indian.region_candidates()[indian.best_model_name(region_table)]
    oof = indian.out_of_fold_predictions(region_best, X_region, y_region)
    report = indian.per_class_f1(y_region, oof, indian.REGIONS)
    card = indian.fit_and_save(df, veg_table, region_table, report)
    print("Veg / non-veg:\n", veg_table.round(3).to_string(index=False))
    print("Region:\n", region_table.round(3).to_string(index=False))
    print("Out-of-fold F1 per region:\n", report.round(3).to_string())
    print(f"Saved {card['veg']['model']} (veg) and {card['region']['model']} (region).")
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("track", nargs="?", choices=["cuisine", "indian", "all"], default="all")
    args = parser.parse_args()
    pd.set_option("display.width", 120)
    if args.track in ("cuisine", "all"):
        train_cuisine()
    if args.track in ("indian", "all"):
        train_indian()
