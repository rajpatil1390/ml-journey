"""Reusable code for module 06 (Natural Language Processing): Review Radar.

- data.py:      paths, the rating → sentiment label rule, and the dataset loaders
- text.py:      text cleaning and clause splitting
- hinglish.py:  a small Hinglish → English sentiment lexicon (accha → good, bekar → useless, ...)
- aspects.py:   aspect detection (battery, camera, delivery, price, ...)
- nltk_data.py: download NLTK corpora only when they are missing, without ever raising
- lexicon.py:   word-list baselines (TextBlob, VADER)
- train.py:     TF-IDF + classifiers, cross-validation, saving the model
- radar.py:     the saved model at work: sentiment, top words and per-aspect sentiment

Import from notebooks with:  sys.path.append(".."); from src import ...
Import from app.py with:     from src import ...
"""
