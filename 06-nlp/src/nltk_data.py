"""Fetch NLTK data packages (corpora, tokenizers, lexicons) only when they are missing.

NLTK keeps its data outside the pip package, in an `nltk_data` folder. `ensure_nltk()` checks the
folders NLTK already searches and downloads only what is missing, from NLTK's own index. It
never raises: offline, a missing package is reported as False, and the caller decides what to
skip. The deployed app needs none of these packages: TextBlob's sentiment ships with the pip
package itself.
"""

import nltk

# Package id → the resource path NLTK looks for once it is installed.
RESOURCES = {
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    "brown": "corpora/brown",
    "wordnet": "corpora/wordnet",
    "conll2000": "corpora/conll2000",
    "stopwords": "corpora/stopwords",
    "vader_lexicon": "sentiment/vader_lexicon",
}
# What TextBlob's tokenising, tagging, noun phrases and lemmatising need (lessons 1-3).
TEXTBLOB_PACKAGES = ("punkt_tab", "averaged_perceptron_tagger_eng", "brown", "wordnet",
                     "conll2000")


def _installed(package: str) -> bool:
    """True if NLTK can find the package, unzipped or (as wordnet and VADER stay) still zipped."""
    path = RESOURCES.get(package, package)
    for candidate in (path, f"{path}.zip"):
        try:
            nltk.data.find(candidate)
        except LookupError:
            continue
        return True
    return False


def ensure_nltk(*packages: str) -> dict[str, bool]:
    """{package: available} for each package, downloading the missing ones quietly."""
    status = {}
    for package in packages:
        if not _installed(package):
            try:
                nltk.download(package, quiet=True, raise_on_error=False)
            except Exception:  # no network, a proxy, a full disk: report it, don't crash
                pass
        status[package] = _installed(package)
    return status
