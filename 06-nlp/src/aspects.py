"""Aspect detection: which parts of a product or order a review talks about.

Eight aspects, each found by a hand-picked list of words and phrases. Detection runs on
prepared text (`src.text.prepare`), so Hinglish such as "daam" (price) or "paisa vasool" (value for
money) is found too. `aspect_mentions()` splits a review into clauses first, so "camera is great
but the battery drains fast" gives the camera and the battery separate clauses; `src.radar` then
scores each clause with the sentiment model.
"""

from dataclasses import dataclass

from src.text import prepare, split_clauses


@dataclass(frozen=True)
class Aspect:
    key: str
    label: str
    icon: str
    terms: tuple[str, ...]  # words and phrases, as they appear in prepared text


ASPECTS: tuple[Aspect, ...] = (
    Aspect("battery", "Battery", "🔋", (
        "battery", "batteries", "battery life", "battery backup", "backup", "charge", "charges",
        "charging", "charged", "charger", "mah", "drain", "drains", "draining",
    )),
    Aspect("camera", "Camera", "📷", (
        "camera", "cameras", "camera quality", "photo", "photos", "pic", "pics", "pictures",
        "selfie", "selfies", "lens",
    )),
    Aspect("display", "Display", "🖥️", (
        "display", "display quality", "screen", "screens", "screen quality", "brightness",
        "resolution", "amoled", "lcd", "picture quality",
    )),
    Aspect("delivery", "Delivery", "🚚", (
        "delivery", "delivered", "deliver", "delivery boy", "courier", "shipping", "shipped",
        "dispatch", "dispatched", "arrived",
    )),
    Aspect("packaging", "Packaging", "📦", (
        "packaging", "packing", "package", "packed", "box", "wrapping", "wrapped", "sealed",
    )),
    Aspect("price", "Price / value", "💰", (
        "price", "prices", "priced", "value", "value for money", "money", "cost", "costly",
        "expensive", "cheap", "cheaper", "affordable", "budget", "worth", "rupees",
    )),
    Aspect("quality", "Quality", "🛠️", (
        "quality", "build", "built", "build quality", "product quality", "cheap quality",
        "material", "durable", "durability", "sturdy", "flimsy", "finishing",
    )),
    Aspect("service", "Service", "🧑‍🔧", (
        "service", "services", "customer care", "customer service", "customer support",
        "warranty", "guarantee", "return", "returned", "replacement", "replace", "replaced",
        "refund", "installation", "install", "installed", "technician", "engineer", "demo",
    )),
)
ASPECTS_BY_KEY = {aspect.key: aspect for aspect in ASPECTS}

# Longest terms first, so "picture quality" (display) wins over "quality" (quality) and
# "value for money" is one price mention, not two.
_TERMS = sorted(
    ((tuple(term.split()), aspect.key) for aspect in ASPECTS for term in aspect.terms),
    key=lambda item: -len(item[0]),
)


@dataclass(frozen=True)
class AspectMention:
    aspect: str  # key in ASPECTS_BY_KEY
    term: str  # the word or phrase that was found
    clause: str  # the clause as written
    prepared: str  # the clause as the model sees it


def find_terms(prepared_text: str) -> list[tuple[str, str]]:
    """(aspect key, term) for every aspect term in prepared text, in reading order.

    Each word belongs to at most one term: a matched phrase consumes its words.
    """
    tokens = prepared_text.split()
    found = []
    i = 0
    while i < len(tokens):
        match = next(((words, key) for words, key in _TERMS
                      if tuple(tokens[i:i + len(words)]) == words), None)
        if match:
            words, key = match
            found.append((key, " ".join(words)))
            i += len(words)
        else:
            i += 1
    return found


def find_aspects(prepared_text: str) -> list[str]:
    """The aspect keys mentioned in prepared text, each once, in order of first mention."""
    return list(dict.fromkeys(key for key, _ in find_terms(prepared_text)))


def aspect_mentions(text: str, hinglish: bool = True) -> list[AspectMention]:
    """One mention per (clause, aspect) pair of a raw review, in reading order."""
    mentions = []
    for clause in split_clauses(text):
        prepared = prepare(clause, hinglish)
        terms: dict[str, str] = {}
        for key, term in find_terms(prepared):
            terms.setdefault(key, term)
        mentions.extend(AspectMention(key, term, clause, prepared) for key, term in terms.items())
    return mentions
