"""A small Hinglish → English sentiment lexicon.

Hinglish (Hindi written in Latin letters, mixed with English) has no fixed spelling: "accha",
"achha" and "acha" are the same word. The training reviews are almost all English, so the model
has barely seen these words. `normalise()` maps the common sentiment words, intensifiers and
negations to the English words the model knows, and moves a Hindi negation in front of the word
it negates ("accha nahi hai" → "not good").

It works on text that already went through `src.text.clean_text` (lower case, words separated by
spaces). The lexicon is deliberately small: words outside it are left unchanged.
"""

NEGATION = "not"

# English word → its Hinglish spellings (Latin and Devanagari, after clean_text).
WORDS: dict[str, tuple[str, ...]] = {
    # sentiment words
    # ("ache" is left out on purpose: it is also English, as in "ear ache")
    "good": ("accha", "achha", "acha", "achcha", "achchha", "acchha", "acchi", "achhi", "achi",
             "acche", "achhe", "अच्छा", "अच्छी", "अच्छे"),
    "awesome": ("mast", "mstt", "मस्त"),
    "excellent": ("zabardast", "jabardast", "zabardust", "zabrdast", "jabrdast", "behtareen",
                  "behtarin", "जबरदस्त", "बेहतरीन"),
    "great": ("badhiya", "badiya", "badhia", "badia", "bdiya", "बढिया"),
    "happy": ("khush", "खुश"),
    "okay": ("theek", "thik", "theekh", "ठीक"),
    "useless": ("bekar", "bekaar", "bekkar", "बेकार"),
    "rubbish": ("bakwas", "bakwaas", "bakvas", "bakwass", "बकवास"),
    "terrible": ("ghatiya", "ghatia", "ghaatiya", "ghatiyaa", "ghtiya", "घटिया"),
    "bad": ("kharab", "kharaab", "khrab", "kharabh", "bura", "buri", "खराब", "बुरा"),
    "waste": ("faltu", "faaltu", "फालतू"),
    "fraud": ("dhokha", "dhoka", "धोखा"),
    "expensive": ("mehenga", "mehnga", "mahanga", "महंगा"),
    # intensifiers
    "very": ("bahut", "bahot", "bohot", "bohat", "bhut", "bht", "ekdum", "ekdam", "बहुत", "एकदम"),
    "totally": ("bilkul", "बिल्कुल", "बिलकुल"),
    "quite": ("kaafi", "kafi", "काफी"),
    # aspect words, so "daam" (price) and Devanagari spellings reach their aspect
    "price": ("daam", "keemat", "kimat", "दाम", "कीमत"),
    "battery": ("बैटरी",),
    "camera": ("कैमरा",),
    "delivery": ("डिलीवरी",),
    "quality": ("क्वालिटी",),
    # glue words
    "also": ("bhi", "भी"),
    "this": ("yeh", "ye", "यह", "ये"),
    "and": ("aur", "और"),
    "but": ("lekin", "magar", "लेकिन", "मगर"),  # not "par": it also means "on"
}

# Multi-word expressions, matched before single words.
PHRASES: dict[str, tuple[str, ...]] = {
    "value for money": ("paisa vasool", "paisa wasool", "paise vasool", "paise wasool",
                        "paisa vasul", "paisa wasul", "पैसा वसूल"),
    "waste of money": ("paisa barbad", "paisa barbaad", "paise barbad", "paise barbaad",
                       "पैसा बर्बाद"),
    "average": ("theek thaak", "thik thak", "theek thak", "thik thaak", "ठीक ठाक"),
    "do not buy": ("mat lena", "mat lo", "mat kharido", "mat kharidna", "mat lijiye", "मत लेना"),
    "not working": ("kaam nahi karta", "kaam nahi karti", "kaam nahi kar raha", "kaam nhi karta",
                    "kaam nahi kar rha", "काम नहीं करता"),
    "wonderful": ("kya baat hai", "kya baat", "क्या बात है"),
    "liked it": ("pasand aaya", "pasand aya", "pasand aayi", "पसंद आया"),
    "did not like it": ("pasand nahi aaya", "pasand nahi aya", "pasand nhi aaya",
                        "pasand nahi aayi", "पसंद नहीं आया"),
}

# Hindi negations. Hindi puts them after the word they negate: "accha nahi" = "not good".
NEGATIONS = ("nahi", "nahin", "nhi", "nahee", "nai hai", "नहीं", "नही")
# Verbs "is / was / are" carry no sentiment; dropping them lets a negation reach its word.
FILLERS = ("hai", "hain", "h", "tha", "thi", "है", "हैं", "था", "थी")

# Words a trailing Hindi negation flips ("bahut accha nahi" → "not very good").
NEGATABLE = {"good", "awesome", "excellent", "great", "happy", "okay", "useless", "rubbish",
             "terrible", "bad", "waste", "value for money", "worth"}
_NEG_MARK = "\x00neg"  # placeholder for a Hindi negation until we know where "not" goes


def _index(table: dict[str, tuple[str, ...]]) -> dict[tuple[str, ...], str]:
    return {tuple(variant.split()): english for english, variants in table.items()
            for variant in variants}


_SINGLE = {variant[0]: english for variant, english in _index(WORDS).items()}
_MULTI = sorted(
    [*_index(PHRASES).items(), *((tuple(n.split()), _NEG_MARK) for n in NEGATIONS if " " in n)],
    key=lambda item: -len(item[0]),
)
_NEGATION_WORDS = {n for n in NEGATIONS if " " not in n}
_FILLERS = set(FILLERS)


def normalise_with_hits(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Normalised text, plus the (Hinglish, English) pairs that were replaced, in order."""
    tokens = text.split()
    out: list[str] = []
    hits: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        phrase = next(((words, english) for words, english in _MULTI
                       if tuple(tokens[i:i + len(words)]) == words), None)
        if phrase:
            words, english = phrase
            out.append(english)
            hits.append((" ".join(words), NEGATION if english == _NEG_MARK else english))
            i += len(words)
            continue
        token = tokens[i]
        if token in _NEGATION_WORDS:
            out.append(_NEG_MARK)
            hits.append((token, NEGATION))
        elif token in _FILLERS:
            pass
        elif token in _SINGLE:
            out.append(_SINGLE[token])
            hits.append((token, _SINGLE[token]))
        else:
            out.append(token)
        i += 1
    return " ".join(_place_negations(out)), hits


def normalise(text: str) -> str:
    """Hinglish sentiment words → English; see the module docstring."""
    return normalise_with_hits(text)[0]


def _place_negations(tokens: list[str]) -> list[str]:
    """Turn each Hindi negation into "not", moved before the word it negates.

    "good not" → "not good"; "very good not" → "not very good". A negation with no negatable
    word just before it stays where it is.
    """
    out: list[str] = []
    for token in tokens:
        if token != _NEG_MARK:
            out.append(token)
            continue
        if out and out[-1] in NEGATABLE:
            start = len(out) - 1
            while start > 0 and out[start - 1] in {"very", "totally", "quite"}:
                start -= 1
            out.insert(start, NEGATION)
        else:
            out.append(NEGATION)
    return out
