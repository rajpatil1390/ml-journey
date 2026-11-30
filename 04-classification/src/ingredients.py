"""Ingredient-name normalisation shared by the notebooks, the training script and app.py.

Recipes and people name the same ingredient in many ways: "Curd", "dahi", "दही", "yoghurt" and
"Greek yogurt" are all yogurt to our models. `normalize_ingredient` maps a name to one canonical
English name (lower case, singular), so the lesson's cuisine data, Indian Food 101 and the app's
free-text box all share one vocabulary.

The steps, in order:

1. Unicode NFC, lower case, digits and punctuation removed (Devanagari letters are kept).
2. Spelling fixes word by word ("chili" -> "chilli", "daal" -> "dal", "yoghurt" -> "yogurt").
3. The last word made singular ("green chillies" -> "green chilli", "curry leaves" -> "curry leaf").
4. A synonym table maps Hindi/regional and English variants to one canonical name.
5. If that fails: drop descriptive words ("fresh", "chopped", "a pinch of") and look up again.
6. If that fails: drop a trailing form word ("powder", "paste", "seed") when the rest is known.
"""

import re
import unicodedata
from collections.abc import Iterable

# --- 2. spelling variants, fixed word by word ------------------------------------------------
SPELLING = {
    "chili": "chilli",
    "chilly": "chilli",
    "chile": "chilli",
    "chilies": "chillies",
    "chillis": "chillies",
    "daal": "dal",
    "dhal": "dal",
    "yoghurt": "yogurt",
    "yoghourt": "yogurt",
    "elachi": "elaichi",
    "ilaichi": "elaichi",
    "power": "powder",  # Indian Food 101 lists "fried milk power"
}

# --- 3. singular forms -----------------------------------------------------------------------
IRREGULAR_PLURALS = {
    "chillies": "chilli",
    "leaves": "leaf",
    "halves": "half",
    "loaves": "loaf",
    "potatoes": "potato",
    "tomatoes": "tomato",
    "mangoes": "mango",
}
# Words that end in "s" but are not plurals.
NOT_PLURAL = {
    "asparagus", "brussels", "citrus", "couscous", "cress", "hummus", "khus", "molasses",
    "swiss", "watercress", "lotus", "hibiscus", "masoor", "chess", "glass",
}

# --- 4. synonyms: canonical name -> the variants that mean it ---------------------------------
# Transliterated Hindi first, then regional names and English variants.
CANONICAL_VARIANTS: dict[str, list[str]] = {
    "yogurt": ["dahi", "curd", "greek yogurt", "hung curd", "plain yogurt", "doi", "thayir",
               "दही"],
    "cumin": ["jeera", "zeera", "jira", "cumin seed", "cumin powder", "safed jeera", "जीरा"],
    "black cumin": ["kala jeera", "shahi jeera"],
    "turmeric": ["haldi", "turmeric powder", "manjal", "हल्दी"],
    "ginger": ["adrak", "ginger paste", "ginger powder", "saunth", "sonth", "dry ginger", "inji",
               "अदरक"],
    "garlic": ["lehsun", "lahsun", "lasun", "garlic paste", "garlic powder", "garlic clove",
               "poondu", "लहसुन"],
    "onion": ["pyaz", "pyaaz", "pyaj", "kanda", "red onion", "pearl onion", "white onion",
              "प्याज", "प्याज़"],
    "scallion": ["spring onion", "green onion", "hara pyaz"],
    "tomato": ["tamatar", "tomato paste", "tomato puree", "टमाटर"],
    "tomato sauce": ["ketchup", "tomato ketchup"],
    "potato": ["aloo", "alu", "batata", "mashed potato", "boiled potato", "baby potato", "आलू"],
    "sweet potato": ["shakarkandi", "shakarkand"],
    "cauliflower": ["gobi", "gobhi", "phool gobi", "phool gobhi", "गोभी"],
    "cabbage": ["patta gobi", "patta gobhi", "band gobhi"],
    "spinach": ["palak", "पालक"],
    "fenugreek": ["methi", "methi seed", "fenugreek seed", "methi dana", "मेथी"],
    "fenugreek leaf": ["methi leaf", "kasuri methi", "dried fenugreek leaf"],
    "coriander": ["dhania", "dhaniya", "coriander leaf", "coriander powder", "coriander seed",
                  "cilantro", "hara dhania", "kothamalli", "धनिया"],
    "asafoetida": ["hing", "heeng", "perungayam", "हींग"],
    "cardamom": ["elaichi", "green cardamom", "cardamom pod", "cardamom powder", "choti elaichi",
                 "इलायची"],
    "black cardamom": ["badi elaichi", "kali elaichi"],
    "clove": ["laung", "lavang", "loung", "लौंग"],
    "cinnamon": ["dalchini", "dalcheeni", "cinnamon stick", "दालचीनी"],
    "bay leaf": ["tej patta", "tejpatta", "tej pata", "तेज पत्ता"],
    "curry leaf": ["kadi patta", "kadhi patta", "curry patta", "kari patta", "kariveppilai"],
    "tamarind": ["imli", "tamarind paste", "puli", "इमली"],
    "coconut": ["nariyal", "dry coconut", "coconut flake", "copra", "thengai", "नारियल"],
    "coconut milk": ["canned coconut milk", "nariyal doodh"],
    "coconut oil": ["nariyal tel"],
    "mustard": ["rai", "sarson", "mustard seed", "yellow mustard", "black mustard seed", "kadugu",
                "सरसों"],
    "mustard oil": ["sarson ka tel", "sarson tel"],
    "mustard green": ["sarson ka saag", "sarson saag"],
    "butter": ["makhan", "makkhan", "white butter", "मक्खन"],
    "ghee": ["clarified butter", "desi ghee", "घी"],
    "milk": ["doodh", "dudh", "full cream milk", "buffalo milk", "dharwadi buffalo milk",
             "litre milk", "whole milk", "दूध"],
    "sugar": ["chini", "cheeni", "shakkar", "powdered sugar", "caster sugar", "white sugar",
              "icing sugar", "चीनी"],
    "jaggery": ["gud", "gur", "jaggery syrup", "vellam", "गुड़"],
    "gram flour": ["besan", "besan flour", "bengal gram flour", "chickpea flour",
                   "roasted gram flour", "chana flour", "बेसन"],
    "whole wheat flour": ["atta", "wheat flour", "gehun ka atta", "chapati flour", "आटा"],
    "all purpose flour": ["maida", "maida flour", "plain flour", "refined flour", "white flour",
                          "flour", "मैदा"],
    "semolina": ["sooji", "suji", "rava", "rawa", "bombay rava", "upma rava", "सूजी"],
    "rice": ["chawal", "raw rice", "cooked rice", "soaked rice", "idli rice", "parboiled rice",
             "basmati rice", "basmati", "blend rice", "sona masoori", "चावल"],
    "sticky rice": ["glutinous rice"],
    "black rice": ["forbidden black rice"],
    "rice flour": ["chawal ka atta"],
    "poha": ["thick poha", "thin poha", "beaten rice", "beaten rice flake", "rice flake",
             "thin rice flake"],
    "paneer": ["cottage cheese", "panir", "पनीर"],
    "chhena": ["chenna", "chenna cheese", "chena"],
    "khoa": ["khoya", "mawa", "khova"],
    "cream": ["malai", "heavy cream", "whipping cream", "nestle cream", "मलाई"],
    "green chilli": ["hari mirch", "hari mirchi", "green chilli paste", "हरी मिर्च"],
    "red chilli": ["lal mirch", "lal mirchi", "red chilli powder", "chilli powder", "dry chilli",
                   "dried red chilli", "whole red chilli", "whole red", "kashmiri chilli",
                   "kashmiri mirch", "deggi mirch", "लाल मिर्च"],
    "chilli": ["mirch", "mirchi", "मिर्च"],
    "black pepper": ["kali mirch", "peppercorn", "black peppercorn", "milagu", "काली मिर्च"],
    "bell pepper": ["shimla mirch", "capsicum", "green bell pepper", "red bell pepper"],
    "eggplant": ["baingan", "brinjal", "aubergine", "बैंगन"],
    "okra": ["bhindi", "ladies finger", "lady finger", "भिंडी"],
    "bottle gourd": ["lauki", "ghiya", "dudhi", "लौकी"],
    "bitter gourd": ["karela", "करेला"],
    "ridge gourd": ["turai", "tori", "turiya"],
    "pea": ["matar", "mattar", "green pea", "मटर"],
    "chickpea": ["chana", "chole", "chhole", "kabuli chana", "kala chana", "bhuna chana",
                 "white chana", "चना"],
    "chana dal": ["bengal gram", "split bengal gram", "चना दाल"],
    "kidney bean": ["rajma", "red kidney bean", "whole red bean", "राजमा"],
    "mung bean": ["moong", "moong dal", "moong bean", "green moong bean", "yellow moong dal",
                  "green gram", "मूंग"],
    "urad dal": ["urad", "split urad dal", "white urad dal", "whole urad dal", "black lentil",
                 "black gram", "ulundu", "उड़द"],
    "toor dal": ["arhar dal", "tur dal", "tuvar dal", "toor", "arhar", "pigeon pea",
                 "split pigeon pea", "अरहर"],
    "masoor dal": ["masoor", "red lentil", "मसूर"],
    "lentil": ["dal", "mixed dal", "दाल"],
    "sago": ["sabudana", "tapioca pearl", "साबूदाना"],
    "fennel": ["saunf", "sonf", "fennel seed", "सौंफ"],
    "nigella": ["kalonji", "nigella seed", "onion seed", "कलौंजी"],
    "poppy seed": ["khus khus", "khuskhus", "khus", "posta", "khus khus seed"],
    "carom seed": ["ajwain", "ajowan", "carom", "अजवाइन"],
    "sesame seed": ["til", "sesame", "white sesame seed", "black sesame seed", "तिल"],
    "cashew": ["kaju", "cashew nut", "काजू"],
    "almond": ["badam", "sliced almond", "slivered almond", "बादाम"],
    "raisin": ["kishmish", "kismis", "sultana", "किशमिश"],
    "pistachio": ["pista", "पिस्ता"],
    "walnut": ["akhrot", "अखरोट"],
    "peanut": ["moongphali", "mungfali", "groundnut", "raw peanut", "shengdana", "मूंगफली"],
    "saffron": ["kesar", "zafran", "केसर"],
    "mint": ["pudina", "pudina leaf", "mint leaf", "पुदीना"],
    "lemon": ["nimbu", "neembu", "lemon juice", "nimbu ras", "नींबू"],
    "dry mango powder": ["amchur", "amchur powder", "amchoor", "अमचूर"],
    "garam masala": ["garam masala powder", "गरम मसाला"],
    "biryani masala": ["biryani masala powder"],
    "sambar powder": ["sambar masala"],
    "vegetable oil": ["oil", "refined oil", "cooking oil", "tel", "तेल"],
    "salt": ["namak", "rock salt", "sendha namak", "table salt", "नमक"],
    "black salt": ["kala namak", "काला नमक"],
    "egg": ["anda", "ande", "whole egg", "egg yolk", "egg white", "अंडा"],
    "chicken": ["murgh", "murg", "chicken thigh", "chicken chunk", "chicken breast",
                "skinless chicken breast", "मुर्गा", "चिकन"],
    "mutton": ["gosht", "goat meat", "मटन"],
    "fish": ["machli", "machhli", "macchi", "fish fillet", "meen", "मछली"],
    "prawn": ["jhinga", "shrimp", "chingri", "झींगा"],
    "honey": ["shahad", "madhu", "शहद"],
    "rose water": ["gulab jal", "गुलाब जल"],
    "kewra": ["kewra water", "kewda"],
    "tea": ["chai patti", "tea leaf", "tea bag", "चाय"],
    "maize flour": ["makki atta", "makki ka atta", "makka atta", "cornmeal"],
    "corn flour": ["cornflour", "corn starch", "cornstarch"],
    "sorghum flour": ["jowar flour", "jowar atta", "jowar"],
    "pearl millet flour": ["bajra", "bajra flour", "bajra atta"],
    "finger millet flour": ["ragi", "ragi flour", "nachni"],
    "colocasia leaf": ["arbi ke patte", "arbi leaf", "patra leaf"],
    "colocasia": ["arbi", "taro"],
    "pumpkin": ["kaddu", "firm white pumpkin", "white pumpkin", "कद्दू"],
    "carrot": ["gajar", "गाजर"],
    "radish": ["mooli", "मूली"],
    "cucumber": ["kheera", "khira", "खीरा"],
    "beet": ["beetroot", "chukandar"],
    "raw banana": ["kachha kela", "plantain", "green banana"],
    "banana": ["kela", "केला"],
    "mango": ["aam", "आम"],
    "amla": ["gooseberry", "indian gooseberry", "awla", "आंवला"],
    "pomegranate": ["anar", "अनार"],
    "apple": ["seb", "सेब"],
    "date": ["khajur", "khajoor", "dry date", "खजूर"],
    "nut": ["dry fruit", "dried fruit", "mixed nut"],
    "vinegar": ["sirka", "wine vinegar", "सिरका"],
    "milk powder": ["skimmed milk powder", "dried milk powder", "fried milk powder"],
    "condensed milk": ["sweetened condensed milk", "sweetened milk", "reduced milk"],
    "drumstick": ["moringa", "sahjan", "सहजन"],
    "bean": ["french bean", "green bean", "long bean"],
    "baking soda": ["meetha soda", "cooking soda", "sodium bicarbonate"],
}

# Self-contained names that rule 6 must never shorten ("milk powder" is not "milk").
KEEP_AS_IS = {"baking powder", "milk powder", "sesame seed", "poppy seed", "chia seed",
              "carom seed", "musk melon seed", "sambar powder", "curry powder"}

# --- 5. descriptive words that never change what the ingredient is ----------------------------
DESCRIPTORS = {
    "fresh", "frozen", "chopped", "grated", "sliced", "slivered", "boiled", "mashed", "cooked",
    "soaked", "canned", "finely", "thinly", "crushed", "minced", "baby", "skinless", "boneless",
    "desiccated", "large", "small", "medium", "organic", "ripe", "peeled", "diced", "shredded",
    "some", "a", "few", "pinch", "of", "cup", "tbsp", "tsp", "teaspoon", "tablespoon", "g", "kg",
    "gm", "ml", "litre", "liter", "handful", "bunch", "piece", "inch", "to", "taste", "as",
    "required", "needed", "optional",
}
# Trailing words describing the form of an ingredient (rule 6).
FORM_WORDS = {"powder", "paste", "seed", "pod", "stick", "leaf", "juice", "puree", "clove"}

# Names in Indian Food 101 that are not ingredients ("dough", "filling", "steamer", ...).
NOT_INGREDIENTS = {
    "dough", "filling", "fry", "gravy", "low fat", "marinade", "steamer", "sweet", "dry roasted",
    "spice", "masala", "sauce", "green", "water", "hot water", "pani", "पानी",
}

# Display names for the app: canonical name -> how people say it in Hindi.
HINDI_NAMES = {
    "yogurt": "dahi · दही", "cumin": "jeera · जीरा", "turmeric": "haldi · हल्दी",
    "ginger": "adrak · अदरक", "garlic": "lehsun · लहसुन", "onion": "pyaz · प्याज़",
    "tomato": "tamatar · टमाटर", "potato": "aloo · आलू", "cauliflower": "gobi · गोभी",
    "spinach": "palak · पालक", "fenugreek": "methi · मेथी", "coriander": "dhania · धनिया",
    "asafoetida": "hing · हींग", "cardamom": "elaichi · इलायची", "clove": "laung · लौंग",
    "cinnamon": "dalchini · दालचीनी", "bay leaf": "tej patta · तेज पत्ता",
    "curry leaf": "kadi patta", "tamarind": "imli · इमली", "coconut": "nariyal · नारियल",
    "mustard": "rai, sarson · सरसों", "butter": "makhan · मक्खन", "ghee": "घी",
    "milk": "doodh · दूध", "sugar": "chini · चीनी", "jaggery": "gur · गुड़",
    "gram flour": "besan · बेसन", "whole wheat flour": "atta · आटा",
    "all purpose flour": "maida · मैदा", "semolina": "sooji, rava · सूजी",
    "rice": "chawal · चावल", "paneer": "पनीर", "cream": "malai · मलाई",
    "green chilli": "hari mirch · हरी मिर्च", "red chilli": "lal mirch · लाल मिर्च",
    "black pepper": "kali mirch · काली मिर्च", "bell pepper": "shimla mirch",
    "eggplant": "baingan · बैंगन", "okra": "bhindi · भिंडी", "bottle gourd": "lauki · लौकी",
    "bitter gourd": "karela · करेला", "pea": "matar · मटर", "chickpea": "chana · चना",
    "kidney bean": "rajma · राजमा", "mung bean": "moong · मूंग", "urad dal": "उड़द",
    "toor dal": "arhar · अरहर", "lentil": "dal · दाल", "fennel": "saunf · सौंफ",
    "nigella": "kalonji · कलौंजी", "carom seed": "ajwain · अजवाइन", "sesame seed": "til · तिल",
    "cashew": "kaju · काजू", "almond": "badam · बादाम", "raisin": "kishmish · किशमिश",
    "peanut": "moongphali · मूंगफली", "saffron": "kesar · केसर", "mint": "pudina · पुदीना",
    "lemon": "nimbu · नींबू", "dry mango powder": "amchur", "egg": "anda · अंडा",
    "chicken": "murgh · मुर्गा", "mutton": "gosht · मटन", "fish": "machli · मछली",
    "prawn": "jhinga · झींगा", "carrot": "gajar · गाजर", "radish": "mooli · मूली",
    "salt": "namak · नमक", "sago": "sabudana · साबूदाना", "khoa": "khoya, mawa",
}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# Variant -> canonical (the canonical names map to themselves), with keys cleaned like input.
SYNONYMS: dict[str, str] = {}

# ASCII punctuation, digits and underscores become spaces; Devanagari letters and marks stay.
_PUNCTUATION = re.compile(r"[0-9!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~·]")


def _clean(text: str) -> str:
    """Steps 1-3: Unicode NFC, lower case, punctuation out, spelling fixed, last word singular."""
    words = _PUNCTUATION.sub(" ", _nfc(str(text)).lower()).split()
    words = [SPELLING.get(word, word) for word in words]
    if words:
        words[-1] = singular(words[-1])
    return " ".join(words)


def singular(word: str) -> str:
    """A small rule-based singulariser, good enough for ingredient names."""
    if word in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[word]
    if word in NOT_PLURAL or len(word) <= 3 or not word.isascii():
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("oes", "ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


for _canonical, _variants in CANONICAL_VARIANTS.items():
    SYNONYMS[_clean(_canonical)] = _canonical
    for _variant in _variants:
        SYNONYMS[_clean(_variant)] = _canonical
_NOT_INGREDIENTS = {_clean(name) for name in NOT_INGREDIENTS}


def normalize_ingredient(name: str) -> str:
    """Map one ingredient name to its canonical English name ("" for non-ingredients).

    >>> normalize_ingredient("Dahi"), normalize_ingredient("green chillies")
    ('yogurt', 'green chilli')
    """
    phrase = _clean(name)
    if not phrase or phrase in _NOT_INGREDIENTS:
        return ""
    if phrase in SYNONYMS:
        return SYNONYMS[phrase]
    # Step 5: drop words like "fresh" or "a pinch of" and try again.
    words = [word for word in phrase.split() if word not in DESCRIPTORS]
    if not words:
        return ""
    phrase = _clean(" ".join(words))
    if phrase in SYNONYMS:
        return SYNONYMS[phrase]
    if phrase in _NOT_INGREDIENTS:
        return ""
    # Step 6: "jeera powder" -> "jeera" -> cumin, but keep "baking powder" whole.
    if len(words) > 1 and words[-1] in FORM_WORDS and phrase not in KEEP_AS_IS:
        rest = _clean(" ".join(words[:-1]))
        if rest in SYNONYMS:
            return SYNONYMS[rest]
    return phrase


def split_ingredients(text: str) -> list[str]:
    """Split free text such as "dahi, jeera and haldi; adrak" into separate names."""
    parts = re.split(r"[,;\n/+&|]|\band\b|\bwith\b|\baur\b", str(text), flags=re.IGNORECASE)
    return [part.strip() for part in parts if part.strip()]


def normalize_list(names: Iterable[str]) -> list[str]:
    """Normalise many names, dropping blanks and duplicates but keeping the first-seen order."""
    seen: dict[str, None] = {}
    for name in names:
        for part in split_ingredients(name):
            canonical = normalize_ingredient(part)
            if canonical:
                seen.setdefault(canonical, None)
    return list(seen)


def display_name(canonical: str) -> str:
    """Label for the app, e.g. "cumin (jeera · जीरा)"."""
    hindi = HINDI_NAMES.get(canonical)
    return f"{canonical} ({hindi})" if hindi else canonical
