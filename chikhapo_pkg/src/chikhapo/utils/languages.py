import pycountry
import re
import string

def convert_iso_to_name(lang):
    code = lang.split("_")[0].strip()          # "fra_Latn" -> "fra"
    try:
        name = pycountry.languages.lookup(code).name
    except LookupError:
        return ""
    return re.sub(r"\s*\(.*?\)", "", name).strip()   # "Swahili (macrolanguage)" -> "Swahili"

def get_direction_of_lang_pair(lang_pair):
    if lang_pair.endswith("_eng") or lang_pair.endswith("-eng"):
        return "X_to_eng"
    elif lang_pair.startswith("eng_") or lang_pair.startswith("eng-"):
        return "eng_to_X"
    raise Exception(f"{lang_pair} is invalid as it does not start with eng_ or ends with eng_")

def get_language_from_pair(lang_pair):
    direction = get_direction_of_lang_pair(lang_pair)
    if direction == "X_to_eng":
        return lang_pair[:-4]
    elif direction == "eng_to_X":
        return lang_pair[4:]
    else:
        raise Exception("Invalid DIRECTION")

def get_language_pair(lang, DIRECTION):
    if DIRECTION == "X_to_eng":
        return f"{lang}_eng"
    elif DIRECTION == "eng_to_X":
        return f"eng_{lang}"
    else:
        raise Exception("Improper direction")
