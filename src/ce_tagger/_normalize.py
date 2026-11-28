"""Word normalisation, identical to the one the training corpus went through.

The rules are those of the Chechen corpus toolkit (``ChechenTextProcessor.normalize_word``): lower case, palochka
written as Latin i / digit 1 / Greek iota / Ukrainian i becomes ``ӏ``, a few accented look-alikes are mapped back,
tokens with digits and Roman numerals are dropped.
"""

import re

_LETTERS = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюяӏ")
_REPLACE = str.maketrans({"i": "ӏ", "ι": "ӏ", "і": "ӏ", "à": "а", "á": "а", "ò": "о", "è": "е", "é": "е", "y": "у"})
_ROMAN = re.compile(r"^(?=[MDCLXVI])M{0,4}(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})$")
_TWO_DIGITS = re.compile(r"\d{2,}|\d+-")


def normalize_word(word: str) -> str:
    """Return the normalised word, or an empty string for a token that is not a word."""
    word = word.lower()
    if _ROMAN.match(word.upper()):
        return ""
    word = word.translate(_REPLACE)
    if "1" in word and not _TWO_DIGITS.search(word) and sum(ch.isdigit() for ch in word) == 1:
        word = word.replace("1", "ӏ")  # кӏант typed as к1ант; years and numbers are left alone
    if any(ch.isdigit() for ch in word):
        return ""
    if "-" in word:
        parts = word.split("-")
        if all(part and all(ch in _LETTERS for ch in part) for part in parts):
            return word
    return "".join(ch for ch in word if ch in _LETTERS)
