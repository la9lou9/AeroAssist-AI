"""Airport-specific help for Derja speech recognition.

Whisper hears "سبعة مية و عشرين" and "تي يو" fine but writes them out as
words, while the rest of the pipeline needs "720" and "TU". This module:

- PROMPT: an example Derja airport sentence passed to Whisper as
  initial_prompt, which nudges it toward airport words and toward writing
  digits and Latin codes directly.
- postprocess(): turns leftover number words into digits and spelled-out
  letters next to a number into a code ("تي يو سبعة مية و عشرين" -> "TU 720").

Both are conservative: a lone "واحد" ("someone") or "في" ("in") is left alone
unless it is clearly part of a flight/gate number.
"""

import itertools
import re

PROMPT = (
    "نحب نسأل على الفول TU 720، تأخر قداش؟ وين البوابة B12؟ "
    "الباقاج متاعي ضاع. وقتاش يبدا الcheck-in و الembarquement؟ "
    "Tunisair، Nouvelair، Air France، مطار تونس قرطاج، Terminal 1، الcomptoir."
)

# ---------------------------------------------------------------- numbers

def _norm(word):
    word = re.sub(r"[ً-ٰٟـ]", "", word)
    word = re.sub("[أإآ]", "ا", word)
    return word.replace("ة", "ه").replace("ى", "ي")


def _table(pairs):
    return {_norm(w): v for words, v in pairs for w in words.split()}


UNITS = _table([
    ("صفر زيرو", 0), ("واحد واحده", 1), ("زوز اثنين ثنين اثنان", 2),
    ("ثلاثه تلاثه ثلاث تلاث", 3), ("اربعه ربعه اربع", 4), ("خمسه خمس", 5),
    ("سته ست", 6), ("سبعه سبع", 7), ("ثمنيه ثمانيه تمنيه ثمنه ثمن", 8),
    ("تسعه تسع", 9), ("عشره", 10),
    ("حداش احداش", 11), ("ثناش اثناش طناش", 12), ("ثلطاش تلطاش ثلاثطاش", 13),
    ("اربعطاش ربعطاش", 14), ("خمسطاش خمستاش", 15), ("سطاش ستاش", 16),
    ("سبعطاش سبعتاش", 17), ("ثمنطاش ثمنتاش", 18), ("تسعطاش تسعتاش", 19),
    ("عشرين", 20), ("ثلاثين تلاثين", 30), ("اربعين", 40), ("خمسين", 50),
    ("ستين", 60), ("سبعين", 70), ("ثمانين ثمنين تمانين", 80), ("تسعين", 90),
])
HUNDRED = _table([("ميه مايه مائه مئه", 100)])
HUNDREDS = _table([("ميتين", 200)])
# hundreds written as one word: "أربعمية" = 400
FUSED_HUNDREDS = _table([
    ("ثلاثمية تلاثمية ثلثمية تلتمية", 300), ("اربعمية ربعمية", 400), ("خمسمية", 500),
    ("ستمية", 600), ("سبعمية", 700), ("ثمنمية ثمانمية تمنمية", 800), ("تسعمية", 900),
])
THOUSAND = _table([("الف الاف", 1000)])
THOUSANDS = _table([("الفين", 2000)])
# short unit forms ("سبع", "ست") only count as numbers before مية/آلاف
_SHORT = {_norm(w) for w in "ثلاث تلاث اربع خمس ست سبع ثمن تسع".split()}

# words after which even a single number word is clearly a code/number
NUMBER_CONTEXT = {_norm(w) for w in (
    "فول الفول عالفول طياره الطياره vol flight رقم نومرو numero numéro بوابه البوابه porte gate "
    "terminal تيرمينال comptoir كونتوار quai siege siège كرسي"
).split()}


def _number_value(word):
    w = _norm(word)
    for table in (UNITS, HUNDRED, HUNDREDS, FUSED_HUNDREDS, THOUSAND, THOUSANDS):
        if w in table:
            return w, table
    return None, None


def _strip_wa(word):
    """'وعشرين' -> 'عشرين' when the rest is a number word."""
    if len(word) > 2 and word[0] == "و" and _number_value(word[1:])[0]:
        return word[1:], True
    return word, False


def _parse_number(tokens, i):
    """Parse one number starting at tokens[i].

    Derja order: hundreds, then units, then tens ("سبعة مية و خمسة و عشرين"
    = 725), optionally preceded by thousands. Slots: H (hundreds), U (1-9),
    X (10-19), T (20-90). A word that doesn't fit the open slots ends the
    number, so "زوز ثلاثة" stays two numbers.
    Returns (value, next_index, words_used).
    """
    thousands, H, U, X, T = 0, 0, 0, 0, 0
    used, j = 0, i
    while j < len(tokens):
        tok = tokens[j]
        if tok == "و":
            if used and j + 1 < len(tokens) and _number_value(tokens[j + 1])[0]:
                j += 1
                continue
            break
        word = _strip_wa(tok)[0] if used else tok
        w, table = _number_value(word)
        if not w:
            break
        nxt = _norm(_strip_wa(tokens[j + 1])[0]) if j + 1 < len(tokens) else ""
        if w in _SHORT and nxt not in HUNDRED and nxt not in THOUSAND:
            break  # "سبع" (lion), "ثمن" (price): numbers only before مية/الاف
        current = H + U + X + T
        if table is UNITS:
            v = UNITS[w]
            if v == 0 and not used:
                pass
            elif 1 <= v <= 9 and not (U or X or T):
                U = v
            elif 10 <= v <= 19 and not (U or X or T):
                X = v
            elif v >= 20 and not (X or T):
                T = v
            else:
                break
            if v == 0:
                U = 0
        elif table is HUNDRED:
            if H or X or T:
                break
            H, U = (U or 1) * 100, 0
        elif table is HUNDREDS or table is FUSED_HUNDREDS:
            if H or U or X or T:
                break
            H = table[w]
        elif table is THOUSAND:
            if thousands:
                break
            thousands, H, U, X, T = (current or 1) * 1000, 0, 0, 0, 0
        elif table is THOUSANDS:
            if thousands or current:
                break
            thousands = 2000
        used += 1
        j += 1
    return thousands + H + U + X + T, j, used


# ---------------------------------------------------------------- letters

LETTERS = {}
for letter, names in {
    "A": "ا آ", "B": "بي", "C": "سي سيه", "D": "دي", "E": "ؤ",
    "F": "اف ايف", "G": "جي جيه", "H": "اش آش", "I": "اي ايي", "J": "جي جيي",
    "K": "كا كاه", "L": "ال ايل", "M": "ام ايم", "N": "ان اين", "O": "او",
    "P": "بي", "Q": "كو كي", "R": "ار اير ير", "S": "اس ايس", "T": "تي",
    "U": "يو يي اي", "V": "في", "W": "دوبل_في", "X": "اكس ايكس",
    "Y": "ايقراك اغراك", "Z": "زاد زد",
}.items():
    for name in names.split():
        LETTERS.setdefault(_norm(name), []).append(letter)

# airline codes help pick between look-alikes (بي = B or P, جي = G or J)
KNOWN_CODES = {
    "TU", "BJ", "AF", "AH", "AT", "LH", "TK", "TO", "HV", "QR", "EK", "FR",
    "EC", "U2", "MS", "SV", "LX", "AZ", "IB", "VY", "KL", "BA", "OS", "SN",
    "UG", "XK", "XY", "EY", "RJ", "ME", "PC", "W6", "V7",
}


def _letters_to_code(names):
    options = [LETTERS[_norm(n)] for n in names]
    combos = ["".join(c) for c in itertools.product(*options)]
    for code in combos:
        if code in KNOWN_CODES:
            return code
    return combos[0]


# everyday words that are also letter names: only read as letters in a pair
_COMMON_WORDS = {_norm(w) for w in "اي في ال يا اش او ام ان كي دي".split()}

# ---------------------------------------------------------------- main

_DIGITS = re.compile(r"^\d+$")


def _drop_stutter(tokens):
    """'أربعمية و أربعمية و عشرين و عشرين' -> 'أربعمية و عشرين'.

    Nobody repeats the same number word joined by و, but the decoder
    sometimes does.
    """
    out = []
    for tok in tokens:
        w, table = _number_value(_strip_wa(tok)[0])
        big = w and (table is not UNITS or UNITS[w] >= 10)  # "خمسة و خمسة" may be meant
        if (len(out) >= 2 and out[-1] == "و" and big
                and _norm(_strip_wa(tok)[0]) == _norm(_strip_wa(out[-2])[0])):
            out.pop()  # drop the و, skip the repeat
            continue
        out.append(tok)
    return out


def postprocess(text):
    """Number words -> digits and spelled letters before a number -> code."""
    if not text:
        return text
    tokens = _drop_stutter(text.split())
    out = []
    i = 0
    while i < len(tokens):
        value, j, used = _parse_number(tokens, i)
        prev = _norm(out[-1]).lstrip("و") if out else ""
        after_letter = bool(out) and prev in LETTERS and prev not in _COMMON_WORDS
        if used >= 2 or (used == 1 and (prev in NUMBER_CONTEXT or after_letter)):
            out.append(str(value))
            i = j
            continue
        out.append(tokens[i])
        i += 1

    # letter names directly before a number (or a context word) -> Latin code
    result = []
    k = 0
    while k < len(out):
        run = []
        m = k
        while m < len(out) and _norm(out[m]) in LETTERS and len(run) < 3:
            run.append(out[m])
            m += 1
        followed_by_number = m < len(out) and _DIGITS.match(out[m])
        prev = _norm(result[-1]).lstrip("و") if result else ""
        ambiguous = len(run) == 1 and _norm(run[0]) in _COMMON_WORDS
        if run and not ambiguous and (followed_by_number or (prev in NUMBER_CONTEXT and len(run) <= 2)):
            result.append(_letters_to_code(run))
            k = m
            continue
        result.append(out[k])
        k += 1
    return " ".join(result)
