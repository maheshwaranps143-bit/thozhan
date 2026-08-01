"""A single phoneme inventory covering Tamil and English.

This is the principled fix for the problem described in :mod:`thozhan.tts`:
XTTS-v2 takes one language code per call and applies one phonemiser to the whole
string, so a Tanglish sentence has to be mangled into whichever language you
picked. Both options are bad.

The way out is to stop passing text at all. Phonemise Tamil and English
*separately*, with the right rules for each, into one shared IPA inventory, and
hand the model phonemes. The one-language-per-call limit stops mattering because
there is no longer a language to declare.

Why Tamil G2P is tractable
--------------------------
Tamil orthography is close to phonemic — unlike English, you can derive the
pronunciation from the spelling with rules. The complication is allophony, and
Tamil has a well-documented, completely regular system of it. The plosive series
க ச ட த ப has four surface realisations depending on position:

    word-initial      voiceless unaspirated       பால்    [paːl]
    geminated         voiceless, long             பப்பா  [pappaː]
    after nasal       voiced                      தம்பி   [tambi]
    intervocalic      voiced fricative            அப்பா vs அபாயம் [aβaːjam]

A phonemiser that ignores this produces the flat, robotic Tamil that gives most
Indian TTS its characteristic sound. Getting it right is most of the value here,
and it is deterministic — no model needed.

English is the harder half, ironically. Its orthography is not phonemic, so
correct G2P needs a pronunciation dictionary. :func:`english_g2p` looks one up
when available and falls back to rules that are frankly mediocre; see the TODO.

Nothing in this module requires a trained model. It is all implemented.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

from thozhan.codemix import TaggedToken, tag_tokens

log = logging.getLogger("thozhan.phonemes")

Phoneme = str
"""An IPA symbol, possibly multi-character (``t̪``, ``tʃ``, ``ːu``)."""

Manner = Literal[
    "vowel", "plosive", "nasal", "fricative", "approximant", "lateral", "trill", "tap"
]
Place = Literal[
    "bilabial", "labiodental", "dental", "alveolar", "retroflex", "palatal",
    "velar", "glottal", "front", "central", "back",
]


# ---------------------------------------------------------------------------
# Tamil orthography
# ---------------------------------------------------------------------------

VIRAMA = "்"
"""Pulli ் — suppresses the inherent vowel."""

AYTHAM = "ஃ"
"""Aytham ஃ — realised as [x] or [h] depending on register."""

INDEPENDENT_VOWELS: dict[str, Phoneme] = {
    "அ": "a", "ஆ": "aː", "இ": "i", "ஈ": "iː", "உ": "u", "ஊ": "uː",
    "எ": "e", "ஏ": "eː", "ஐ": "ai", "ஒ": "o", "ஓ": "oː", "ஔ": "au",
}

VOWEL_SIGNS: dict[str, Phoneme] = {
    "ா": "aː", "ி": "i", "ீ": "iː", "ு": "u", "ூ": "uː",
    "ெ": "e", "ே": "eː", "ை": "ai", "ொ": "o", "ோ": "oː",
    "ௌ": "au",
}

INHERENT_VOWEL: Phoneme = "a"

CONSONANTS: dict[str, Phoneme] = {
    # Vallinam — the plosive series that carries all the allophony.
    "க": "k", "ச": "tʃ", "ட": "ʈ", "த": "t̪", "ப": "p", "ற": "r̆",
    # Mellinam — nasals.
    "ங": "ŋ", "ஞ": "ɲ", "ண": "ɳ", "ந": "n̪", "ம": "m", "ன": "n",
    # Idaiyinam — approximants and liquids.
    "ய": "j", "ர": "ɾ", "ல": "l", "வ": "ʋ", "ழ": "ɻ", "ள": "ɭ",
    # Grantha — borrowed letters for Sanskrit and English loans.
    "ஜ": "dʒ", "ஷ": "ʂ", "ஸ": "s", "ஹ": "h",
}

PLOSIVE_SERIES: frozenset[Phoneme] = frozenset({"k", "tʃ", "ʈ", "t̪", "p"})
"""The five consonants subject to positional voicing."""

VOICED_ALLOPHONE: dict[Phoneme, Phoneme] = {
    "k": "ɡ", "tʃ": "dʒ", "ʈ": "ɖ", "t̪": "d̪", "p": "b",
}
"""Realisation after a homorganic nasal: தம்பி [tambi], not [tampi]."""

FRICATIVE_ALLOPHONE: dict[Phoneme, Phoneme] = {
    "k": "x", "tʃ": "s", "ʈ": "ɖ", "t̪": "ð", "p": "β",
}
"""Realisation between vowels. ``க`` intervocalically is [x] in careful speech
and [h] colloquially; [x] is used here because it is what the reference
grammars give and it keeps the mapping deterministic."""

NASALS: frozenset[Phoneme] = frozenset({"m", "n", "n̪", "ɳ", "ɲ", "ŋ"})

HOMORGANIC: dict[Phoneme, frozenset[Phoneme]] = {
    "k": frozenset({"ŋ"}),
    "tʃ": frozenset({"ɲ"}),
    "ʈ": frozenset({"ɳ"}),
    "t̪": frozenset({"n̪", "n"}),
    "p": frozenset({"m"}),
}
"""Which nasal triggers voicing for which plosive. Tamil orthography is strict
about this — ங only ever precedes க — so the check is nearly redundant, but
romanised input is not strict at all and needs it."""

VOWELS: frozenset[Phoneme] = frozenset(
    {"a", "aː", "i", "iː", "u", "uː", "e", "eː", "ai", "o", "oː", "au",
     "æ", "ʌ", "ɔ", "ɔː", "ɜː", "ə", "ɪ", "ʊ", "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ"}
)
"""Every vowel in the unified inventory, Tamil and English."""


# ---------------------------------------------------------------------------
# Tamil grapheme to phoneme
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Syllable:
    """One orthographic unit: an optional consonant plus an optional vowel.

    Attributes:
        consonant: Base consonant phoneme, or None for an independent vowel.
        vowel: Vowel phoneme, or None when the virama suppressed it.
        geminate: True when this consonant is the second of a doubled pair.
    """

    consonant: Phoneme | None
    vowel: Phoneme | None
    geminate: bool = False


def parse_tamil(text: str) -> list[Syllable]:
    """Break Tamil script into syllables.

    Args:
        text: Tamil script, one word. Non-Tamil characters are skipped.

    Returns:
        Syllables in order.
    """
    syllables: list[Syllable] = []
    i = 0
    n = len(text)

    while i < n:
        char = text[i]

        if char in INDEPENDENT_VOWELS:
            syllables.append(Syllable(None, INDEPENDENT_VOWELS[char]))
            i += 1
            continue

        if char == AYTHAM:
            syllables.append(Syllable("x", None))
            i += 1
            continue

        if char not in CONSONANTS:
            i += 1
            continue

        consonant = CONSONANTS[char]
        i += 1

        # A geminate is written C + virama + C + vowel (அப்பா). The *second*
        # consonant carries the length, so the flag goes on this syllable when
        # the previous one is the same consonant with its vowel suppressed.
        previous = syllables[-1] if syllables else None
        geminate = (
            previous is not None
            and previous.consonant == consonant
            and previous.vowel is None
        )

        if i < n and text[i] == VIRAMA:
            syllables.append(Syllable(consonant, None, geminate=geminate))
            i += 1
        elif i < n and text[i] in VOWEL_SIGNS:
            syllables.append(Syllable(consonant, VOWEL_SIGNS[text[i]], geminate=geminate))
            i += 1
        else:
            syllables.append(Syllable(consonant, INHERENT_VOWEL, geminate=geminate))

    return syllables


def tamil_g2p(word: str) -> list[Phoneme]:
    """Convert a Tamil-script word to phonemes, with allophony applied.

    Args:
        word: One word in Tamil script.

    Returns:
        IPA phonemes in order.
    """
    return _apply_allophony(parse_tamil(word))


def _apply_allophony(syllables: list[Syllable]) -> list[Phoneme]:
    """Resolve the plosive series against its phonological context.

    The four contexts, checked in this order because they are mutually
    exclusive and the earlier ones are more specific:

    1. Geminate — the plosive is doubled, so it stays voiceless and lengthens.
    2. Post-nasal — a homorganic nasal precedes, so it voices.
    3. Intervocalic — vowels on both sides, so it lenites to a fricative.
    4. Everything else — word-initial or post-consonantal, so it stays voiceless.

    Args:
        syllables: Output of :func:`parse_tamil`.

    Returns:
        Phonemes with allophones substituted.
    """
    out: list[Phoneme] = []

    for index, syllable in enumerate(syllables):
        consonant = syllable.consonant

        if consonant is not None and consonant in PLOSIVE_SERIES:
            consonant = _resolve_plosive(syllables, index, consonant)

        if consonant is not None:
            out.append(consonant)
        if syllable.vowel is not None:
            out.append(syllable.vowel)

    return out


def _resolve_plosive(syllables: list[Syllable], index: int, base: Phoneme) -> Phoneme:
    """Pick the surface form of one plosive."""
    syllable = syllables[index]
    previous = syllables[index - 1] if index > 0 else None
    following = syllables[index + 1] if index + 1 < len(syllables) else None

    # 1. Geminate: ப்ப in அப்பா. Stays voiceless, marked long.
    if syllable.geminate:
        return base + "ː"
    if (
        following is not None
        and following.consonant == base
        and syllable.vowel is None
    ):
        # First half of a geminate pair; the second half carries the length.
        return base

    # 2. Post-nasal: தம்பி → [tambi].
    if previous is not None and previous.consonant in HOMORGANIC.get(base, frozenset()):
        return VOICED_ALLOPHONE[base]

    # 3. Intervocalic: a vowel before and a vowel on this syllable.
    preceded_by_vowel = previous is not None and previous.vowel is not None
    if preceded_by_vowel and syllable.vowel is not None:
        return FRICATIVE_ALLOPHONE[base]

    # 4. Word-initial or after a non-nasal consonant.
    return base


# ---------------------------------------------------------------------------
# Romanised Tamil to phonemes
# ---------------------------------------------------------------------------

_ROMAN_TAMIL_RULES: tuple[tuple[str, Phoneme], ...] = (
    # Longest first — order is load-bearing.
    ("zh", "ɻ"), ("ngg", "ŋɡ"), ("ng", "ŋ"), ("ny", "ɲ"),
    ("chch", "tʃː"), ("ch", "tʃ"), ("sh", "ʂ"),
    ("th", "t̪"), ("dh", "ð"), ("ph", "p"), ("bh", "b"), ("gh", "ɡ"), ("kh", "k"),
    ("kk", "kː"), ("tt", "ʈː"), ("pp", "pː"), ("cc", "tʃː"),
    ("nn", "ɳ"), ("ll", "ɭ"), ("rr", "r̆"), ("mm", "mː"),
    ("aa", "aː"), ("ee", "eː"), ("ii", "iː"), ("oo", "oː"), ("uu", "uː"),
    ("ai", "ai"), ("au", "au"), ("ay", "ai"),
    ("a", "a"), ("e", "e"), ("i", "i"), ("o", "o"), ("u", "u"),
    ("k", "k"), ("g", "ɡ"), ("c", "tʃ"), ("j", "dʒ"), ("t", "ʈ"), ("d", "ɖ"),
    ("n", "n"), ("p", "p"), ("b", "b"), ("m", "m"), ("y", "j"), ("r", "ɾ"),
    ("l", "l"), ("v", "ʋ"), ("w", "ʋ"), ("s", "s"), ("h", "h"), ("f", "f"),
    ("z", "s"), ("x", "ks"), ("q", "k"),
)
"""Greedy longest-match rules for romanised Tamil.

Romanised Tamil has no standard orthography — the same word appears as
"vanakkam", "vanakam" and "vaNakkam" — so this is a best-effort mapping rather
than a correct one. It exists so that LLM output, which is romanised, can be
phonemised at all. The right long-term answer is to have the LLM emit Tamil
script and use :func:`tamil_g2p`; see the TODO in :func:`g2p`.
"""


def romanized_tamil_g2p(word: str) -> list[Phoneme]:
    """Convert romanised Tamil to phonemes by greedy longest match.

    Args:
        word: One romanised Tamil word, any casing.

    Returns:
        IPA phonemes in order.
    """
    text = word.lower()
    out: list[Phoneme] = []
    i = 0

    while i < len(text):
        for pattern, phoneme in _ROMAN_TAMIL_RULES:
            if text.startswith(pattern, i):
                out.append(phoneme)
                i += len(pattern)
                break
        else:
            i += 1  # unmapped character, skip

    return out


# ---------------------------------------------------------------------------
# English to phonemes
# ---------------------------------------------------------------------------

ARPABET_TO_IPA: dict[str, Phoneme] = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ",
    "EH": "e", "ER": "ɜː", "EY": "eɪ", "IH": "ɪ", "IY": "iː", "OW": "oʊ",
    "OY": "ɔɪ", "UH": "ʊ", "UW": "uː",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}
"""CMUdict ARPABET to IPA. Stress digits are stripped before lookup."""

_ENGLISH_FALLBACK_RULES: tuple[tuple[str, Phoneme], ...] = (
    ("tion", "ʃən"), ("sion", "ʒən"), ("ough", "ʌf"), ("augh", "æf"),
    ("ch", "tʃ"), ("sh", "ʃ"), ("th", "θ"), ("ph", "f"), ("wh", "w"),
    ("ck", "k"), ("ng", "ŋ"), ("qu", "kw"),
    ("ee", "iː"), ("ea", "iː"), ("oo", "uː"), ("ou", "aʊ"), ("ow", "aʊ"),
    ("ai", "eɪ"), ("ay", "eɪ"), ("oi", "ɔɪ"), ("oy", "ɔɪ"), ("au", "ɔː"),
    ("a", "æ"), ("e", "e"), ("i", "ɪ"), ("o", "ɒ"), ("u", "ʌ"),
    ("b", "b"), ("c", "k"), ("d", "d"), ("f", "f"), ("g", "ɡ"), ("h", "h"),
    ("j", "dʒ"), ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"),
    ("r", "ɹ"), ("s", "s"), ("t", "t"), ("v", "v"), ("w", "w"), ("x", "ks"),
    ("y", "j"), ("z", "z"),
)
"""Letter-to-sound fallback for words missing from the dictionary.

These rules are not good. English spelling is not rule-derivable, and this will
mispronounce anything irregular — which is most of the frequent vocabulary. It
exists so that an unknown word produces *something* rather than silence.
"""


class PronunciationDictionary:
    """Word to ARPABET lookup, backed by CMUdict when it is installed.

    Attributes:
        entries: Word to phoneme list, lowercased keys.
    """

    def __init__(self, entries: dict[str, list[Phoneme]] | None = None) -> None:
        """Create a dictionary.

        Args:
            entries: Preloaded word to IPA mapping. When None, an attempt is
                made to load CMUdict via ``nltk``; failure is not an error and
                leaves the dictionary empty, so callers fall back to rules.
        """
        self.entries: dict[str, list[Phoneme]] = entries or {}
        if entries is None:
            self._try_load_cmudict()

    def _try_load_cmudict(self) -> None:
        """Load CMUdict if nltk has it, otherwise leave the dictionary empty."""
        try:
            from nltk.corpus import cmudict  # type: ignore[import-untyped]

            raw = cmudict.dict()
        except Exception as exc:  # noqa: BLE001 - absence is the normal case
            log.debug("CMUdict unavailable (%s); using letter-to-sound rules", exc)
            return

        for word, pronunciations in raw.items():
            first = pronunciations[0]
            self.entries[word] = [
                ARPABET_TO_IPA[p.rstrip("0123456789")]
                for p in first
                if p.rstrip("0123456789") in ARPABET_TO_IPA
            ]
        log.info("loaded CMUdict: %d entries", len(self.entries))

    def lookup(self, word: str) -> list[Phoneme] | None:
        """Look a word up.

        Args:
            word: Any casing.

        Returns:
            IPA phonemes, or None when the word is not in the dictionary.
        """
        return self.entries.get(word.lower())


_DICTIONARY: PronunciationDictionary | None = None


def pronunciation_dictionary() -> PronunciationDictionary:
    """Process-wide dictionary, loaded on first use."""
    global _DICTIONARY
    if _DICTIONARY is None:
        _DICTIONARY = PronunciationDictionary()
    return _DICTIONARY


def english_g2p(word: str, dictionary: PronunciationDictionary | None = None) -> list[Phoneme]:
    """Convert an English word to phonemes.

    Args:
        word: One English word.
        dictionary: Dictionary to consult. Defaults to the process-wide one.

    Returns:
        IPA phonemes in order.
    """
    lookup = (dictionary or pronunciation_dictionary()).lookup(word)
    if lookup is not None:
        return list(lookup)

    # TODO: replace this fallback with a real neural G2P. g2p-en (LSTM,
    # CMUdict-trained) handles out-of-vocabulary English properly and is small
    # enough to run alongside everything else. The rules below are a
    # placeholder that will mispronounce most irregular spellings.
    text = word.lower()
    out: list[Phoneme] = []
    i = 0
    while i < len(text):
        for pattern, phoneme in _ENGLISH_FALLBACK_RULES:
            if text.startswith(pattern, i):
                out.extend(phoneme.split()) if " " in phoneme else out.append(phoneme)
                i += len(pattern)
                break
        else:
            i += 1
    return out


# ---------------------------------------------------------------------------
# Unified phonemiser
# ---------------------------------------------------------------------------

WORD_BOUNDARY: Phoneme = "|"
"""Marker inserted between words, so alignment can recover word boundaries."""


def g2p(text: str, dictionary: PronunciationDictionary | None = None) -> list[Phoneme]:
    """Phonemise mixed Tamil-English text into one shared inventory.

    Each token is routed by :func:`thozhan.codemix.tag_token`: Tamil script goes
    through :func:`tamil_g2p`, romanised Tamil through
    :func:`romanized_tamil_g2p`, English through :func:`english_g2p`. The result
    is a single phoneme sequence with no language boundary in it, which is
    exactly what a phoneme-conditioned TTS model wants.

    Args:
        text: Tanglish text, either script, mixed freely.
        dictionary: English pronunciation dictionary.

    Returns:
        IPA phonemes with :data:`WORD_BOUNDARY` between words.
    """
    out: list[Phoneme] = []

    for index, tagged in enumerate(tag_tokens(text)):
        if index > 0:
            out.append(WORD_BOUNDARY)
        out.extend(phonemise_token(tagged, dictionary))

    return out


def phonemise_token(
    tagged: TaggedToken, dictionary: PronunciationDictionary | None = None
) -> list[Phoneme]:
    """Phonemise one already-tagged token.

    Args:
        tagged: Token with its language tag.
        dictionary: English pronunciation dictionary.

    Returns:
        IPA phonemes for that token.
    """
    from thozhan.codemix import is_tamil_script

    if is_tamil_script(tagged.text):
        return tamil_g2p(tagged.text)
    if tagged.lang == "tamil":
        # TODO: this is the lossy path. Romanised Tamil has no standard
        # orthography, so the rules in _ROMAN_TAMIL_RULES guess. The better
        # design is to transliterate romanised Tamil back to Tamil script first
        # (aksharamukha can do it) and then run tamil_g2p, which gets the
        # allophony right. Measure both against the eval set before choosing.
        return romanized_tamil_g2p(tagged.text)
    if tagged.lang == "english":
        return english_g2p(tagged.text, dictionary)
    # Neutral: numerals, symbols, unknown proper nouns.
    return _neutral_g2p(tagged.text, dictionary)


def _neutral_g2p(token: str, dictionary: PronunciationDictionary | None) -> list[Phoneme]:
    """Handle numerals and unclassifiable tokens.

    Args:
        token: The token.
        dictionary: English dictionary, used for spelled-out numerals.

    Returns:
        Phonemes, or an empty list for pure punctuation.
    """
    if token.isdigit():
        # TODO: number expansion should be Tanglish-aware and happen upstream of
        # the phonemiser — "2 manikku" is said "rendu manikku", not "two
        # manikku". Spelling digits out in English here is a placeholder.
        return english_g2p(_spell_number(token), dictionary)
    if any(ch.isalpha() for ch in token):
        return english_g2p(token, dictionary)
    return []


_DIGIT_NAMES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _spell_number(digits: str) -> str:
    """Spell a digit string out, one digit at a time."""
    return " ".join(_DIGIT_NAMES[int(d)] for d in digits if d.isdigit())


# ---------------------------------------------------------------------------
# Phoneme to viseme
# ---------------------------------------------------------------------------

IPA_TO_VISEME: dict[Phoneme, str] = {
    # Bilabial — lips together.
    "p": "PP", "pː": "PP", "b": "PP", "m": "PP", "mː": "PP", "β": "PP",
    # Labiodental — lip to teeth.
    "f": "FF", "v": "FF", "ʋ": "FF",
    # Dental — tongue to teeth. Tamil's dental series belongs here visually,
    # not with the alveolars, which is a distinction the ARPABET table in
    # visemes.py cannot express.
    "θ": "TH", "ð": "TH", "t̪": "TH", "t̪ː": "TH", "d̪": "TH",
    # Alveolar and retroflex stops. Retroflexes are visually close to alveolars
    # — the tongue tip is not visible — so they share a viseme.
    "t": "DD", "d": "DD", "ʈ": "DD", "ʈː": "DD", "ɖ": "DD", "r̆": "DD",
    # Velar and glottal.
    "k": "kk", "kː": "kk", "ɡ": "kk", "x": "kk", "h": "kk",
    # Postalveolar.
    "tʃ": "CH", "tʃː": "CH", "dʒ": "CH", "ʃ": "CH", "ʒ": "CH", "ʂ": "CH",
    # Sibilants.
    "s": "SS", "z": "SS",
    # Nasals and laterals.
    "n": "nn", "n̪": "nn", "ɳ": "nn", "ɲ": "nn", "ŋ": "nn",
    "l": "nn", "ɭ": "nn",
    # Rhotics. Tamil ழ [ɻ] is visually distinct — it involves noticeable lip
    # rounding that the alveolar tap does not — but the 15-viseme set has
    # nowhere else to put it.
    "ɾ": "RR", "ɹ": "RR", "ɻ": "RR", "ɜː": "RR",
    # Vowels.
    "a": "aa", "aː": "aa", "æ": "aa", "ʌ": "aa", "ɑː": "aa", "aɪ": "aa", "aʊ": "aa",
    "e": "E", "eː": "E", "eɪ": "E", "ai": "E",
    "i": "ih", "iː": "ih", "ɪ": "ih", "j": "ih",
    "o": "oh", "oː": "oh", "ɔ": "oh", "ɔː": "oh", "oʊ": "oh", "ɔɪ": "oh", "ɒ": "oh",
    "u": "ou", "uː": "ou", "ʊ": "ou", "au": "ou", "w": "ou",
    # Boundaries.
    WORD_BOUNDARY: "sil",
}
"""IPA to the 15-viseme Oculus set used by :mod:`thozhan.visemes`.

This supersedes the ARPABET table there for anything that goes through the
phonemiser. The ARPABET table remains for aligners that emit ARPABET directly.
"""


def phoneme_to_viseme(phoneme: Phoneme) -> str:
    """Map one IPA phoneme to a viseme.

    Args:
        phoneme: IPA symbol.

    Returns:
        A viseme name from the Oculus set, or ``"sil"`` for anything
        unrecognised.
    """
    if phoneme in IPA_TO_VISEME:
        return IPA_TO_VISEME[phoneme]
    # Strip a length mark and retry — "ɖː" is visually "ɖ".
    base = phoneme.rstrip("ː")
    return IPA_TO_VISEME.get(base, "sil")


@dataclass(frozen=True, slots=True)
class PhonemeInfo:
    """Articulatory description of a phoneme, for duration and blending models.

    Attributes:
        ipa: The symbol.
        manner: How it is produced.
        place: Where it is produced.
        voiced: Whether the vocal folds vibrate.
        viseme: Its mouth shape.
        typical_ms: Rough duration in conversational speech, used to seed
            alignment when no forced aligner is available.
    """

    ipa: Phoneme
    manner: Manner
    place: Place
    voiced: bool
    viseme: str
    typical_ms: float


def describe(phoneme: Phoneme) -> PhonemeInfo:
    """Look up the articulatory description of a phoneme.

    Durations are rough averages from conversational speech: vowels run longer
    than consonants, long vowels roughly double short ones, and plosives are the
    shortest of all. They are only used as a fallback when nothing better is
    available.

    Args:
        phoneme: IPA symbol.

    Returns:
        Its description. Unknown phonemes come back as a silent placeholder.
    """
    viseme = phoneme_to_viseme(phoneme)
    is_long = phoneme.endswith("ː")
    base = phoneme.rstrip("ː")

    if base in VOWELS or phoneme in VOWELS:
        return PhonemeInfo(phoneme, "vowel", "central", True, viseme, 140.0 if is_long else 80.0)
    if base in {"p", "b", "t", "d", "ʈ", "ɖ", "k", "ɡ", "t̪", "d̪"}:
        return PhonemeInfo(phoneme, "plosive", "alveolar", base in {"b", "d", "ɖ", "ɡ", "d̪"},
                           viseme, 90.0 if is_long else 55.0)
    if base in NASALS:
        return PhonemeInfo(phoneme, "nasal", "alveolar", True, viseme, 70.0)
    if base in {"s", "z", "ʃ", "ʒ", "ʂ", "f", "v", "θ", "ð", "x", "β", "h"}:
        return PhonemeInfo(phoneme, "fricative", "alveolar", base in {"z", "ʒ", "v", "ð", "β"},
                           viseme, 95.0)
    if base in {"l", "ɭ"}:
        return PhonemeInfo(phoneme, "lateral", "alveolar", True, viseme, 65.0)
    if base in {"ɾ", "r̆"}:
        return PhonemeInfo(phoneme, "tap", "alveolar", True, viseme, 35.0)
    if base in {"j", "w", "ʋ", "ɹ", "ɻ"}:
        return PhonemeInfo(phoneme, "approximant", "palatal", True, viseme, 60.0)

    return PhonemeInfo(phoneme, "vowel", "central", False, "sil", 40.0)


def estimate_durations(phonemes: list[Phoneme], total_s: float) -> list[float]:
    """Distribute a known total duration across a phoneme sequence.

    A crude substitute for forced alignment: scale each phoneme's typical
    duration so the sequence fits the audio exactly. Wrong in detail — it cannot
    know that a stressed syllable took longer — but right in aggregate, and it
    produces usable lip sync with no aligner at all.

    Args:
        phonemes: The sequence.
        total_s: Measured duration of the audio, in seconds.

    Returns:
        Duration in seconds for each phoneme, summing to ``total_s``.

    Raises:
        ValueError: If ``phonemes`` is empty.
    """
    if not phonemes:
        raise ValueError("cannot distribute duration across an empty sequence")

    typical = [describe(p).typical_ms for p in phonemes]
    total_typical = sum(typical)
    if total_typical == 0:
        return [total_s / len(phonemes)] * len(phonemes)

    scale = total_s / (total_typical / 1000.0)
    return [t / 1000.0 * scale for t in typical]


def strip_boundaries(phonemes: list[Phoneme]) -> list[Phoneme]:
    """Remove word-boundary markers.

    Args:
        phonemes: Sequence possibly containing :data:`WORD_BOUNDARY`.

    Returns:
        The sequence without boundaries.
    """
    return [p for p in phonemes if p != WORD_BOUNDARY]


def to_ipa_string(phonemes: list[Phoneme]) -> str:
    """Render a phoneme sequence as an IPA string, for logs and debugging.

    Args:
        phonemes: The sequence.

    Returns:
        IPA with spaces at word boundaries.
    """
    return "".join(" " if p == WORD_BOUNDARY else p for p in phonemes)


_WHITESPACE = re.compile(r"\s+")


def normalise_for_tts(text: str) -> str:
    """Strip everything the synthesiser would read aloud but should not.

    Markdown, emoji and stray symbols all get pronounced by XTTS — asterisks
    become "asterisk", emoji become nothing or noise. This runs before
    phonemisation.

    Args:
        text: Raw LLM output.

    Returns:
        Cleaned text.
    """
    text = re.sub(r"[*_`#>~\[\]()]+", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿]", " ", text)
    text = re.sub(r"\s*[-—–]\s*", ", ", text)
    return _WHITESPACE.sub(" ", text).strip()
