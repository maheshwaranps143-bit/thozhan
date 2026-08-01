"""Measuring and controlling how much Tamil and English are mixed.

Everything else in this project is engineering that someone else could redo.
This module is the part that is actually novel: treating the code-mix ratio as a
measurable, controllable quantity rather than something you hope the prompt
produces.

Why it matters
--------------
"Tanglish" is not one register. A Chennai software engineer and a Madurai
shopkeeper both code-mix, at wildly different ratios and switching at different
syntactic boundaries. An assistant with a fixed mixing style sounds wrong to
most speakers, in the same way that a fixed accent would.

So: measure the ratio, expose it as a parameter, and steer generation towards a
target. That gives a demo nobody else has — a slider that moves the assistant
from near-Tamil to near-English while staying natural at every point.

What is here
------------
* :func:`tag_tokens` — per-token language identification, including romanised
  Tamil, which is the hard case and the reason off-the-shelf LID does not work.
* :func:`code_mix_index` — the Gambäck & Das utterance-level CMI.
* :func:`switch_point_fraction` — how often the speaker crosses languages, which
  is a different axis from how much of each they use.
* :class:`LogitBiasController` — a closed-loop controller that nudges decoding
  towards a target CMI.

Tagging is rule-based and implemented. It is also the weakest link: it has never
been evaluated, because there is no annotated Tanglish corpus to evaluate it
against. Building one is roadmap item 4 and everything here should be re-checked
once it exists.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Literal

log = logging.getLogger("thozhan.codemix")

Lang = Literal["tamil", "english", "neutral"]
"""Language tag for one token. ``neutral`` covers numerals, punctuation, and
words that belong to neither language (proper nouns, acronyms)."""

TAMIL_BLOCK = ("஀", "௿")
"""Unicode range for Tamil script."""


# ---------------------------------------------------------------------------
# Romanised Tamil identification
# ---------------------------------------------------------------------------

TAMIL_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        # Pronouns
        "naan", "naa", "nan", "nee", "nii", "neenga", "ninga", "avan", "aval",
        "avanga", "adhu", "athu", "idhu", "ithu", "avaru", "naanga", "namma",
        "enakku", "unakku", "avanukku", "enaku", "unaku", "en", "un", "avan",
        # Question words
        "enna", "epdi", "eppadi", "eppo", "eppothu", "enga", "engae", "yaaru",
        "yaar", "yen", "yenna", "edhukku", "ethuku", "evlo", "evvalavu",
        # Common verbs and copulas
        "iruku", "irukku", "iruken", "irukken", "irukanga", "illa", "illai",
        "poren", "poraen", "ponen", "poga", "varen", "varaen", "vandhu",
        "vanthu", "panna", "pannu", "panren", "panraen", "pannitten", "sollu",
        "solren", "sonna", "sonnen", "paaru", "paakalam", "theriyum",
        "theriyala", "puriyala", "venum", "vendam", "mudiyala", "mudiyum",
        # Discourse and connectives
        "aana", "aanaa", "apram", "appuram", "adhanaala", "athaan", "adhaan",
        "thaan", "appadi", "apdi", "ippadi", "ipdi", "innum", "kooda", "kuda",
        "mattum", "vera", "pinna", "seri", "sari", "aama", "aamaa", "ille",
        # Quantifiers and modifiers
        "romba", "konjam", "neriya", "nerya", "oru", "rendu", "moonu",
        "andha", "indha", "antha", "intha", "ellam", "ellaam", "sila",
        # Address and tags
        "da", "di", "machan", "machi", "anna", "akka", "thambi", "sir",
        "vanakkam", "nandri",
    }
)
"""High-frequency romanised Tamil words. Membership is decisive evidence."""

TAMIL_SUFFIXES: tuple[str, ...] = (
    # Verb endings
    "kiren", "kiraen", "kirean", "ren", "raen", "reen", "rien",
    "kiraan", "kiraal", "kiraarkal", "kiranga", "ranga", "runga",
    "aachu", "achu", "aacchu", "itten", "ittaen", "ittanga", "ittu", "ittaal",
    "nen", "naen", "naan", "naar", "naal", "naanga",
    # Case markers and postpositions
    "kku", "ku", "oda", "odu", "aala", "aal", "ala", "ile", "ila", "le", "la",
    "ukku", "ukkaaga", "kaaga", "kaga", "vida", "varai", "vare",
    # Clitics
    "laam", "lam", "num", "nnum", "thaan", "than", "aavathu", "aachum",
    "nnu", "nu", "naa", "na",
)
"""Romanised Tamil morphology. Suffix evidence is weaker than wordlist hits —
English words end in "la" and "na" too — so it is scored, not decisive."""

ENGLISH_COMMON: frozenset[str] = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "can",
        "could", "should", "may", "might", "must", "shall",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
        "them", "my", "your", "his", "its", "our", "their", "this", "that",
        "these", "those", "what", "which", "who", "whom", "whose", "when",
        "where", "why", "how", "and", "or", "but", "if", "because", "so",
        "as", "of", "to", "in", "on", "at", "for", "with", "from", "by",
        "about", "into", "over", "after", "before", "not", "no", "yes",
        # Short English words. These need listing explicitly: the fallback in
        # _score treats unrecognised tokens of three characters or fewer as
        # Tamil clitics, so without them "am", "go" and "us" tag as Tamil and
        # every English sentence scores as code-mixed.
        "am", "go", "up", "us", "ok", "okay", "get", "got", "put", "let",
        "say", "see", "saw", "now", "new", "old", "one", "two", "ten", "day",
        "way", "man", "run", "big", "bad", "top", "own", "any", "all", "few",
        "may", "use", "try", "ask", "end", "job", "car", "buy", "pay", "cut",
        "add", "set", "win", "bit", "fix", "hi", "bye", "sir", "his", "her",
        # Words that survive untranslated in Tanglish and are genuinely English
        "meeting", "call", "office", "project", "team", "manager", "email",
        "phone", "message", "file", "system", "server", "code", "test",
        "problem", "issue", "update", "install", "download", "network",
        "computer", "laptop", "mobile", "internet", "software", "hardware",
        "morning", "evening", "night", "today", "tomorrow", "yesterday",
        "time", "week", "month", "year", "money", "work", "home", "school",
        "college", "class", "exam", "doctor", "hospital", "train", "bus",
    }
)
"""Frequent English words, including the technical vocabulary that Tanglish
speakers keep in English rather than translating."""

_TAMIL_ORTHOGRAPHY = re.compile(r"(zh|aa|ee|oo|ii|uu|dh|th|nn|ll|rr|kk|pp|tt|cch)")
"""Digraphs characteristic of romanised Tamil. ``zh`` in particular is nearly
unique to it — it transcribes ழ, which has no English equivalent."""

_ENGLISH_ONLY_LETTERS = re.compile(r"[qwxf]")
"""Letters that romanised Tamil almost never uses. ``z`` is excluded because of
``zh``; ``f`` appears only in English loans."""

_WORD_RE = re.compile(r"[\w஀-௿']+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class TaggedToken:
    """One token with its language tag and the confidence of that tag.

    Attributes:
        text: The token as it appeared.
        lang: Assigned language.
        score: Confidence in [0, 1]. Low scores concentrate on short romanised
            tokens that are ambiguous between the two languages ("na", "la",
            "call" as English verb versus Tamil-adapted noun).
    """

    text: str
    lang: Lang
    score: float = 1.0


def is_tamil_script(text: str) -> bool:
    """Whether the text contains Tamil-script characters."""
    return any(TAMIL_BLOCK[0] <= ch <= TAMIL_BLOCK[1] for ch in text)


def tokenize(text: str) -> list[str]:
    """Split text into word tokens, keeping Tamil script intact.

    Args:
        text: Any text.

    Returns:
        Word tokens with punctuation removed.
    """
    return _WORD_RE.findall(text)


def tag_token(token: str) -> TaggedToken:
    """Identify the language of a single token.

    Decision order, most to least reliable:

    1. Tamil script is decisive.
    2. Pure numerals and symbols are neutral.
    3. Wordlist membership, either language, is near-decisive.
    4. Orthographic and morphological scoring for everything else.

    Args:
        token: A single word.

    Returns:
        The token with its tag and a confidence score.
    """
    if is_tamil_script(token):
        return TaggedToken(token, "tamil", 1.0)

    folded = _fold(token)
    if not folded or not any(ch.isalpha() for ch in folded):
        return TaggedToken(token, "neutral", 1.0)

    if folded in TAMIL_FUNCTION_WORDS:
        return TaggedToken(token, "tamil", 0.95)
    if folded in ENGLISH_COMMON:
        return TaggedToken(token, "english", 0.95)

    tamil_score, english_score = _score(folded)
    total = tamil_score + english_score
    if total == 0:
        # Nothing to go on — an unknown proper noun or acronym.
        return TaggedToken(token, "neutral", 0.3)

    if tamil_score >= english_score:
        return TaggedToken(token, "tamil", tamil_score / total)
    return TaggedToken(token, "english", english_score / total)


def _fold(token: str) -> str:
    """Lowercase and strip accents and edge punctuation."""
    stripped = token.strip(".,!?;:\"'()[]{}…-—").lower()
    return "".join(
        ch for ch in unicodedata.normalize("NFD", stripped) if not unicodedata.combining(ch)
    )


def _score(word: str) -> tuple[float, float]:
    """Score a romanised token for Tamil-ness and English-ness.

    Args:
        word: Folded token.

    Returns:
        ``(tamil_score, english_score)``, both non-negative.
    """
    tamil = 0.0
    english = 0.0

    # Tamil digraphs. "zh" is close to conclusive on its own.
    for match in _TAMIL_ORTHOGRAPHY.finditer(word):
        tamil += 1.5 if match.group() == "zh" else 0.4

    # Tamil morphology, longest suffix wins so "kiren" does not also score "ren".
    for suffix in sorted(TAMIL_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix) and len(word) > len(suffix):
            tamil += 0.5 + 0.1 * len(suffix)
            break

    # Letters romanised Tamil does not use.
    english += 1.2 * len(_ENGLISH_ONLY_LETTERS.findall(word))

    # English orthographic patterns that Tamil romanisation does not produce.
    if word.endswith(("tion", "sion", "ment", "ness", "able", "ible", "ing", "ed")):
        english += 1.2
    if re.search(r"[bcdfghjklmnpqrstvwxyz]{3}", word):
        # Three-consonant clusters are common in English, rare in Tamil.
        english += 0.6

    # Very short unknown tokens are usually Tamil clitics.
    if len(word) <= 3 and tamil == 0 and english == 0:
        tamil += 0.3

    return tamil, english


def tag_tokens(text: str) -> list[TaggedToken]:
    """Tag every token in a text.

    Args:
        text: Any text.

    Returns:
        Tagged tokens in order.
    """
    return [tag_token(token) for token in tokenize(text)]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def code_mix_index(text: str) -> float:
    """Gambäck & Das utterance-level Code-Mixing Index.

    Defined as ``100 × (1 − max_language_tokens / language_tagged_tokens)``.
    Neutral tokens are excluded from both terms, because numerals and proper
    nouns say nothing about mixing.

    Args:
        text: Utterance to measure.

    Returns:
        A value in [0, 50] for a two-language utterance:

        * 0 — monolingual, all Tamil or all English
        * 25 — a 3:1 mix
        * 50 — perfectly balanced

        Returns 0.0 for text with no language-tagged tokens.
    """
    counts = language_counts(text)
    n = counts["tamil"] + counts["english"]
    if n == 0:
        return 0.0
    dominant = max(counts["tamil"], counts["english"])
    return 100.0 * (1.0 - dominant / n)


def balance(text: str) -> float:
    """Code-mix balance normalised to [0, 1], for use as a control target.

    :func:`code_mix_index` tops out at 50, which is an awkward range to hand a
    user or a controller. This is the same quantity scaled so 1.0 means an even
    mix.

    Args:
        text: Utterance to measure.

    Returns:
        ``code_mix_index(text) / 50``, in [0, 1].
    """
    return code_mix_index(text) / 50.0


def switch_point_fraction(text: str) -> float:
    """Fraction of adjacent token pairs that cross a language boundary.

    A different axis from CMI. "naan naan naan meeting meeting meeting" and
    "naan meeting naan meeting naan meeting" have identical CMI but completely
    different rhythm — the second is what natural code-mixing sounds like.

    Neutral tokens are skipped rather than breaking a run, so a numeral between
    two Tamil words does not count as two switches.

    Args:
        text: Utterance to measure.

    Returns:
        A value in [0, 1]. 0.0 when there are fewer than two language-tagged
        tokens.
    """
    langs = [t.lang for t in tag_tokens(text) if t.lang != "neutral"]
    if len(langs) < 2:
        return 0.0
    switches = sum(1 for a, b in zip(langs, langs[1:]) if a != b)
    return switches / (len(langs) - 1)


def language_counts(text: str) -> dict[str, int]:
    """Token counts per language.

    Args:
        text: Any text.

    Returns:
        A dict with ``tamil``, ``english`` and ``neutral`` keys, always present.
    """
    counter = Counter(t.lang for t in tag_tokens(text))
    return {
        "tamil": counter.get("tamil", 0),
        "english": counter.get("english", 0),
        "neutral": counter.get("neutral", 0),
    }


def dominant_language(text: str) -> Lang:
    """Which language carries the utterance.

    Args:
        text: Any text.

    Returns:
        ``"tamil"``, ``"english"``, or ``"neutral"`` when neither is present.
        Ties resolve to Tamil, since Tanglish is Tamil-framed by default.
    """
    counts = language_counts(text)
    if counts["tamil"] == 0 and counts["english"] == 0:
        return "neutral"
    return "tamil" if counts["tamil"] >= counts["english"] else "english"


@dataclass(frozen=True, slots=True)
class CodeMixProfile:
    """Full mixing description of an utterance or a corpus.

    Attributes:
        cmi: Code-Mixing Index, 0-50.
        spf: Switch-point fraction, 0-1.
        tamil_ratio: Tamil share of language-tagged tokens.
        tokens: Total tokens measured.
    """

    cmi: float
    spf: float
    tamil_ratio: float
    tokens: int

    @classmethod
    def measure(cls, text: str) -> "CodeMixProfile":
        """Compute every mixing statistic for one text."""
        counts = language_counts(text)
        n = counts["tamil"] + counts["english"]
        return cls(
            cmi=code_mix_index(text),
            spf=switch_point_fraction(text),
            tamil_ratio=counts["tamil"] / n if n else 0.0,
            tokens=sum(counts.values()),
        )

    @classmethod
    def aggregate(cls, texts: Iterable[str]) -> "CodeMixProfile":
        """Average the profile over a corpus, weighted by token count.

        Args:
            texts: Utterances.

        Returns:
            A token-weighted mean profile. Weighting matters — an unweighted
            mean lets one-word utterances dominate.
        """
        profiles = [cls.measure(t) for t in texts]
        total = sum(p.tokens for p in profiles)
        if total == 0:
            return cls(0.0, 0.0, 0.0, 0)
        return cls(
            cmi=sum(p.cmi * p.tokens for p in profiles) / total,
            spf=sum(p.spf * p.tokens for p in profiles) / total,
            tamil_ratio=sum(p.tamil_ratio * p.tokens for p in profiles) / total,
            tokens=total,
        )


# ---------------------------------------------------------------------------
# Control
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LanguageTokenSets:
    """Vocabulary partitioned by language, for logit biasing.

    Attributes:
        tamil: Token ids whose text is romanised Tamil or Tamil script.
        english: Token ids whose text is English.
        vocab_size: Size of the tokenizer vocabulary this was built from.
    """

    tamil: frozenset[int]
    english: frozenset[int]
    vocab_size: int

    @classmethod
    def build(cls, decode: object, vocab_size: int, min_chars: int = 3) -> "LanguageTokenSets":
        """Partition a tokenizer vocabulary by language.

        Every token id is decoded and tagged. Tokens shorter than ``min_chars``
        are skipped: subword fragments carry no reliable language signal, and
        biasing them wrecks the model's ability to spell anything.

        Args:
            decode: Callable mapping a token id to its text — for llama.cpp,
                ``llm.detokenize([tid]).decode()``.
            vocab_size: Number of token ids to scan.
            min_chars: Minimum decoded length to consider.

        Returns:
            The partitioned sets.
        """
        tamil: set[int] = set()
        english: set[int] = set()

        for tid in range(vocab_size):
            try:
                text = decode(tid)  # type: ignore[operator]
            except Exception:  # noqa: BLE001 - vocab holes are normal
                continue
            stripped = str(text).strip()
            if len(stripped) < min_chars or not any(c.isalpha() for c in stripped):
                continue
            tagged = tag_token(stripped)
            if tagged.score < 0.7:
                continue
            if tagged.lang == "tamil":
                tamil.add(tid)
            elif tagged.lang == "english":
                english.add(tid)

        log.info(
            "language token sets: %d tamil, %d english, %d total vocab",
            len(tamil),
            len(english),
            vocab_size,
        )
        return cls(frozenset(tamil), frozenset(english), vocab_size)


@dataclass(slots=True)
class LogitBiasController:
    """Steers generation towards a target code-mix ratio.

    A proportional controller. After each generated chunk, measure the running
    CMI, compare it to the target, and adjust a logit bias applied to the Tamil
    and English token sets. Too much English pulls the bias towards Tamil, and
    vice versa.

    Proportional rather than PID on purpose: replies are two or three sentences,
    so an integral term has no time to do anything useful and a derivative term
    just amplifies the noise in a per-token measurement.

    The bias is clamped hard. A large logit bias does not produce more Tamil, it
    produces a model that has stopped forming sentences.

    Attributes:
        target_balance: Desired :func:`balance`, in [0, 1]. 0.0 is monolingual,
            1.0 an even mix. Around 0.6 is typical conversational Tanglish.
        target_tamil_ratio: Desired Tamil share, in [0, 1]. 0.65 means a
            Tamil-framed sentence with English content words.
        gain: Proportional gain. Bias units per unit of ratio error.
        max_bias: Clamp on the absolute bias.
        deadband: Error below which no correction is applied, to stop the
            controller oscillating around the target.
    """

    target_balance: float = 0.6
    target_tamil_ratio: float = 0.65
    gain: float = 4.0
    max_bias: float = 2.5
    deadband: float = 0.05

    _bias_tamil: float = field(default=0.0, init=False)
    _bias_english: float = field(default=0.0, init=False)

    @property
    def bias_tamil(self) -> float:
        """Current additive logit bias for Tamil tokens."""
        return self._bias_tamil

    @property
    def bias_english(self) -> float:
        """Current additive logit bias for English tokens."""
        return self._bias_english

    def reset(self) -> None:
        """Clear the bias, ready for a new reply."""
        self._bias_tamil = 0.0
        self._bias_english = 0.0

    def update(self, generated_so_far: str) -> tuple[float, float]:
        """Recompute the bias from what has been generated.

        Args:
            generated_so_far: The reply text produced up to now.

        Returns:
            ``(bias_tamil, bias_english)``, to be added to the logits of the
            respective token sets on the next step.
        """
        counts = language_counts(generated_so_far)
        n = counts["tamil"] + counts["english"]
        if n < 3:
            # Too little evidence; biasing this early distorts the opening.
            return self._bias_tamil, self._bias_english

        actual_ratio = counts["tamil"] / n
        error = self.target_tamil_ratio - actual_ratio

        if abs(error) < self.deadband:
            decay = 0.5
            self._bias_tamil *= decay
            self._bias_english *= decay
            return self._bias_tamil, self._bias_english

        correction = _clamp(self.gain * error, -self.max_bias, self.max_bias)
        self._bias_tamil = correction
        self._bias_english = -correction

        log.debug(
            "codemix control: tamil_ratio=%.2f target=%.2f bias=%+.2f",
            actual_ratio,
            self.target_tamil_ratio,
            correction,
        )
        return self._bias_tamil, self._bias_english

    def apply(self, logits: object, sets: LanguageTokenSets) -> object:
        """Apply the current bias to a logit vector in place.

        Args:
            logits: A numpy array or torch tensor of shape ``(vocab_size,)``.
            sets: Token sets built from the same tokenizer.

        Returns:
            The modified logits.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: index-assign the biases. With numpy this is two fancy-index adds
        # against precomputed int arrays; converting the frozensets to arrays on
        # every token is what will make this slow, so cache them on the
        # LanguageTokenSets when it is built.
        # TODO: llama-cpp-python exposes this through the `logits_processor`
        # argument to create_completion. Check the per-token overhead before
        # enabling by default — a Python callback per token can cost more than
        # the biasing is worth.
        raise NotImplementedError("Logit bias application is not implemented yet")


def _clamp(value: float, low: float, high: float) -> float:
    """Constrain a value to a range."""
    return max(low, min(high, value))


def describe_target(target_tamil_ratio: float) -> str:
    """Human-readable name for a mixing target, for logs and UI labels.

    Args:
        target_tamil_ratio: Desired Tamil share in [0, 1].

    Returns:
        A short description.
    """
    if target_tamil_ratio >= 0.9:
        return "near-pure Tamil"
    if target_tamil_ratio >= 0.7:
        return "Tamil-framed Tanglish"
    if target_tamil_ratio >= 0.45:
        return "balanced Tanglish"
    if target_tamil_ratio >= 0.25:
        return "English-framed Tanglish"
    return "near-pure English"
