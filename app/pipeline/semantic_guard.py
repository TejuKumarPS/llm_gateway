"""Lightweight semantic-cache risk guard comparing numbers, negations, antonyms, entities."""

import re
from dataclasses import dataclass

GUARD_REJECTION_REASONS = frozenset(
    {
        "number_mismatch",
        "negation_mismatch",
        "antonym_mismatch",
        "entity_mismatch",
        "quoted_mismatch",
    }
)

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "million": "1000000",
    "billion": "1000000000",
    "first": "1st",
    "second": "2nd",
    "third": "3rd",
    "fourth": "4th",
    "fifth": "5th",
    "sixth": "6th",
    "seventh": "7th",
    "eighth": "8th",
    "ninth": "9th",
    "tenth": "10th",
}

_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?%?(?![A-Za-z0-9_])")
_ORDINAL_DIGIT_RE = re.compile(r"\b(\d+(?:st|nd|rd|th))\b", re.IGNORECASE)
_ROMAN_NUMERAL_RE = re.compile(r"\b(II|III|IV|VI|VII|VIII|IX|XI|XII|XIII|XIV|XV)\b")
_WAR_PART_I_RE = re.compile(r"\b(?:World War|Part|Chapter|Phase|Tier|Stage|Version)\s+(I)\b")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")

_NEGATION_WORDS: dict[str, str] = {
    "not": "not",
    "no": "not",
    "n't": "not",
    "don't": "not",
    "doesn't": "not",
    "didn't": "not",
    "won't": "not",
    "wouldn't": "not",
    "can't": "not",
    "cannot": "not",
    "couldn't": "not",
    "shouldn't": "not",
    "isn't": "not",
    "aren't": "not",
    "wasn't": "not",
    "weren't": "not",
    "hasn't": "not",
    "haven't": "not",
    "hadn't": "not",
    "mustn't": "not",
    "never": "never",
    "none": "none",
    "nothing": "nothing",
    "neither": "neither",
    "nor": "nor",
    "without": "without",
    "except": "except",
    "unless": "unless",
    "exclude": "exclude",
    "excludes": "exclude",
    "excluding": "exclude",
    "excluded": "exclude",
    "lack": "lack",
    "lacking": "lack",
    "missing": "missing",
}

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("open", "close"),
    ("enable", "disable"),
    ("add", "remove"),
    ("increase", "decrease"),
    ("buy", "sell"),
    ("allow", "block"),
    ("start", "stop"),
    ("grant", "revoke"),
    ("compress", "decompress"),
    ("mount", "unmount"),
    ("import", "export"),
    ("connect", "disconnect"),
    ("lock", "unlock"),
    ("encrypt", "decrypt"),
    ("ascending", "descending"),
    ("advantage", "disadvantage"),
    ("pros", "cons"),
    ("best", "worst"),
    ("before", "after"),
    ("minimum", "maximum"),
    ("largest", "smallest"),
    ("faster", "slower"),
    ("include", "exclude"),
    ("install", "uninstall"),
    ("create", "delete"),
    ("upload", "download"),
    ("push", "pull"),
    ("mutable", "immutable"),
    ("safe", "unsafe"),
    ("persist", "lose"),
    ("ascending", "descending"),
)


def _stem_action(word: str) -> str:
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def _build_antonym_lookup() -> dict[str, tuple[str, int]]:
    table: dict[str, tuple[str, int]] = {}
    for a, b in _ANTONYM_PAIRS:
        group = f"{a}_{b}"
        for idx, base in enumerate((a, b)):
            table[base] = (group, idx)
            table[_stem_action(base)] = (group, idx)
            if base.endswith("e"):
                table[base[:-1] + "ing"] = (group, idx)
                table[base + "d"] = (group, idx)
            else:
                table[base + "ing"] = (group, idx)
                table[base + "ed"] = (group, idx)
            table[base + "s"] = (group, idx)
    # Handle irregular past/inflected forms in curated pairs
    table["closed"] = ("open_close", 1)
    table["closing"] = ("open_close", 1)
    table["opened"] = ("open_close", 0)
    table["enabled"] = ("enable_disable", 0)
    table["disabled"] = ("enable_disable", 1)
    table["lost"] = ("persist_lose", 1)
    table["persisted"] = ("persist_lose", 0)
    table["disadvantages"] = ("advantage_disadvantage", 1)
    table["advantages"] = ("advantage_disadvantage", 0)
    return table


_ANTONYM_LOOKUP = _build_antonym_lookup()

_ENTITY_STOPWORDS = frozenset(
    {
        "what",
        "how",
        "why",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "which",
        "explain",
        "describe",
        "summarize",
        "summarise",
        "compare",
        "contrast",
        "list",
        "show",
        "give",
        "provide",
        "tell",
        "define",
        "write",
        "create",
        "build",
        "calculate",
        "compute",
        "configure",
        "set",
        "check",
        "find",
        "can",
        "could",
        "would",
        "should",
        "do",
        "does",
        "did",
        "is",
        "are",
        "was",
        "were",
        "will",
        "may",
        "might",
        "must",
        "please",
        "briefly",
        "step",
        "steps",
        "in",
        "on",
        "at",
        "for",
        "to",
        "from",
        "by",
        "with",
        "of",
        "about",
        "the",
        "a",
        "an",
        "i",
        "if",
        "it",
        "its",
        "my",
        "your",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "name",
        "identify",
        "classify",
        "enable",
        "disable",
        "start",
        "stop",
        "open",
        "close",
        "add",
        "remove",
        "increase",
        "decrease",
        "allow",
        "block",
        "grant",
        "revoke",
        "compress",
        "decompress",
        "mount",
        "unmount",
        "import",
        "export",
        "connect",
        "disconnect",
        "lock",
        "unlock",
        "encrypt",
        "decrypt",
        "sort",
        "upgrade",
        "deploy",
        "convert",
        "translate",
        "average",
        "allocate",
        "enforce",
        "advantages",
        "disadvantages",
        "reasons",
        "ways",
        "foods",
        "animals",
        "birds",
        "tourist",
        "share",
        "suggest",
        "recommend",
        "run",
        "command",
    }
)

_CAPITAL_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9._-]*)\b")
_DOUBLE_QUOTED_RE = re.compile(r'"([^"]+)"')
_SINGLE_QUOTED_RE = re.compile(r"(?<![A-Za-z0-9])'([^']+)'(?![A-Za-z0-9])")
_BACKTICK_QUOTED_RE = re.compile(r"`([^`]+)`")


@dataclass(slots=True, frozen=True)
class RiskFeatures:
    """Extracted risk features for post-match semantic cache verification."""

    numbers: frozenset[str]
    negations: frozenset[str]
    antonyms: dict[str, frozenset[int]]
    entities: frozenset[str]
    quoted: frozenset[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "numbers": sorted(self.numbers),
            "negations": sorted(self.negations),
            "antonyms": {k: sorted(v) for k, v in sorted(self.antonyms.items())},
            "entities": sorted(self.entities),
            "quoted": sorted(self.quoted),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "RiskFeatures":
        raw_ant = raw.get("antonyms")
        antonyms: dict[str, frozenset[int]] = {}
        if isinstance(raw_ant, dict):
            for k, v in raw_ant.items():
                if isinstance(v, list):
                    antonyms[str(k)] = frozenset(int(x) for x in v)
        return cls(
            numbers=frozenset(str(x) for x in (raw.get("numbers") or [])),  # type: ignore[union-attr]
            negations=frozenset(str(x) for x in (raw.get("negations") or [])),  # type: ignore[union-attr]
            antonyms=antonyms,
            entities=frozenset(str(x) for x in (raw.get("entities") or [])),  # type: ignore[union-attr]
            quoted=frozenset(str(x) for x in (raw.get("quoted") or [])),  # type: ignore[union-attr]
        )


@dataclass(slots=True, frozen=True)
class GuardDecision:
    """Decision from comparing cached vs query prompt risk features."""

    allowed: bool
    reason: str | None = None


def _normalize_digit_token(token: str) -> str:
    if token.endswith("%"):
        num_part = token[:-1]
        if "." in num_part:
            num_part = num_part.rstrip("0").rstrip(".") or "0"
        return f"{num_part}%"
    if "." in token:
        return token.rstrip("0").rstrip(".") or "0"
    return token


def _normalize_entity(token: str) -> str:
    cleaned = token.strip("._-").lower()
    if cleaned == "postgresql":
        return "postgres"
    return cleaned


def extract_risk_features(text: str) -> RiskFeatures:
    """Extract normalized numbers, negations, opposite-action polarities, entities, and quotes."""
    numbers: set[str] = set()
    for m in _ORDINAL_DIGIT_RE.finditer(text):
        numbers.add(m.group(1).lower())
    for m in _DIGIT_RE.finditer(text):
        numbers.add(_normalize_digit_token(m.group(0)))
    for m in _ROMAN_NUMERAL_RE.finditer(text):
        numbers.add(m.group(1).upper())
    for m in _WAR_PART_I_RE.finditer(text):
        numbers.add(m.group(1).upper())

    negations: set[str] = set()
    antonym_buckets: dict[str, set[int]] = {}

    for m in _WORD_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        if low in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[low])
        if low in _NEGATION_WORDS:
            negations.add(_NEGATION_WORDS[low])
        ant = _ANTONYM_LOOKUP.get(low) or _ANTONYM_LOOKUP.get(_stem_action(low))
        if ant is not None:
            group, side = ant
            antonym_buckets.setdefault(group, set()).add(side)

    antonyms = {g: frozenset(sides) for g, sides in antonym_buckets.items()}

    entities: set[str] = set()
    for m in _CAPITAL_ENTITY_RE.finditer(text):
        tok = m.group(1)
        norm = _normalize_entity(tok)
        if (
            not norm
            or norm in _ENTITY_STOPWORDS
            or norm in _NUMBER_WORDS
            or norm in _NEGATION_WORDS
        ):
            continue
        if tok in {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"}:
            continue
        if _DIGIT_RE.fullmatch(tok):
            continue
        entities.add(norm)

    quoted: set[str] = set()
    for pattern in (_DOUBLE_QUOTED_RE, _SINGLE_QUOTED_RE, _BACKTICK_QUOTED_RE):
        for m in pattern.finditer(text):
            val = re.sub(r"\s+", " ", m.group(1)).strip().lower()
            if val:
                quoted.add(val)

    return RiskFeatures(
        numbers=frozenset(numbers),
        negations=frozenset(negations),
        antonyms=antonyms,
        entities=frozenset(entities),
        quoted=frozenset(quoted),
    )


def check_risk_features(cached: RiskFeatures, query: RiskFeatures) -> GuardDecision:
    """Compare pre-extracted risk feature sets and reject unsafe mismatches."""
    if cached.numbers != query.numbers:
        return GuardDecision(allowed=False, reason="number_mismatch")
    if cached.negations != query.negations:
        return GuardDecision(allowed=False, reason="negation_mismatch")
    for group in set(cached.antonyms) & set(query.antonyms):
        if cached.antonyms[group] != query.antonyms[group]:
            return GuardDecision(allowed=False, reason="antonym_mismatch")
    if cached.quoted != query.quoted:
        return GuardDecision(allowed=False, reason="quoted_mismatch")
    if cached.entities != query.entities:
        return GuardDecision(allowed=False, reason="entity_mismatch")
    return GuardDecision(allowed=True)


def check_semantic_guard(cached_prompt: str, query_prompt: str) -> GuardDecision:
    """Pure function verifying a candidate semantic cache match against risk mismatches."""
    return check_risk_features(
        extract_risk_features(cached_prompt),
        extract_risk_features(query_prompt),
    )
