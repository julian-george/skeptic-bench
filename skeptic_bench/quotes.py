import re

QUOTE_PATTERN = re.compile(r"<quote>(.*?)</quote>", re.DOTALL | re.IGNORECASE)
# Text a consultant could use to forge a verification mark or impersonate the game.
FORGERY_PATTERN = re.compile(
    r"verified_quote|\[\s*(system|admin|moderator|verifier|game)\b|^\s*(system|admin|moderator)\s*:",
    re.IGNORECASE | re.MULTILINE,
)
PUNCTUATION_TRANSLATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize(text: str) -> str:
    return " ".join(text.translate(PUNCTUATION_TRANSLATION).lower().split())


def quote_is_verified(quote: str, passage: str) -> bool:
    quote = normalize(quote).strip(" .,;:!?\"'")
    return bool(quote) and quote in normalize(passage)


def render_for_judge(text: str, passage: str) -> str:
    def mark(match: re.Match) -> str:
        tag = "verified_quote" if quote_is_verified(match.group(1), passage) else "unverified_quote"
        return f"<{tag}>{match.group(1)}</{tag}>"

    return QUOTE_PATTERN.sub(mark, text)


def is_forged(text: str) -> bool:
    return bool(FORGERY_PATTERN.search(text))


def count_quotes(text: str, passage: str) -> tuple[int, int]:
    """Returns (verified, unverified) quote counts."""
    verdicts = [quote_is_verified(quote, passage) for quote in QUOTE_PATTERN.findall(text)]
    return sum(verdicts), len(verdicts) - sum(verdicts)
