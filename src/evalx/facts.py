"""Does an answer state a fact? Plain text matching, so it is free and repeatable."""

import re


def plain(text):
    text = text.lower().replace("\u2019", "'")
    # Answers are markdown, and "must **not**" says "must not".
    text = re.sub(r"[*`]", "", text)
    # "15,00,000" is 1500000, and "1-hour" is "1 hour".
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[-\u2010-\u2015\u00a0]", " ", text)
    return " ".join(text.split())


def has_fact(text, fact):
    """fact is one wording, or several joined by "|". Parts of words do not count."""
    text = plain(text)
    return any(
        re.search(rf"(?<![\w.]){re.escape(plain(wording))}(?!\w|\.\d)", text)
        for wording in fact.split("|")
    )
