"""Tokenisation shared by BM25 and the extractive FakeLLM."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if of to in on at for from by with without about as is are was were be
    been being do does did done have has had i me my we our you your he she it its they them their
    this that these those there here what which who whom whose when where why how can could should
    would will shall may might must not no yes so than then too very just also any all each every
    into out up down over under again more most some such only own same other s t don get got
    please tell know need want like""".split()
)

_TOKEN = re.compile(r"[a-z0-9€]+(?:[.,][0-9]+)*")


def _stem(token: str) -> str:
    # Deliberately tiny stemmer: plural/possessive "s". Enough for policy English.
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return [_stem(t) for t in tokens if t not in STOPWORDS]
