"""Ingestion: read markdown documents with YAML front matter, validate metadata, chunk.

Fail-closed rule: a document without a valid, non-empty `access` list is rejected
(IngestionError) instead of being indexed as "public by default".
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import yaml

from .models import Chunk, Document

REQUIRED_FIELDS = ("id", "department", "title", "author", "date", "version", "access")
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)


class IngestionError(ValueError):
    pass


def parse_document(text: str, path: str = "<memory>") -> Document:
    match = _FRONT_MATTER.match(text)
    if not match:
        raise IngestionError(f"{path}: missing YAML front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()

    missing = [f for f in REQUIRED_FIELDS if meta.get(f) in (None, "", [])]
    if missing:
        raise IngestionError(f"{path}: missing required metadata {missing}")
    access = meta["access"]
    if not isinstance(access, list) or not all(isinstance(g, str) and g for g in access):
        raise IngestionError(f"{path}: 'access' must be a non-empty list of group names")

    return Document(
        id=str(meta["id"]),
        department=str(meta["department"]),
        title=str(meta["title"]),
        author=str(meta["author"]),
        date=str(meta["date"]),  # YAML parses dates; str() gives ISO format back
        version=str(meta["version"]),
        access=tuple(sorted(set(access))),
        body=body,
        path=path,
        supersedes=str(meta["supersedes"]) if meta.get("supersedes") else None,
        classification=str(meta.get("classification", "internal")),
    )


def load_documents(corpus_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(corpus_dir.rglob("*.md")):
        docs.append(parse_document(path.read_text(encoding="utf-8"), str(path.relative_to(corpus_dir))))
    ids = [d.id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise IngestionError(f"duplicate document ids: {sorted(dupes)}")
    return docs


def resolve_supersession(docs: list[Document]) -> dict[str, str]:
    """Map every superseded doc id to the LATEST doc that replaces it (follows chains)."""
    by_id = {d.id: d for d in docs}
    replaced_by: dict[str, str] = {}
    for d in docs:
        if d.supersedes:
            if d.supersedes not in by_id:
                raise IngestionError(f"{d.id} supersedes unknown document {d.supersedes}")
            if d.supersedes in replaced_by:
                raise IngestionError(f"{d.supersedes} is superseded by two documents")
            replaced_by[d.supersedes] = d.id

    latest: dict[str, str] = {}
    for old in replaced_by:
        current, seen = replaced_by[old], {old}
        while current in replaced_by:
            if current in seen:
                raise IngestionError(f"supersession cycle involving {current}")
            seen.add(current)
            current = replaced_by[current]
        latest[old] = current
    return latest


def _split_paragraphs(body: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def _words(text: str) -> int:
    return len(text.split())


Length = Callable[[str], int]


def _pack_words(words: list[str], fits: Callable[[str], bool]) -> list[str]:
    """Greedily pack words into pieces that each satisfy `fits` (a single word is always kept)."""
    pieces: list[str] = []
    current: list[str] = []
    for w in words:
        if current and not fits(" ".join(current + [w])):
            pieces.append(" ".join(current))
            current = []
        current.append(w)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_long(para: str, fits: Callable[[str], bool]) -> list[str]:
    """Split a paragraph that does not fit: by lines first, then by words."""
    if fits(para):
        return [para]
    pieces: list[str] = []
    current: list[str] = []
    for line in para.splitlines():
        if current and not fits("\n".join(current + [line])):
            pieces.append("\n".join(current))
            current = []
        if not fits(line):
            pieces.extend(_pack_words(line.split(), fits))
        else:
            current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _tail(text: str, overlap: int, length: Length = _words) -> str:
    """Last ~`overlap` units (words or tokens) of a chunk, keeping whole trailing paragraphs when they fit."""
    if overlap <= 0:
        return ""
    kept: list[str] = []
    for para in reversed(_split_paragraphs(text)):
        if length("\n\n".join([para] + kept)) > overlap:
            if not kept:
                words = para.split()
                tail: list[str] = []
                for w in reversed(words):
                    if tail and length(" ".join([w] + tail)) > overlap:
                        break
                    tail.insert(0, w)
                kept = [" ".join(tail)]
            break
        kept.insert(0, para)
    return "\n\n".join(kept)


def chunk_text(body: str, size: int, overlap: int, length: Length = _words, prefix: str = "") -> list[str]:
    """Pack paragraphs into chunks with `length(prefix + chunk) <= size` (line structure preserved).

    `length` counts words by default; the index passes the embedding model's token counter and the
    title as `prefix`, so the text that is actually embedded fits the model window (D-035).
    Each chunk after the first starts with the last ~`overlap` units of the previous one,
    so a fact cut at a boundary stays retrievable. Oversized paragraphs are split."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    def fits(text: str) -> bool:
        return length(prefix + text) <= size

    units = [piece for para in _split_paragraphs(body) for piece in _split_long(para, fits)]

    chunks: list[str] = []
    current: list[str] = []
    has_new = False  # does `current` contain anything beyond the overlap?
    for unit in units:
        if has_new and not fits("\n\n".join(current + [unit])):
            chunks.append("\n\n".join(current))
            tail = _tail(chunks[-1], overlap, length)
            current = [tail] if tail and fits("\n\n".join([tail, unit])) else []
            has_new = False
        current.append(unit)
        has_new = True
    if has_new:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_documents(docs: list[Document], size: int, overlap: int, length: Length | None = None) -> list[Chunk]:
    """Chunk every document. With `length` (a token counter), `size` bounds the INDEXED text, i.e. the
    title line plus the chunk (`Chunk.index_text`); without it, `size` counts body words only."""
    latest = resolve_supersession(docs)
    chunks: list[Chunk] = []
    for d in docs:
        texts = (chunk_text(d.body, size, overlap) if length is None
                 else chunk_text(d.body, size, overlap, length=length, prefix=f"{d.title}\n"))
        for pos, text in enumerate(texts):
            chunks.append(
                Chunk(
                    chunk_id=f"{d.id}#{pos}",
                    doc_id=d.id,
                    position=pos,
                    text=text,
                    department=d.department,
                    title=d.title,
                    author=d.author,
                    date=d.date,
                    version=d.version,
                    access=d.access,
                    classification=d.classification,
                    superseded_by=latest.get(d.id),
                )
            )
    return chunks
