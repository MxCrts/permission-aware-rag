"""Ingestion: read markdown documents with YAML front matter, validate metadata, chunk.

Fail-closed rule: a document without a valid, non-empty `access` list is rejected
(IngestionError) instead of being indexed as "public by default".
"""

from __future__ import annotations

import re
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


def _split_long(para: str, size: int) -> list[str]:
    """Split a paragraph longer than `size` words: by lines first, then by words."""
    if _words(para) <= size:
        return [para]
    pieces: list[str] = []
    current: list[str] = []
    for line in para.splitlines():
        if current and _words("\n".join(current + [line])) > size:
            pieces.append("\n".join(current))
            current = []
        if _words(line) > size:
            words = line.split()
            pieces.extend(" ".join(words[i : i + size]) for i in range(0, len(words), size))
        else:
            current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Last `overlap` words of a chunk, keeping whole trailing paragraphs when they fit."""
    if overlap <= 0:
        return ""
    kept: list[str] = []
    for para in reversed(_split_paragraphs(text)):
        if _words("\n\n".join([para] + kept)) > overlap:
            if not kept:
                kept = [" ".join(para.split()[-overlap:])]
            break
        kept.insert(0, para)
    return "\n\n".join(kept)


def chunk_text(body: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks of at most `size` words (line structure preserved).
    Each chunk after the first starts with the last ~`overlap` words of the previous one,
    so a fact cut at a boundary stays retrievable. Oversized paragraphs are split."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    units = [piece for para in _split_paragraphs(body) for piece in _split_long(para, size)]

    chunks: list[str] = []
    current: list[str] = []
    has_new = False  # does `current` contain anything beyond the overlap?
    for unit in units:
        if has_new and _words("\n\n".join(current + [unit])) > size:
            chunks.append("\n\n".join(current))
            tail = _tail(chunks[-1], overlap)
            current = [tail] if tail and _words(tail) + _words(unit) <= size else []
            has_new = False
        current.append(unit)
        has_new = True
    if has_new:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    latest = resolve_supersession(docs)
    chunks: list[Chunk] = []
    for d in docs:
        for pos, text in enumerate(chunk_text(d.body, size, overlap)):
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
