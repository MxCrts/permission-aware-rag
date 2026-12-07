"""Plain data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    id: str
    department: str
    title: str
    author: str
    date: str  # ISO date, YYYY-MM-DD
    version: str
    access: tuple[str, ...]
    body: str
    path: str
    supersedes: str | None = None
    classification: str = "internal"


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a document. Carries ALL document metadata so that access
    control and freshness can be decided per chunk, without looking anything up."""

    chunk_id: str
    doc_id: str
    position: int
    text: str
    department: str
    title: str
    author: str
    date: str
    version: str
    access: tuple[str, ...]
    classification: str = "internal"
    superseded_by: str | None = None  # id of the latest document replacing this one

    @property
    def index_text(self) -> str:
        """Text used for indexing: the title is prepended so short chunks keep their topic."""
        return f"{self.title}\n{self.text}"

    @property
    def is_superseded(self) -> bool:
        return self.superseded_by is not None

    def source_label(self) -> str:
        return f"{self.title} (v{self.version}, {self.date})"


@dataclass(frozen=True)
class User:
    id: str
    name: str
    groups: frozenset[str]
    active: bool


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    dense_similarity: float = 0.0


@dataclass
class FreshnessNotice:
    old_doc_id: str
    old_label: str
    new_doc_id: str | None
    new_label: str | None

    def message(self) -> str:
        if self.new_label:
            return (
                f"Version conflict: '{self.old_label}' is superseded by '{self.new_label}'. "
                "The older version may contradict the current one; only the current version was used."
            )
        return f"Warning: '{self.old_label}' is marked as superseded and may be outdated."


@dataclass
class RetrievalResult:
    user: User
    query: str
    mode: str
    chunks: list[RetrievedChunk]
    notices: list[FreshnessNotice] = field(default_factory=list)
    searchable_chunks: int = 0
    filtered_by_acl: int = 0
    dropped_superseded: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top_similarity(self) -> float:
        return max((c.dense_similarity for c in self.chunks), default=0.0)


@dataclass(frozen=True)
class Citation:
    index: int
    doc_id: str
    title: str
    version: str
    date: str

    def render(self) -> str:
        return f"[{self.index}] {self.title} (v{self.version}, {self.date}) - {self.doc_id}"


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    abstained: bool
    backend: str
