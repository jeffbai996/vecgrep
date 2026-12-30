from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

from ..store import CorpusError, CorpusRegistry


class IndexRequest(BaseModel):
    visual_key: str | None = None
    source: str | None = Field(default=None, description="File path, directory, or URL")
    sources: list[str] | None = Field(default=None, description="Batch of local file paths for one corpus")
    corpus: str
    chunker: str = "sentence_window"
    force: bool = False
    # Reprocess unchanged sources, embedding only chunks whose embedded text changed.
    refresh: bool = False
    include: str | None = None  # filename glob for directory indexing, e.g. "*.md"

    @field_validator("corpus")
    @classmethod
    def _validate_corpus(cls, v: str) -> str:
        try:
            CorpusRegistry.validate_user_name(v)
        except CorpusError as exc:
            raise ValueError(str(exc)) from exc
        return v

    @model_validator(mode="after")
    def _require_source_or_sources(self) -> IndexRequest:
        has_single = bool(self.source and self.source.strip())
        has_batch = bool(self.sources and any(s and s.strip() for s in self.sources))
        if not has_single and not has_batch:
            raise ValueError("Provide either 'source' or a non-empty 'sources' list")
        return self


class IndexResponse(BaseModel):
    docs: int
    chunks: int
    skipped: int = 0
    failed: list[str] = []     # "<source_id>: <error>" per document the chunker raised on


class SearchRequest(BaseModel):
    query: str
    corpus: str | None = None
    corpora: list[str] | None = None
    top_k: int | None = Field(None, ge=1, le=500)
    mode: str = "hybrid"
    rerank: bool = False  # opt-in: benchmark showed +127ms tax + quality wash on default-on
    rerank_model: str | None = None
    # Score at most this many candidates. The server's own limit still applies;
    # a request can only ask for fewer.
    rerank_pool: int | None = Field(None, ge=1, le=500)
    filters: list[str] = []
    explain: bool = False
    # Breadth mode: top full_k hits keep context; the rest degrade to
    # one-line stubs (see SearchStub) until ~token_ceiling estimated tokens.
    budget: bool = False
    full_k: int = Field(8, ge=0, le=100)
    # Keep the REST API's breadth ceiling aligned with the service default;
    # the human UI explicitly requests 40 for a useful dense first page.
    max_total: int = Field(100, ge=1, le=100)
    token_ceiling: int = Field(4000, ge=100, le=20000)

    @model_validator(mode="after")
    def validate_budget_shape(self) -> SearchRequest:
        if self.full_k > self.max_total:
            raise ValueError("full_k cannot exceed max_total")
        if self.corpus is not None and self.corpora is not None:
            raise ValueError("corpus and corpora are mutually exclusive")
        if self.corpora is not None and not self.corpora:
            raise ValueError("corpora cannot be empty")
        return self


class SearchHit(BaseModel):
    similarity_pct: float
    chunk: str
    context_before: str
    context_after: str
    source_id: str
    corpus: str
    metadata: dict
    # Deterministic chunk id — pass to GET /api/chunk/{corpus}/{chunk_id} to
    # fetch a wider context window.
    chunk_id: str = ""
    matched_by: list[str] = []
    doc_timestamp: float | None = None
    # Precise anchors: 1-based inclusive line range + compact citation string
    # ("path#L12-L24") so a caller can cite/re-open the exact region.
    line_start: int | None = None
    line_end: int | None = None
    anchor: str = ""
    # Going-forward names: relevance_pct == similarity_pct (compat alias);
    # relevance_label is the qualitative bucket (exact/strong/related/weak).
    relevance_pct: float = 0.0
    relevance_label: str = ""
    explain: dict = {}
    # Deployment-defined origin stamp (source_labels.json) — e.g. the
    # agent/host that owns this source's channel. None when unmapped.
    source_label: str | None = None


class SearchStub(BaseModel):
    """A one-line result reference (budget mode's tail tier): no context
    windows. Expand via GET /api/chunk/{corpus}/{chunk_id}."""
    chunk_id: str
    corpus: str
    source_id: str
    doc_timestamp: float | None = None
    snippet: str
    similarity_pct: float
    # `similarity_pct` is the legacy compatibility name. In hybrid mode this
    # is a calibrated relevance display, not raw vector cosine.
    relevance_pct: float
    relevance_label: str
    matched_by: list[str] = Field(default_factory=list)
    scores: dict = Field(default_factory=dict)


class ChunkWindow(BaseModel):
    """Expanded context around a chunk. Returned by GET /api/chunk."""
    corpus: str
    chunk_id: str
    source_id: str
    chunk_start: int
    chunk_end: int
    before: str
    chunk: str
    after: str
    source_length: int
    # Echoes the requested window (in chars) or -1 for full source.
    window: int


class Calibration(BaseModel):
    """The score-display calibration the server used for this corpus's model, so
    the web UI's client-side re-derivation of similarity_pct matches the server
    instead of drifting from a hardcoded default."""
    cosine_center: float
    cosine_slope: float
    bm25_top: float
    bm25_floor: float


class TimelineRequest(BaseModel):
    query: str
    corpus: str | None = None
    top_k: int = Field(10, ge=1, le=100)
    max_groups: int = Field(4, ge=1, le=20)
    padding: int = Field(1200, ge=0, le=20000)
    mode: str = "hybrid"
    filters: list[str] = []


class CompareRequest(BaseModel):
    query: str = Field(min_length=1)
    corpus: str = Field(min_length=1)
    a_after: str | None = None
    a_before: str | None = None
    b_after: str | None = None
    b_before: str | None = None
    top_k: int = Field(8, ge=1, le=100)
    mode: str = "hybrid"


class IncidentRequest(BaseModel):
    query: str
    corpus: str | None = None
    mode: str = "hybrid"
    filters: list[str] = []


class BrowseRequest(BaseModel):
    corpus: str
    channel: str | None = None
    date: str | None = None
    source_path: str | None = None
    since: str | None = None
    until: str | None = None
    # The REST boundary must always enforce a finite response window. The
    # service accepts None for trusted in-process callers, but accepting JSON
    # null here would let remote callers bypass this cap entirely.
    tail: int = Field(default=100, ge=1, le=1000)


class TimelineEvent(BaseModel):
    speaker: str
    time: str
    text: str


class TimelineGroup(BaseModel):
    """One source file's contiguous slice, parsed into chronological events.
    slice_text is set only when the source isn't a transcript (no events)."""
    corpus: str
    source_id: str
    doc_timestamp: float | None = None
    slice_start: int
    slice_end: int
    events: list[TimelineEvent]
    slice_text: str = ""


class SearchWarningOut(BaseModel):
    corpus: str
    code: str
    message: str


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    # Budget mode only: the stub tail below the full-context hits.
    stubs: list[SearchStub] = Field(default_factory=list)
    calibration: Calibration | None = None
    warnings: list[SearchWarningOut] = Field(default_factory=list)
    # Server-side wall time. A slow search and a slow NETWORK look identical
    # from the browser, and "it took a minute" is not a bug report anyone can
    # act on. This is the server's own answer, so a gap
    # between it and what the page felt is the round trip, not the retrieval.
    took_ms: int | None = None
    # Where took_ms went: admit / embed / vector / bm25 (summed over corpora searched
    # in parallel), retrieve / rerank_wait / rerank / total (wall clock), and corpora.
    # Budget mode leaves it empty.
    timings_ms: dict[str, float] = Field(default_factory=dict)


class CorpusOut(BaseModel):
    name: str
    embed_backend: str
    embed_model: str
    dim: int
    chunker: str
    doc_count: int
    chunk_count: int
    sources: list[str]
    created_at: float
    updated_at: float
    decay_half_life_days: float | None = None
    rank_weight: float = 1.0
    bm25_weight: float | None = None
    description: str = ""
    use_for: list[str] = Field(default_factory=list)
    avoid_for: list[str] = Field(default_factory=list)


class CorpusContextRequest(BaseModel):
    description: str = Field(default="", max_length=500)
    use_for: list[str] = Field(default_factory=list, max_length=8)
    avoid_for: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_hints(self) -> CorpusContextRequest:
        self.description = self.description.strip()
        self.use_for = [hint.strip() for hint in self.use_for]
        self.avoid_for = [hint.strip() for hint in self.avoid_for]
        for label, hints in (("use_for", self.use_for), ("avoid_for", self.avoid_for)):
            if any(not hint for hint in hints):
                raise ValueError(f"{label} hints cannot be empty")
            if any(len(hint) > 240 for hint in hints):
                raise ValueError(f"each {label} hint must be at most 240 characters")
        return self


class WeightRequest(BaseModel):
    # None / omitted resets to neutral 1.0; a finite positive number sets the weight.
    weight: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Bm25WeightRequest(BaseModel):
    # None / omitted clears the override; a finite number >= 0 sets the weight.
    weight: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class DecayRequest(BaseModel):
    # None / omitted disables decay; a finite positive number sets the half-life.
    half_life_days: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class ConfigOut(BaseModel):
    home: str
    ollama_url: str
    embed_model: str
    openai_configured: bool
    api_host: str
    api_port: int
    default_top_k: int
