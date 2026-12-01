"""
Data structures for the question segmentation/parsing layer.

This layer reads ONLY from SourceDocument/PageExtraction (schemas.py) --
never from raw files. Its job: turn page-shaped text into
question-shaped records, using pure text-structure parsing (regex,
line/block heuristics). No LLM calls happen here -- that's a later,
separate stage, same "don't collapse stages" discipline as the rest of
the pipeline.

Same "flag, don't repair" principle as text_quality.py:
  - source_answer (parsed from an answer-key page) and verified_answer
    (filled in by a future verification stage) are kept permanently
    separate. Nothing here ever guesses verified_answer.
  - Anything ambiguous, conflicting, or malformed becomes a structured
    anomaly or Suggestion, never a silent repair or a dropped record.

subtopic/taxonomy: still explicitly out of scope. QuestionDocument
carries subject/topic straight through from SourceDocument; subtopic
stays null.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class QuestionType(str, Enum):
    MCQ = "mcq"
    FILL_IN_BLANK = "fill_in_blank"
    MATCHING = "matching"


class SourceSpan(BaseModel):
    """Where in the source document a piece of content came from.

    `pages` is a list (not a single int) specifically so a question
    that starts on one page and finishes on the next can carry both
    page numbers -- multi-page stitching produces a SourceSpan with
    len(pages) > 1 rather than picking just one page and losing the
    other.
    """

    pages: list[int]


class Option(BaseModel):
    """One answer choice in an MCQ."""

    label: str  # as it appeared in source: "a", "A", "1", etc. -- not normalized to a fixed set
    text: str
    # qextract: how the label was read -- "text" (printed), "glyph" (a
    # circled/boxed graphic recognised by OCR) or "inline" (split out of a
    # line holding several options). Additive; None on older records.
    label_source: Optional[str] = None


class MatchingPair(BaseModel):
    """One left/right pair in a matching-section sub-question, as
    presented in column (A) / column (B) form. Kept as raw source
    pairs -- this is NOT the answer key; the correct pairing (if any)
    comes from a MODEL ANSWERS block and is attached as source_answer,
    same as MCQ/fill-in-blank.
    """

    left_label: str  # "1", "2", ... from column (A)
    left_text: str
    right_label: str  # "A", "B", ... from column (B)
    right_text: str


class Suggestion(BaseModel):
    """A non-binding hint generated during parsing -- e.g. 'this
    garbled answer-key token is probably question 50, based on its
    position in the sequence'. Suggestions never get written into
    canonical fields automatically; a human or a later stage decides
    whether to accept one.
    """

    kind: str  # e.g. "answer_key_ocr_correction", "possible_duplicate"
    message: str
    confidence: Optional[float] = None


class UnmatchedAnswerKeyEntry(BaseModel):
    """An answer-key line that couldn't be confidently tied to a
    question number -- e.g. the 'so-' OCR glitch instead of '50-'.
    Recorded as its own top-level record rather than silently dropped
    or silently guessed into a question's source_answer.
    """

    raw_token: str  # the raw key text as it appeared, e.g. "so-"
    raw_value: str  # the answer value paired with it, e.g. "c"
    section_type: QuestionType
    page: int
    suggestions: list[Suggestion] = Field(default_factory=list)


class ExtractionProvenance(BaseModel):
    """How a record was extracted -- additive, optional, never used for routing.

    `method` is one of: "builtin" (segmentation.py's hand-written
    parsers), "layout_profile" (a stored, previously validated layout
    profile), "ai_discovered_layout" (a profile inferred by the AI for
    this very document and validated on it).

    Line refs look like "p7:12": page 7, 12th non-empty line of that
    page's reconstructed text (counted BEFORE running-header/footer
    stripping, so they can be located in the SourceDocument JSON). They
    are only filled by the layout-profile engine; builtin records carry
    page spans only (SourceSpan), as before.
    """

    method: str
    profile_id: Optional[str] = None
    profile_state: Optional[str] = None
    first_line_ref: Optional[str] = None
    last_line_ref: Optional[str] = None
    answer_ref: Optional[str] = None  # where source_answer was read from


class AnswerEvidence(BaseModel):
    """One piece of evidence for source_answer, as found in the source.

    kind: key_table (a separate key: list/table/strip), answer_line
    ("Answer: b" under the question), side_mark (an isolated letter beside
    the question), marked_option (an option flagged by * / check mark or
    by a style that differs from all its siblings).
    """

    kind: str
    value: str
    ref: Optional[str] = None  # "p36:r812" = page 36, global row 812
    block_title: Optional[str] = None
    ocr_confidence: Optional[float] = None


class ChapterInfo(BaseModel):
    index: int  # 1-based, order of appearance
    title: Optional[str] = None
    heading_path: list[str] = Field(default_factory=list)  # outer -> inner headings seen
    question_count: int = 0
    first_page: Optional[int] = None
    key_blocks: list[str] = Field(default_factory=list)  # titles/refs of aligned key blocks


class LayoutResolution(BaseModel):
    """Document-level record of how the layout was understood. Additive."""

    method: str  # builtin | layout_profile | ai_discovered_layout | unresolved
    profile_id: Optional[str] = None
    profile_state: Optional[str] = None
    validation_verdict: str = "unknown"  # pass | weak | fail
    validation_score: float = 0.0
    checks: list[dict] = Field(default_factory=list)
    considered: list[dict] = Field(default_factory=list)  # every candidate tried
    ai_model: Optional[str] = None
    ai_attempts: int = 0
    ai_cache_hit: bool = False
    notes: list[str] = Field(default_factory=list)
    resolved_at: Optional[str] = None


class QuestionRecord(BaseModel):
    """One parsed question, of whatever type."""

    question_id: str  # f"{document_id}-q{stable_index}"
    document_id: str
    section_type: QuestionType

    # The number as printed in the source (string, not int -- some
    # sources print "4" for a matching sub-question restart, and OCR
    # glitches like "so-" belong in UnmatchedAnswerKeyEntry, not here).
    question_number: str

    # Chapter/section heading this question sits under, for documents
    # where numbering restarts per chapter ("Spinal cord", "Brain stem",
    # ...). Pure provenance read from the source -- NOT the project's
    # subtopic (that stays a human-assigned null). None when the
    # document has no such grouping, or the heading couldn't be found.
    group_label: Optional[str] = None

    question_text: str
    options: list[Option] = Field(default_factory=list)
    matching_pairs: list[MatchingPair] = Field(default_factory=list)

    # Parsed straight from a MODEL ANSWERS block, kept as source text
    # (e.g. "b", "Anatomical position", "1-B,2-C,3-D,4-A,5-E"). Never
    # hand-edited, never used as a stand-in for verified_answer.
    source_answer: Optional[str] = None

    # Reserved for a future verification stage. Always null here --
    # this layer has no way to verify anything and must not pretend to.
    verified_answer: Optional[str] = None

    # ---- Human verification stage (Layer 4) -- additive, optional ----
    # Set only by review_server.py when a human reviewer submits a
    # decision for this record. verified_at is None means "not yet
    # reviewed by a human" -- same "silence is never confidence"
    # convention as ai_reviewed_at. verification_note is free text for
    # whatever the reviewer wants to record (why they changed the
    # answer, that they couldn't resolve it and are escalating it,
    # etc.) -- never parsed or acted on by code, purely for a human
    # reading it later.
    verified_at: Optional[str] = None
    verification_note: Optional[str] = None

    # ---- Structural review (Layer 4 addition) -- additive, optional ----
    # These exist alongside verified_answer, not instead of it: a
    # question can be answer-correct but structurally broken (garbled
    # question text) or structurally fine but answer-uncertain, and a
    # reviewer needs to be able to record either independently. Same
    # "never overwrite the original" discipline as everywhere else --
    # question_text/options/matching_pairs above stay exactly what
    # segmentation produced, so a reviewer (or anyone auditing later)
    # can always see what was originally parsed and what a human
    # corrected it to.
    #
    # duplicate_of_question_id: set when a reviewer recognizes this
    # question as a repeat of another one elsewhere -- possibly in a
    # different document (e.g. the same exam bank reused across files).
    # Points at the OTHER question's question_id. This is deliberately
    # not a count -- storing a manually-maintained duplicate count
    # invites drift the moment a third copy turns up. The count is
    # always computed fresh (by whatever reads this field, e.g.
    # review_server.py) by asking "how many questions in the whole
    # corpus have duplicate_of_question_id pointing at the same root
    # question, plus the root itself" -- so it can never go stale.
    # Marking a question as a duplicate does NOT excuse it from also
    # needing verified_answer -- each copy may have independently
    # correct or incorrect source_answer/verified_answer, so both are
    # still tracked per-record.
    duplicate_of_question_id: Optional[str] = None

    # verified_question_text / verified_options / verified_matching_pairs:
    # a reviewer's corrected version of a structurally broken field
    # (e.g. question_text that looped/duplicated itself, or an option
    # list with repeated labels). None means "reviewer hasn't supplied
    # a correction" -- a later stage reads the verified_* value if
    # present, otherwise falls back to the original. The original
    # field is NEVER edited in place.
    verified_question_text: Optional[str] = None
    verified_options: Optional[list[Option]] = None
    verified_matching_pairs: Optional[list[MatchingPair]] = None

    # Stamped whenever a reviewer touches any of the structural fields
    # above (duplicate_of_question_id, verified_question_text,
    # verified_options, verified_matching_pairs). Independent of
    # verified_at -- a reviewer might fix structure without yet having
    # an opinion on the answer, or vice versa. Same "silence is never
    # confidence" convention as verified_at/ai_reviewed_at.
    structural_reviewed_at: Optional[str] = None

    source_spans: list[SourceSpan] = Field(default_factory=list)

    # How this record was extracted (builtin parser vs layout profile vs
    # AI-discovered layout). Additive; None on records from older runs.
    extraction: Optional[ExtractionProvenance] = None

    # Structured anomalies (e.g. "multi_block_answer_conflict",
    # "mid_question_duplicate_content") -- deduplicated, never silently
    # repaired away.
    anomalies: list[str] = Field(default_factory=list)
    suggestions: list[Suggestion] = Field(default_factory=list)

    # ---- AI Parser stage (Layer 3) -- all additive, all optional ----
    # This stage never re-parses or touches question_text/options/
    # matching_pairs/source_answer above; it only adds a judgment pass
    # on top of segmentation's already-structured output. A None value
    # here means "not yet reviewed" (or a review attempt that failed
    # and was left for retry) -- it never means "reviewed and found
    # perfect". Routing to auto-import vs needs-review is computed by
    # ai_parser.py from these fields plus `anomalies` above; it is not
    # stored as its own field so it's always freshly derived, never
    # stale.
    ai_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ai_concerns: list[str] = Field(default_factory=list)
    ai_notes: Optional[str] = None
    ai_model_used: Optional[str] = None
    ai_reviewed_at: Optional[str] = None

    # ---- Answer-correctness stage (answer_check.py) -- additive, optional ----
    # A SECOND-OPINION from a hosted LLM on whether the answer key is
    # factually right, plus an explanation. Entirely separate from the
    # ai_* fields above (those judge parse STRUCTURE only) and from
    # source_answer / verified_answer (never touched by this stage).
    # None / empty means "not checked yet", never "checked and fine".
    #
    # check_given_answer: the answer that was actually checked
    #   (verified_answer if a human set one, else source_answer).
    # check_agrees: derived deterministically in answer_check.py by
    #   comparing check_suggested_answer to check_given_answer -- the
    #   model's own "agrees" flag is not trusted over that comparison.
    # check_suggested_answer: the option label the model believes is
    #   correct. check_explanation and check_why_others_wrong describe
    #   THAT option, so they explain the key only when check_agrees.
    # check_input_hash: fingerprint of (text, options, answer) at check
    #   time; if a reviewer edits any of them the check is redone.
    check_given_answer: Optional[str] = None
    check_agrees: Optional[bool] = None
    check_suggested_answer: Optional[str] = None
    check_explanation: Optional[str] = None
    check_why_others_wrong: Optional[dict[str, str]] = None
    check_concerns: list[str] = Field(default_factory=list)
    check_model_used: Optional[str] = None
    check_input_hash: Optional[str] = None
    check_reviewed_at: Optional[str] = None
    # Jury mode (answer_check.py, several independent models answer
    # BLIND -- none of them is shown the key):
    # check_status: confirmed | majority | key_likely_wrong | contested |
    #   proposed | no_consensus | explained (a human already set
    #   verified_answer, so only an explanation was generated).
    # check_votes: juror name -> option label it picked (None = it said
    #   no option is correct). check_model_used lists the jurors.
    check_status: Optional[str] = None
    check_votes: Optional[dict[str, Optional[str]]] = None

    # ---- qextract (layout-independent extractor) -- additive, optional ----
    # code follows the MediQ reference coding: SUBJECT-MODULE-CHAPTER-NUMBER,
    # e.g. "AN-NEC-03-07" = Anatomy, Neck, 3rd chapter of this document,
    # question printed as 7. Unique inside a document; question_id prefixes
    # it with the document id so it is unique across the corpus.
    code: Optional[str] = None
    chapter_index: Optional[int] = None
    chapter_title: Optional[str] = None
    section_heading: Optional[str] = None
    # provenance printed next to the question, normalised ("2019",
    # "DEPT BOOK", "IPKA", "COMMON", "BATCH 194", "PREVIOUS YEARS") and raw.
    source_tags: list[str] = Field(default_factory=list)
    source_tags_raw: list[str] = Field(default_factory=list)
    source_code: Optional[str] = None  # a question code printed in the source itself
    # explanation ONLY when printed in the source (never generated here;
    # generated explanations live in check_explanation).
    explanation: Optional[str] = None
    answer_evidence: list[AnswerEvidence] = Field(default_factory=list)
    # text inside the question region that is neither stem, option, answer
    # nor explanation -- kept verbatim and flagged, never dropped.
    unclassified_text: Optional[str] = None
    extraction_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class QuestionDocument(BaseModel):
    """Output of the segmentation stage for one SourceDocument."""

    document_id: str
    original_filename: str
    subject: Optional[str] = None
    topic: Optional[str] = None
    subtopic: Optional[str] = None  # still a placeholder -- not this layer's job

    questions: list[QuestionRecord] = Field(default_factory=list)
    unmatched_answer_key_entries: list[UnmatchedAnswerKeyEntry] = Field(
        default_factory=list
    )

    # Document-level parsing anomalies not tied to one question, e.g.
    # "no_sections_detected", "duplicate_MODEL_ANSWERS_block_conflict".
    document_anomalies: list[str] = Field(default_factory=list)

    # How the layout of this document was resolved (adaptive layer).
    # Additive; None on documents segmented by plain segmentation.py.
    layout_resolution: Optional[LayoutResolution] = None

    # ---- qextract -- additive, optional ----
    module: Optional[str] = None  # e.g. "205" from "Anatomy | 205 | Neck | Galal.pdf"
    author: Optional[str] = None  # e.g. "Galal"
    file_hash: Optional[str] = None
    extractor_version: Optional[str] = None
    chapters: list[ChapterInfo] = Field(default_factory=list)
    extraction_report: Optional[dict] = None

    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    def compute_rollup(self) -> None:
        reasons: list[str] = list(self.document_anomalies)
        for q in self.questions:
            for a in q.anomalies:
                reasons.append(f"{q.question_id}:{a}")
        for u in self.unmatched_answer_key_entries:
            reasons.append(f"unmatched_answer_key:{u.raw_token}@p{u.page}")
        self.review_reasons = reasons
        self.needs_review = len(reasons) > 0
