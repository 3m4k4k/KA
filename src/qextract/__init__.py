"""Layout-independent question extraction (qextract).

Pipeline (each stage is a pure function of the previous one's output):

    PDF ──► layout.py      positioned, styled text segments per page
                           (PDF text layer + OCR for image-only pages and for
                            text that lives inside images), furniture
                            (running headers/footers/watermarks) marked,
                            column-aware reading order, visual rows.
        ──► structure.py   generic structure inference over rows:
                           question numbering, option-label sequences,
                           chapters (numbering restarts + headings),
                           provenance tags, explanations.
        ──► keys.py        answer evidence of every kind that can be read
                           from geometry/text without knowing the layout:
                           key tables/lists (number→letter on one visual row),
                           inline "Answer: b" lines, side-column marks, and
                           key-block → chapter alignment.
        ──► validate.py    per-question and per-document checks; anything
                           uncertain becomes an anomaly (flag, never repair).
        ──► build.py       QuestionDocument (question_schemas.py), MediQ-style
                           question codes (AN-NEC-03-07).

Nothing in here knows about any particular professor, file, or template.
"""

EXTRACTOR_VERSION = "qextract-1.0"
