# Span-verify rate (interview evidence extraction)

**What this measures.** The fraction of evidence quotes the model extracted that pass the adapter's verbatim grounding check (the quote appears in the student's own turns). It does NOT measure whether a quote was tagged to the right dimension, indicator, polarity or strength: grounding is not validity.

**Definitions.**

- `E`: evidence items the model emitted (after JSON/schema parse)
- `V`: items that passed the adapter's verbatim grounding check = E - all rejected items (verbatim is the adapter's last rejection check; excluded items passed it)
- `span_verify_rate`: V / E
- `verbatim`: quote is a substring of the student's turns after normalize_text (casefold, curly->straight quotes, whitespace collapsed); no fuzzy matching

**Transcripts.** T = 20, **synthetic** (`eval/transcripts/synthetic_v2`): the real interviewer (`/conversation/start` + `/turn`) interviewing a Gemini-simulated student persona. Model-written student text may make grounding look cleaner than real speech would. Hashes are in `MANIFEST.json`.

## Condition `prod_t0.1`: gemini-3.1-flash-lite, temperature 0.1 (production 0.1), K = 3

| run | E | V | span-verify rate | not_verbatim | other rejects | contradicting | duplicate | over_cap |
|---|---|---|---|---|---|---|---|---|
| 1 | 138 | 135 | 97.83% | 3 | 0 | 3 | 0 | 0 |
| 2 | 143 | 142 | 99.30% | 1 | 0 | 2 | 0 | 1 |
| 3 | 136 | 135 | 99.26% | 1 | 0 | 2 | 0 | 0 |

Mean over runs: **98.80%** (min 97.83%, max 99.30%). Pooled: 412/417 = 98.80%.
Identical raw model output across the K runs: 3/20 transcripts.
Transcripts with mean E <= 3: none.

## Provenance

- git: `feat/interview-path` @ `2afb13bb1b27315cdf3a463979571e620902496b`; pipeline files modified vs commit: none
- google-genai 2.21.0, Python 3.12.10
- commands:
  - `python3 -m eval.span_verify generate --set synthetic_v2 --results extraction_eval_synthetic --db <scratch.db>`
  - `python3 -m eval.span_verify extract --set synthetic_v2 --results extraction_eval_synthetic --db <scratch.db> --condition prod_t0.1 --k 3`
  - `python3 -m eval.span_verify measure --set synthetic_v2 --results extraction_eval_synthetic`
