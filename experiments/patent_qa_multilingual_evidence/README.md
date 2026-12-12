# Patent evidence in all available abstract languages

For each of the 4,000 questions, collect the languages of the abstracts in its linked publications using positive `source_qrels`. A language needs one supporting passage, even if both publications have an abstract in that language. The backfill checks each missing language, preferring the question's source publication. It uses the other linked publication when the first abstract lacks verified support.

A new passage must support the complete answer and occur verbatim in the identified language edition. The release writes the passage to `evidence_all_languages` and `evidence_<language>` and records its publication, edition, retrieval-text offsets, and verifier receipt. Unresolved entries carry a disposition in `evidence_alignment_status`. The evidence update preserves the original question, answer, and retrieval judgments.

Run from the repository root with the pinned 4,000-question release under `data/hf_export/patents-qa-4000/`. The inventory is local and uses no API calls.

```sh
.venv/bin/python experiments/patent_qa_multilingual_evidence/backfill.py --describe
.venv/bin/python experiments/patent_qa_multilingual_evidence/backfill.py --workers 12
.venv/bin/python experiments/patent_qa_multilingual_evidence/second_pass.py --workers 12
.venv/bin/python experiments/patent_qa_multilingual_evidence/release_evidence.py build
.venv/bin/python experiments/patent_qa_multilingual_evidence/hub_evidence.py publish
```

Verification uses the configured OpenRouter account and follows `QA4000_BUDGET_USD` from the expansion run. Set it to the authorized cumulative ceiling for this backfill, or `inf` for an uncapped run. The workers resume from SQLite in `data/hf_export/patents-qa-multilingual-evidence/work/`. The build checks the stored responses and quotations against the linked editions. Publication uses a guarded commit on the parent revision and checks the uploaded files with anonymous reads.
