# Balanced patent QA expansion

This release adds 2,453 questions to the 1,547 verified questions at Hugging Face revision
`2e0c54c1d1730fc0a5eb3c5cd2333c3dc4dcb285`. The seven corpus languages give 21 language
pairs and 42 retrieval directions. The original questions have 1,648 verified cross-language
links. Each new question has one designated translated target.

Run the scripts from the repository root with the project Python environment. The candidate
builder reads the pinned local corpus under `data/hf_export/patents-language-cap-250k-20261209/`
and the original `data/chemistry/ai4chem_abstract_pairs/accepted_pairs.csv`. Checkpoints,
accepted questions and the assembled release are stored under `data/hf_export/patents-qa-4000/`.

```sh
.venv/bin/python experiments/patent_qa_expansion/candidates.py
.venv/bin/python experiments/patent_qa_expansion/run_expansion.py run --workers 32
.venv/bin/python experiments/patent_qa_expansion/release.py audit
.venv/bin/python experiments/patent_qa_expansion/release.py build
.venv/bin/python experiments/patent_qa_expansion/hub_qa.py publish
```

Generation uses the configured OpenRouter account. Set `QA4000_BUDGET_USD` to the authorized
cumulative spend ceiling, or to `inf` to run without a ceiling. The default $0.50 supports a pilot.
Resume with the same command to reuse completed provider calls and verified rows. Use
`--limit` to bound the number of additional acceptances in an invocation, and `--direction`
(for example, `fr-es`) to work on one quota.

The scheduler fills deficits after accounting for the original questions. Generation reads
only the selected source abstract. Separate graders assess its question and answer, then a
bilingual verifier must find a verbatim target quotation supporting the same answer.
`release.py audit` checks saved judgments, both edition IDs and quotations against the corpus.
The build checks the 4,000 unique questions and final counts for all 42 directions. Publishing
adds the QA, evidence, retrieval judgments, translation provenance and coverage tables in one
commit guarded against changes to the pinned parent.
