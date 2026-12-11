# project.md — Single Source of Truth
<!-- Any mention of PROGRESS.md or PROJECT_CONTEXT.md in a prompt means this file. -->

---

## 1 · SPEC

### Goal
Simplify legal / government documents (rental agreements, terms of service,
government notices) into plain language. Highlight **obligations, rights,
deadlines, penalties**. Answer questions grounded in the user's own document.
Languages: **English, Hindi, Punjabi**. Every output carries a disclaimer:

> *"This is for general understanding only and does not constitute legal advice."*

### Modules

| ID | Module | Detail |
|----|--------|--------|
| M1 | Extraction + Cleaning | PDF / DOCX / plain-text ingestion; no OCR (scanned PDFs out of scope); normalisation |
| M2 | Clause Segmentation + Doc-Type Detection | Regex rule segmenter with LLM fallback (no ML segmenter); doc-type classifier |
| M3 | Clause Tagging | Fine-tuned XLM-R, multi-label (obligation / right / deadline / penalty); LLM field extraction (party / date / amount) |
| M4 | Clause-Structured Summary + Highlighting | Abstractive clause-level summaries; colour-coded highlights |
| M5 | Hybrid RAG Q&A | BM25 + multilingual dense (FAISS), top-k retrieval, clause citations; abstain when unsupported |
| M6 | Language Layer + Disclaimer | Translate / generate in Hindi & Punjabi; append disclaimer |

### Model Ladder (compare)

| Task | Baseline 1 | Baseline 2 | Baseline 3 | Proposed |
|------|-----------|-----------|-----------|----------|
| Tagging | TF-IDF + LR | BiLSTM | Zero-shot LLM | Fine-tuned XLM-R |
| Summarisation | TextRank | Flan-T5 | Prompt-only LLM | Clause-structured (proposed) |
| Q&A | TF-IDF / BM25 top clause | SQuAD2 reader | Full-context LLM | Hybrid RAG (proposed) |

### Hardware Constraints
- **GPU:** NVIDIA RTX 3050 6 GB
- **RAM:** 16 GB
- Strategy: fp16, small batches, gradient accumulation, 4-bit LoRA where needed

---

## 2 · WORKING RULES

1. Python 3.11 in conda env `NLP_Project`.
2. Run every command via `conda run -n NLP_Project --no-capture-output <cmd>`.
3. Always quote paths (the project folder has a space).
4. Type hints, docstrings, small testable functions.
5. No secrets in code — use `.env` / `config.py`.
6. Never fabricate data or results.
7. Any mention of *PROGRESS.md* or *PROJECT_CONTEXT.md* means **this file** (`project.md`).
8. **End of every step:**
   - Run `pytest` until green.
   - Update this file: tick the checklist, add a dated LOG entry (what was built, how to run it, known limitations, next step).
   - `git add -A && git commit -m "Step N: <summary>" && git push`

---

## 3 · PROGRESS CHECKLIST

- [x] **Step 0** — Scaffold + conda env + repo
- [x] **Step 1** — Extraction / cleaning / segmentation / doc-type
- [x] **Step 2** — Corpus manifest + annotation tool
- [x] **Step 3** — Classical baselines (TF-IDF+LR, TextRank, BM25)
- [ ] **Step 4** — BiLSTM + XLM-R tagging (grouped CV)
- [ ] **Step 5** — Gemini layer (field extraction + summaries)
- [ ] **Step 6** — Hybrid RAG Q&A
- [ ] **Step 7** — Hindi / Punjabi + disclaimers
- [ ] **Step 8** — FastAPI + frontend
- [ ] **Step 9** — Evaluation scripts
- [ ] **Step 10** — Docs + demo

### Data Collection Checklist

| `doc_id` | `doc_type` | Status |
|----------|------------|--------|
| `rent_01` | `rental_agreement` | `[x]` collected (`rent_01.txt`, ~5p eq., `CC0-1.0`, 29 clauses) |
| `rent_02` | `rental_agreement` | `[x]` collected (`rent_02.docx`, 9p, `CC BY 4.0`, 43 clauses) |
| `rent_03` | `rental_agreement` | `[x]` collected (`rent_03.pdf`, 12p, `CC BY 3.0 AU`, 290 clauses — flagged `>80`) |
| `rent_04` | `rental_agreement` | `[x]` collected (`rent_04.pdf`, 14p, Crown Copyright non-commercial, 51 clauses) |
| `tos_01` | `terms_of_service` | `[x]` collected (`tos_01.txt`, ~7p eq., `CC BY 4.0`, 44 clauses) |
| `tos_02` | `terms_of_service` | `[x]` collected (`tos_02.txt`, ~5p eq., `CC0-1.0`, 25 clauses) |
| `tos_03` | `terms_of_service` | `[x]` collected (`tos_03.txt`, ~3p eq., `CC BY-SA 4.0`, 22 clauses) |
| `tos_04` | `terms_of_service` | `[x]` collected (`tos_04.txt`, ~7p eq., `CC BY-SA 2.0`, 25 clauses) |
| `gov_01` | `government_notice` | `[x]` collected (`gov_01.pdf`, 5p, `UNCLEAR - verify before publishing`, 32 clauses) |
| `gov_02` | `government_notice` | `[x]` collected (`gov_02.pdf`, 3p, `UNCLEAR - verify before publishing`, 15 clauses) |
| `gov_03` | `government_notice` | `[x]` collected (`gov_03.txt`, ~10p eq., `OGL v3.0`, 48 clauses) |
| `gov_04` | `government_notice` | `[x]` collected (`gov_04.pdf`, 2p, US Public Domain `17 U.S.C. 105`, 10 clauses) |

---

## 4 · LOG

### 2026-12-11 — Step 2b: Public corpus collection & M1/M2 fixes

**What was built / updated:**
- **SPEC alignment (`project.md` Section 1):** Updated M1 to specify `no OCR (scanned PDFs out of scope)` and M2 to specify `Regex rule segmenter with LLM fallback (no ML segmenter)`.
- **Corpus manifest & raw files (`data/manifest.csv`, `data/raw/*` gitignored):** Collected 12 real public English documents (4 `rental_agreement`, 4 `terms_of_service`, 4 `government_notice`, 2–14 pages / eq., zero private PII), verified source reuse/license notices on every origin page, and converted HTML/Markdown ToS/notice/template sources cleanly to `.txt`.
- **Gold templates (`data/gold/*.clauses.json`, `*.qa.json`, `*.summary.txt`):** Generated annotation templates for all 12 documents (`634` total clauses; `0` annotated yet).
- **Ingestion/cleaning/segmentation fixes from real-corpus audit (+4 tests, 39 total passing):**
  - `src/legalassist/ingestion/extract.py`: added `_extract_pdf_page_text` column-aware PDF extraction (detects clean two-column prose bands outside top banners/footers and bordered grids so `rent_03` and `gov_04` read left column before right column).
  - `src/legalassist/ingestion/clean.py`: normalized embedded `Page N of M` / `Page N` tokens in `_header_footer_key` when counting `>50%` repeated header/footer lines (`rent_03`, `rent_04`, `gov_02`).
  - `src/legalassist/segmentation/segment.py`: added substantial-preamble (`>=200` chars) retention, lone top ALL-CAPS title fallback to `_paragraph_fallback` (`tos_03`), capital-letter (`A. ...`), Roman (`I. ...`), and bare-integer (`1 Title`) heading detection with false-positive guards (`F. No.`, lone `AND`), consecutive wrapped ALL-CAPS heading merging (`gov_04`), non-alphabetic orphan stub filtering (`gov_01`), and line/whitespace fallback in `_split_span_sentences` so every clause obeys `<= 1200` chars.
  - Updated `tests/test_annotation_tooling.py` for the populated 12-row `manifest.csv` and added regression tests in `tests/test_ingestion.py` and `tests/test_segmentation.py`.

**How to run:**
```powershell
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output pytest "tests" -v
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.prepare_annotation
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.corpus_stats
```

**Corpus statistics (`scripts.corpus_stats` after fixes):**
- `Documents: 12 | Clauses: 634 | Annotated: 0` (correct `doc_type` detected for all 12).
- Per-doc clauses: `gov_01=32`, `gov_02=15`, `gov_03=48`, `gov_04=10`, `rent_01=29`, `rent_02=43`, `rent_03=290`, `rent_04=51`, `tos_01=44`, `tos_02=25`, `tos_03=22`, `tos_04=25`.
- Clause count flags (`< 10` or `> 80`): **`rent_03` (`290` clauses)** exceeds 80 because Form 18a spans 12 two-column pages with 18 Items and 44 statutory clauses broken into fine-grained `(a)–(f)` sub-clauses. All other 11 documents are between `10` and `51` clauses.

**Known limitations:**
- `gov_01` and `gov_02` (`gstcouncil.gov.in`) carry `UNCLEAR - verify before publishing` due to the site's permission-by-email copyright policy clause.
- Page 1 of `rent_04` retains its unique Crown copyright/form footer string (`"2229E (2020/12) © Queen's Printer for Ontario, 2020 Disponible en français Page 1 of 14"`) inside `c3` while pages 2–14 footers are stripped cleanly.
- Gold clause tags, Q&A pairs, and reference summaries are initialized as unannotated templates pending manual annotation.

**Next step:**
- Manually annotate gold clause tags (via `tools/annotate.html`), QA pairs (`*.qa.json`), and reference summaries (`*.summary.txt`), then re-run Step 3 baselines and proceed to Step 4 (BiLSTM + XLM-R tagging).

### 2026-12-01 — Step 3: Classical baselines and evaluation utilities

**Step 0 pre-check (`corpus_stats` on real `data/gold/`):**
- `python -m scripts.corpus_stats` output: `No *.clauses.json files found.` (`0` documents, `0` clauses, `0` annotated clauses, `obligation=0, right=0, deadline=0, penalty=0`).
- Synced `README.md` status table for Steps 1–2 in commit `b4882ee` (`Fix: sync Step 1-2 status`).

**What was built:**
- Extended annotation schema consistency across `scripts/prepare_annotation.py`, `tools/annotate.html`, `scripts/corpus_stats.py`, and `docs/annotation_guidelines.md`: added an explicit per-clause `"annotated": bool` flag (`false` on template generation, set `true` via tag selection or `[0] No tags apply` in `tools/annotate.html`, plus top-level `"annotated": true` support) so reviewed negative clauses (`tags: []`) are cleanly distinguished from unannotated clauses.
- `src/legalassist/evaluation/data.py`: `load_gold_clauses`, `load_all_clauses`, `load_gold_qa`, `load_reference_summary`, `load_cleaned_document_text`, `doc_type_from_id`, deterministic `grouped_folds(doc_ids, n_folds=4)` (holding out the `i`-th doc of each type when 4 per type exist and handling smaller corpora gracefully), and JSON/git metadata helpers.
- `src/legalassist/evaluation/metrics.py`: multi-label `tagging_metrics` (per-tag precision/recall/F1/support, macro-F1, micro-F1), `retrieval_metrics` (`hit@1`, `hit@3`, `hit@5`, `mrr`), `rouge_l` (`rouge-score`), and `readability` (`textstat`: `flesch_reading_ease`, `fk_grade`).
- `src/legalassist/tagging/classical.py` & `scripts/run_tagging_baseline.py`: classical preprocessing (lowercase, stopword removal via NLTK with sklearn fallback, optional Porter stemming), TF-IDF (word 1–2 grams) + `OneVsRestClassifier(LogisticRegression(class_weight="balanced"))` (`build_model`, `fit`, `predict_proba`, `predict` at `0.5`), and 4-fold grouped CV runner writing `results/tagging_tfidf_lr.json`.
- `src/legalassist/qa/baselines.py` & `scripts/run_retrieval_baseline.py`: `TfidfRetriever` and `BM25Retriever` (`retrieve(query, k)` + `top1_answer(query)`) and evaluation runner writing `results/retrieval_baselines.json`.
- `src/legalassist/summarization/textrank.py` & `scripts/run_textrank_baseline.py`: pure-NumPy TextRank extractive summarizer (TF-IDF sentence vectors, cosine graph, power-iteration PageRank with damping `0.85`, 200-word budget in original sentence order) and runner writing `results/summarization_textrank.json`.
- Synthetic unit tests in `tests/test_evaluation.py` and `tests/test_baselines.py`, plus updated schema test in `tests/test_annotation_tooling.py` (35 total tests passing).

**How to run:**
```powershell
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output pytest "tests" -v
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.run_tagging_baseline
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.run_retrieval_baseline
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.run_textrank_baseline
```

**Results on current `data/gold/` (partial run — 0 documents collected yet):**
- `results/tagging_tfidf_lr.json`: `n_docs=0`, `n_clauses=0`, `is_complete_corpus=false`, `partial=true` (`fewer than 4 annotated docs (0 found); tags with fewer than 5 positive examples: obligation=0, right=0, deadline=0, penalty=0`), `macro_f1=0.0`, `micro_f1=0.0`.
- `results/retrieval_baselines.json`: `n_docs=0`, `n_questions=0`, `is_complete_corpus=false`, `partial=true` (`fewer than 4 documents with gold QA (0 found); no answerable gold questions found`), `tfidf` & `bm25` `hit@1/3/5=0.0`, `mrr=0.0`.
- `results/summarization_textrank.json`: `n_docs=0`, `word_budget=200`, `is_complete_corpus=false`, `partial=true` (`fewer than 4 documents with reference summaries (0 found)`), `rouge_l=0.0`, `source_fk_grade=0.0`, `summary_fk_grade=0.0`.

**Known limitations:**
- Real corpus documents (`rent_01..04`, `tos_01..04`, `gov_01..04`) are not collected/annotated yet, so `results/*.json` currently reflect empty-gold partial runs (`0` documents); re-run the three scripts once gold annotations are populated.
- `run_tagging_baseline.py` skips any CV fold with empty train or val split when `< 2` docs are annotated.

**Next step:**
- Collect & annotate the 12 gold documents and re-run the Step 3 baseline scripts for real numbers, then proceed to Step 4 (BiLSTM + XLM-R tagging with grouped CV).

### 2026-11-25 — Step 2: Corpus manifest & annotation tooling

**What was built:**
- `data/manifest.csv` with columns `doc_id,doc_type,title,source_url,license_or_terms_note,language,pages,notes` and `data/README.md` documenting the 12-document target (`rent_01..rent_04`, `tos_01..tos_04`, `gov_01..gov_04`), public-sources/no-PII policy, and gitignore policy.
- `docs/annotation_guidelines.md` defining multi-label clause tags (`obligation`, `right`, `deadline`, `penalty` with 2 examples each), 150–250 word grade-8 reference summaries, and 5 answerable + 2 unanswerable QA pairs per document.
- `scripts/prepare_annotation.py` running `extract -> clean -> segment` across `data/raw/` into `data/gold/<doc_id>.clauses.json`, `<doc_id>.qa.json`, and `<doc_id>.summary.txt` while preserving any files that already contain annotations.
- `tools/annotate.html` self-contained offline HTML/JS clause tagger (file picker, 1–4 tag shortcuts, Left/Right navigation, `S` JSON download, progress counter, jump to next unannotated clause).
- `scripts/corpus_stats.py` reporting per-doc and total clause/tag counts and flagging documents with zero annotated clauses.
- `tests/test_annotation_tooling.py` testing `prepare_annotation`, annotation preservation, `corpus_stats`, manifest/guidelines, and offline HTML annotator.

**How to run:**
```powershell
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.prepare_annotation
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.corpus_stats
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output pytest "tests" -v
```

**Known limitations:**
- `data/raw/` and `data/gold/` contain no collected documents yet (`0 / 12` collected — see Data Collection Checklist above).
- `tools/annotate.html` exports updated `<doc_id>.clauses.json` via browser download (save/replace back into `data/gold/`).
- No automated summary readability/length validator or QA ID validator yet (can be added alongside evaluation in Step 9 or pre-training checks).

**Next step:**
- Collect the 12 public documents into `data/raw/`, log them in `data/manifest.csv`, annotate via `tools/annotate.html`, and proceed to Step 3 (classical baselines).

### 2026-11-25 — Step 1: Extraction, cleaning, segmentation, doc-type (M1 & M2)

**What was built:**
- `src/legalassist/ingestion/extract.py`: `extract_pages(data, filename)` supporting `.pdf` (`pdfplumber`), `.docx` (`python-docx`, preserving paragraphs and deduplicated table cell rows in document order), and `.txt` (`utf-8-sig` with `latin-1` fallback); raises `UnsupportedFileTypeError` or `EmptyDocumentError` (subclassing `ExtractionError`).
- `src/legalassist/ingestion/clean.py`: `clean_pages(pages)` removing lines repeating on >50% of pages (when `len(pages) >= 2`), stripping standalone page numbers (`Page 3 of 10`, `- 3 -`, etc.), de-hyphenating line-break words, and normalizing unicode quotes/dashes and whitespace while preserving clause numbering.
- `src/legalassist/segmentation/segment.py`: `Clause` dataclass, `segment_clauses(text)` detecting `1.`, `1.1`, `1.1.1`, `(a)`, `(i)`, `Clause/Section/Article N`, and ALL-CAPS headings with hierarchical parent numbers (e.g. `4.2(a)`), sentence-boundary splitting above 1200 chars, paragraph-splitting fallback, and `llm_segment_fallback(text)` stub (`NotImplementedError` for Step 5).
- `src/legalassist/segmentation/doctype.py`: `DOC_TYPE_KEYWORDS` dict and `detect_doc_type(text)` returning `(doc_type, confidence)` over `rental_agreement`, `terms_of_service`, `government_notice`, `unknown`.
- `scripts/analyze.py`: CLI (`python -m scripts.analyze <file>`) outputting doc type, confidence, clause count, and segmented clauses as JSON.
- `tests/fixtures/`: three 15-clause synthetic fixtures (`rental_agreement.txt`, `terms_of_service.txt`, `government_notice.txt`) plus `tests/conftest.py`, `tests/test_ingestion.py`, and `tests/test_segmentation.py` (16 total tests passing).

**How to run:**
```powershell
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output pytest "tests" -v
& "C:\ProgramData\miniconda3\condabin\conda.bat" run -n NLP_Project --no-capture-output python -m scripts.analyze "tests/fixtures/rental_agreement.txt"
```

**Known limitations:**
- Scanned/image-only PDFs raise `EmptyDocumentError` (OCR is out of scope).
- Unnumbered documents with implicit clause breaks use paragraph splitting until `llm_segment_fallback` is implemented in Step 5.
- Doc-type detection is purely English keyword/phrase weighted; Hindi/Punjabi documents and ML classifiers are not added yet.
- Soft PDF line wraps within a paragraph are kept as `\n` (except hyphenated breaks) so key-value lines and table rows stay separated; may be refined when processing real corpus PDFs in Step 2.

**Next step:**
- Step 2: Corpus manifest + annotation tool.

### 2026-11-25 — Step 0: Scaffold, conda env, repo

**What was built:**
- Conda environment `NLP_Project` (Python 3.11) with PyTorch (`2.14.1+cu126`, CUDA available: `True`),
  core deps (FastAPI, pdfplumber, scikit-learn, etc.), and ML deps
  (transformers, sentence-transformers, faiss-cpu, google-genai, etc.).
  - *Env note:* Used the `cu126` PyTorch index (`https://download.pytorch.org/whl/cu126`) instead of
    `cu121` because `cu121` caps at `torch 2.5.1` while `accelerate` (`1.16.0`) requires `torch>=2.6.0`.
    All packages installed cleanly on Windows with no dependency conflicts (`pip check` passed; Windows
    Smart App Control was temporarily disabled by the user to allow loading unsigned Python extension DLLs).
- Full repo skeleton under `src/legalassist/` with 8 subpackages + `config.py`.
- `tests/test_smoke.py` — imports all packages and verifies config paths.
- `.gitignore`, `.env.example`, `requirements-core.txt`, `requirements-ml.txt`,
  `environment.yml`, `scripts/setup_env.ps1`, `README.md`, `project.md`.
- Public GitHub repo created and pushed.

**How to run:**
```powershell
conda run -n NLP_Project --no-capture-output pytest tests/ -v
```

**Known limitations:**
- No feature code yet — just the scaffold.
- `C:\ProgramData\miniconda3\condabin\conda.bat` and `C:\Program Files\GitHub CLI\gh.exe` are used explicitly when not on default shell `PATH`.

**Next step:**
- Step 1: PDF/DOCX ingestion, text cleaning, clause segmentation, doc-type detection.
