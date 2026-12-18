# PCOS Clinical Reasoning Agent

An auditable, local-first reference implementation for assessing the three PCOS diagnostic criteria independently against the **International Evidence-based Guideline for the Assessment and Management of PCOS 2023**, with page-cited dense retrieval over that guideline, endocrine differential-diagnosis guidelines and open-access case reports.

It is clinical decision support, not a diagnostic device. A clinician must exclude alternative causes and apply age-, life-stage-, assay- and local-context-specific judgment.

## Pipeline

```
source PDF (unmodified, SHA-256 in manifest)
  → Docling DocumentConverter (layout + table structure, no OCR)
  → HybridChunker: structure-aware, heading-aware, page-linked chunks (≤480 bge tokens)
  → ingestion QC against the PDF text layer (cutoffs, units, tables, page provenance)
  → BAAI/bge-large-en-v1.5 embeddings (pinned revision, normalised, query instruction)
  → persistent local Chroma (cosine; separate `guidelines` and `case_reports` collections)
  → routed retrieval → verified, page-level citations
  → MedGemma 27B via local Ollama (explains the status; never decides it)
  → deterministic polarity policy, exclusion logic and validators
  → JSON audit trace (schema 2.0)
```

Patient facts come **only** from the narrative. Evidence extraction, missing-information detection, exclusion assessment, criterion status and the overall assessment are all deterministic and run before retrieval, so retrieved literature cannot fill in a missing finding or test result. The `no_literature_inference` validator re-derives them from the narrative alone and fails the trace if anything differs.

## Sources

`sources/manifest.json` is the versioned source manifest. It holds metadata only, no copyrighted text, so it is safe to commit. Each entry records: document ID, title, source type, disease/topic, publisher, year, version, URL, DOI, PMID and PMCID where they apply, licence status, PDF SHA-256, page count, split and authority. `sources/manifest.template.json` documents the fields.

| Split | What | Count |
|---|---|---|
| `index`, guideline | Primary PCOS guideline + 12 endocrine differential guidelines/consensus statements in `data/PCOS_DIFFERENTIAL_GUIDELINE_PDFS/` | 13 |
| `index`, case report | Open-access PMC case reports listed in `data/pdfs of case reports/case_reports/sources.csv` (hash-checked against the CSV) | 113 |
| `heldout_eval` | The 8 top-level case reports in `data/pdfs of case reports/` (one per differential, not in `sources.csv`); **never indexed** | 8 |

**Primary guideline version.** `data/pcos-guideline-2023.pdf` (SHA-256 `d2d34e8e…`, 274 pages) is the *February 2023 current version* of the international guideline. This copy is the **2026 reissue that renames PCOS to "polyendocrine metabolic ovarian syndrome (PMOS)"** (PDF created 2026-06-11). The reissue states that the recommendations and diagnostic criteria are unchanged. It is registered once, as `monash-pcos-2023`, and was not replaced or duplicated. The DOI printed on its page 6 (10.26180/23625288.v1) belongs to the Technical Report; the manifest records both DOIs. Expect "PMOS/PCOS" wording in cited excerpts.

**Authority.** Only the primary guideline is cited for C1–C3. Exclusion topics cite disease-matched endocrine guidelines. Case reports appear only as `case_report_examples` with `authority: secondary_example`. They are never sent to the LLM and are never used for rules or thresholds.

**Data gaps.** 8 rows in `sources.csv` have no journal or year. The manifest records `publisher: unknown` and notes the gap; fill them in the CSV and re-run `pcos-agent manifest`.

**Licensing.** Guideline PDFs other than the Monash guideline are recorded as `copyright_unverified`: local use only, do not redistribute. Case-report licences come from `sources.csv` (CC BY, CC BY-NC, CC BY-NC-ND, and so on). PDFs, the vector store and Docling caches are git-ignored.

## Setup from a fresh clone

**You need:** Python 3.11–3.13 and git. Plan for about 4 GB of local disk (measured): the venv with CPU PyTorch (1.7 GB), the Hugging Face models (1.8 GB), the vector store (85 MB) and the Docling cache (45 MB). To build the index you also need the source PDFs, which are **not in this repository** (step 5). [Ollama](https://ollama.com) is optional; without it the agent runs deterministic reasoning only.

**1. Clone and create a virtual environment** outside OneDrive or other synced folders.

```powershell
# Windows (PowerShell)
git clone https://github.com/javairiaqasim24/Pcos_agent.git
cd Pcos_agent
py -3.13 -m venv D:\pcos-agent-local\venv
D:\pcos-agent-local\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

```bash
# macOS / Linux
git clone https://github.com/javairiaqasim24/Pcos_agent.git
cd Pcos_agent
python3 -m venv ~/pcos-agent-local/venv
source ~/pcos-agent-local/venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # Linux; on macOS use: pip install torch torchvision
pip install -e ".[dev]"
```

**2. Configure.** Copy `.env.example` to `.env` (git-ignored) and set the three storage paths to a local, non-synced folder. Every variable and its default is listed in the file and under [Configuration](#configuration). The agent does not read `.env` by itself, so load it into the shell before running `pcos-agent` or `pytest`:

```powershell
# Windows (PowerShell): load .env into the current session
Copy-Item .env.example .env    # then edit .env
Get-Content .env | Where-Object { $_ -match '^\s*[A-Z_]+=' } | ForEach-Object {
    $name, $value = $_ -split '=', 2
    Set-Item "env:$($name.Trim())" ($value -replace '\s+#.*$', '').Trim()
}
```

```bash
# macOS / Linux: load .env into the current shell
cp .env.example .env           # then edit .env, e.g. PCOS_CHROMA_PATH=$HOME/pcos-agent-local/chroma
set -a; source .env; set +a
```

To make the settings permanent instead, use `setx NAME value` on Windows (new shells only) or add `export NAME=value` lines to your shell profile.

**3. Check the install without any data.** The fast tests use small synthetic indexes in temporary folders. Tests that need a source PDF or the real index are skipped when those are missing. `pcos-agent assess` itself needs the ingested index for its citations, so it only works after steps 4–5.

```bash
pytest -m "not slow"
```

**4. Get the source PDFs.** Copyrighted and separately licensed PDFs are git-ignored, so a clone contains only `sources/manifest.json`. That file lists each document's path under `data/`, title, URL, DOI, PMID/PMCID and SHA-256.

- Primary guideline: `pcos-agent fetch` downloads it from Monash University into `data/pcos-guideline-2023.pdf`.
- Endocrine guidelines and case reports: download each from its publisher or PubMed Central using the identifiers in the manifest, and save it at the manifest's `path` under `data/`. Licences vary (see [Sources](#sources)); do not redistribute them.
- Ingestion checks every PDF against the manifest's SHA-256. A missing file, or a different version (publishers sometimes reissue a PDF, as happened with the primary guideline), makes only that document fail; the others are still indexed and the command exits with code 2.
- Keep the committed manifest. `pcos-agent manifest` rebuilds it from the files on disk and also needs the case-report list `data/pdfs of case reports/case_reports/sources.csv`, which is not committed either. A rebuilt manifest changes what is indexed, so results are no longer comparable with the ones reported here.

**5. Build the index and run a first assessment.** Full ingestion takes about 4 hours on a 4-core CPU; re-runs skip unchanged PDFs.

```bash
pcos-agent ingest
pcos-agent qc
pcos-agent status            # fingerprint and collection counts
pcos-agent check-leakage     # held-out cases must not be retrievable
pcos-agent assess --text "A 28-year-old has irregular cycles and hirsutism; ultrasound has not been performed." --no-llm
```

For MedGemma reasoning, install Ollama and run `ollama pull medgemma:27b-it-q4_K_M` (see [Reasoning model](#reasoning-model-medgemma-27b-via-ollama)); then leave out `--no-llm`. The Windows section below has the same steps with measured timings, progress output and ingestion options.

## Windows setup

Use a local, non-synced drive for the virtual environment, the model caches and the vector store. The examples use `D:\pcos-agent-local`; any folder outside the repository and outside OneDrive works. The agent **refuses** a Chroma path inside the repository or a OneDrive folder.

```powershell
# 0. From the repository folder
cd "$env:USERPROFILE\OneDrive\Desktop\clinical agent"
$L = "D:\pcos-agent-local"
New-Item -ItemType Directory -Force "$L\chroma", "$L\docling-cache", "$L\hf-cache" | Out-Null

# 1. Virtual environment (Python 3.11-3.13) outside OneDrive; CPU-only PyTorch
py -3.13 -m venv "$L\venv"
& "$L\venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Locations (current shell, then persist for new shells)
$env:HF_HOME = "$L\hf-cache"; $env:PCOS_CHROMA_PATH = "$L\chroma"; $env:PCOS_CACHE_DIR = "$L\docling-cache"
setx HF_HOME "$L\hf-cache"; setx PCOS_CHROMA_PATH "$L\chroma"; setx PCOS_CACHE_DIR "$L\docling-cache"

# 3. Build or refresh the manifest, then ingest everything (measured: ~4 h on a 4-core CPU; see below)
pcos-agent manifest
pcos-agent ingest *> "$L\reports\ingest.log"      # watch: Get-Content "$L\reports\ingest.log" -Wait -Tail 20
pcos-agent qc
pcos-agent status
pcos-agent check-leakage
```

Each progress line shows documents and pages completed, elapsed time and an ETA:

```
[10/126 docs | 549/1338 pages 41% | 1h55m elapsed | ~2h45m left] indexed monash-pcos-2023: 644 chunks, 148 tables
```

**Measured cost (4-core laptop CPU, 16 GB RAM):** Docling about 3 s/page, and bge-large about 2 s per chunk. The first full ingestion (1,338 pages, 5,210 chunks) took about 4 h 15 min, roughly two-thirds of it embedding. Re-runs skip unchanged PDFs and finish in about 1–2 minutes. Keep free RAM above about 3 GB: one 4-page document took 38 min instead of 1 min while only 0.8 GB was free.

If PyPI is slow on your connection, [uv](https://github.com/astral-sh/uv) installs the same dependencies much faster thanks to parallel downloads: `uv pip install --python "$L\venv\Scripts\python.exe" -e ".[dev]"`.

`pcos-agent ingest` is idempotent. Unchanged PDFs (same SHA-256) are skipped. A changed PDF is refused until the manifest is regenerated and reviewed. Documents moved out of the `index` split are deleted from Chroma. Docling conversions are cached by PDF hash in `PCOS_CACHE_DIR`. Useful options:

```powershell
pcos-agent ingest --source-type guideline            # only guidelines
pcos-agent ingest --only monash-pcos-2023 --force    # re-index one document
pcos-agent ingest --rebuild                          # drop and rebuild both collections
pcos-agent ingest --only monash-pcos-2023 --force --export-markdown "$L\markdown-review"   # optional review copy
```

The ingestion report (`$L\reports\ingest-*.json`) lists, per document: the Docling conversion status and errors, pages with no extracted content, chunks **without page provenance (reported and not indexed)**, table counts, and QC results. The command exits with code 2 if any document fails conversion or QC.

### Quality control

`pcos-agent qc` re-runs QC for every indexed document from the Docling cache, without re-embedding. It also re-chunks each cached conversion and confirms that the regenerated chunk IDs exactly match those stored in Chroma, which tests determinism and idempotence. It writes `$L\reports\qc-*.json` and exits with code 2 on any QC failure, chunk-ID mismatch or chunk without page provenance. `warn` results are for human review against the page image.

QC compares Docling output with an independent text layer (pypdf) of the same unmodified PDF, page by page:

- **Critical cutoffs** of the primary guideline must be on their known PDF pages and inside an indexed chunk whose provenance includes that page. They are: <21 or >35 days; <21 or >45 days; <8 cycles/year; >90 days; FNPO ≥20; OV ≥10 ml / FNPS ≥10; mFG ≥4–6; AMH not in adolescents. A miss marks the document `fail`.
- **Numbers with clinical units** in each chunk (days, ml, nmol/L, mIU/L, ng/mL, %, MHz, follicles, …) must appear on the chunk's cited page(s).
- **Numeric table cells** must appear on the table's page. Tables with less than 90% of cells verified are flagged.

## Retrieval

- Encoder: `BAAI/bge-large-en-v1.5` at revision `d4aa6901d3a41ba39fb536a557fa166f842b0e09`, loaded through sentence-transformers. Queries are prefixed with `Represent this sentence for searching relevant passages: `; passages are not. All vectors are L2-normalised.
- Chroma `PersistentClient` collections use `hnsw:space = cosine` and are created with `embedding_function=None`. Every vector is computed by the agent, so Chroma's default embedding model can never be used.
- Each collection stores an **index fingerprint**: a hash of encoder name, revision, instruction, normalisation, distance, chunker, token limit, OCR and table settings. If the configuration changes, retrieval stops with an error and `ingest` rebuilds the collections.
- Every chunk stores its text, document ID, title, heading path, disease, source type, authority, PDF page(s), URL, DOI, PMID/PMCID, version and source SHA-256.
- No lexical, TF-IDF or BM25 ranking is used.
- **Reference lists are not retrieved.** Chunks under a "References" or "Bibliography" heading (about 17% of all chunks) are tagged `section: references`. They stay in the store for provenance, but every query filters on `section == body`; the pilot showed bibliography entries crowding out guidance. Headings such as "Reference ranges for testosterone" stay `body`. Indexes built before this field existed are tagged in place by `pcos-agent ingest`, without re-embedding.

Inspect retrieval directly:

```powershell
pcos-agent retrieve "Definition of irregular menstrual cycles by years post menarche" --document monash-pcos-2023
pcos-agent retrieve "initial tests for Cushing syndrome" --disease cushing_syndrome
pcos-agent retrieve "nonclassic CAH presenting as hirsutism" --collection case_report
```

### Citation verification

For every citation in the trace, the pipeline re-reads the chunk from Chroma by ID. It confirms that the quote is verbatim chunk text, the cited page is among the chunk's pages, the chunk was indexed with the current fingerprint, the document is in the manifest's `index` split, the SHA-256 matches the manifest, and the page is within the PDF's page range. The results are stored in `citation_checks`, and the `citation_grounding` validator fails the trace if any check fails.

## Reasoning model: MedGemma 27B via Ollama

The reasoning model is pinned to `medgemma:27b-it-q4_K_M` (Ollama digest prefix `58238ae38f99`, about 17 GB). MedGemma is used only for reasoning; it is not the encoder. Before any request, the agent checks through `/api/tags` that this exact tag and digest are installed. If not, each criterion falls back to deterministic reasoning, and the fallback reason is recorded. Requests use `/api/chat` with a JSON schema (`status`, `rationale`), temperature 0, seed 0 and `num_ctx` 8192.

```powershell
# Optional: keep Ollama models off a full C: drive (set before starting Ollama)
setx OLLAMA_MODELS "D:\pcos-agent-local\ollama-models"
ollama pull medgemma:27b-it-q4_K_M
pcos-agent assess --text "A 28-year-old has irregular cycles and hirsutism; ultrasound has not been performed." --output traces\example.json
pcos-agent assess --file narrative.txt --no-llm     # deterministic only
```

Guards around the LLM:

- **Polarity guard:** the deterministic policy decides the status. If the model returns a different status, the response is corrected (`ollama_corrected`) and the original is recorded.
- **Grounding guard:** a rationale containing numbers found neither in the patient evidence nor in the supplied guideline excerpts is replaced by the deterministic rationale, because it would be an inferred finding or an invented threshold.
- **Context:** the prompt contains only primary-guideline excerpts, labelled `[document_id p.page]`. Case reports are never included.

Hardware: the Q4_K_M 27B model needs roughly 17 GB of disk and more than 17 GB of free RAM or VRAM. On a 16 GB-RAM, CPU-only machine it cannot run usefully. The agent then records `deterministic_fallback`, and every safety property still holds. For development you can point `PCOS_LLM_MODEL` at another tag and clear the pin with `$env:PCOS_LLM_MODEL_DIGEST=""`. The trace records the tag and digest actually used.

## Criterion policy, exclusions and trace (unchanged behaviour)

- Each criterion is `supported`, `unsupported` or `indeterminate`. Missing evidence is never negative. For C2, clinical OR biochemical positive evidence supports the criterion, and both pathways must be negative to call it unsupported.
- Routine exclusions (TSH, prolactin, 17-OHP, FSH) need explicit results. Explicit abnormal results or red flags take precedence. The overall statuses are unchanged: `pcos_criteria_met`, `pcos_criteria_met_with_testing_caution`, `alternative_causes_not_excluded`, `alternative_diagnosis_must_be_excluded`, `pcos_criteria_not_met`, `indeterminate`.
- When an exclusion is missing, unclear or abnormal, or a red flag fires, the trace adds `exclusion_guidance.<topic>` with citations from the matching endocrine guideline, plus secondary case-report examples. The deterministic exclusion state itself is not changed.
- Audit trace schema **2.0** adds `sources`, `retrieval` (encoder, revision, fingerprint, store, collection counts, routing), `exclusion_guidance` and `citation_checks`. Citations now carry `chunk_id`, `pages`, `title`, `source_type`, `authority`, `heading`, `disease`, `version`, `url`, `doi`, `pmcid`, `source_sha256` and the `query` used. `model` records the pinned and resolved digests.
- Validators: `evidence_grounding`, `explicitness`, `assessment_adequacy`, `polarity_consistency`, `overall_consistency`, `citation_grounding`, `source_routing`, `no_literature_inference`.

## Held-out evaluation and leakage checks

`pcos-agent check-leakage [--eval-set eval.json]` exits with code 1 if a held-out case could be retrieved. It checks four things: held-out or excluded document IDs present in Chroma; chunks carrying a held-out PDF's SHA-256; indexed manifest entries sharing a PMCID, PMID or DOI with a held-out entry; and 12-word shingle overlap (25 or more shared) between held-out texts or eval narratives and any indexed document. Shingles found in 3 or more indexed documents are ignored as boilerplate. Reference lists are ignored on both sides, because two papers citing the same article is not leakage; the first full check flagged exactly such shared citations. The eval file format is `{"cases": [{"case_id": "...", "narrative": "..."}]}`.

### The held-out set (`eval/`)

- `eval/heldout.json`: 8 narratives, one per held-out case report (manifest `split: heldout_eval`, never indexed). Each paraphrases the presenting history, examination and first-line tests, and stops before the confirmatory work-up. Values and reference ranges come from the report. No final diagnosis appears; a test enforces this. Prior misdiagnoses, such as an earlier "PCOS" label, are kept as realistic misleading cues.
- `eval/heldout_gold.json`: the expected C1/C2/C3 status (with any also-acceptable status), exclusion state, overall status, the routine tests expected to be abnormal, the true diagnosis and notes. **These labels are drafts and need clinician review.** All 8 cases mimic PCOS, so the expected overall status is always `alternative_diagnosis_must_be_excluded`.

| Case | Source | True diagnosis |
|---|---|---|
| HO-01 | PMC7775022 | Sertoli-Leydig cell tumour |
| HO-02 | PMC6465757 | Macroprolactinoma (adolescent) |
| HO-03 | PMC5432798 | Primary hypothyroidism with ovarian hyperstimulation (adolescent) |
| HO-04 | PMC11301536 | Adrenal Cushing's syndrome |
| HO-05 | PMC11301563 | Non-classic CAH, 3β-HSD2 deficiency (adolescent) |
| HO-06 | PMC12892860 | Functional hypothalamic amenorrhoea (athlete) |
| HO-07 | PMC7475287 | Primary ovarian insufficiency with high AMH |
| HO-08 | PMC6880477 | Type A insulin resistance syndrome |

```powershell
pcos-agent check-leakage --eval-set eval\heldout.json
pcos-agent evaluate --no-llm --output D:\pcos-agent-local\reports\heldout_eval.json --traces D:\pcos-agent-local\reports\heldout_traces
```

`evaluate` never shows the agent the gold file. It reports overall and exclusion accuracy, exact and acceptable criterion accuracy, recall of abnormal routine tests, **false-reassurance cases** (any `pcos_criteria_met*` verdict on a mimic) and validator failures. Drop `--no-llm` to use MedGemma once it is installed.

Deterministic results (December 2026, without MedGemma), with 0 leakage findings:

| Metric | Baseline | After text-rule fixes |
|---|---|---|
| Overall status | 6/8 | 8/8 |
| Exclusion state | 6/8 | 8/8 |
| Criteria, exact match | 16/24 | 24/24 |
| Criteria, acceptable match | 19/24 | 24/24 |
| Abnormal-test recall | 7/11 | 10/11 |
| False reassurance | 0 | 0 |
| Validator failures | 0 | 0 |

**The second column is not an unbiased score.** The fixes were designed from the baseline misses on these same 8 cases, so this set has become a development set. A fair estimate needs new held-out case reports that played no part in writing the rules. The one remaining miss is real: in HO-04, FSH 5 IU/L is inappropriately normal next to an undetectable estradiol, and the rules cannot judge that without a printed range.

What the baseline exposed, and what changed (`labs.py`, `exclusions.py`, `extraction.py`; tested in `tests/test_text_rules.py` with wording unlike the eval narratives):

1. **Numbers are compared with their reference ranges.** `labs.py` reads "analyte value unit (reference a–b)", including ">1000", "<5" and upper-only ranges, and labels the value high, low or normal. When no range is printed, fixed cut-offs (FSH ≥25 IU/L, prolactin >25 ng/mL or >530 mIU/L) can mark a value high but never normal. The audit trace's `basis` names the limit that was actually used, for example `high vs printed reference 5-25` or `high vs fixed cut-off >25 ng/mL (no reference range printed)`. Testosterone with a printed range now counts as biochemical C2 evidence.
2. **Each test reads its own part of the sentence.** "a low estradiol … and a normal prolactin" no longer makes prolactin abnormal. A bare list ("TSH, prolactin and FSH are normal") still takes the shared qualifier. An out-of-range free T4 marks the TSH screen abnormal, because a TSH inside its range does not exclude central hypothyroidism.
3. **More warning signs, with negation that understands lists.**
   - New warning signs: virilisation (clitoromegaly, voice deepening, temporal balding), a pelvic or adnexal mass, galactorrhoea, excess cortisol (stated or above its printed range), and testosterone at 2× or more the printed upper limit.
   - The Cushing feature group adds plethora, moon face, buffalo hump and blood pressure ≥140/90; the hypothalamic group adds athlete descriptions, eating disorders, low energy availability and a low LH value. A group flag lists each matched feature with its own exact span (`features`), instead of one span stretching from the first feature to the last.
   - "No acne, moon face or buffalo hump" counts as negated. New warning signs are routed to the prolactinoma, androgen-secreting-tumour and Cushing guidance topics.
4. **Past regular cycles become history.** A negative C1 finding in the past tense ("were regular until…", or past tense followed by later irregularity) becomes uncertain `history` evidence, so it no longer cancels current oligo- or amenorrhoea. "Cycles are regular every 28 days" still refutes C1.
5. **More wordings recognised:** cycle ranges ("cycles of 28 to 120 days", "45–70 day intervals"), loss of periods ("menses have not returned", "has had no menses"), coarse or dark hair at a named body site, "androgen levels were normal", follicle counts written with "antral … measuring 2–9 mm", and "polycystic appearance of both ovaries".
6. **Adolescents:** for patients under 18, or within 8 years of menarche, ultrasound and AMH findings become uncertain, so C3 is indeterminate, as the guideline requires.

## Tests

```powershell
pytest -m "not slow"          # fast: policy, manifest, Chroma, routing, citations, LLM guards, leakage
pytest -m "slow and not index" # real Docling conversion + bge-large (downloads models on first run)
pytest -m index                # retrieval pilot against the real ingested index
```

**Chroma cache capacity on Windows.** Chroma 1.5.x sizes its in-memory HNSW cache as the C runtime's stdio limit ÷ 5. On Windows that is 512 ÷ 5 = 102 indexes. With this capacity, about 2% of fresh two-collection databases lost their first collection's index when the second collection was written. A small collection has not been saved to disk yet, so every later read failed with `Error creating hnsw segment reader: Nothing found on disk`. That was the intermittent test failure.

`VectorStore` (`ensure_chroma_cache_capacity` in `src/pcos_agent/vectorstore.py`) raises the limit before it creates its client. This applies to production runs and tests alike. Windows has two C runtimes here, and both must be raised:

- **msvcrt** is the limit Chroma reads to size the cache. It is raised to 2048, which gives a 409-index cache.
- **ucrt** is the runtime that actually opens the files. Each cached index keeps 4 files open, and Docling's parser shares the same file table. It is raised to 8192.

Raising only msvcrt lets a full cache use up ucrt's default 512 files. After that, unrelated file opens fail (`Error loading hnsw index`, docling_parse `filename does not exists`). This was seen once about 64 test stores were alive in one process.

The effect of the cache size on fresh two-collection databases:

| Cache capacity | Failed databases |
|---|---|
| 102 | 11 of 600 |
| 409 | 0 of 2,000 |

`test_vectorstore.py` checks the cache capacity, checks that ucrt has at least 5 times as many file streams as the cache holds (Chroma's own sizing rule), and stress-tests 300 fresh stores (slow test). Data, collections and retrieval behaviour are unchanged; only the cache size differs. The production index was checked: all 2,383 guideline rows and 2,827 case-report rows are reachable through HNSW.

## Configuration

| Variable | Default |
|---|---|
| `PCOS_DATA_DIR` | `<repo>\data` |
| `PCOS_MANIFEST` | `<repo>\sources\manifest.json` |
| `PCOS_CHROMA_PATH` | `%LOCALAPPDATA%\pcos-agent\chroma` (must be outside the repo and OneDrive) |
| `PCOS_CACHE_DIR` | `%LOCALAPPDATA%\pcos-agent\docling-cache` |
| `HF_HOME` | Hugging Face default (set it to a local drive) |
| `PCOS_RETRIEVAL_TOP_K` / `PCOS_EXCLUSION_TOP_K` / `PCOS_CASE_REPORT_TOP_K` | `4` / `2` / `2` |
| `PCOS_LLM_BASE_URL` | `http://127.0.0.1:11434` (empty string disables the LLM) |
| `PCOS_LLM_MODEL` | `medgemma:27b-it-q4_K_M` |
| `PCOS_LLM_MODEL_DIGEST` | `58238ae38f99` (empty string disables the digest pin) |
| `PCOS_LLM_TIMEOUT` | `600` seconds |

Authoritative source: Monash University, DOI `10.26180/24003834.v1`.
