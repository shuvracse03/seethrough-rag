# Enterprise RAG Benchmarking Platform

Upload documents, ask questions about them, see exactly how each answer was made, and measure
which retrieval setup works best on your own data. Everything runs on your machine: PostgreSQL
with pgvector for search, Ollama for the models.

`backend/` is FastAPI + Celery, `frontend/` is the Streamlit interface. The design is described in
[enterprise_rag_benchmarking_plan.md](enterprise_rag_benchmarking_plan.md).

## Architecture & Engineering Highlights

<img src="images/architecture.jpeg" alt="Enterprise RAG architecture" width="100%">

This project is built as a local-first, observable, and testable RAG workbench rather than a black-box wrapper:

- **Full-Stage Execution Tracing:** Every query persists a step-by-step trace (`Query changes` → `Search` → `Rerank` → `Context` → `Answer`) with per-stage latency, token counts, intermediate scores, and explicit drop-off reasons.
- **Asynchronous Ingestion & Evaluation:** Heavy document parsing (Docling + OCR), chunking, embedding, and batch evaluation experiments run asynchronously via **Celery + Redis** with live status updates.
- **Modular Strategy Registry:** Swap chunking (`fixed`, `recursive`, `sentence`, `layout`, `parent_child`, `semantic`, `contextual_header`, `proposition`), retrieval (`dense`, `bm25`, `hybrid` RRF, `mmr`), query transforms (`rewrite`, `multi_query`, `hyde`), and cross-encoder reranking without rewriting core pipelines.
- **Quantitative Benchmarking:** Compare up to 4 pipelines side by side on frozen datasets using `Hit Rate@k`, `Recall@k`, `Precision@k`, `MRR@k`, `MAP@k`, `NDCG@k`, citation accuracy, abstention correctness, and optional LLM-as-a-judge grading—with `metrics_by_k` stored so `k` can be rescored instantaneously.
- **Local-First & Zero Vendor Lock-In:** Powered by PostgreSQL (`pgvector`), Redis, Ollama (`nomic-embed-text`, `qwen2.5:7b-instruct`), and Sentence-Transformers cross-encoders.

- [How the interface works](#how-the-interface-works): [top bar](#the-top-bar),
  [Documents](#1-documents), [Playground](#2-playground), [Evaluation](#3-evaluation),
  [Glossary](#4-glossary)
- [Setup](#setup) and [Run](#run)
- [Troubleshooting](#troubleshooting)
- Using the API directly: [Try it](#try-it), [Ask a question](#ask-a-question),
  [Evaluate and compare pipelines](#evaluate-and-compare-pipelines)

## How the interface works

A first session follows the three screens in order:

1. **Documents:** create a collection, upload files and build an index.
2. **Playground:** ask questions and check how each answer was made.
3. **Evaluation:** run a set of questions through several setups and compare the scores.

A few terms used below:

| Term        | Meaning                                                                         |
| ----------- | ------------------------------------------------------------------------------- |
| Collection  | A named set of documents that are searched together                             |
| Chunk       | A small piece of a document. Search finds chunks, not whole documents           |
| Index build | One way of cutting a collection into chunks and storing them for search         |
| Pipeline    | A saved set of question-answering settings (search method, reranking and so on) |

[`sample_documents/`](sample_documents/README.md) has PDFs and text files to try, with questions
whose answers are known.

### The top bar

The same controls sit at the top of every screen.

- **Documents / Playground / Evaluation / Glossary** switches screens.
- **Collection** chooses which documents you are working with.
- **New collection** creates one. Do this first: the other controls need a collection.
- **Index build** chooses which set of chunks is searched. A label such as
  `layout 200, 12-17 01:51` means the `layout` chunking strategy, a size of 200 tokens, and the
  date and time it was built. Keeping several builds lets you compare chunking strategies.

### 1. Documents

Here you add documents, turn them into chunks and read the result.

<img src="images/chunking.png" alt="The Documents screen with one indexed PDF, the chunking menu open and the list of chunks" width="1771">

**Add documents.** Drop files into the box, then press **Upload**. PDF, DOCX, PPTX, XLSX, CSV,
TXT, Markdown and HTML are accepted, up to 50 MB each.

**The document list (left)** shows each file's status and its number of chunks in the chosen
index build. A newly uploaded file says _Uploaded_: it is stored, but cannot be searched until you
build an index. **Delete** asks for confirmation, then removes the file and its chunks from every
build. It cannot be undone.

**Build a new index (below the list).** Choose a chunking strategy, adjust its sizes and press
**Build index**. The work runs in the background and the screen updates by itself. A build covers
the documents present when it starts, so build again after adding more. The strategies are
described under [Chunking strategies](#chunking-strategies).

**One document (right).** Click a file name to see its size and every chunk made from it, with
page numbers and token counts.

- **Find in chunks** shows only the chunks containing a word. It is a quick way to check that a
  fact survived parsing.
- Open a chunk to read all of it. Look for tables cut in half, or headings separated from their
  text: both make answers worse.
- **Process again** reads the original file afresh. Build a new index afterwards to use the result.

### 2. Playground

Here you ask one question and inspect every step between the question and the answer.

<img src="images/playground_1.png" alt="The Playground with a question, its answer, the cited source and the five stages" width="1771">

#### Ask a question

| Control              | What it does                                                  |
| -------------------- | ------------------------------------------------------------- |
| Settings             | Opens the less common options, listed below                   |
| Chunks to retrieve   | How many candidates the search collects (up to 100)           |
| Rerank them          | A second, more careful model re-orders those candidates       |
| Keep after reranking | How many of the best ones the language model reads (up to 50) |

With reranking off, the second number is called **Chunks to use** and is simply how many the search
returns. Type the question and press **Ask**. On a CPU an answer can take a minute or two.

Inside **Settings**:

- **Before search:** _Rewrite the question_, _Multi-query_ (also search other phrasings) and
  _HyDE_ (search with a made-up answer). These change only what is searched for. You can also
  load a saved pipeline here.
- **Search:** the method. `dense` matches meaning, `bm25` matches words, `hybrid` combines both,
  and `mmr` avoids near-duplicate results. You can also choose the reranker model.
- **Context and answer:** show the parent chunk, add neighbouring chunks, compress chunks to the
  relevant sentences, limit the context size, or choose another chat model. Give these settings a
  name and press **Save as pipeline** to use them in an experiment.

#### Read the answer

The answer is on the left, and each small number in it is a citation. On the right, press
**Source 1**, **Source 2** and so on to read the chunk behind a number, with its file name and
page. The whole chunk is highlighted: a citation points to a chunk, not to one sentence.
**See all chunks of this document** jumps to the Documents screen. If the sources do not contain
the answer, the system should say it does not know.

#### How this answer was made

The five boxes show what happened at each step and how long it took. The bar under each shows its
share of the total time. Click a box to see its details.

| Stage            | What you see                                                                                                   |
| ---------------- | -------------------------------------------------------------------------------------------------------------- |
| 1. Query changes | Your question, and any rewritten or extra versions of it                                                       |
| 2. Search        | What each query found, and the combined list with scores. `hybrid` also shows each chunk's dense and BM25 rank |
| 3. Rerank        | The order before and after reranking, side by side                                                             |
| 4. Context       | The exact text the model was given, and what was left out and why                                              |
| 5. Answer        | Model, prompt version, tokens, time and the list of citations                                                  |

<img src="images/playground_2.png" alt="The Rerank stage: search order on the left, reranked order on the right" width="1695">

In the **Rerank** view, a green ▲ means a chunk moved up, a red ▼ that it moved down, and
_dropped_ that it did not make the final list. Above, the chunk that search placed 10th moved to
2nd.

**Finding the cause of a wrong answer.** Work through the stages in order:

1. **Search:** is the right chunk there at all? If not, try `hybrid`, retrieve more, or change the
   chunking.
2. **Rerank:** was it retrieved but then dropped? Keep more chunks.
3. **Context:** did the model receive it? Check the token limit and compression.
4. If the model had the right text and still answered wrongly, the problem is the model.

### 3. Evaluation

One question tells you little. Here you run many questions through several pipelines and compare
them.

<img src="images/evaluation.png" alt="The Evaluation screen with retrieval scores, precision and recall charts, answer scores and per-question results" width="1016">

#### Run an experiment

Open **Run a new experiment**.

1. **Import a question set:** give it a name, choose a `.jsonl` or `.csv` file and press
   **Import**. `sample_documents/evaluation/` has 20 questions about the HSA sample PDF. The file
   format is described under [Evaluate and compare pipelines](#evaluate-and-compare-pipelines).
2. **Choose up to four pipelines.** The first is the baseline. The **Add dense, hybrid and
   hybrid + rerank** button creates three to start with.
3. Optionally tick **Grade answers with the language model** to score whether answers are correct
   and faithful to their sources. It is much slower.
4. Name the experiment and press **Run experiment**. It uses the index build selected in the top
   bar. Progress bars show how far each pipeline has got.

Pick any finished run from **Experiment**.

#### Retrieval: did search find the right text?

| Score       | Question it answers (1 is best)                    |
| ----------- | -------------------------------------------------- |
| Precision@k | What share of the top k results are relevant?      |
| Recall@k    | What share of the relevant items are in the top k? |
| Hit rate@k  | Is there anything relevant in the top k?           |
| MRR@k       | How near the top is the first relevant result?     |
| MAP@k       | Are the relevant results ranked early?             |
| NDCG@k      | How close is the ranking to the ideal one?         |

- **k** is how many top results to score. Changing it rescores the saved results at once.
- **Judge relevance by** passages (did the chunk contain the expected text?) or documents (did it
  come from the right file?). With only one document, use passages.
- The two charts show precision and recall at every k, one line per pipeline. The dashed line
  marks your k. With several pipelines, the best score in each column is bold.

Low precision is not always bad. A question with one relevant passage can reach at most 0.2 at
k = 5, which is why the screenshot shows precision 0.20 with recall 1.00.

#### Answers: was the reply good, and what did it cost?

_Correct_ and _Faithful_ appear when grading is on; the judge is a model, so spot-check it.
_Citations right_ is the share of cited chunks that are relevant. _Answered or declined rightly_
covers questions the documents cannot answer. Then come seconds per answer, input tokens and
**Errors**.

**Check Errors first.** A question whose answer failed keeps its retrieval scores, because the
search had already worked, but it has no answer scores. The screen lists the failures and the
first error. Fix the cause and run the experiment again before comparing pipelines. (In the
screenshot, 13 of 20 questions failed because the computer ran short of memory, and that older
run scored only the other 7.)

#### Question by question

Each button shows one question's precision and recall for one pipeline (`P 0.20 · R 1.00`), or
_Error_ if the search failed, or _(no answer)_ after it if only the answer did. Click a score to open that run in the Playground and see the five stages.
**Download CSV** at the bottom exports the experiment.

### 4. Glossary

Short definitions of the chunking, query and retrieval strategies, the reranking and context
options and every metric. It needs no collection.

<img src="images/glossary.png" alt="Explanation of different terms/techniques used " width="1016">

## Troubleshooting

| What you see                                              | What to do                                                                                                                                                                                                                                                                          |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model requires more system memory ... than is available` | Ollama cannot load the chat model. Restart the worker after updating. Close other programs, set `OLLAMA_NUM_PARALLEL=1` for the Ollama service, or set `CHAT_MODEL` in `backend/.env` to a smaller model you have pulled, then restart the API and worker. Run the experiment again |
| Pipelines have identical scores or lines                  | Look for errors first. Otherwise the questions are too easy to tell them apart: try k = 1, or add harder questions                                                                                                                                                                  |
| A job or build stays queued                               | Check that the Celery worker and Redis are running. The worker does one job at a time                                                                                                                                                                                               |
| The interface cannot reach the backend                    | Start the API, or set `BACKEND_URL` if it is not on port 8000                                                                                                                                                                                                                       |
| A new document is not found by search                     | Build a new index: older builds do not include it                                                                                                                                                                                                                                   |
| No retrieval scores                                       | The questions name no relevant documents or passages                                                                                                                                                                                                                                |

## Setup

Needs PostgreSQL with pgvector, Redis, Ollama and Python 3.12. Run everything from `backend/`.

```bash
source ~/Documents/JobPreparation/RayAdvertizing/Assignment/.venv/bin/activate
pip install -r requirements-dev.txt -r requirements-parsing.txt -r requirements-rerank.txt   # or: uv pip install ...
pip install -r ../frontend/requirements.txt
ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct       # answers questions; also used by proposition chunking

cp -n .env.example .env               # if .env is missing; then set a password in both URLs
./scripts/setup_postgres.sh           # once, uses sudo: pgvector, role, both databases
alembic upgrade head
```

The setup script expects a letters-and-digits password and a local cluster (`pg_lsclusters`).

## Run

```bash
uvicorn app.main:app --reload --port 8000                    # terminal 1
celery -A app.workers.celery_app worker --loglevel=info      # terminal 2
```

```bash
cd ../frontend && streamlit run streamlit_app.py             # terminal 3
```

Then open the interface at http://127.0.0.1:8501. API docs: http://127.0.0.1:8000/docs. Readiness: `GET /api/v1/ready`.

## Try it

```bash
A=http://127.0.0.1:8000/api/v1
curl -X POST $A/collections -H 'content-type: application/json' -d '{"name":"hr-policies"}'
curl -X POST $A/collections/<collection_id>/documents -F file=@handbook.pdf
curl $A/jobs/<job_id>
curl $A/documents/<document_id>

# Index the collection. With no body: recursive, 512 tokens, 64 overlap.
curl -X POST $A/collections/<collection_id>/index-builds
curl -X POST $A/collections/<collection_id>/index-builds -H 'content-type: application/json' \
  -d '{"chunking":{"strategy":"fixed","parameters":{"chunk_size":300,"chunk_overlap":30}}}'
curl $A/index-builds/<index_build_id>            # status and per-document outcome
curl $A/index-builds/<index_build_id>/stats
curl $A/documents/<document_id>/chunks           # ?index_build_id=&page=&min_tokens=&max_tokens=
curl $A/chunks/<chunk_id>/neighbors
curl $A/strategies/chunking                      # parameters, defaults and ranges
```

## Ask a question

```bash
curl -X POST $A/query -H 'content-type: application/json' \
  -d '{"collection_id":"<collection_id>","query":"How many days of leave do employees get?","debug":true}'
curl $A/runs/<run_id>            # answer, settings, model versions, tokens
curl $A/runs/<run_id>/trace      # each step with its duration
curl $A/runs/<run_id>/retrieval  # ranks, scores, and why a chunk was left out
curl $A/runs/<run_id>/context    # exactly what the model was given
```

Only `collection_id` and `query` are required. The optional settings, with their defaults:

```json
{
  "index_build_id": null,
  "retrieval": { "strategy": "dense", "parameters": { "top_k": 5 } },
  "reranking": { "strategy": "none", "parameters": {} },
  "query_transformations": [],
  "context": {
    "max_context_tokens": 2000,
    "expand_parent": false,
    "adjacent_chunks": 0,
    "compress": false
  },
  "generation": { "model": null, "temperature": 0, "max_output_tokens": 500 }
}
```

- Without `index_build_id`, the active build is used, else the newest successful one.
- `model: null` means `CHAT_MODEL` from `.env` (default `qwen2.5:7b-instruct`).
- On a CPU, expect about 20 s for a small context and a few minutes for a large one.
- Citations are checked to point at a supplied source, not that the source supports the claim.
  Measuring that is part of the evaluation milestone.
- Questions and answers are saved. Deleting a document removes its chunk text from old runs,
  but an answer already written may still quote it. Deleting the collection removes its runs.

## Retrieval and reranking

Choose them per query; nothing needs re-indexing. `GET /strategies` lists every parameter.

| Retrieval         | What it does                            | Main settings (default)                                            |
| ----------------- | --------------------------------------- | ------------------------------------------------------------------ |
| `dense` (default) | Similar meaning                         | `top_k` 5, `score_threshold`                                       |
| `bm25`            | Shared words: names, codes, exact terms | `top_k` 5, `k1` 1.2, `b` 0.75                                      |
| `hybrid`          | Both, merged by Reciprocal Rank Fusion  | `dense_candidates` 30, `bm25_candidates` 30, `rrf_k` 60, weights 1 |
| `mmr`             | Similar but not repetitive              | `candidate_k` 20, `lambda_mult` 0.5                                |

```json
{
  "retrieval": { "strategy": "hybrid", "parameters": { "top_k": 5 } },
  "reranking": {
    "strategy": "cross_encoder",
    "parameters": { "candidate_k": 20 }
  }
}
```

- With reranking, `candidate_k` chunks are retrieved and the best `top_k` are kept.
  Reranking replaces the retrieval order, including MMR's variety ordering.
- Scores mean different things per strategy (cosine, BM25, RRF, reranker), so do not
  compare them across strategies. Each result's `scores` keeps every earlier score and rank.
- Reranking needs `pip install -r requirements-rerank.txt`. The default model
  (`cross-encoder/ms-marco-MiniLM-L-6-v2`) downloads on first use, reads at most 512 tokens
  of question plus chunk, and is English only. Allowed models are set by `RERANKER_MODELS`.
- BM25 stems English words.

## Query and context enhancements

All are off by default. To compare, ask the same question with and without one and look at
`/runs/<run_id>/trace`.

```json
{
  "query_transformations": [
    { "strategy": "multi_query", "parameters": { "variants": 3 } }
  ],
  "context": { "expand_parent": true, "adjacent_chunks": 1, "compress": true }
}
```

| Transformation | What is searched                                 | Main settings (default)  |
| -------------- | ------------------------------------------------ | ------------------------ |
| `rewrite`      | A clearer version of the question                | `include_original` false |
| `multi_query`  | The question and other phrasings, merged by rank | `variants` 3             |
| `hyde`         | A made-up answer passage                         | `include_original` true  |

- List them in the order above, each at most once. `"enabled": false` switches one off.
- Only the search uses them. Reranking and the answer use your own question.
- Each one is an extra model call: more seconds, and more tokens (counted in `metrics`).

| Context setting   | Effect                                                                    |
| ----------------- | ------------------------------------------------------------------------- |
| `expand_parent`   | Shows the parent of a `parent_child` or `proposition` chunk               |
| `adjacent_chunks` | Adds up to 3 neighbouring chunks on each side                             |
| `compress`        | Keeps the sentences most like the question (`compress_keep`, default 0.5) |

- If a widened passage does not fit `max_context_tokens`, the chunk alone is tried.
- Compression can drop the sentence with the answer, or an exception to a rule.
- `/runs/<run_id>/context` returns `context_text`: exactly what the model read.

## Evaluate and compare pipelines

1. **Write questions** in a `.jsonl` or `.csv` file, one per line:

   ```json
   {"question": "How many days of leave?", "reference_answer": "Twenty days.", "relevant_documents": ["leave.md"], "relevant_passages": ["twenty days of paid leave"]}
   {"question": "What is the parking fee?", "answerable": false}
   ```

   In CSV, separate several documents with `;` and several passages with `||`.

2. **Load and check them.**

   ```bash
   curl -X POST $A/datasets -H 'content-type: application/json' -d '{"name":"golden"}'
   curl -X POST $A/datasets/<dataset_id>/import -F file=@questions.jsonl
   curl -X POST $A/datasets/<dataset_id>/validate -H 'content-type: application/json' -d '{"collection_id":"<collection_id>"}'
   ```

3. **Save the pipelines** to compare (same settings as a query).

   ```bash
   curl -X POST $A/pipelines -H 'content-type: application/json' -d '{"name":"hybrid","config":{"retrieval":{"strategy":"hybrid"}}}'
   ```

4. **Run an experiment.** The first variant is the baseline. Give a variant its own
   `index_build_id` to compare chunking strategies.

   ```bash
   curl -X POST $A/experiments -H 'content-type: application/json' -d '{
     "name": "retrieval", "collection_id": "<collection_id>", "dataset_id": "<dataset_id>",
     "variants": [{"label": "dense", "pipeline_id": "<id>"}, {"label": "hybrid", "pipeline_id": "<id>"}],
     "evaluation": {"k": 5, "judge": {"enabled": false}}}'
   curl -X POST $A/experiments/<experiment_id>/run
   curl $A/experiments/<experiment_id>            # progress
   curl $A/experiments/<experiment_id>/results    # totals, per question, regressions
   curl "$A/experiments/<experiment_id>/report?format=csv" -o report.csv
   ```

A single pipeline can be run with `POST /evaluations`; `/evaluations/<id>/failures` lists the
questions to look at. Each question is a normal run, so its trace is at `/runs/<run_id>/trace`.

| Metric                                                            | Meaning (1 is best)                                                                        |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `doc_*`, `passage_*`                                              | `hit_rate`, `recall`, `precision`, `mrr`, `map`, `ndcg` at `k`, for documents and passages |
| `context_recall`                                                  | Share of passages in the text the model read                                               |
| `citation_coverage`, `citation_correctness`                       | Sentences that cite; citations that point to relevant text                                 |
| `abstention_correct`                                              | Answered when it should, said "I don't know" when it should                                |
| `faithfulness`, `answer_relevance`, `correctness`, `completeness` | From the judge model, if enabled                                                           |

- Retrieval metrics are also saved for every k from 1 to 50 (`metrics_by_k`), so the
  interface can change k without running again.
- Passages are matched as text, so they work across chunkings. One split over two chunks is missed.
- Judge scores are estimates: check a sample yourself, especially if the judge also answered.
- Evaluating takes about one query per question and variant (20 s or more on a CPU);
  the judge roughly doubles or triples that. The worker does nothing else meanwhile.
- A dataset is frozen once evaluated; `POST /datasets/<id>/versions` makes an editable copy.
- Use at least 50 reviewed questions before drawing conclusions.

## Chunking strategies

| Strategy              | What it does                             | Main settings (default)                          |
| --------------------- | ---------------------------------------- | ------------------------------------------------ |
| `fixed`               | Equal windows                            | `chunk_size` 512, `chunk_overlap` 64             |
| `recursive` (default) | Paragraph, line, sentence, word          | `chunk_size` 512, `chunk_overlap` 64             |
| `sentence`            | Groups of sentences                      | `sentences_per_chunk` 8, `overlap_sentences` 1   |
| `layout`              | Sections, tables, slides, sheets         | `max_chunk_size` 512                             |
| `parent_child`        | Small children, larger parent            | `child_size` 200, `parent_size` 1000             |
| `semantic`            | Splits where the topic changes           | `max_chunk_size` 512, `breakpoint_percentile` 95 |
| `contextual_header`   | A base strategy plus title and headings  | `base_strategy`, `base_parameters`               |
| `proposition`         | LLM rewrites text as single facts (slow) | `passage_size` 512, `model`                      |

`parent_child` and `proposition` store parents (context only) and children (searched);
filter with `GET /documents/{id}/chunks?role=child`.

## Code layout

```
app/api/         HTTP routes and request/response shapes
app/services/    what each operation does (index_build_service.py is the ingestion pipeline)
app/ingestion/   parsers, chunkers, embeddings, vector store
app/rag/         retrieval/, reranking/, context building, prompt, citations
app/evaluation/  metrics, judge, import, comparison
app/providers/   language model clients
app/db/          tables and migrations
app/workers/     Celery tasks
```

## Test

```bash
pytest          # wipes the database in TEST_DATABASE_URL (its name must end in _test)
ruff check . && ruff format --check .
RUN_INTEGRATION=1 pytest tests/test_real_stack.py   # real Docling and Ollama
```

## Behaviour worth knowing

- Accepted types: PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown, HTML; 50 MB by default.
- The same content twice in one collection returns 409 with the existing document ID.
- Deleting a document keeps its row and job history but removes the file.
  Deleting a collection removes everything in it.
- If Redis is down during an upload, the job is saved as `failed`; use `POST /jobs/{id}/retry`.
- An index build snapshots the collection's documents. If any one fails, the build fails and
  keeps no chunks. Documents uploaded later need a new build.
- Activating a build makes it the default for chunk listing.
- The first parse of a PDF is slow on CPU and downloads Docling models. Parser output is cached;
  `reprocess` clears it.
- Scanned PDFs are read with OCR. DOCX and other unpaged formats have no page numbers.
- The vector column is 768-dimensional; another embedding size needs a migration.
- Restart the API and worker after pulling code changes.
- There is **no authentication** yet. Keep the API bound to localhost.
