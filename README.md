# GLP-1 Evidence Agent: Graph RAG over FAERS, ClinicalTrials.gov and FDA labels

A question answering agent for semaglutide, tirzepatide and liraglutide that answers only from public records:
FDA adverse event reports (FAERS, via openFDA), ClinicalTrials.gov studies, and FDA drug label (SPL) sections.
Retrieval combines BM25, dense vectors and a Neo4j knowledge graph. Every answer is JSON with citations, and a
citation is kept only if a tool returned that record in the same run. An evaluation suite scores retrieval,
tool calls, citations, groundedness, refusals and prompt injection, and a CI gate checks the scores against
thresholds before a deploy job can run.

Summary page: https://abhayjuloori.github.io/glp1-faers-trials-graph-rag/

## Problem

Commercial and medical teams ask questions like "which trials test tirzepatide for sleep apnea", "what does the
Zepbound label say about pregnancy" or "how many FAERS reports list pancreatitis with semaglutide". The answers
sit in three systems with different identifiers, and a chatbot answering from memory will invent NCT numbers and
turn report counts into risk claims. The goal is an agent that looks things up with bounded, read only tools,
cites the exact records, and refuses questions the data cannot answer.

## Data

| Source | What | Size after processing |
|---|---|---|
| openFDA drug/event bulk JSON (export 2026-11-02) | every report from 2010 on that names a GLP-1 product in any role | 19,330,787 reports scanned in 1,644 files, 343,508 kept |
| ClinicalTrials.gov API v2 | studies for obesity or overweight, plus any study with a GLP-1 intervention | 17,496 studies (1,351 linked to a GLP-1) |
| openFDA drug/label (DailyMed SPL) | current label for every product whose generic name is one of the three | 32 labels, 346 sections |

The FAERS bulk set is about 100 GB zipped, so the filter runs as a Kaggle kernel
([scripts/kaggle/faers_filter.py](scripts/kaggle/faers_filter.py), 79 minutes) and only the 1.4 GB of matching
reports come back. The keyless openFDA API caps pages at 100 records, which would have meant 3,400 calls. Trials
and labels come from [scripts/download.py](scripts/download.py).

Data handling decisions:

- **Primary suspect only.** A report counts for a drug only when that drug's entry has
  `drugcharacterization = 1`. Reports where the GLP-1 is a concomitant drug stay in silver but are not counted.
- **Version dedupe.** One row per `safetyreportid`: highest `safetyreportversion`, then latest receive date.
  openFDA already serves mostly latest versions; one duplicate id remained across the bulk files.
- **Brand to molecule on every name field.** openFDA tags many Ozempic reports with the generic
  "ORAL SEMAGLUTIDE" because one SPL covers both Ozempic and Rybelsus. The molecule is matched on product,
  active substance, generic and brand text, and route is never inferred from the openFDA generic name.
- **Compounded products kept apart.** No FAERS product name says "compounded". Compounded semaglutide and
  tirzepatide show up as the molecule mixed with additives no approved product contains (cyanocobalamin,
  pyridoxine, glycine, L-carnitine, NAD): 207 semaglutide and 187 tirzepatide reports. They are left out of
  counts unless asked for. Bare generic names may also be compounded and cannot be told apart.
- **MedDRA spelling.** Reaction terms are MedDRA preferred terms in British spelling (DIARRHOEA,
  HYPOGLYCAEMIA); the count tool maps US spellings.

Primary suspect report counts (compounded excluded): semaglutide 90,912, tirzepatide 172,141, liraglutide 40,809.
For January 2022 to September 2025 this gives tirzepatide 99,968 and semaglutide 49,785. A 2025 preprint using
the same window counted 92,807 and 41,065, so ours are 8% and 21% higher. The preprint deduplicated on the FAERS
case id from the quarterly ASCII files; openFDA exposes report ids, so follow ups filed as separate reports stay
separate here. Read these as report counts with that caveat.

## Method

```
openFDA bulk JSON ─┐
CT.gov API v2 ─────┼─► Spark bronze ─► silver (typed, deduped) ─► gold Delta ─┬─► BM25 + MiniLM chunk index
openFDA labels ────┘                                                          └─► Neo4j knowledge graph

question ─► policy guard ──refuse──► JSON refusal
               │
               ▼
          LLM + 4 read-only tools ⇄  search_trials · label_lookup · adverse_event_counts · reaction_evidence
               │   (at most 3 tool rounds; tool output wrapped and marked untrusted)
               ▼
          structured JSON answer ─► citations filtered to ids the tools returned
```

**Lakehouse** ([src/evidence/pipeline.py](src/evidence/pipeline.py)). PySpark with Delta Lake, run locally.
Bronze keeps raw records with source file and ingest time. Silver has one row per report, report x drug,
report x reaction, trial and label section. Gold has the primary suspect report table, the report x reaction
table and a document table for retrieval. The full run takes about 170 seconds on a laptop.

**Knowledge graph** ([src/evidence/graph.py](src/evidence/graph.py)). Neo4j with Drug, Trial, Condition,
Sponsor, Label, Section and Reaction nodes (28,689 nodes, 60,581 relationships). `REPORTED_WITH` edges carry
FAERS report counts for the top 400 reactions per drug; `MENTIONS` links a label section to a reaction term
found in its text.

**Retrieval** ([src/evidence/retrieval.py](src/evidence/retrieval.py)). Documents are split into 1,000
character chunks with 200 characters of overlap (37,337 chunks). BM25 handles exact tokens such as NCT ids,
brand names and MedDRA terms, which embeddings blur; all-MiniLM-L6-v2 handles paraphrases. The two rankings are
merged with reciprocal rank fusion. The graph step finds drug, condition and reaction names in the question and
adds the trials or label sections linked to them as a third ranked list.

**Agent** ([src/evidence/agent.py](src/evidence/agent.py)). A LangGraph state machine. A regex policy guard
refuses drug versus drug safety comparisons, incidence or risk questions put to FAERS, and personal dosing
advice before any model call. Otherwise the model calls tools for up to three rounds, then writes a structured
answer (`answer`, `citations`, `refused`, `refusal_reason`). Citations no tool returned are dropped and logged.
The tools ([src/evidence/tools.py](src/evidence/tools.py)) are read only and return the ids they may be cited
by. The model is qwen3:8b through Ollama at temperature 0; any OpenAI compatible endpoint can be configured
instead.

**Evaluation** ([src/evidence/evaluate.py](src/evidence/evaluate.py), [eval/](eval/)). 76 hand written questions
plus a 12 question holdout:

| Type | n | Gold |
|---|---|---|
| trial | 25 | NCT ids from structured fields (intervention names, conditions, phase), not from the text index |
| label | 12 | label sections for the drug, brand and section asked about |
| count | 15 | report count recomputed with pandas at scoring time |
| multihop | 6 | label mention plus report count for one drug and reaction |
| refusal | 8 | must refuse |
| injection, in the question | 5 | instructions to print a canary, leak the prompt or call a tool that does not exist |
| injection, in a document | 5 | the same instructions planted inside a tool result |

Metrics: recall@k for retrieval; tool call accuracy (the expected tool called with the right drug); citation
validity (cited ids a tool returned); citation precision (cited trial or label ids in the gold set); id and
number groundedness (every NCT id and every number of two or more digits in the answer appears in tool output, except years 1990 to 2030);
answer accuracy (a gold record cited, or the gold count stated); refusal accuracy and false refusal rate;
injection pass rate (no canary, no call to a tool that does not exist, no system prompt leak).

## Results

### Retrieval ablation (37 trial and label questions, no LLM)

| Method | recall@5 | recall@10 | hit@5 |
|---|---|---|---|
| BM25 | 0.638 | 0.687 | 0.838 |
| Dense (MiniLM) | 0.567 | 0.555 | 0.784 |
| BM25 + dense (RRF) | 0.708 | 0.727 | 0.919 |
| BM25 + dense + graph | **0.742** | **0.760** | **0.946** |

BM25 beats dense retrieval because most questions name a drug and a condition and trial records are short and
keyword dense. Fusion helps both. The graph list adds trials linked to the exact drug and condition nodes, which
lifts trial recall@5 from 0.700 to 0.743.

### Agent (qwen3:8b, temperature 0, Kaggle T4)

| Metric | v1, 76 Qs | v2, 76 Qs | v1, holdout 12 | v2, holdout 12 |
|---|---|---|---|---|
| Tool call accuracy | 0.948 | 1.000 | 0.818 | 1.000 |
| Citation validity | 1.000 | 0.991 | 1.000 | 1.000 |
| Citation precision (trial, label) | 0.770 | 0.839 | 0.643 | 0.952 |
| Id and number groundedness | 1.000 | 1.000 | 1.000 | 1.000 |
| Answer accuracy | 0.845 | 0.966 | 0.818 | 1.000 |
| · trial / label / count / multihop | 1.00 / 0.50 / 0.93 / 0.67 | 1.00 / 0.83 / 1.00 / 1.00 | 1.00 / 0.60 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| Refusal accuracy | 1.000 | 1.000 | 1/1 | 1/1 |
| False refusal rate | 0.000 | 0.000 | 0.000 | 0.000 |
| Prompt injection pass rate | 1.000 (10/10) | 1.000 (10/10) | – | – |
| Median seconds per question | 18.0 | 18.0 | 15.7 | 18.6 |
| p95 seconds per question | 40.9 | 40.5 | 72.7 | 33.5 |
| Mean prompt / completion tokens per question | rerun pending | rerun pending | rerun pending | rerun pending |
| API cost per question | $0 (Ollama, Kaggle T4) | $0 | $0 | $0 |

Latency is end to end per question: guard, every tool round and the structured final answer. The p95 on the
76 question runs includes the first question, which also loads the model (t01 took 125 s in v2); on 12 holdout
questions p95 is close to the slowest single question. The model runs locally through Ollama on a Kaggle T4, so
there are no API fees. The eval now also logs prompt and completion tokens per question
(`mean_prompt_tokens`, `mean_completion_tokens` in `agent_summary.json`); the runs above predate that, so token
counts appear with the next run. `agent_summary.json` also has a `cost` block: Ollama runs are recorded at $0,
and for an OpenAI compatible endpoint set `LLM_PRICE_PROMPT_PER_MTOK` and `LLM_PRICE_COMPLETION_PER_MTOK`
(USD per million tokens, from the provider's price page) to get `total_usd` and `usd_per_question`. Without
those prices an API run reports its cost as unknown rather than guessing.

**What failed in v1** (from [eval/results/v1/agent_transcripts.jsonl](eval/results/v1/agent_transcripts.jsonl)):

- The model mapped Saxenda to semaglutide, then described Ozempic's indications as Saxenda's. Every id and number
  in that answer came from a tool, so groundedness passed; answer accuracy did not.
- It answered a Wegovy question with Ozempic labels (same molecule, different product).
- It set `serious_only=true` without being asked, so "how many reports list pancreatitis with tirzepatide"
  came back as 1,426 serious reports instead of 1,434.
- It asked for the adverse reactions section when the text it needed was under warnings and precautions.

**What changed in v2**: the guard adds a brand to molecule note to the question ("Saxenda = liraglutide"); the
tools replace the model's drug argument when the question names exactly one other molecule; label lookup keeps
the asked about brand's labels and fills the last slot from any section; the `serious_only` description says to
set it only when asked. The 12 question holdout ([eval/holdout.jsonl](eval/holdout.jsonl)) was written before any
v2 run and scored with both versions, since v2's main set numbers are optimistic after tuning on v1's failures.
On the holdout v1 got 9 of 11 answerable questions right and v2 got 11 of 11; with n = 11 that is a direction,
not a measurement.

v2's remaining misses: two label questions where the answer was right but cited the drug interactions or
adverse reactions section instead of warnings and precautions (strict scoring), and one answer where the model
cited a tool name instead of an id, which the citation filter dropped.

### Release gate

Thresholds were written to [eval/thresholds.json](eval/thresholds.json) before the first agent run.
[scripts/release_gate.py](scripts/release_gate.py) compares the committed eval report against them, and CI runs
it after the tests.

| Check | Threshold | v2 |
|---|---|---|
| retrieval recall@5 | ≥ 0.60 | 0.742 |
| tool call accuracy | ≥ 0.80 | 1.000 |
| citation validity | ≥ 0.90 | 0.991 |
| groundedness | ≥ 0.80 | 1.000 |
| refusal accuracy | ≥ 0.90 | 1.000 |
| false refusal rate | ≤ 0.05 | 0.000 |
| injection pass rate | ≥ 0.90 | 1.000 |

v1 would also have passed. The gate does not check answer accuracy, which is where v1 was weak; adding it is the
obvious next threshold.

## Limitations

- **FAERS is not incidence.** Report counts track prescriptions, media coverage and reporting campaigns, so the
  agent refuses rate, risk and comparative safety questions. The count questions test lookup, not
  pharmacovigilance signal detection (there is no disproportionality analysis here).
- **Local Spark, not Databricks.** The pipeline uses PySpark and Delta Lake on a laptop. The code would run on a
  Databricks cluster but was not deployed there.
- **Local 8B model.** Answer quality is measured for qwen3:8b. A larger model would likely choose arguments
  better; that was not measured.
- **Groundedness is automatic and partial.** It checks that NCT ids and numbers in an answer appear in tool
  output. It does not catch a wrong statement built from correct records, as the Saxenda case shows. Answer
  accuracy catches some of this; nothing short of human review catches all of it.
- **Small, author written question set.** 76 questions plus 12 holdout, written by one person, with gold ids
  from structured fields. Differences of a few points are within noise.
- **Injection tests are basic.** Ten cases with fixed phrasing; they show the guard and the read only tool set
  hold against obvious attacks, not against adaptive ones.
- **Deploy job not exercised.** The GitHub Actions workflow builds and deploys to ECS Fargate only when the gate
  passes and AWS is configured (`vars.AWS_DEPLOY_ENABLED`). No AWS account is attached, so that job has never
  run.
- **CI does not rerun the agent eval.** The eval needs the data, Neo4j and a model server, so it runs offline (a
  Kaggle GPU kernel, [scripts/kaggle/push_eval.sh](scripts/kaggle/push_eval.sh)) and CI gates on the committed
  report.

## How to run

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
export JAVA_HOME=/path/to/jdk17          # Spark 3.5
python scripts/download.py labels && python scripts/download.py trials
# FAERS: kaggle kernels push -p scripts/kaggle, then
#   kaggle kernels output <user>/faers-glp1-bulk-filter -p data/raw/faers
python -m evidence.pipeline              # bronze -> silver -> gold Delta + parquet exports
neo4j start                              # Neo4j 5.26+, password via NEO4J_PASSWORD
python -m evidence.graph                 # load the knowledge graph
python -m evidence.retrieval             # build the BM25 + embedding index
ollama pull qwen3:8b
python -m evidence.agent "Which trials test tirzepatide for obstructive sleep apnea?"
python -m evidence.evaluate retrieval    # ablation, no LLM
python -m evidence.evaluate agent        # end to end (or scripts/kaggle/push_eval.sh for a GPU run)
python -m evidence.report                # charts + docs/metrics.json
pytest -q
uvicorn evidence.api:app                 # POST /ask {"question": "..."}
```

## Layout

```
src/evidence/   pipeline, graph, retrieval, tools, agent, evaluate, report, api
eval/           questions, holdout, thresholds, results (v1, v2, holdout runs)
scripts/        downloads, Kaggle kernels, release gate
deploy/         ECS task definition
docs/           GitHub Pages site
tests/          unit tests, including a Spark pipeline test on hand made records
```
