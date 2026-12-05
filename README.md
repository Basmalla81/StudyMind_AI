# StudyMind AI - Database & Evaluation (Member 6)

This package covers everything assigned to Member 6 in the project document:
**database design, saving results, performance analysis, quality testing.**

```
studymind_db_eval/
├── db/                         PART 1 - DATABASE
│   ├── schema.sql              PostgreSQL tables (run once)
│   ├── models.py               same tables as SQLAlchemy classes
│   ├── database.py             connection + FastAPI dependency get_db()
│   ├── repository.py           functions Member 2 calls (save/load/grade)
│   └── analysis.py             topic-based performance analysis
├── evaluation/                 PART 2 - EVALUATION
│   ├── generate_testset.py     builds the test set from a lecture PDF using an LLM
│   ├── llm.py                  Groq client (also the LLM judge)
│   ├── metrics.py              all metrics (Recall@5, faithfulness, ...)
│   ├── run_eval.py             runs the tests against the backend, writes a report
│   ├── human_eval_rubric.md    scoring sheet for manual review
│   └── datasets/testset_template.json   test questions (you fill this in)
├── tests/                      automatic tests for both parts
├── requirements.txt
└── .env.example
```

---------------------------------------------------------------------

## PART 1 - DATABASE

### 1.1 Tables and how they connect

```
users ──< lectures ──< summaries          (one cached summary per lecture + language)
               │
               └──< quizzes ──< questions (type MCQ/TF, topic, source_page)
                       │
                       └──< results ──< topic_performance   (correct/total per topic)

evaluation_runs ──< evaluation_items      (stores every evaluation run)
```
Embeddings are NOT here: they stay in ChromaDB and are linked by `lecture_id`.

| Table | Purpose | Key fields |
|---|---|---|
| users | accounts | name, email |
| lectures | uploaded PDFs | language (ar/en/mixed), page_count, status (uploaded/processing/ready/failed) |
| summaries | cached summaries (saves LLM cost) | lecture_id + language unique, content JSON |
| quizzes | one generated quiz | lecture_id |
| questions | quiz questions | type, options, correct_answer, **topic**, **source_page**, validated |
| results | one quiz attempt | score, total, percentage, answers JSON |
| topic_performance | per-topic counts for the analysis feature | topic, correct, total |
| evaluation_runs / items | history of evaluation runs | metrics JSON, per-item payload |

Additions compared with the project document (all small): `status` on lectures, `position`/`explanation`/`validated` on questions, `total`/`percentage` on results, and the two evaluation tables.

### 1.2 Setup (5 minutes)
```bash
pip install -r requirements.txt
createdb studymind                      # or create it in pgAdmin
psql studymind -f db/schema.sql         # creates all tables  (or: python -c "from db.database import init_db; init_db()")
cp .env.example .env                    # edit DATABASE_URL if needed
```

### 1.3 What each API endpoint should call (for Member 2)
| Endpoint | Call |
|---|---|
| POST /api/lectures | `create_lecture(...)`, then `set_lecture_status(db, id, "processing")` -> `"ready"` or `"failed"` |
| GET /api/lectures/{id} | `db.get(Lecture, id)` (status + page_count) |
| POST /api/lectures/{id}/summary | `get_summary(...)` first (cache hit = no LLM call); else generate, then `save_summary(...)` |
| POST /api/lectures/{id}/quiz | Member 5 returns a list of question dicts -> `create_quiz(db, lecture_id, questions)` |
| POST /api/quizzes/{id}/submit | `submit_quiz(db, quiz_id, user_id, {question_id: answer})` - returns score, wrong count, wrong questions with correct answers |
| GET /api/quizzes/{id}/analysis | `get_analysis(db, quiz_id)` |
| history page (optional) | `list_history(db, user_id)` |

Question dict format (agree this with Member 5):
```json
{"type":"MCQ","text":"...","options":["...","...","...","..."],"correct_answer":"B",
 "topic":"Activation Functions","source_page":8,"explanation":"...","validated":true}
```
TF questions: `options` omitted, `correct_answer` = `"True"`/`"False"` (Arabic `صح`/`خطأ` also accepted when grading).

### 1.4 Performance analysis rules
Per topic: `percentage = correct / total`.
- >= 90% -> **Excellent**
- >= 70% -> **Good**
- < 70% -> **Needs Revision**, and the response lists `review_pages` (source pages of the questions the student got wrong).

This reproduces the document's example: 5/5 Excellent, 4/5 Good, 2/5 Needs Revision. Change the two constants in `db/analysis.py` to tune it.

Example output of `get_analysis`:
```json
{"score":12,"total":16,"percentage":75.0,
 "topics":[{"topic":"Activation Functions","correct":2,"total":5,"percentage":40.0,"level":"Needs Revision","review_pages":[8]}, ...],
 "strong_topics":["Neural Networks","Backpropagation"],"revise_topics":["Activation Functions"]}
```

---------------------------------------------------------------------

## PART 2 - EVALUATION

### 2.1 What is measured (matches section 11 of the document)
| Feature | Metric | How it is computed | Suggested target |
|---|---|---|---|
| Retrieval | **Hit@5 / Recall@5**, MRR | are the hand-labelled relevant pages inside the top-5 retrieved chunks | Hit@5 >= 0.85 |
| Citations | citation precision / recall | cited pages vs. relevant pages | precision >= 0.80 |
| Chatbot | **Faithfulness** | LLM judge (fraction of claims supported by retrieved text); without a judge a word-overlap proxy `support_ratio` is used | >= 0.90 |
| Chatbot | **Answer Correctness** | LLM judge vs. reference answer, plus token-F1 (works for Arabic) | >= 0.80 |
| Chatbot | Hallucination guard | for questions NOT in the lecture the system must answer "insufficient information" (`refusal_ok`); for answerable ones it must not refuse (`false_refusal`) | refusal_ok >= 0.90 |
| Quiz | structure valid | 4 distinct options, answer inside options, topic + source_page present | >= 0.95 |
| Quiz | answer supported by lecture | word-overlap with the source page (+ optional LLM judge) | >= 0.85 |
| Summary | key-point coverage | how many hand-written key points appear in the summary | >= 0.75 |
| Summary + Quiz | **Human evaluation** | two reviewers, rubric in `human_eval_rubric.md` | mean >= 4/5 |
| All | Arabic vs English | every table is split by language | no big gap |
| System | latency p50 / p95, error count | measured per chat call | - |

Targets are suggestions - agree on the final numbers with your supervisor.

### 2.0 Generate the test set automatically (Groq)
You do **not** write the questions by hand. A script reads the lecture PDF and asks an LLM (Groq) to create the test set; you only review a sample.

One-time setup:
1. Create a free key at https://console.groq.com -> API Keys.
2. Copy `.env.example` to `.env` and paste the key after `GROQ_API_KEY=` (the file `.env` is git-ignored; never share the key).
3. `python -m pip install requests pypdf`

Generate (once per lecture; use `--append` so lectures accumulate in the same file):
```bash
python -m evaluation.generate_testset "C:\lectures\ml_lecture.pdf" --lecture-id 1 --language en
python -m evaluation.generate_testset "C:\lectures\nn_lecture_ar.pdf" --lecture-id 2 --language ar --append
```
`--lecture-id` must be the id the lecture has in the backend/database.

What it produces in `evaluation/datasets/testset.json`:
| Part | How it is made | Used for |
|---|---|---|
| ~12 single-page questions + reference answer + exact page | LLM writes them from one page at a time, so the correct page is known automatically | Recall@5, correctness, citations |
| 2 multi-page questions | built from two adjacent pages | harder retrieval |
| 4 questions NOT in the lecture | LLM invents related questions the lecture does not cover | hallucination test |
| 8 key points | LLM lists the main ideas | summary coverage |
| 1 quiz entry | lecture id + PDF path | quiz checks |

Built-in quality filter: an answer is dropped automatically if its words are not found in the source page.

**Your review (about 20 minutes per lecture):** open `testset.json`, read ~20% of the items, delete bad ones (unclear question, wrong answer, an "out-of-scope" question that the lecture actually answers). Report in your documentation that the test set was LLM-generated and human-reviewed - this is a standard method.

Use the same LLM as the judge for faithfulness/correctness/quiz support:
```bash
python -m evaluation.run_eval --testset evaluation/datasets/testset.json --judge evaluation.llm:ask_llm
```
Limits to mention in the report: generated questions can be easier than real student questions, and using the same model family to generate and to judge can be slightly optimistic. Free-tier rate limits are handled automatically (retry + `--sleep`). The default model name may change - set `GROQ_MODEL` in `.env` if Groq renames it. Lecture text is sent to the LLM provider, so only use lectures you are allowed to share.

### 2.2 Step-by-step workflow
1. **Week 1-2 - build the test set:** generate it with `generate_testset.py` (section 2.0), then review a sample and delete bad items. The manual rules below only tell you what a good test set contains:
   - Pick 4-5 lectures: >= 2 English, >= 2 Arabic, 1 mixed.
   - Per lecture write ~15 questions: ~70% answerable (definition, factual, comparison, multi-page), ~30% not in the lecture.
   - For every answerable question write `gold_answer` and `relevant_pages`.
   - Per lecture write 5-8 `key_points` for the summary check.
2. **Week 1-2 - model comparison** (risk table in the document): run the evaluation once per embedding model / LLM and compare Arabic results. Use `--name` to label each run.
3. **Week 3 onward - run on every major change**:
   ```bash
   python -m evaluation.run_eval --base-url http://localhost:8000 \
       --testset evaluation/datasets/testset.json --k 5 --name embed-multilingual-e5
   ```
   Output goes to `evaluation/results/<name>.md` (readable table with PASS/FAIL) and `.json` (details), plus two CSV sheets for manual review.
4. **Week 5 - human evaluation**: fill the two CSVs (`summary_human_review.csv`, `quiz_human_review.csv`) following the rubric, then report averages and agreement.
5. **Final report**: paste the .md tables into the documentation, discuss failures (look at `details` in the .json to find the worst questions).

### 2.3 What you need from teammates
- **Member 4 (RAG)** - for *true* Recall@5, expose a function and pass it with `--retriever`:
  ```python
  def retrieve(question: str, lecture_id: int, k: int) -> list[dict]:   # [{"page": 4, "text": "..."}]
  ```
  Without it the script falls back to cited pages (marked `cited_pages_proxy` in the report).
- **Member 2 (backend)** - if endpoint payloads differ from the proposal, edit the 3 small methods in `Client` (`run_eval.py`).
- **LLM judge (optional but recommended)** - pass `--judge mymodule:ask_llm` where `ask_llm(prompt: str) -> str` wraps whichever LLM API the team uses. Use a different/stronger model than the one that generated the answers if possible.
- Add `--save-db` to store each run in the `evaluation_runs` / `evaluation_items` tables.

---------------------------------------------------------------------

## Quick health check
```bash
python check_setup.py
```
Connects to your PostgreSQL, creates the tables if needed, runs the full flow (user -> lecture -> summary -> quiz -> submit -> analysis), prints PASS/FAIL per step and removes its test data. Send the printed output if anything fails.

## Testing
```bash
python -m pytest -q
```
- `tests/test_metrics.py` - retrieval metrics, Arabic normalization, token-F1, quiz validation.
- `tests/test_db.py` - runs on in-memory SQLite: saving a quiz, submitting answers, grading (letter / option text / Arabic True-False), analysis reproducing the document's example, summary caching.

Status of this package: `check_setup.py` passed on SQLite (all repository functions: user, lecture, summary cache, quiz, grading, analysis, history). Evaluation metric tests and test-set generator tests pass. `schema.sql` has not been run on a real PostgreSQL server by the author - if you hit any problem there, create the tables with `python -c "from db.database import init_db; init_db()"` instead (same tables, created from the models).
