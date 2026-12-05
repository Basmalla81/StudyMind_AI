-- StudyMind AI - PostgreSQL schema (Member 6: Database)
-- Embeddings live in ChromaDB, linked to lectures by lecture_id.

CREATE TABLE users (
    id            SERIAL PRIMARY KEY,
    name          VARCHAR(120) NOT NULL,
    email         VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE lectures (
    id            SERIAL PRIMARY KEY,
    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title         VARCHAR(255) NOT NULL,
    language      VARCHAR(5) NOT NULL DEFAULT 'en' CHECK (language IN ('ar','en','mixed')),
    file_path     TEXT NOT NULL,
    page_count    INTEGER,
    status        VARCHAR(12) NOT NULL DEFAULT 'uploaded'
                  CHECK (status IN ('uploaded','processing','ready','failed')),
    error_message TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_lectures_user ON lectures(user_id);

-- One cached summary per (lecture, language)
CREATE TABLE summaries (
    id         SERIAL PRIMARY KEY,
    lecture_id INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    language   VARCHAR(2) NOT NULL CHECK (language IN ('ar','en')),
    content    JSONB NOT NULL,   -- {main_topics, important_points, key_definitions, sections}
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (lecture_id, language)
);

CREATE TABLE quizzes (
    id         SERIAL PRIMARY KEY,
    lecture_id INTEGER NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    title      VARCHAR(255),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_quizzes_lecture ON quizzes(lecture_id);

CREATE TABLE questions (
    id             SERIAL PRIMARY KEY,
    quiz_id        INTEGER NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    position       INTEGER NOT NULL DEFAULT 0,
    type           VARCHAR(3) NOT NULL CHECK (type IN ('MCQ','TF')),
    text           TEXT NOT NULL,
    options        JSONB,            -- MCQ: ["...","...","...","..."]; TF: NULL
    correct_answer VARCHAR(255) NOT NULL,  -- MCQ: letter A-D; TF: 'True'/'False'
    topic          VARCHAR(255) NOT NULL DEFAULT 'General',
    source_page    INTEGER,
    explanation    TEXT,
    validated      BOOLEAN NOT NULL DEFAULT FALSE  -- answer verified against lecture text
);
CREATE INDEX ix_questions_quiz ON questions(quiz_id);

CREATE TABLE results (
    id         SERIAL PRIMARY KEY,
    quiz_id    INTEGER NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    score      INTEGER NOT NULL,             -- number of correct answers
    total      INTEGER NOT NULL,
    percentage DOUBLE PRECISION NOT NULL,
    answers    JSONB NOT NULL,               -- {question_id: {answer, is_correct}}
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_results_quiz ON results(quiz_id);
CREATE INDEX ix_results_user ON results(user_id);

CREATE TABLE topic_performance (
    id        SERIAL PRIMARY KEY,
    result_id INTEGER NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    topic     VARCHAR(255) NOT NULL,
    correct   INTEGER NOT NULL,
    total     INTEGER NOT NULL CHECK (total > 0),
    CHECK (correct BETWEEN 0 AND total)
);
CREATE INDEX ix_topicperf_result ON topic_performance(result_id);

-- Evaluation tracking (stores every evaluation run so results can be compared over time)
CREATE TABLE evaluation_runs (
    id         SERIAL PRIMARY KEY,
    name       VARCHAR(255) NOT NULL,
    config     JSONB,      -- model names, chunk size, top-k, etc.
    metrics    JSONB,      -- aggregated metrics
    notes      TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE evaluation_items (
    id       SERIAL PRIMARY KEY,
    run_id   INTEGER NOT NULL REFERENCES evaluation_runs(id) ON DELETE CASCADE,
    category VARCHAR(10) NOT NULL CHECK (category IN ('rag','quiz','summary')),
    language VARCHAR(2),
    ref      VARCHAR(100),
    payload  JSONB NOT NULL   -- per-item scores and raw output
);
CREATE INDEX ix_evalitems_run ON evaluation_items(run_id);
