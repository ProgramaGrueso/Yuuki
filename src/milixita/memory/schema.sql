-- src/milixita/memory/schema.sql
-- Esquema SQLite WAL + FTS5 (español) + sqlite-vec (384 dims) para Milixita.

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    title TEXT,
    active_voice_identity TEXT NOT NULL,
    active_vocal_style TEXT NOT NULL,
    incognito INTEGER NOT NULL DEFAULT 0 CHECK (incognito IN (0, 1)),
    summary_status TEXT NOT NULL DEFAULT 'open'
        CHECK (summary_status IN ('open', 'consolidated', 'archived')),
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    turn_id_runtime INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    content_normalized TEXT NOT NULL,
    vocal_style TEXT,
    stt_confidence REAL,
    audio_duration_ms INTEGER,
    token_count_est INTEGER NOT NULL,
    is_consolidated INTEGER NOT NULL DEFAULT 0 CHECK (is_consolidated IN (0, 1)),
    created_at INTEGER NOT NULL,
    UNIQUE (session_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_turns_session_unconsolidated
    ON turns(session_id, is_consolidated, turn_index);

CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    level TEXT NOT NULL CHECK (level IN ('rolling_window', 'session_final', 'periodic_digest')),
    start_turn_index INTEGER NOT NULL,
    end_turn_index INTEGER NOT NULL,
    summary_text TEXT NOT NULL,
    summary_normalized TEXT NOT NULL,
    token_count_est INTEGER NOT NULL,
    superseded_by INTEGER REFERENCES summaries(id) ON DELETE SET NULL,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_summaries_active
    ON summaries(session_id, level, created_at)
    WHERE superseded_by IS NULL;

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_key TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN (
        'identidad', 'preferencia', 'relacion', 'trabajo_proyecto',
        'rutina_horario', 'salud_contexto', 'instruccion_permanente', 'otro'
    )),
    subject TEXT NOT NULL DEFAULT 'usuario',
    content TEXT NOT NULL,
    content_normalized TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    source_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    source_turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
    valid_from INTEGER NOT NULL,
    valid_until INTEGER,
    superseded_by INTEGER REFERENCES facts(id) ON DELETE SET NULL,
    is_deleted INTEGER NOT NULL DEFAULT 0 CHECK (is_deleted IN (0, 1)),
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at INTEGER,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_active
    ON facts(category, fact_key, updated_at DESC)
    WHERE is_deleted = 0 AND superseded_by IS NULL AND valid_until IS NULL;

CREATE INDEX IF NOT EXISTS idx_facts_key
    ON facts(fact_key, valid_from DESC);

CREATE TABLE IF NOT EXISTS voice_profile (
    identity_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'es',
    anchor_wav_path TEXT NOT NULL,
    anchor_embedding_blob BLOB NOT NULL, -- 2048 float32 = 8192 bytes
    default_style TEXT NOT NULL,
    current_style TEXT NOT NULL,
    style_bank_json TEXT NOT NULL,
    min_similarity_threshold REAL NOT NULL DEFAULT 0.82,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS delegation_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT UNIQUE NOT NULL,
    session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    origin_turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
    agent_role TEXT NOT NULL,
    model_target TEXT NOT NULL,
    title TEXT NOT NULL,
    input_payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    progress_pct INTEGER NOT NULL DEFAULT 0 CHECK (progress_pct >= 0 AND progress_pct <= 100),
    result_summary_es TEXT,
    error_message TEXT,
    estimated_cost_units REAL NOT NULL DEFAULT 0.0,
    actual_tokens_in INTEGER NOT NULL DEFAULT 0,
    actual_tokens_out INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_delegation_status_created
    ON delegation_log(status, created_at DESC);

-- Tablas FTS5 en español (unicode61 + plegado de diacríticos)
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content_normalized,
    category,
    fact_key,
    content='facts',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_facts_ai AFTER INSERT ON facts
WHEN new.is_deleted = 0
BEGIN
    INSERT INTO facts_fts(rowid, content_normalized, category, fact_key)
    VALUES (new.id, new.content_normalized, new.category, new.fact_key);
END;

CREATE TRIGGER IF NOT EXISTS trg_facts_ad AFTER DELETE ON facts
WHEN old.is_deleted = 0
BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content_normalized, category, fact_key)
    VALUES ('delete', old.id, old.content_normalized, old.category, old.fact_key);
END;

CREATE TRIGGER IF NOT EXISTS trg_facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content_normalized, category, fact_key)
    SELECT 'delete', old.id, old.content_normalized, old.category, old.fact_key
    WHERE old.is_deleted = 0;
    INSERT INTO facts_fts(rowid, content_normalized, category, fact_key)
    SELECT new.id, new.content_normalized, new.category, new.fact_key
    WHERE new.is_deleted = 0;
END;

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
    summary_normalized,
    content='summaries',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_summaries_ai AFTER INSERT ON summaries BEGIN
    INSERT INTO summaries_fts(rowid, summary_normalized)
    VALUES (new.id, new.summary_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_summaries_ad AFTER DELETE ON summaries BEGIN
    INSERT INTO summaries_fts(summaries_fts, rowid, summary_normalized)
    VALUES ('delete', old.id, old.summary_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_summaries_au AFTER UPDATE ON summaries BEGIN
    INSERT INTO summaries_fts(summaries_fts, rowid, summary_normalized)
    VALUES ('delete', old.id, old.summary_normalized);
    INSERT INTO summaries_fts(rowid, summary_normalized)
    VALUES (new.id, new.summary_normalized);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    content_normalized,
    content='turns',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, content_normalized)
    VALUES (new.id, new.content_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content_normalized)
    VALUES ('delete', old.id, old.content_normalized);
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_au AFTER UPDATE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content_normalized)
    VALUES ('delete', old.id, old.content_normalized);
    INSERT INTO turns_fts(rowid, content_normalized)
    VALUES (new.id, new.content_normalized);
END;

-- Tablas vectoriales sqlite-vec (384 dims, paraphrase-multilingual-MiniLM-L12-v2 en CPU)
CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(
    fact_id INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
);

CREATE VIRTUAL TABLE IF NOT EXISTS summaries_vec USING vec0(
    summary_id INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
);
