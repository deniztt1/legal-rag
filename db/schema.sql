-- Turkish Legal Research Assistant: database schema
-- One row per law, one row per madde (article).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS laws (
    id          SERIAL PRIMARY KEY,
    code        TEXT NOT NULL UNIQUE,      -- short name: 'TMK', 'TBK', 'TCK' ...
    name        TEXT NOT NULL,             -- 'Türk Medeni Kanunu'
    kanun_no    TEXT,                      -- official number, e.g. '4721'
    source_url  TEXT,                      -- where the text was downloaded from
    fetched_at  TIMESTAMPTZ                -- when it was downloaded (laws change!)
);

CREATE TABLE IF NOT EXISTS articles (
    id            SERIAL PRIMARY KEY,
    law_id        INTEGER NOT NULL REFERENCES laws(id) ON DELETE CASCADE,
    madde_no      TEXT NOT NULL,           -- '1', '5/A', 'Geçici 1', 'Ek 2'
    position      INTEGER NOT NULL,        -- order inside the law, for sorting
    heading       TEXT,                    -- madde başlığı, e.g. 'Kanunun uygulanması'
    section_path  TEXT,                    -- e.g. 'BİRİNCİ KİTAP > BİRİNCİ KISIM'
    text          TEXT NOT NULL,           -- full madde text
    is_repealed   BOOLEAN NOT NULL DEFAULT FALSE,  -- 'Mülga' articles

    -- Keyword search: Postgres has a built-in Turkish text-search config
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('turkish', coalesce(heading, '') || ' ' || text)
    ) STORED,

    -- Vector search: 1024 dims fits both bge-m3 and multilingual-e5-large
    embedding vector(1024),

    UNIQUE (law_id, madde_no)
);

CREATE INDEX IF NOT EXISTS articles_tsv_idx ON articles USING GIN (tsv);
CREATE INDEX IF NOT EXISTS articles_embedding_idx
    ON articles USING hnsw (embedding vector_cosine_ops);

-- Which model made the stored embeddings. Question vectors must come from the
-- same model, or search silently gets worse; search/retrieve.py checks this.
CREATE TABLE IF NOT EXISTS embedding_info (
    id          INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),  -- exactly one row
    model       TEXT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
