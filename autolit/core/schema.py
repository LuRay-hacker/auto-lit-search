"""資料庫 migration。只能在最後新增，不可修改已發布的項目。"""

MIGRATIONS: list[str] = [
    # 1：初始結構
    """
    CREATE TABLE papers (
        id INTEGER PRIMARY KEY,
        title TEXT NOT NULL,
        title_key TEXT NOT NULL,
        abstract TEXT,
        authors TEXT NOT NULL DEFAULT '[]',
        first_author_key TEXT NOT NULL DEFAULT '',
        doi TEXT UNIQUE,
        arxiv_id TEXT UNIQUE,
        acl_id TEXT UNIQUE,
        openalex_id TEXT UNIQUE,
        venue TEXT,
        year INTEGER,
        published_at TEXT,
        pub_status TEXT NOT NULL CHECK (pub_status IN ('preprint', 'claimed', 'published')),
        pub_evidence TEXT,
        landing_url TEXT,
        pdf_url TEXT,
        code_url TEXT,
        citations INTEGER,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    CREATE INDEX papers_title ON papers (title_key, first_author_key);

    CREATE TABLE paper_sources (
        source TEXT NOT NULL,
        external_id TEXT NOT NULL,
        paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
        raw TEXT,
        fetched_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        PRIMARY KEY (source, external_id)
    );
    CREATE INDEX paper_sources_paper ON paper_sources (paper_id);

    CREATE TABLE embeddings (
        paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (paper_id, model)
    );

    CREATE TABLE ranker_versions (
        id INTEGER PRIMARY KEY,
        parent_id INTEGER REFERENCES ranker_versions (id),
        params TEXT NOT NULL DEFAULT '{}',
        note TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('active', 'candidate', 'retired')),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    CREATE UNIQUE INDEX one_active_ranker ON ranker_versions (status) WHERE status = 'active';
    INSERT INTO ranker_versions (note, status) VALUES ('冷啟動：主題描述與固定權重', 'active');

    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL,
        depth TEXT,
        status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'done', 'failed')),
        ranker_version_id INTEGER REFERENCES ranker_versions (id),
        stats TEXT NOT NULL DEFAULT '{}',
        error TEXT,
        started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        finished_at TEXT
    );

    CREATE TABLE run_candidates (
        run_id INTEGER NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
        paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
        stage TEXT NOT NULL,
        score REAL,
        kept INTEGER NOT NULL CHECK (kept IN (0, 1)),
        reason TEXT,
        PRIMARY KEY (run_id, paper_id, stage)
    );

    CREATE TABLE evaluations (
        id INTEGER PRIMARY KEY,
        paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
        stage TEXT NOT NULL CHECK (stage IN ('abstract', 'deep', 'review')),
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        result TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        UNIQUE (paper_id, stage, provider, model, prompt_version)
    );

    CREATE TABLE recommendations (
        id INTEGER PRIMARY KEY,
        run_id INTEGER NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
        paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        slot TEXT NOT NULL CHECK (slot IN ('ranked', 'explore')),
        score REAL,
        reason_zh TEXT NOT NULL,
        evidence TEXT NOT NULL DEFAULT '[]',
        ranker_version_id INTEGER REFERENCES ranker_versions (id),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        UNIQUE (run_id, paper_id),
        UNIQUE (run_id, position)
    );

    CREATE TABLE feedback (
        id INTEGER PRIMARY KEY,
        paper_id INTEGER NOT NULL REFERENCES papers (id) ON DELETE CASCADE,
        run_id INTEGER REFERENCES runs (id) ON DELETE SET NULL,
        context TEXT NOT NULL CHECK (context IN ('calibration', 'weekly')),
        worth_reading INTEGER CHECK (worth_reading IN (0, 1)),
        novelty INTEGER CHECK (novelty BETWEEN 0 AND 2),
        extension INTEGER CHECK (extension BETWEEN 0 AND 2),
        reading_state TEXT CHECK (reading_state IN ('later', 'read')),
        reason TEXT,
        note TEXT,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    CREATE INDEX feedback_paper ON feedback (paper_id, id);
    CREATE VIEW latest_feedback AS
        SELECT * FROM feedback WHERE id IN (SELECT max(id) FROM feedback GROUP BY paper_id);

    CREATE TABLE calibration_items (
        paper_id INTEGER PRIMARY KEY REFERENCES papers (id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        stratum TEXT NOT NULL CHECK (stratum IN ('high', 'boundary', 'general'))
    );

    CREATE TABLE proposals (
        id INTEGER PRIMARY KEY,
        run_id INTEGER REFERENCES runs (id) ON DELETE SET NULL,
        title TEXT NOT NULL,
        body TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'adopted', 'kept', 'rejected')),
        user_note TEXT,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        decided_at TEXT
    );

    CREATE TABLE llm_calls (
        id INTEGER PRIMARY KEY,
        provider TEXT NOT NULL,
        model TEXT,
        purpose TEXT NOT NULL,
        ok INTEGER NOT NULL CHECK (ok IN (0, 1)),
        seconds REAL NOT NULL,
        input_tokens INTEGER,
        output_tokens INTEGER,
        error TEXT,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE VIRTUAL TABLE papers_fts USING fts5 (
        title, abstract, content='papers', content_rowid='id', tokenize='porter unicode61'
    );
    CREATE TRIGGER papers_ai AFTER INSERT ON papers BEGIN
        INSERT INTO papers_fts (rowid, title, abstract) VALUES (new.id, new.title, new.abstract);
    END;
    CREATE TRIGGER papers_ad AFTER DELETE ON papers BEGIN
        INSERT INTO papers_fts (papers_fts, rowid, title, abstract)
        VALUES ('delete', old.id, old.title, old.abstract);
    END;
    CREATE TRIGGER papers_au AFTER UPDATE OF title, abstract ON papers BEGIN
        INSERT INTO papers_fts (papers_fts, rowid, title, abstract)
        VALUES ('delete', old.id, old.title, old.abstract);
        INSERT INTO papers_fts (rowid, title, abstract) VALUES (new.id, new.title, new.abstract);
    END;
    """,
    # 2：區分使用者本人與專家代評。同一篇有使用者的判斷時，一律以使用者為準
    """
    DROP VIEW latest_feedback;
    ALTER TABLE feedback ADD COLUMN rater TEXT NOT NULL DEFAULT 'user'
        CHECK (rater IN ('user', 'expert'));
    CREATE VIEW latest_feedback AS
        WITH latest AS (
            SELECT * FROM feedback WHERE id IN (SELECT max(id) FROM feedback GROUP BY paper_id, rater)
        ),
        own AS (SELECT * FROM latest WHERE rater = 'user'),
        expert AS (SELECT * FROM latest WHERE rater = 'expert')
        SELECT own.* FROM own LEFT JOIN expert ON expert.paper_id = own.paper_id
        WHERE own.worth_reading IS NOT NULL OR expert.worth_reading IS NULL
        UNION ALL
        SELECT expert.id, expert.paper_id, expert.run_id, expert.context, expert.worth_reading,
            expert.novelty, expert.extension, own.reading_state, expert.reason,
            coalesce(own.note, expert.note), expert.created_at, expert.rater
        FROM expert LEFT JOIN own ON own.paper_id = expert.paper_id
        WHERE own.id IS NULL
            OR (own.worth_reading IS NULL AND expert.worth_reading IS NOT NULL);
    """,
    # 3：已匯入的雲端檔案。跟資料庫存在一起，只還原資料庫時才會重新匯入
    """
    CREATE TABLE imported_files (
        name TEXT PRIMARY KEY,
        imported_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
    # 4：研究方向的後續相近論文，以及重新查核前的舊版提案
    """
    CREATE TABLE proposal_matches (
        proposal_id INTEGER NOT NULL REFERENCES proposals(id) ON DELETE CASCADE,
        paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
        relation TEXT NOT NULL CHECK (relation IN ('solves', 'partial', 'related', 'unrelated')),
        why_zh TEXT NOT NULL,
        quote TEXT NOT NULL,
        similarity REAL NOT NULL,
        model TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        PRIMARY KEY (proposal_id, paper_id)
    );
    CREATE TABLE proposal_revisions (
        id INTEGER PRIMARY KEY,
        proposal_id INTEGER NOT NULL REFERENCES proposals(id) ON DELETE CASCADE,
        title TEXT NOT NULL,
        body TEXT NOT NULL CHECK (json_valid(body)),
        replaced_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
    # 5：分成每日新論文（backlog = 0）與舊論文庫（backlog = 1）。
    # 既有論文以收錄時發布未滿 30 天為新論文。editions 記錄各來源的會議名單第一次出現的時間，
    # 既有名單都算早就公布，之後補抓到的不會變成新論文
    """
    ALTER TABLE papers ADD COLUMN backlog INTEGER NOT NULL DEFAULT 0 CHECK (backlog IN (0, 1));
    UPDATE papers SET backlog = 1
        WHERE coalesce(published_at < date(created_at, '-30 days'), pub_status = 'published');
    CREATE INDEX papers_backlog ON papers (backlog);
    CREATE TABLE editions (
        source TEXT NOT NULL,
        venue TEXT NOT NULL,
        year INTEGER NOT NULL,
        first_seen TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        PRIMARY KEY (source, venue, year)
    );
    INSERT INTO editions (source, venue, year, first_seen)
        SELECT DISTINCT s.source, p.venue, p.year, '1970-01-01T00:00:00Z'
        FROM papers p JOIN paper_sources s ON s.paper_id = p.id
        WHERE p.pub_status = 'published' AND p.venue IS NOT NULL AND p.year IS NOT NULL;
    """,
    # 6：list_checks 記錄會議名單何時還沒公開、何時第一次出現，用來判斷是不是剛公布。
    # feedback_models 記錄專家判斷用的模型，換模型後才能用同一套標準重新判斷。
    # purpose：daily 是每日推薦與對照，backlog 是舊論文精選，check 是抽查評分
    # effort 記錄每次呼叫的投入程度，才能比較品質與額度用量
    """
    DROP TABLE editions;
    CREATE TABLE list_checks (
        job TEXT PRIMARY KEY,
        missing_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        released_at TEXT
    );
    INSERT OR IGNORE INTO list_checks (job)
        SELECT s.key FROM runs r, json_each(r.stats, '$.status.sources') s
        WHERE json_extract(s.value, '$.state') = 'not_published';
    CREATE TABLE evaluation_failures (
        paper_id INTEGER PRIMARY KEY REFERENCES papers (id) ON DELETE CASCADE,
        tries INTEGER NOT NULL DEFAULT 1,
        last_on TEXT NOT NULL
    );
    CREATE TABLE feedback_models (
        feedback_id INTEGER PRIMARY KEY REFERENCES feedback (id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        purpose TEXT NOT NULL CHECK (purpose IN ('daily', 'backlog', 'check'))
    );
    ALTER TABLE llm_calls ADD COLUMN effort TEXT;
    """,
    # 7：feedback_models 的用途增加 rescue，是分數略低、由 AI 專家補選的新論文
    """
    ALTER TABLE feedback_models RENAME TO old_models;
    CREATE TABLE feedback_models (
        feedback_id INTEGER PRIMARY KEY REFERENCES feedback (id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        purpose TEXT NOT NULL CHECK (purpose IN ('daily', 'backlog', 'check', 'rescue'))
    );
    INSERT INTO feedback_models SELECT feedback_id, model, purpose FROM old_models;
    DROP TABLE old_models;
    """,
    # 8：每週漏抓檢查補進的論文。near_id 是當時最接近的切題論文
    """
    CREATE TABLE coverage_papers (
        paper_id INTEGER PRIMARY KEY REFERENCES papers (id) ON DELETE CASCADE,
        near_id INTEGER REFERENCES papers (id) ON DELETE SET NULL,
        score REAL NOT NULL,
        added_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
    # 9：venue_audits 是每篇論文的來源審核。basis 是審核時的發表資料，改變時才重審；
    # 預印本沒有期刊，basis 是空字串。paper_audits 是論文本身的審核，每篇只審一次
    """
    CREATE TABLE venue_audits (
        paper_id INTEGER PRIMARY KEY REFERENCES papers (id) ON DELETE CASCADE,
        basis TEXT NOT NULL,
        verdict TEXT NOT NULL
            CHECK (verdict IN ('preprint', 'trusted', 'suspicious', 'predatory', 'unknown')),
        name TEXT,
        reason_zh TEXT,
        model TEXT,
        effort TEXT,
        checked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    CREATE INDEX venue_audits_basis ON venue_audits (basis);
    CREATE TABLE paper_audits (
        paper_id INTEGER PRIMARY KEY REFERENCES papers (id) ON DELETE CASCADE,
        verdict TEXT NOT NULL
            CHECK (verdict IN ('clear', 'doubtful', 'bogus', 'retracted', 'unknown')),
        quote TEXT,
        reason_zh TEXT,
        model TEXT,
        effort TEXT,
        checked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
]
