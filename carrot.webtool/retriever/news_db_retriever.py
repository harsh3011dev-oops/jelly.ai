"""
PROJECT NOVA - Local News Database Retriever (Milestone 7 & 9)
=============================================================
Directly queries the 24/7 Live News Ingestion Database (news_database.db).
Bypasses internet scraping latency (<0.05s response time) using SQLite FTS5 BM25 search.
Converts stored records into ExtractedDocument evidence blocks for grounded LLM synthesis.
"""

import hashlib
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlparse
from config import settings
from retriever.models import ExtractedDocument

logger = logging.getLogger("nova.news_retriever")


STOPWORDS = {
    "tell", "me", "who", "won", "have", "has", "had", "the", "a", "an", "record", "of",
    "in", "on", "at", "to", "for", "and", "or", "between", "first", "last", "what", "is",
    "are", "was", "were", "which", "team", "match", "latest", "update", "news", "about",
    "today", "yesterday", "current", "reports", "indicate", "that", "this", "some", "with",
    "from", "give", "show", "can", "you", "does", "did", "their", "there"
}


def clean_mojibake(text: str) -> str:
    """Fix UTF-8 bytes mis-decoded as Latin-1/Windows-1252 (e.g. 'â‚¹12,595' -> '₹12,595', 'â\\x82¹12,595' -> '₹12,595')."""
    if not text:
        return ""
    out = text
    for bad, good in (
        ("â€“", "–"), ("â€”", "—"), ("â€˜", "'"), ("â€™", "'"),
        ("â€œ", '"'), ("â€\x9d", '"'), ("â€\xa0", " "), ("Â ", " "),
        ("â€¢", "•"), ("â€¦", "..."), ("Â°", "°"), ("â‚¹", "₹"),
        ("â\x82¹", "₹"), ("â\x80\x9c", '"'), ("â\x80\x9d", '"'),
        ("â\x80\x98", "'"), ("â\x80\x99", "'"), ("â\x80\x93", "–"),
        ("â\x80\x94", "—"), ("â\x80\xa2", "•"), ("â\x80\xa6", "..."),
        ("â\x80\xa0", " "),
    ):
        if bad in out:
            out = out.replace(bad, good)
    # Then try full Latin-1 -> UTF-8 repair for any remaining mojibake (including C1 \x80-\x9f)
    _has_moji = bool(
        re.search(
            r"[ÃÄÅáâ][\x80-\xbf\u20ac\u201a\u201e\u2026\u2020\u2021\u02c6\u2030\u0160\u2039\u0152\u017d"
            r"\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u02dc\u2122\u0161\u203a\u0153\u017e\u0178]"
            r"|Â[\x80-\xbf ]",
            out,
        )
    )
    if _has_moji:
        try:
            out = out.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            try:
                out = out.encode("cp1252").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                # Mixed Unicode + mojibake string: repair individual Latin-1 UTF-8 byte runs
                def _fix_run(m: re.Match) -> str:
                    s = m.group(0)
                    for enc in ("latin-1", "cp1252"):
                        try:
                            return s.encode(enc).decode("utf-8")
                        except (UnicodeEncodeError, UnicodeDecodeError):
                            pass
                    return s

                out = re.sub(
                    r"(?:[ÃÄÅÂ][\x80-\xbf\u0080-\u00ff]|[\u00e0-\u00ef][\x80-\xbf\u20ac\u201a\u201e\u2026\u2020\u2021\u02c6\u2030\u0160\u2039\u0152\u017d\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u02dc\u2122\u0161\u203a\u0153\u017e\u0178]{1,2})+",
                    _fix_run,
                    out,
                )
    if "â€" in out:
        out = out.replace("â€", '"')
    return re.sub(r"\s+", " ", out).strip() if "\n" not in out else out


def normalize_qa_key(query: str) -> str:
    """Canonical lowercase key for exact/near-exact repeat Q&A memory lookup."""
    q = (query or "").strip().lower()
    q = re.sub(r"\bwheather\b", "weather", q)
    q = re.sub(r"\btoday'?s\b", "today", q)
    q = re.sub(r"[^a-z0-9\s]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    while True:
        new_q = re.sub(r"^(?:hey\s+jelly|jelly|please|can\s+you|could\s+you|tell\s+me)\s+", "", q)
        if new_q == q:
            break
        q = new_q.strip()
    return q


class LocalNewsRetriever:
    """Retrieves freshly ingested news articles from the local SQLite FTS5 database."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else settings.NEWS_DB_PATH

    def is_available(self) -> bool:
        return self.db_path.exists()

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                article_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT,
                url TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                author TEXT,
                published_at TEXT,
                category TEXT,
                content TEXT NOT NULL,
                word_count INTEGER DEFAULT 0
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                article_id UNINDEXED,
                title,
                content,
                content='articles',
                content_rowid='article_id',
                tokenize='porter unicode61'
            );
            CREATE TABLE IF NOT EXISTS web_cache_meta (
                article_id INTEGER PRIMARY KEY,
                query_text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                cached_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS qa_memory (
                query_norm TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT DEFAULT '[]',
                route TEXT DEFAULT 'WEB_SEARCH',
                is_time_sensitive INTEGER DEFAULT 0,
                saved_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );
        """)

    def save_qa_memory(
        self,
        query: str,
        answer: str,
        docs: List[ExtractedDocument],
        route: str = "WEB_SEARCH",
        is_time_sensitive: bool = False,
        ttl_seconds: int = 86400,
    ) -> bool:
        """Persist a single VERIFIED Q&A answer cleanly for instant, hallucination-free repeat recall."""
        qkey = normalize_qa_key(query)
        clean_ans = clean_mojibake((answer or "").strip())
        if not qkey or len(clean_ans) < 12:
            return False
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        sources = [
            {
                "source_index": i + 1,
                "title": clean_mojibake(d.title or "Source"),
                "url": d.url or "",
                "published_date": d.published_date,
            }
            for i, d in enumerate((docs or [])[:3])
        ]
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            self._ensure_schema(conn)
            conn.execute(
                """
                INSERT INTO qa_memory (query_norm, question, answer, sources_json, route, is_time_sensitive, saved_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(query_norm) DO UPDATE SET
                    question=excluded.question,
                    answer=excluded.answer,
                    sources_json=excluded.sources_json,
                    route=excluded.route,
                    is_time_sensitive=excluded.is_time_sensitive,
                    saved_at=excluded.saved_at,
                    expires_at=excluded.expires_at
                """,
                (qkey, query.strip(), clean_ans, json.dumps(sources, ensure_ascii=False), route, int(bool(is_time_sensitive)), now, now + ttl_seconds),
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Failed saving qa_memory: {e}")
            return False

    def lookup_qa_memory(self, query: str) -> Optional[Tuple[str, List[ExtractedDocument], str]]:
        """Look up a previously VERIFIED answer from qa_memory (respecting TTL)."""
        if not self.is_available():
            return None
        qkey = normalize_qa_key(query)
        if not qkey:
            return None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            has_tbl = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='qa_memory'").fetchone())
            if not has_tbl:
                conn.close()
                return None
            now = time.time()
            row = conn.execute(
                "SELECT answer, sources_json, route, expires_at FROM qa_memory WHERE query_norm = ?",
                (qkey,),
            ).fetchone()
            conn.close()
            if not row:
                return None
            answer, sources_json, route, expires_at = row
            if float(expires_at) < now:
                return None
            docs: List[ExtractedDocument] = []
            try:
                for src in json.loads(sources_json or "[]"):
                    docs.append(
                        ExtractedDocument(
                            source_index=int(src.get("source_index", len(docs) + 1)),
                            title=src.get("title") or "Saved Source",
                            url=src.get("url") or "",
                            clean_text=answer,
                            published_date=src.get("published_date"),
                            word_count=len(answer.split()),
                            is_success=True,
                        )
                    )
            except Exception:
                pass
            return clean_mojibake(answer), docs, (route or "WEB_SEARCH")
        except Exception as e:
            logger.debug(f"qa_memory lookup skipped: {e}")
            return None

    def save_articles(
        self,
        query: str,
        docs: List[ExtractedDocument],
        category: str = "web_cached",
        ttl_seconds: int = 86400,
    ) -> int:
        """
        Persists crawled live web/weather/news documents into news_database.db with TTL,
        enforcing NEWS_DB_MAX_MB and incremental FTS5 sync.
        """
        if not docs:
            return 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists() and (self.db_path.stat().st_size / (1024 * 1024)) >= settings.NEWS_DB_MAX_MB:
            logger.warning(f"News/Cache DB reached cap ({settings.NEWS_DB_MAX_MB} MB); skipping auto-save.")
            return 0

        now = time.time()
        expires_at = now + ttl_seconds
        saved = 0
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            self._ensure_schema(conn)
            cur = conn.cursor()

            # Prune expired cached articles cleanly
            expired_ids = [
                r[0] for r in cur.execute("SELECT article_id FROM web_cache_meta WHERE expires_at < ?", (now,)).fetchall()
            ]
            for aid in expired_ids:
                old_art = cur.execute("SELECT title, content FROM articles WHERE article_id = ?", (aid,)).fetchone()
                if old_art:
                    cur.execute(
                        "INSERT INTO articles_fts(articles_fts, rowid, article_id, title, content) VALUES ('delete', ?, ?, ?, ?)",
                        (aid, aid, old_art[0], old_art[1]),
                    )
                cur.execute("DELETE FROM articles WHERE article_id = ?", (aid,))
                cur.execute("DELETE FROM web_cache_meta WHERE article_id = ?", (aid,))

            for doc in docs:
                text = clean_mojibake((doc.clean_text or "").strip())
                url = (doc.url or "").strip()
                word_cnt = len(text.split())
                # Keep full extracted pages AND substantial search snippets (e.g. blocked news sites with useful summaries)
                if not url or (not doc.is_success and word_cnt < 15) or word_cnt < 12:
                    continue

                # Prepend query anchor lightly if query mentions weather typo etc. so repeat searches match cleanly
                stored_title = clean_mojibake(doc.title or "Cached Web Source")
                source_id = urlparse(url).netloc or "web"
                chash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                existing = cur.execute(
                    "SELECT article_id, title, content FROM articles WHERE url = ?", (url,)
                ).fetchone()

                if existing:
                    aid, old_title, old_content = existing
                    cur.execute(
                        "INSERT INTO articles_fts(articles_fts, rowid, article_id, title, content) VALUES ('delete', ?, ?, ?, ?)",
                        (aid, aid, old_title, old_content),
                    )
                    cur.execute(
                        """
                        UPDATE articles SET title=?, author=?, published_at=?, category=?, content=?, word_count=?
                        WHERE article_id=?
                        """,
                        (stored_title, doc.author, doc.published_date, category, text, len(text.split()), aid),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO articles (source_id, url, title, author, published_at, category, content, word_count)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (source_id, url, stored_title, doc.author, doc.published_date, category, text, len(text.split())),
                    )
                    aid = cur.lastrowid

                cur.execute(
                    "INSERT INTO articles_fts(rowid, article_id, title, content) VALUES (?, ?, ?, ?)",
                    (aid, aid, stored_title, text),
                )
                cur.execute(
                    """
                    INSERT INTO web_cache_meta (article_id, query_text, content_hash, cached_at, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(article_id) DO UPDATE SET
                        query_text=excluded.query_text, content_hash=excluded.content_hash,
                        cached_at=excluded.cached_at, expires_at=excluded.expires_at
                    """,
                    (aid, query, chash, now, expires_at),
                )
                saved += 1

            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to auto-save crawled articles to local DB: {e}")
        return saved

    def search(self, query: str, limit: int = 3, category: Optional[str] = None) -> List[ExtractedDocument]:
        """
        Executes BM25 search against the local news/cache database (ignoring expired TTL entries).
        Ensures high semantic relevance; rejects loose single-word false matches.
        """
        if not self.is_available():
            logger.info(f"News database not initialized yet at {self.db_path}")
            return []

        norm_q = re.sub(r"\bwheather\b", "weather", query.lower())
        norm_q = re.sub(r"\btoday'?s\b", "today", norm_q)
        raw_words = [re.sub(r"[^\w]", "", w) for w in norm_q.split()]
        significant_tokens = [w for w in raw_words if len(w) > 2 and w not in STOPWORDS]

        if not significant_tokens:
            return []

        formatted_tokens = []
        for t in significant_tokens:
            if t.isdigit() or len(t) <= 4:
                formatted_tokens.append(f'"{t}"')
            else:
                formatted_tokens.append(f'"{t}"*')

        # Try strict AND first, then fallback to OR if multiple terms
        fts_queries = [" AND ".join(formatted_tokens[:3])] if len(formatted_tokens) >= 2 else [formatted_tokens[0]]
        if len(formatted_tokens) >= 2:
            fts_queries.append(" OR ".join(formatted_tokens[:6]))

        results: List[ExtractedDocument] = []
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            conn.row_factory = sqlite3.Row
            has_meta = bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='web_cache_meta'").fetchone()
            )
            now = time.time()
            retention_cutoff = now - (settings.NEWS_RETENTION_DAYS * 86400)

            rows = []
            for fts_q in fts_queries:
                sql = """
                    SELECT a.article_id, a.source_id, a.url, a.title, a.author, a.published_at,
                           a.category, a.content, a.word_count,
                           bm25(articles_fts) as rank
                    FROM articles_fts f
                    JOIN articles a ON a.article_id = f.article_id
                    WHERE articles_fts MATCH ?
                """
                params: List[object] = [fts_q]
                if category:
                    sql += " AND a.category = ?"
                    params.append(category)
                sql += " ORDER BY rank LIMIT ?"
                params.append(max(limit * 3, 6))
                rows = conn.execute(sql, params).fetchall()
                if rows:
                    break

            scored_rows: List[Tuple[int, sqlite3.Row]] = []
            for r in rows:
                if has_meta:
                    exp = conn.execute(
                        "SELECT cached_at, expires_at FROM web_cache_meta WHERE article_id = ?", (r["article_id"],)
                    ).fetchone()
                    if exp and (exp["expires_at"] < now or exp["cached_at"] < retention_cutoff):
                        continue
                hay = (r["content"] or "").lower() + " " + (r["title"] or "").lower()
                matched_count = sum(1 for token in significant_tokens if re.search(rf"\b{re.escape(token)}", hay))
                min_req = 1 if len(significant_tokens) == 1 else max(2, (len(significant_tokens) + 1) // 2)
                if matched_count < min_req:
                    continue
                scored_rows.append((matched_count, r))

            scored_rows.sort(key=lambda x: x[0], reverse=True)
            for idx, (_, r) in enumerate(scored_rows[:limit], start=1):
                clean_content = clean_mojibake(r["content"] or "")
                clean_title = clean_mojibake(r["title"] or "News Article")
                results.append(
                    ExtractedDocument(
                        source_index=idx,
                        title=clean_title,
                        url=r["url"],
                        clean_text=clean_content,
                        published_date=r["published_at"],
                        author=r["author"],
                        word_count=r["word_count"] or len(clean_content.split()),
                        is_success=True,
                    )
                )

            conn.close()
            if results:
                logger.info(f"Local News DB returned {len(results)} verified relevant articles for '{query}'")

        except Exception as e:
            logger.error(f"Error querying local news DB: {e}")

        return results

