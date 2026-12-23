"""
PROJECT NOVA - Expandable Indian Knowledge Base Retriever (SQLite FTS5 BM25)
=============================================================================
Retrieves verified, storage-capped Indian facts across history, geography, polity,
science/tech, culture/festivals, sports, and economy before hitting live web search.
"""

import hashlib
import logging
import re
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import List, Optional, Set, Tuple

from config import settings
from retriever.models import ExtractedDocument

logger = logging.getLogger("nova.india_kb")

INDIA_STOPWORDS: Set[str] = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "the", "a", "an", "in", "on", "at", "to",
    "for", "of", "and", "or", "with", "from", "by", "about", "tell", "me",
    "give", "show", "can", "you", "please", "does", "do", "did", "explain",
    "detail", "details", "more", "info", "information", "summary", "summarize",
    "brief", "briefly", "short", "long", "overview", "elaborate", "example", "examples",
    "india", "indian",
}


class IndiaKBRetriever:
    """BM25 + structured-facts retriever for the local Indian Knowledge Base (`india_kb.db`)."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else settings.INDIA_KB_PATH

    def is_available(self) -> bool:
        return self.db_path.exists()

    def _core_tokens(self, query: str) -> List[str]:
        raw = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", query)]
        seen: Set[str] = set()
        out: List[str] = []
        for w in raw:
            if w in INDIA_STOPWORDS or len(w) <= 1 or w in seen:
                continue
            seen.add(w)
            out.append(w)
        return out

    def _lookup_structured(self, conn: sqlite3.Connection, query_lower: str) -> List[ExtractedDocument]:
        docs: List[ExtractedDocument] = []
        rows = conn.execute("SELECT domain, fact_key, fact_value, source_title, date FROM structured_facts").fetchall()
        fact_triggers = {
            "capital_of_india": ("capital of india", "capital city of india"),
            "states_count": ("how many states", "union territories"),
            "haryana_capital_and_panipat": ("haryana", "panipat"),
            "constitution_dates": ("constitution of india", "republic day", "adopted"),
            "parliament_houses": ("lok sabha", "rajya sabha", "parliament of india"),
            "chandrayaan_3": ("chandrayaan", "south pole"),
            "isro_hq": ("isro", "indian space research"),
            "national_symbols": ("national anthem", "jana gana mana", "vande mataram", "national bird", "national animal"),
            "currency_and_rbi": ("indian rupee", "reserve bank of india", "rbi"),
        }
        for _, fkey, fval, src_title, dt in rows:
            triggers = fact_triggers.get(fkey, ())
            if any(re.search(rf"\b{re.escape(t)}\b", query_lower) for t in triggers):
                docs.append(
                    ExtractedDocument(
                        source_index=len(docs) + 1,
                        title=src_title,
                        url="https://en.wikipedia.org/wiki/India",
                        clean_text=fval,
                        published_date=dt,
                        word_count=len(fval.split()),
                        is_success=True,
                    )
                )
        return docs

    def search(self, query: str, limit: int = 3, category: Optional[str] = None) -> List[ExtractedDocument]:
        if not self.is_available():
            return []

        query_lower = query.lower()
        tokens = self._core_tokens(query)
        results: List[ExtractedDocument] = []
        seen_texts: Set[str] = set()

        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            for doc in self._lookup_structured(conn, query_lower):
                sig = doc.clean_text[:100].lower()
                if sig not in seen_texts:
                    seen_texts.add(sig)
                    results.append(doc)

            search_tokens = tokens or (["india"] if "india" in query_lower else [])
            if search_tokens:
                fts_query = " OR ".join(f'"{t}"' for t in search_tokens[:8])
                sql = """
                    SELECT c.doc_id, c.title, c.topic, c.source_url, c.date, c.text, bm25(chunks_fts) AS rank
                    FROM chunks_fts f
                    JOIN chunks c ON c.rowid = f.rowid
                    WHERE chunks_fts MATCH ?
                """
                params: List[object] = [fts_query]
                if category:
                    sql += " AND c.topic = ?"
                    params.append(category)
                sql += " ORDER BY rank LIMIT ?"
                params.append(max(limit * 4, 8))

                rows = conn.execute(sql, params).fetchall()
                scored: List[Tuple[float, Tuple]] = []
                for row in rows:
                    doc_id, title, topic, url, dt, text, bm25_rank = row
                    hay = (title + " " + text).lower()
                    overlap = sum(1 for t in search_tokens if re.search(rf"\b{re.escape(t)}\b", hay))
                    if overlap == 0:
                        continue
                    team_boost = 0.0
                    if re.search(r"\b(who\s+won|won|winner|champion|cup|tournament)\b", query_lower) and "team" in title.lower():
                        team_boost = 8.0
                    scored.append((overlap * 10.0 + team_boost - float(bm25_rank), row))

                scored.sort(key=lambda x: x[0], reverse=True)
                is_team_winner_q = bool(re.search(r"\b(who\s+won|won|winner|champion|cup|tournament)\b", query_lower))
                top_is_team = bool(scored and "team" in scored[0][1][1].lower())
                seen_doc_ids: Set[str] = set()
                for _, (doc_id, title, topic, url, dt, text, _) in scored:
                    if len(results) >= limit:
                        break
                    # When a tournament-winner query already matched a national team article,
                    # skip individual athlete bios unless that athlete was named in the query
                    if is_team_winner_q and top_is_team and "team" not in title.lower():
                        t_parts = [w for w in re.findall(r"[a-z]{3,}", title.lower()) if w not in {"wikipedia", "the"}]
                        if t_parts and not any(w in query_lower for w in t_parts):
                            continue
                    if doc_id in seen_doc_ids:
                        continue
                    seen_doc_ids.add(doc_id)

                    # Gather full document chunks in reading order so full stored text is analyzed
                    full_parts = [
                        r[0]
                        for r in conn.execute(
                            "SELECT text FROM chunks WHERE doc_id = ? ORDER BY rowid",
                            (doc_id,),
                        ).fetchall()
                    ]
                    full_text = "\n\n".join(full_parts).strip() or text
                    sig = full_text[:100].lower()
                    if sig in seen_texts:
                        continue
                    seen_texts.add(sig)
                    results.append(
                        ExtractedDocument(
                            source_index=len(results) + 1,
                            title=title,
                            url=url or "https://en.wikipedia.org/wiki/India",
                            clean_text=full_text,
                            published_date=dt,
                            word_count=len(full_text.split()),
                            is_success=True,
                        )
                    )
            conn.close()
        except Exception as e:
            logger.error(f"Error querying India KB: {e}")

        for i, d in enumerate(results[:limit], start=1):
            d.source_index = i
        return results[:limit]

    def has_sufficient_evidence(self, query: str, docs: List[ExtractedDocument]) -> bool:
        if not docs:
            return False
        # Do not hijack international / non-India sports leagues (e.g. FIFA World Cup vs Indian cricket)
        if re.search(
            r"\b(fifa|premier\s+league|champions\s+league|la\s+liga|bundesliga|serie\s+a|"
            r"super\s+bowl|nba|nfl|mlb|nhl|wimbledon|uefa|manchester|real\s+madrid|barcelona)\b",
            query,
            re.IGNORECASE,
        ):
            return False
        core = self._core_tokens(query)
        if not core:
            return bool(re.search(r"\b(india|indian)\b", query, re.IGNORECASE))
        # Biographical / entity-intro queries ("Who was Adolf Hitler?") must match an article title/subject,
        # not a passing mention inside an unrelated Indian biography (e.g. Subhas Chandra Bose mentioning Hitler).
        m_subj = re.match(
            r"^(?:can\s+you\s+tell\s+me\s+|please\s+)?(?:who\s+(?:is|was|are)|tell\s+me\s+about|biography\s+of)\s+(?:the\s+)?(.+?)[?.!]*$",
            query.strip(),
            re.IGNORECASE,
        )
        if m_subj:
            subj_toks = [t for t in self._core_tokens(m_subj.group(1)) if len(t) >= 3]
            if subj_toks:
                titles_low = " ".join(d.title.lower() for d in docs)
                if not any(re.search(rf"\b{re.escape(st)}\b", titles_low) for st in subj_toks):
                    return False
        combined = " ".join((d.title + " " + d.clean_text).lower() for d in docs)
        matched = sum(1 for t in core if re.search(rf"\b{re.escape(t)}\b", combined))
        # Require at least one single document to independently match core query terms
        # (prevents 3-word CS queries from scattering across 4 unrelated articles like RBI/Delhi)
        best_single = max(
            sum(1 for t in core if re.search(rf"\b{re.escape(t)}\b", f"{d.title} {d.clean_text}".lower()))
            for d in docs
        )
        if len(core) <= 2:
            return matched == len(core) and best_single == len(core)
        return (matched / len(core)) >= 0.70 and best_single >= max(2, int(len(core) * 0.65 + 0.5))

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                topic TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                license TEXT NOT NULL,
                date TEXT NOT NULL,
                last_verified TEXT NOT NULL,
                hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                topic TEXT NOT NULL,
                source_url TEXT NOT NULL,
                license TEXT NOT NULL,
                date TEXT NOT NULL,
                hash TEXT NOT NULL,
                text TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                title, topic, text,
                content='chunks', content_rowid='rowid',
                tokenize='porter unicode61'
            );
            CREATE TABLE IF NOT EXISTS structured_facts (
                domain TEXT NOT NULL,
                fact_key TEXT UNIQUE NOT NULL,
                fact_value TEXT NOT NULL,
                source_title TEXT NOT NULL,
                date TEXT NOT NULL
            );
        """)

    @staticmethod
    def _chunk_text(text: str, target_words: int = 220, max_chars: int = 25000) -> List[str]:
        cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())[:max_chars]
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", cleaned)]
        paras = [p for p in paras if len(p.split()) >= 8]
        if not paras:
            return [cleaned] if cleaned else []
        chunks: List[str] = []
        buf: List[str] = []
        buf_words = 0
        for p in paras:
            pw = len(p.split())
            if buf and buf_words + pw > target_words:
                chunks.append(" ".join(buf).strip())
                buf = [p]
                buf_words = pw
            else:
                buf.append(p)
                buf_words += pw
        if buf:
            chunks.append(" ".join(buf).strip())
        return chunks

    def save_documents(self, docs: List[ExtractedDocument], topic: str = "web_learned") -> int:
        """
        Incrementally persists verified, durable web-crawled documents into india_kb.db
        so repeat queries answer offline with zero web latency, respecting INDIA_KB_MAX_MB.
        """
        if not docs:
            return 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists() and (self.db_path.stat().st_size / (1024 * 1024)) >= settings.INDIA_KB_MAX_MB:
            logger.warning(f"India KB reached max storage cap ({settings.INDIA_KB_MAX_MB} MB); skipping auto-save.")
            return 0

        today = date.today().isoformat()
        saved = 0
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            self._ensure_schema(conn)
            cur = conn.cursor()

            for doc in docs:
                text = (doc.clean_text or "").strip()
                url = (doc.url or "").strip()
                if not doc.is_success or len(text.split()) < 35 or "api.open-meteo.com" in url:
                    continue

                doc_key = url or doc.title
                doc_id = f"web:{hashlib.sha256(doc_key.encode('utf-8')).hexdigest()[:16]}"
                doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
                existing = cur.execute("SELECT hash FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
                if existing and existing[0] == doc_hash:
                    continue

                pub_date = doc.published_date or today
                cur.execute(
                    """
                    INSERT INTO docs (doc_id, title, topic, source_name, source_url, license, date, last_verified, hash)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title=excluded.title, topic=excluded.topic, source_url=excluded.source_url,
                        date=excluded.date, last_verified=excluded.last_verified, hash=excluded.hash
                    """,
                    (doc_id, doc.title, topic, "web_crawl", url, "web_reference", pub_date, today, doc_hash),
                )

                # Remove old FTS entries before deleting chunk rows (contentless FTS sync)
                old_rows = cur.execute(
                    "SELECT rowid, title, topic, text FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
                for rid, ot, otop, otxt in old_rows:
                    cur.execute(
                        "INSERT INTO chunks_fts(chunks_fts, rowid, title, topic, text) VALUES ('delete', ?, ?, ?, ?)",
                        (rid, ot, otop, otxt),
                    )
                cur.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

                for idx, ch_txt in enumerate(self._chunk_text(text)):
                    ch_id = f"{doc_id}#c{idx}"
                    ch_hash = hashlib.sha256(ch_txt.encode("utf-8")).hexdigest()[:16]
                    cur.execute(
                        """
                        INSERT INTO chunks (chunk_id, doc_id, title, topic, source_url, license, date, hash, text)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (ch_id, doc_id, doc.title, topic, url, "web_reference", pub_date, ch_hash, ch_txt),
                    )
                    new_rid = cur.lastrowid
                    cur.execute(
                        "INSERT INTO chunks_fts(rowid, title, topic, text) VALUES (?, ?, ?, ?)",
                        (new_rid, doc.title, topic, ch_txt),
                    )
                saved += 1

            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to auto-save crawled docs to India KB: {e}")
        return saved
