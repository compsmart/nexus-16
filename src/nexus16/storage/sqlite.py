from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from nexus16.types import ChainSample, CycleMetrics, Fact


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT,
                kind TEXT,
                metadata_json TEXT,
                UNIQUE(subject, relation, object)
            );
            CREATE TABLE IF NOT EXISTS cycle_metrics (
                cycle INTEGER PRIMARY KEY,
                ingested_facts INTEGER NOT NULL,
                formatted_facts INTEGER NOT NULL,
                retention REAL,
                hop2_em REAL,
                hop3_em REAL,
                extraction_enrichment REAL,
                metadata_json TEXT
            );
            CREATE TABLE IF NOT EXISTS chain_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cycle INTEGER,
                text TEXT NOT NULL,
                triples_json TEXT NOT NULL,
                domain TEXT NOT NULL,
                direction TEXT NOT NULL,
                format TEXT NOT NULL DEFAULT 'sentence',
                source_query TEXT,
                confidence REAL NOT NULL,
                consumed_in_cycle INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_chain_log_unconsumed
                ON chain_log(consumed_in_cycle);
            """
        )
        self.conn.commit()

    def upsert_fact(self, fact: Fact) -> None:
        self.conn.execute(
            """
            INSERT INTO facts(subject, relation, object, confidence, source, kind, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(subject, relation, object) DO UPDATE SET
                confidence=excluded.confidence,
                source=excluded.source,
                kind=excluded.kind,
                metadata_json=excluded.metadata_json
            """,
            (
                fact.subject,
                fact.relation,
                fact.object,
                fact.confidence,
                fact.source,
                fact.kind,
                json.dumps(fact.metadata),
            ),
        )
        self.conn.commit()

    def insert_metrics(self, metrics: CycleMetrics) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO cycle_metrics(
                cycle, ingested_facts, formatted_facts, retention, hop2_em, hop3_em,
                extraction_enrichment, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                metrics.cycle,
                metrics.ingested_facts,
                metrics.formatted_facts,
                metrics.retention,
                metrics.hop2_em,
                metrics.hop3_em,
                metrics.extraction_enrichment,
                json.dumps(metrics.metadata),
            ),
        )
        self.conn.commit()

    def delete_fact(self, subject: str, relation: str, object_value: str) -> int:
        cursor = self.conn.execute(
            "DELETE FROM facts WHERE subject=? AND relation=? AND object=?",
            (subject, relation, object_value),
        )
        self.conn.commit()
        return cursor.rowcount

    def delete_facts_by(self, *, domain: str | None = None, source: str | None = None) -> int:
        if domain is not None:
            cursor = self.conn.execute(
                "DELETE FROM facts WHERE json_extract(metadata_json, '$.domain') = ?",
                (domain,),
            )
        elif source is not None:
            cursor = self.conn.execute(
                "DELETE FROM facts WHERE source = ?",
                (source,),
            )
        else:
            cursor = self.conn.execute("DELETE FROM facts")
        self.conn.commit()
        return cursor.rowcount

    def list_facts(self) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT subject, relation, object, confidence, source, kind, metadata_json FROM facts"
        ).fetchall()
        facts = []
        for row in rows:
            metadata: dict[str, Any] = json.loads(row["metadata_json"] or "{}")
            facts.append(
                Fact(
                    subject=row["subject"],
                    relation=row["relation"],
                    object=row["object"],
                    confidence=row["confidence"],
                    source=row["source"] or "",
                    kind=row["kind"] or "explicit",
                    metadata=metadata,
                )
            )
        return facts

    def log_chain(
        self,
        sample: ChainSample,
        *,
        source_query: str,
        cycle: int,
        confidence: float,
    ) -> int:
        triples_json = json.dumps(
            [
                {
                    "subject": t.subject,
                    "relation": t.relation,
                    "object": t.object,
                    "confidence": t.confidence,
                    "source": t.source,
                    "kind": t.kind,
                    "metadata": t.metadata,
                }
                for t in sample.triples
            ]
        )
        cursor = self.conn.execute(
            """
            INSERT INTO chain_log(
                cycle, text, triples_json, domain, direction, format,
                source_query, confidence, consumed_in_cycle
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                cycle,
                sample.text,
                triples_json,
                sample.domain,
                sample.direction,
                sample.format,
                source_query,
                float(confidence),
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def unconsumed_chains(self) -> list[tuple[int, ChainSample]]:
        rows = self.conn.execute(
            """
            SELECT id, text, triples_json, domain, direction, format
            FROM chain_log
            WHERE consumed_in_cycle IS NULL
            ORDER BY id ASC
            """
        ).fetchall()
        out: list[tuple[int, ChainSample]] = []
        for row in rows:
            triples_data = json.loads(row["triples_json"])
            triples = [
                Fact(
                    subject=t["subject"],
                    relation=t["relation"],
                    object=t["object"],
                    confidence=t.get("confidence", 1.0),
                    source=t.get("source", ""),
                    kind=t.get("kind", "explicit"),
                    metadata=t.get("metadata", {}) or {},
                )
                for t in triples_data
            ]
            out.append((
                int(row["id"]),
                ChainSample(
                    text=row["text"],
                    triples=triples,
                    domain=row["domain"],
                    direction=row["direction"],
                    format=row["format"],
                ),
            ))
        return out

    def mark_chains_consumed(self, ids: list[int], cycle: int) -> None:
        if not ids:
            return
        placeholders = ",".join("?" * len(ids))
        self.conn.execute(
            f"UPDATE chain_log SET consumed_in_cycle = ? WHERE id IN ({placeholders})",
            (cycle, *ids),
        )
        self.conn.commit()

    def list_metrics(self) -> list[CycleMetrics]:
        rows = self.conn.execute(
            """
            SELECT cycle, ingested_facts, formatted_facts, retention, hop2_em, hop3_em,
                   extraction_enrichment, metadata_json
            FROM cycle_metrics
            ORDER BY cycle
            """
        ).fetchall()
        metrics = []
        for row in rows:
            metadata: dict[str, Any] = json.loads(row["metadata_json"] or "{}")
            metrics.append(
                CycleMetrics(
                    cycle=row["cycle"],
                    ingested_facts=row["ingested_facts"],
                    formatted_facts=row["formatted_facts"],
                    retention=row["retention"],
                    hop2_em=row["hop2_em"],
                    hop3_em=row["hop3_em"],
                    extraction_enrichment=row["extraction_enrichment"],
                    metadata=metadata,
                )
            )
        return metrics
