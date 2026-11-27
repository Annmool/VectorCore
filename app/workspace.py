"""Single-company catalog, ingestion, and permission-scoped retrieval."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
import hashlib
import logging
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile
import threading
import time
import uuid

import numpy as np

from app.workspace_answers import answer_from_passages, answer_profile, profile_identity, profile_request
from vectordb.core.collection import Collection
from vectordb.core.storage import StorageEngine
from vectordb.embeddings.embedder import Embedder
from vectordb.ingestion.chunker import FixedSizeChunker
from vectordb.ingestion.loader import DocumentLoader
from vectordb.retrieval.bm25 import BM25Index
from vectordb.retrieval.hybrid import HybridRetriever


GROUPS = ("everyone", "it", "hr")
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_FILE_BYTES = 10 * 1024 * 1024
EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
LOG = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    username TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE,
    group_name TEXT NOT NULL, admin INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS invitations (
    token_hash TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
    group_name TEXT NOT NULL, expires_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, visibility TEXT NOT NULL,
    owner TEXT NOT NULL, current_version INTEGER, retired INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS versions (
    document_id TEXT NOT NULL REFERENCES documents(id), number INTEGER NOT NULL,
    filename TEXT NOT NULL, original BLOB NOT NULL, effective_date TEXT NOT NULL,
    status TEXT NOT NULL, error TEXT, PRIMARY KEY (document_id, number)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending_version ON versions(document_id)
    WHERE status IN ('queued', 'indexing');
CREATE TABLE IF NOT EXISTS passages (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, version INTEGER NOT NULL,
    text TEXT NOT NULL, page INTEGER, vector BLOB NOT NULL,
    FOREIGN KEY (document_id, version) REFERENCES versions(document_id, number)
);
CREATE INDEX IF NOT EXISTS passages_version ON passages(document_id, version);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY, question TEXT NOT NULL, reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, resolved INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS workspace_state (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    revision INTEGER NOT NULL DEFAULT 0, fingerprint TEXT
);
INSERT OR IGNORE INTO workspace_state(singleton) VALUES (1);
"""


class WorkspaceError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Account:
    username: str
    group: str
    admin: bool
    token_hash: str

    @property
    def visibility(self):
        return GROUPS if self.admin else tuple(sorted({"everyone", self.group}))


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def validate_member(username, group):
    if group not in GROUPS or not re.fullmatch(r"[\w.@-]{1,80}", username):
        raise ValueError("Use a valid username and workspace group.")


class Workspace:
    def __init__(self, directory, *, embedder=None, revision=None, model_lock=None,
                 executor=None, storage_limit=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "workspace.sqlite3"
        self.embedder = embedder or Embedder(
            revision=revision or MINILM_REVISION, cache_embeddings=False
        )
        self.model_lock = model_lock or threading.Lock()
        self.index_lock = threading.Lock()
        self.indexes = {}
        self.index_revision = None
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="workspace-index")
        self.storage_limit = storage_limit
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def issue_key(self, username, group, admin=False):
        validate_member(username, group)
        key = secrets.token_urlsafe(32)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO accounts VALUES (?, ?, ?, ?) ON CONFLICT(username)
                   DO UPDATE SET token_hash=excluded.token_hash, group_name=excluded.group_name,
                                 admin=excluded.admin""",
                (username, token_hash(key), group, int(admin)),
            )
            db.execute("DELETE FROM invitations WHERE username=?", (username,))
        return key

    def revoke(self, username):
        with self.connection() as db:
            accounts = db.execute("DELETE FROM accounts WHERE username=?", (username,)).rowcount
            invitations = db.execute("DELETE FROM invitations WHERE username=?", (username,)).rowcount
            return bool(accounts or invitations)

    def invite(self, account, username, group):
        validate_member(username, group)
        key = secrets.token_urlsafe(32)
        now = int(time.time())
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            db.execute("DELETE FROM invitations WHERE expires_at<=?", (now,))
            if db.execute("SELECT 1 FROM accounts WHERE username=?", (username,)).fetchone():
                raise WorkspaceError(409, "This member already has access.")
            existing = db.execute("SELECT 1 FROM invitations WHERE username=?", (username,)).fetchone()
            total = db.execute("SELECT (SELECT COUNT(*) FROM accounts) + (SELECT COUNT(*) FROM invitations)").fetchone()[0]
            if not existing and total >= 100:
                raise WorkspaceError(409, "This workspace has reached its member limit.")
            db.execute(
                """INSERT INTO invitations VALUES (?,?,?,?) ON CONFLICT(username)
                   DO UPDATE SET token_hash=excluded.token_hash, group_name=excluded.group_name,
                                 expires_at=excluded.expires_at""",
                (token_hash(key), username, group, now + 48 * 3600),
            )
        return key

    def join(self, invitation):
        key = secrets.token_urlsafe(32)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            digest = token_hash(invitation)
            invite = db.execute(
                "SELECT * FROM invitations WHERE token_hash=? AND expires_at>?",
                (digest, int(time.time())),
            ).fetchone()
            if invite is None:
                raise WorkspaceError(404, "This invitation is unavailable or has expired.")
            if db.execute("SELECT 1 FROM accounts WHERE username=?", (invite["username"],)).fetchone():
                raise WorkspaceError(409, "This member already has access.")
            db.execute("INSERT INTO accounts VALUES (?,?,?,0)",
                       (invite["username"], token_hash(key), invite["group_name"]))
            db.execute("DELETE FROM invitations WHERE token_hash=?", (digest,))
        return key

    def members(self, account):
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            return [dict(row) for row in db.execute(
                "SELECT username, group_name, admin FROM accounts ORDER BY username"
            )]

    def remove_member(self, account, username):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            if not db.execute("DELETE FROM accounts WHERE username=? AND admin=0", (username,)).rowcount:
                raise WorkspaceError(404, "Member unavailable.")

    def authenticate(self, key):
        digest = token_hash(key)
        with self.connection() as db:
            row = db.execute("SELECT * FROM accounts WHERE token_hash=?", (digest,)).fetchone()
        if row is None:
            raise WorkspaceError(401, "Enter a valid workspace access key.")
        return Account(row["username"], row["group_name"], bool(row["admin"]), digest)

    def list_documents(self, account):
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            if account.admin:
                rows = db.execute(
                    """SELECT d.*, v.number AS latest_version, v.status, v.error, v.effective_date
                       FROM documents d JOIN versions v ON v.document_id=d.id
                       AND v.number=(SELECT MAX(number) FROM versions WHERE document_id=d.id)
                       ORDER BY d.title, d.id"""
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT d.id, d.title, d.visibility, d.current_version, v.effective_date
                       FROM documents d JOIN versions v ON v.document_id=d.id AND v.number=d.current_version
                       WHERE d.retired=0 AND (d.visibility='everyone' OR d.visibility=?)
                       ORDER BY d.title, d.id""",
                    (account.group,),
                ).fetchall()
        return [dict(row) for row in rows]

    def queue(self, account, filename, original, effective_date, *, title=None,
              visibility="everyone", document_id=None):
        if not account.admin:
            raise WorkspaceError(403, "Only document administrators can publish.")
        if not original or len(original) > MAX_FILE_BYTES:
            raise WorkspaceError(422, "Choose a nonempty file up to 10 MB.")
        if Path(filename).suffix.lower() not in EXTENSIONS:
            raise WorkspaceError(415, "Choose a PDF, Markdown, or text file.")
        if visibility not in GROUPS:
            raise WorkspaceError(422, "Choose a workspace group.")
        if effective_date > date.today():
            raise WorkspaceError(422, "The effective date must be today or earlier.")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            if self.storage_limit is not None:
                used, versions = db.execute(
                    "SELECT COALESCE(SUM(length(original)),0), COUNT(*) FROM versions"
                ).fetchone()
                if used + len(original) > self.storage_limit or versions >= 100:
                    raise WorkspaceError(409, "This workspace has reached its document storage limit.")
            if document_id is None:
                document_id = uuid.uuid4().hex
                db.execute(
                    "INSERT INTO documents(id,title,visibility,owner) VALUES (?,?,?,?)",
                    (document_id, title.strip() if title and title.strip() else Path(filename).stem,
                     visibility, account.username),
                )
                number = 1
            else:
                doc = db.execute("SELECT * FROM documents WHERE id=? AND retired=0", (document_id,)).fetchone()
                if doc is None:
                    raise WorkspaceError(404, "Document unavailable.")
                latest = db.execute(
                    "SELECT number, status FROM versions WHERE document_id=? ORDER BY number DESC LIMIT 1",
                    (document_id,),
                ).fetchone()
                if latest["status"] in ("queued", "indexing"):
                    raise WorkspaceError(409, "This document already has a version being indexed.")
                if doc["current_version"] is not None:
                    current = db.execute(
                        "SELECT effective_date FROM versions WHERE document_id=? AND number=?",
                        (document_id, doc["current_version"]),
                    ).fetchone()
                    if effective_date.isoformat() < current["effective_date"]:
                        raise WorkspaceError(422, "A replacement cannot predate the current version.")
                number = latest["number"] + 1
            db.execute(
                """INSERT INTO versions(document_id,number,filename,original,effective_date,status)
                   VALUES (?,?,?,?,?,'queued')""",
                (document_id, number, filename, original, effective_date.isoformat()),
            )
        return document_id, number

    def submit(self, document_id, number):
        return self.executor.submit(self.index_version, document_id, number)

    def resume(self):
        with self.connection() as db:
            db.execute("UPDATE versions SET status='queued' WHERE status='indexing'")
            jobs = db.execute("SELECT document_id, number FROM versions WHERE status='queued'").fetchall()
        for job in jobs:
            self.submit(*job)

    def index_version(self, document_id, number):
        with self.connection() as db:
            claimed = db.execute(
                "UPDATE versions SET status='indexing' WHERE document_id=? AND number=? AND status='queued'",
                (document_id, number),
            )
            if not claimed.rowcount:
                return
            version = db.execute(
                "SELECT filename, original FROM versions WHERE document_id=? AND number=?", (document_id, number)
            ).fetchone()
        try:
            passages = self.extract(version["filename"], version["original"])
            with self.model_lock:
                fingerprint = self.embedder.fingerprint()
                vectors = self.embedder.embed_texts([text for text, _ in passages])
            if (vectors.shape != (len(passages), self.embedder.dim)
                    or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0)):
                raise ValueError("Embedding returned invalid vectors.")
            rows = [
                (f"{document_id}:{number}:{i}", document_id, number, text, page, vector.astype("<f4").tobytes())
                for i, ((text, page), vector) in enumerate(zip(passages, vectors))
            ]
            with self.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                self.check_fingerprint(db, fingerprint)
                db.executemany("INSERT INTO passages VALUES (?,?,?,?,?,?)", rows)
                db.execute("UPDATE documents SET current_version=? WHERE id=?", (number, document_id))
                db.execute("UPDATE versions SET status='ready' WHERE document_id=? AND number=?", (document_id, number))
                db.execute("UPDATE workspace_state SET revision=revision+1, fingerprint=?", (fingerprint,))
        except Exception as error:
            LOG.warning("Indexing failed for document %s version %d (%s)", document_id, number, type(error).__name__)
            message = str(error) if isinstance(error, WorkspaceError) else "This file could not be indexed."
            with self.connection() as db:
                db.execute(
                    "UPDATE versions SET status='failed', error=? WHERE document_id=? AND number=?",
                    (message, document_id, number),
                )

    @staticmethod
    def extract(filename, original):
        suffix = Path(filename).suffix.lower()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ("upload" + suffix)
            path.write_bytes(original)
            docs = (DocumentLoader.load_pdf(str(path), max_pages=200, max_chars=1_000_000)
                    if suffix == ".pdf" else DocumentLoader.load_file(str(path)))
        if sum(len(doc.content) for doc in docs) > 1_000_000:
            raise WorkspaceError(422, "Extracted text exceeds the workspace limit.")
        chunker = FixedSizeChunker(chunk_size=750, chunk_overlap=100)
        passages = [
            (chunk.text, doc.metadata.get("page"))
            for doc in docs for chunk in chunker.split_document(doc) if chunk.text.strip()
        ]
        if not passages:
            raise WorkspaceError(422, "No readable text was found. Scanned PDFs need a text layer.")
        return passages

    @staticmethod
    def check_fingerprint(db, fingerprint):
        stored = db.execute("SELECT fingerprint FROM workspace_state").fetchone()[0]
        if stored is not None and stored != fingerprint:
            raise WorkspaceError(503, "The workspace embedding backend changed. Restore the configured model before searching or indexing.")

    @staticmethod
    def require_account(db, account):
        authorized = db.execute("SELECT 1 FROM accounts WHERE token_hash=?", (account.token_hash,)).fetchone()
        if not authorized:
            raise WorkspaceError(401, "Your workspace access changed. Sign in again.")

    def retire(self, account, document_id):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            if db.execute(
                "SELECT 1 FROM versions WHERE document_id=? AND status IN ('queued','indexing')", (document_id,)
            ).fetchone():
                raise WorkspaceError(409, "Wait for indexing to finish before retiring this document.")
            updated = db.execute("UPDATE documents SET retired=1 WHERE id=? AND retired=0", (document_id,))
            if not updated.rowcount:
                raise WorkspaceError(404, "Document unavailable.")
            db.execute("UPDATE workspace_state SET revision=revision+1")

    def change_visibility(self, account, document_id, visibility):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            updated = db.execute(
                "UPDATE documents SET visibility=? WHERE id=? AND retired=0", (visibility, document_id)
            )
            if not updated.rowcount:
                raise WorkspaceError(404, "Document unavailable.")
            db.execute("UPDATE workspace_state SET revision=revision+1")

    def source(self, account, document_id, number):
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            row = db.execute(
                """SELECT v.filename, v.original FROM documents d JOIN versions v ON v.document_id=d.id
                   WHERE d.id=? AND d.current_version=? AND v.number=d.current_version
                   AND d.retired=0 AND (d.visibility='everyone' OR d.visibility=? OR ?)""",
                (document_id, number, account.group, account.admin),
            ).fetchone()
        if row is None:
            raise WorkspaceError(404, "Document unavailable.")
        return row

    def visible_index(self, visibility, fingerprint):
        with self.index_lock, self.connection() as db:
            db.execute("BEGIN")
            self.check_fingerprint(db, fingerprint)
            revision = db.execute("SELECT revision FROM workspace_state").fetchone()[0]
            if revision != self.index_revision:
                self.indexes.clear()
                self.index_revision = revision
            if visibility not in self.indexes:
                placeholders = ",".join("?" for _ in visibility)
                rows = db.execute(
                    f"""SELECT p.*, d.title, v.effective_date, v.filename FROM passages p
                        JOIN documents d ON d.id=p.document_id AND d.current_version=p.version
                        JOIN versions v ON v.document_id=d.id AND v.number=p.version
                        WHERE d.retired=0 AND d.visibility IN ({placeholders}) ORDER BY p.id""",
                    visibility,
                ).fetchall()
                collection = Collection("workspace", self.embedder.dim, "hnsw", hnsw_seed=42,
                                        storage_engine=StorageEngine(str(self.directory)))
                bm25 = BM25Index()
                if rows:
                    metadata = [
                        {key: row[key] for key in ("document_id", "version", "title", "effective_date", "filename", "page", "text")}
                        for row in rows
                    ]
                    ids = [row["id"] for row in rows]
                    vectors = np.stack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
                    collection.index.add_batch(ids, vectors, metadata)
                    bm25.add_documents(ids, [row["text"] for row in rows], metadata)
                self.indexes[visibility] = HybridRetriever(collection, bm25, self.embedder)
            return revision, self.indexes[visibility]

    def answer(self, account, query):
        with self.model_lock:
            fingerprint = self.embedder.fingerprint()
        revision, retriever = self.visible_index(account.visibility, fingerprint)
        with self.model_lock:
            candidates = retriever.search(query, k=12)
        request = profile_request(query)
        subject, field = request or (None, None)
        headers = self.profile_headers(account) if subject else ()
        profile = profile_identity(candidates, subject, headers=headers) if request else {}
        message = "I couldn't find enough evidence in the documents available to you."
        if len(profile) > 1:
            answer, evidence = None, []
            message = (
                "More than one profile matches that name. Ask using the person's full name."
                if subject and len(subject.split()) == 1
                else "More than one matching document is available. Specify the résumé or person you mean."
            )
        elif profile:
            (document_id, number), display_name = next(iter(profile.items()))
            passages = self.answer_context(account, document_id, number, candidates)
            answer, evidence = answer_profile(display_name, field, passages)
            if answer is None and field is None:
                answer, evidence = answer_from_passages(query, candidates, subject=subject)
        else:
            answer, evidence = answer_from_passages(query, candidates, subject=subject)
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            current_revision = db.execute("SELECT revision FROM workspace_state").fetchone()[0]
        if current_revision != revision:
            raise WorkspaceError(409, "The document library changed. Ask again for the current answer.")
        return {
            "abstained": answer is None,
            "answer": answer,
            "message": None if answer else message,
            "citations": evidence,
        }

    def profile_headers(self, account):
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            rows = db.execute(
                """SELECT p.document_id, p.version, p.text, v.filename
                   FROM documents d JOIN versions v ON v.document_id=d.id AND v.number=d.current_version
                   JOIN passages p ON p.id=d.id || ':' || d.current_version || ':0'
                   WHERE d.retired=0 AND (d.visibility='everyone' OR d.visibility=? OR ?)""",
                (account.group, account.admin),
            ).fetchall()
        return [{"text": row["text"], "metadata": dict(row)} for row in rows]

    def answer_context(self, account, document_id, version, candidates):
        ranks = {item["id"]: item for item in candidates}
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            rows = db.execute(
                """SELECT p.id, p.document_id, p.version, p.text, p.page, d.title,
                          v.effective_date, v.filename
                   FROM passages p JOIN documents d ON d.id=p.document_id AND d.current_version=p.version
                   JOIN versions v ON v.document_id=d.id AND v.number=p.version
                   WHERE d.id=? AND p.version=? AND d.retired=0
                     AND (d.visibility='everyone' OR d.visibility=? OR ?)
                   ORDER BY p.rowid LIMIT 32""",
                (document_id, version, account.group, account.admin),
            ).fetchall()
        return [
            {
                "id": row["id"], "text": row["text"], "metadata": dict(row),
                "dense_rank": ranks.get(row["id"], {}).get("dense_rank"),
                "bm25_rank": ranks.get(row["id"], {}).get("bm25_rank"),
            }
            for row in rows
        ]

    def report_feedback(self, account, question, reason):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            db.execute(
                "INSERT INTO feedback(id, question, reason) VALUES (?,?,?)",
                (uuid.uuid4().hex, question, reason),
            )

    def pending_feedback(self, account):
        with self.connection() as db:
            db.execute("BEGIN")
            self.require_account(db, account)
            rows = db.execute(
                "SELECT id, question, reason, created_at FROM feedback WHERE resolved=0 ORDER BY created_at DESC LIMIT 100"
            ).fetchall()
        return [dict(row) for row in rows]

    def resolve_feedback(self, account, feedback_id):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require_account(db, account)
            if not db.execute("UPDATE feedback SET resolved=1 WHERE id=?", (feedback_id,)).rowcount:
                raise WorkspaceError(404, "Feedback unavailable.")
