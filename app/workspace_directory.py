"""Provision and locate isolated company workspaces."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
import os
from pathlib import Path
import re
import sqlite3
from threading import Lock
from uuid import uuid4

from app.workspace import MINILM_REVISION, Workspace, WorkspaceError, validate_member
from vectordb.embeddings.embedder import Embedder


SLUG = r"[a-z0-9](?:[a-z0-9-]{1,38}[a-z0-9])"


def public_signup():
    return os.environ.get("VECTORCORE_PUBLIC_SIGNUP") == "1"


def workspaces_only():
    mode = os.environ.get("VECTORCORE_WORKSPACES_ONLY")
    return mode == "1" if mode else public_signup()


class WorkspaceDirectory:
    def __init__(self, root, *, max_workspaces=10, embedder=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = self.root / "directory.sqlite3"
        self.max_workspaces = max_workspaces
        self.embedder = embedder or Embedder(
            revision=os.environ.get("VECTORCORE_EMBEDDING_REVISION") or MINILM_REVISION,
            cache_embeddings=False,
        )
        self.model_lock = Lock()
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="company-index")
        self.cache = {}
        with closing(sqlite3.connect(self.registry)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS companies (slug TEXT PRIMARY KEY, name TEXT NOT NULL, instance TEXT NOT NULL UNIQUE)"
            )

    def _open(self, instance):
        return Workspace(
            self.root / instance, embedder=self.embedder, model_lock=self.model_lock,
            executor=self.executor, storage_limit=100 * 1024 * 1024,
        )

    def create(self, slug, name, owner):
        name = name.strip()
        if not re.fullmatch(SLUG, slug) or not name:
            raise WorkspaceError(422, "Enter a company name and a URL name with 3–40 lowercase letters, digits, or hyphens.")
        try:
            validate_member(owner, "everyone")
        except ValueError as error:
            raise WorkspaceError(422, "Enter a valid owner username.") from error
        with self.lock, closing(sqlite3.connect(self.registry, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM companies WHERE slug=?", (slug,)).fetchone():
                raise WorkspaceError(409, "Choose a different URL name.")
            if db.execute("SELECT COUNT(*) FROM companies").fetchone()[0] >= self.max_workspaces:
                raise WorkspaceError(409, "This host has reached its workspace limit.")
            instance = uuid4().hex
            service = self._open(instance)
            key = service.issue_key(owner, "everyone", admin=True)
            db.execute("INSERT INTO companies VALUES (?,?,?)", (slug, name, instance))
            db.commit()
            self.cache[slug] = (name, service)
            return key

    def resolve(self, slug):
        if not re.fullmatch(SLUG, slug):
            raise WorkspaceError(404, "Workspace unavailable.")
        with self.lock:
            if slug not in self.cache:
                with closing(sqlite3.connect(self.registry, timeout=10)) as db:
                    row = db.execute("SELECT name, instance FROM companies WHERE slug=?", (slug,)).fetchone()
                if row is None:
                    raise WorkspaceError(404, "Workspace unavailable.")
                name, instance = row
                self.cache[slug] = (name, self._open(instance))
            return self.cache[slug]

    def resume(self):
        with closing(sqlite3.connect(self.registry, timeout=10)) as db:
            slugs = [row[0] for row in db.execute("SELECT slug FROM companies")]
        for slug in slugs:
            self.resolve(slug)[1].resume()


@lru_cache(maxsize=1)
def get_workspace_directory():
    return WorkspaceDirectory(
        os.environ.get("VECTORCORE_COMPANIES_DIR", "./data/companies"),
        max_workspaces=int(os.environ.get("VECTORCORE_MAX_WORKSPACES", "10")),
    )
