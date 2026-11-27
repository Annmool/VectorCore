from datetime import date

from fastapi.testclient import TestClient
import pytest

from app.api import app
from app.workspace import Workspace
from app.workspace_api import get_workspace
from app.workspace_directory import WorkspaceDirectory, get_workspace_directory
from vectordb.embeddings.embedder import Embedder


@pytest.fixture
def portal(tmp_path, monkeypatch):
    embedder = Embedder(device="cpu", cache_embeddings=False)
    embedder._model = "fallback"
    directory = WorkspaceDirectory(tmp_path / "companies", max_workspaces=2, embedder=embedder)
    legacy = Workspace(tmp_path / "legacy", embedder=embedder)
    monkeypatch.setenv("VECTORCORE_PUBLIC_SIGNUP", "1")
    monkeypatch.delenv("VECTORCORE_WORKSPACES_ONLY", raising=False)
    app.dependency_overrides[get_workspace_directory] = lambda: directory
    app.dependency_overrides[get_workspace] = lambda: legacy
    try:
        yield TestClient(app), directory, legacy
    finally:
        directory.executor.shutdown(wait=True)
        legacy.executor.shutdown(wait=True)
        app.dependency_overrides.pop(get_workspace_directory, None)
        app.dependency_overrides.pop(get_workspace, None)


def create(client, slug):
    response = client.post("/api/workspace/provision", json={
        "slug": slug, "name": f"{slug.title()} Knowledge", "owner": "alex",
    })
    return response


def headers(slug, key=None):
    values = {"X-VectorCore-Workspace": slug}
    if key:
        values["Authorization"] = f"Bearer {key}"
    return values


def test_signup_gate_validation_capacity_and_research_routing(portal, monkeypatch):
    client, directory, _ = portal
    assert client.get("/api/workspace/onboarding").json() == {"signup_enabled": True, "workspaces_only": True}
    home = client.get("/", follow_redirects=False)
    assert home.status_code == 200
    assert "Company Knowledge" in home.text and "Research Console" in home.text
    assert client.get("/research/").status_code == 404
    assert client.post("/api/search/bm25", json={"query": "HNSW"}).status_code == 404
    assert create(client, "../bad").status_code == 422
    created = create(client, "acme")
    assert created.status_code == 201
    assert created.headers["cache-control"] == "no-store"
    assert create(client, "acme").status_code == 409
    assert create(client, "bravo").status_code == 201
    assert create(client, "third").status_code == 409
    monkeypatch.setenv("VECTORCORE_PUBLIC_SIGNUP", "0")
    assert create(client, "closed").status_code == 403
    research = client.get("/research/")
    assert research.status_code == 200
    assert 'src="/js/app.js' in research.text
    assert client.get("/js/app.js").status_code == 200
    reopened = WorkspaceDirectory(directory.root, embedder=directory.embedder)
    try:
        name, company = reopened.resolve("acme")
        assert name == "Acme Knowledge"
        assert company.authenticate(created.json()["access_key"]).admin
    finally:
        reopened.executor.shutdown(wait=True)


def test_companies_isolate_documents_feedback_and_keys(portal):
    client, directory, legacy = portal
    alpha = create(client, "acme").json()["access_key"]
    bravo = create(client, "bravo").json()["access_key"]
    alpha_headers, bravo_headers = headers("acme", alpha), headers("bravo", bravo)
    company = directory.resolve("acme")[1]
    account = company.authenticate(alpha)
    job = company.queue(account, "policy.txt", b"The orbital travel reimbursement limit is 65 dollars.", date.today())
    company.index_version(*job)
    client.post("/api/workspace/feedback", headers=alpha_headers,
                json={"query": "Acme policy question", "reason": "outdated"})
    assert client.get("/api/workspace/me", headers=alpha_headers).json()["workspace_name"] == "Acme Knowledge"
    assert client.get("/api/workspace/me", headers=headers("bravo", alpha)).status_code == 401
    assert client.get("/api/workspace/me", headers={"Authorization": f"Bearer {alpha}"}).status_code == 401
    assert client.get("/api/workspace/me", headers=headers("../acme", alpha)).status_code == 404
    assert client.get("/api/workspace/documents", headers=bravo_headers).json() == []
    assert client.get("/api/workspace/feedback", headers=bravo_headers).json() == []
    path = f"/api/workspace/documents/{job[0]}/versions/{job[1]}/file"
    assert client.get(path, headers=bravo_headers).status_code == 404
    assert client.get(path, headers=alpha_headers).status_code == 200
    question = {"query": "What is the orbital travel reimbursement limit?"}
    assert client.post("/api/workspace/ask", headers=bravo_headers, json=question).json()["abstained"]
    assert "65 dollars" in client.post("/api/workspace/ask", headers=alpha_headers, json=question).text
    legacy_headers = {"Authorization": f"Bearer {legacy.issue_key('alex', 'everyone')}"}
    assert client.get("/api/workspace/me", headers=legacy_headers).status_code == 200


def test_invitation_is_scoped_single_use_expiring_and_revocable(portal):
    client, directory, _ = portal
    alpha = headers("acme", create(client, "acme").json()["access_key"])
    create(client, "bravo")
    invitation = client.post("/api/workspace/invitations", headers=alpha,
                             json={"username": "sam@example.test", "group": "hr"})
    link = {"invitation": invitation.json()["invitation"]}
    assert client.post("/api/workspace/join", headers=headers("bravo"), json=link).status_code == 404
    joined = client.post("/api/workspace/join", headers=headers("acme"), json=link)
    assert joined.status_code == 201
    member = headers("acme", joined.json()["access_key"])
    identity = client.get("/api/workspace/me", headers=member).json()
    assert identity["group"] == "hr" and not identity["admin"]
    assert client.post("/api/workspace/join", headers=headers("acme"), json=link).status_code == 404
    assert client.get("/api/workspace/members", headers=member).status_code == 403
    assert client.post("/api/workspace/invitations", headers=member,
                       json={"username": "other", "group": "it"}).status_code == 403
    assert client.delete("/api/workspace/members/alex", headers=alpha).status_code == 404
    assert client.delete("/api/workspace/members/sam@example.test", headers=alpha).status_code == 204
    assert client.get("/api/workspace/me", headers=member).status_code == 401
    expired = client.post("/api/workspace/invitations", headers=alpha,
                          json={"username": "lee", "group": "it"}).json()["invitation"]
    with directory.resolve("acme")[1].connection() as db:
        db.execute("UPDATE invitations SET expires_at=0")
    assert client.post("/api/workspace/join", headers=headers("acme"),
                       json={"invitation": expired}).status_code == 404
    cancelled = client.post("/api/workspace/invitations", headers=alpha,
                             json={"username": "lee", "group": "it"}).json()["invitation"]
    company = directory.resolve("acme")[1]
    company.issue_key("lee", "it")
    assert company.revoke("lee")
    assert client.post("/api/workspace/join", headers=headers("acme"),
                       json={"invitation": cancelled}).status_code == 404
