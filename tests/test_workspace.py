from datetime import date, timedelta
from io import BytesIO
import threading
import time

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from app.api import app
from app.workspace import Workspace
from app.workspace_admin import seed_demo
from app.workspace_api import get_workspace
from vectordb.embeddings.embedder import Embedder
from vectordb.evaluation.workspace_demo import DEMO_DOCUMENTS, UNANSWERABLE_QUESTIONS


def offline_embedder():
    embedder = Embedder(device="cpu", cache_embeddings=False)
    embedder._model = "fallback"
    return embedder


@pytest.fixture
def company(tmp_path):
    workspace = Workspace(tmp_path, embedder=offline_embedder())
    app.dependency_overrides[get_workspace] = lambda: workspace
    accounts = {
        group: {"Authorization": f"Bearer {workspace.issue_key(group, group)}"}
        for group in ("everyone", "it", "hr")
    }
    key = workspace.issue_key("admin", "everyone", admin=True)
    accounts["admin"] = {"Authorization": f"Bearer {key}"}
    with TestClient(app, raise_server_exceptions=True) as client:
        yield workspace, client, accounts, key
    workspace.executor.shutdown(wait=True)
    app.dependency_overrides.pop(get_workspace, None)


def upload(client, headers, content, *, document_id=None, group="everyone", filename="Policy.txt"):
    url = "/api/workspace/documents"
    data = {"effective_date": date.today().isoformat()}
    if document_id:
        url += f"/{document_id}/versions"
    else:
        data["visibility"] = group
    return client.post(url, headers=headers, files={"file": (filename, content)}, data=data)


def wait_until(client, headers, document_id, expected):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        docs = client.get("/api/workspace/documents", headers=headers).json()
        doc = next(doc for doc in docs if doc["id"] == document_id)
        if doc["status"] == expected:
            return doc
        time.sleep(0.02)
    pytest.fail(f"{document_id} remained {doc['status']} instead of {expected}")


def ask(client, headers, text):
    response = client.post("/api/workspace/ask", headers=headers, json={"query": text})
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def test_workspace_access_and_source_permissions(company):
    workspace, client, accounts, _ = company
    assert client.get("/workspace/").status_code == 200
    assert client.get("/api/workspace/documents").status_code == 401
    assert upload(client, accounts["everyone"], b"Member upload.").status_code == 403
    policy = b"The salary band review date is June 15."
    created = upload(client, accounts["admin"], policy, group="hr")
    assert created.status_code == 202
    doc = created.json()["id"]
    wait_until(client, accounts["admin"], doc, "ready")
    path = f"/api/workspace/documents/{doc}/versions/1/file"
    assert client.get(path, headers=accounts["everyone"]).status_code == 404
    assert client.get(path, headers=accounts["hr"]).content == policy
    assert client.get("/api/workspace/documents", headers=accounts["it"]).json() == []
    query = "What is the salary band review date?"
    assert ask(client, accounts["everyone"], query)["abstained"]
    assert ask(client, accounts["hr"], query)["citations"][0]["document_id"] == doc
    assert client.patch(f"/api/workspace/documents/{doc}/visibility", headers=accounts["hr"],
                        json={"group": "it"}).status_code == 403
    result = client.patch(f"/api/workspace/documents/{doc}/visibility", headers=accounts["admin"],
                          json={"group": "it"})
    assert result.status_code == 204
    assert ask(client, accounts["hr"], query)["abstained"]
    assert ask(client, accounts["it"], query)["citations"][0]["document_id"] == doc
    workspace.revoke("it")
    assert client.get(path, headers=accounts["it"]).status_code == 401
    public = client.post("/api/search/bm25", json={"query": "salary band review"})
    assert public.status_code == 200
    assert doc not in public.text


def test_replacement_publishes_atomically_and_retirement_removes_search_results(company, monkeypatch):
    workspace, client, accounts, _ = company
    admin, employee = accounts["admin"], accounts["everyone"]
    first = b"The travel reimbursement limit is 65 dollars."
    second = b"The travel reimbursement limit is 90 dollars."
    query = "What is the travel reimbursement limit?"
    doc = upload(client, admin, first).json()["id"]
    wait_until(client, admin, doc, "ready")
    original_extract = workspace.extract
    started, proceed = threading.Event(), threading.Event()

    def delay_second(filename, original):
        if original == second:
            started.set()
            assert proceed.wait(5)
        return original_extract(filename, original)

    monkeypatch.setattr(workspace, "extract", delay_second)
    assert upload(client, admin, second, document_id=doc).status_code == 202
    try:
        assert started.wait(3)
        assert ask(client, employee, query)["citations"][0]["version"] == 1
        assert upload(client, admin, second, document_id=doc).status_code == 409
    finally:
        proceed.set()
    assert wait_until(client, admin, doc, "ready")["current_version"] == 2
    answer = ask(client, employee, query)
    assert answer["answer"] == "The travel reimbursement limit is 90 dollars. [1]"
    assert "90 dollars" in answer["citations"][0]["excerpt"]
    assert {citation["version"] for citation in answer["citations"]} == {2}
    assert client.get(f"/api/workspace/documents/{doc}/versions/1/file", headers=employee).status_code == 404
    assert upload(client, admin, b" \n", document_id=doc).status_code == 202
    assert wait_until(client, admin, doc, "failed")["current_version"] == 2
    assert "90 dollars" in ask(client, employee, query)["citations"][0]["excerpt"]
    assert client.delete(f"/api/workspace/documents/{doc}", headers=admin).status_code == 204
    assert ask(client, employee, query)["abstained"]
    assert client.get(f"/api/workspace/documents/{doc}/versions/2/file", headers=employee).status_code == 404


def test_restart_resumes_jobs_and_preserves_catalog(company):
    workspace, _, _, key = company
    admin = workspace.authenticate(key)
    job = workspace.queue(admin, "printer.txt", b"The printer access code is Cedar Green.", date.today())
    with workspace.connection() as db:
        db.execute("UPDATE versions SET status='indexing'")
    restarted = Workspace(workspace.directory, embedder=offline_embedder())
    try:
        restarted.resume()
        restarted.executor.shutdown(wait=True)
        assert restarted.list_documents(restarted.authenticate(key))[0]["status"] == "ready"
        response = restarted.answer(admin, "What is the printer access code?")
        assert response["citations"][0]["document_id"] == job[0]
        assert restarted.source(admin, *job)["filename"] == "printer.txt"
    finally:
        restarted.executor.shutdown(wait=True)


def test_embedding_fingerprint_mismatch_fails_clearly(company, monkeypatch):
    workspace, client, accounts, _ = company
    admin = accounts["admin"]
    doc = upload(client, admin, b"The printer access code is Cedar Green.").json()["id"]
    wait_until(client, admin, doc, "ready")
    monkeypatch.setattr(workspace.embedder, "fingerprint", lambda: "other:384:l2")
    response = client.post("/api/workspace/ask", headers=admin, json={"query": "printer access code"})
    assert response.status_code == 503
    assert "embedding backend changed" in response.json()["detail"]


def test_upload_validation_and_pdf_citation_page(company):
    _, client, accounts, _ = company
    admin = accounts["admin"]
    assert upload(client, admin, b"data", filename="policy.zip").status_code == 415
    future = client.post("/api/workspace/documents", headers=admin,
                         files={"file": ("Policy.txt", b"Text")},
                         data={"effective_date": (date.today() + timedelta(days=1)).isoformat()})
    assert future.status_code == 422
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    page = writer.add_blank_page(width=200, height=200)
    name = NameObject
    page[name("/Resources")] = DictionaryObject({
        name("/Font"): DictionaryObject({
            name("/F1"): DictionaryObject({
                name("/Type"): name("/Font"), name("/Subtype"): name("/Type1"),
                name("/BaseFont"): name("/Helvetica"),
            }),
        }),
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 10 Tf 12 100 Td (The printer access code is Cedar Green.) Tj ET")
    page[name("/Contents")] = writer._add_object(content)
    data = BytesIO()
    writer.write(data)
    doc = upload(client, admin, data.getvalue(), filename="Printer.pdf").json()["id"]
    wait_until(client, admin, doc, "ready")
    evidence = ask(client, accounts["everyone"], "What is the printer access code?")["citations"][0]
    assert evidence["filename"] == "Printer.pdf"
    assert evidence["page"] == 2


def test_resume_identity_question_summarizes_sections_and_respects_visibility(company):
    _, client, accounts, _ = company
    resume = (
        "Jordan Patel\n"
        "Education\nB.Tech in Computer Science\nNorthbridge University\n"
        "Experience\nSoftware Engineering Intern at Example Labs\n"
        "Technical Skills\nPython, SQL, and FastAPI\n"
        "Projects\nBuilt a catalog search tool for a library.\n"
    ).encode()
    doc = upload(client, accounts["admin"], resume, group="hr", filename="Jordan_Patel_Resume.txt").json()["id"]
    wait_until(client, accounts["admin"], doc, "ready")
    answer = ask(client, accounts["hr"], "Who is Jordan Patel?")
    assert "B.Tech in Computer Science" in answer["answer"]
    assert "Software Engineering Intern" in answer["answer"]
    assert all(citation["document_id"] == doc for citation in answer["citations"])
    assert ask(client, accounts["hr"], "who is jordan?")["answer"] == answer["answer"]
    assert ask(client, accounts["hr"], "Who is Patel?")["answer"] == answer["answer"]
    skills = ask(client, accounts["hr"], "What are Jordan Patel's skills?")
    assert "Python, SQL, and FastAPI" in skills["answer"]
    assert "Northbridge" not in skills["answer"]
    education = ask(client, accounts["hr"], "Where did Jordan Patel study?")
    assert "Northbridge University" in education["answer"]
    assert ask(client, accounts["everyone"], "Who is Jordan Patel?")["abstained"]


def test_question_abstains_when_source_only_repeats_the_name(company):
    _, client, accounts, _ = company
    doc = upload(client, accounts["admin"], b"Jordan Patel\n", filename="Jordan_Patel_Resume.txt").json()["id"]
    wait_until(client, accounts["admin"], doc, "ready")
    answer = ask(client, accounts["everyone"], "Who is Jordan Patel?")
    assert answer["abstained"] and answer["answer"] is None
    assert answer["citations"] == []
    assert ask(client, accounts["everyone"], "Who is Jordan?")["abstained"]


def test_partial_name_ambiguity_depends_on_readable_profiles(company):
    _, client, accounts, _ = company
    public = upload(client, accounts["admin"], b"Jordan Patel\nEducation\nB.Tech in Computer Science.").json()["id"]
    private = upload(client, accounts["admin"], b"Jordan Rivera\nEducation\nMaster of Design.",
                     group="hr", filename="Jordan_Rivera_Resume.txt").json()["id"]
    for document in (public, private):
        wait_until(client, accounts["admin"], document, "ready")
    everyone = ask(client, accounts["everyone"], "Who is Jordan?")
    assert "Jordan Patel" in everyone["answer"]
    assert all(citation["document_id"] == public for citation in everyone["citations"])
    ambiguous = ask(client, accounts["hr"], "Who is Jordan?")
    assert ambiguous["abstained"] and ambiguous["citations"] == []
    assert "full name" in ambiguous["message"]
    precise = ask(client, accounts["hr"], "Who is Jordan Rivera?")
    assert "Master of Design" in precise["answer"]


def test_profile_answer_reads_as_prose_and_rejoins_overlapping_chunks():
    from app.workspace_answers import answer_profile

    text = (
        "Jordan Patel\nEducation\nNorthbridge University\n"
        "Integrated B.Tech and M.Tech in Information Technology | CGPA 8.2/10 May 2027 (Expected)\n"
        "Experience\nExample Labs | Software Engineering Intern May–Jul 2026\n"
        "• Built a dashboard to monitor simulated base stations, refreshing signal strength\n"
        "Skills\nAnalytics | Scenario modeling, KPI monitoring, root-cause analysis\n"
    )
    cut = text.index("Scenario") + len("Scenario")
    passages = [
        {"id": str(index), "text": passage, "metadata": {"page": 1, "title": "Résumé"}}
        for index, passage in enumerate((text[:cut], text[cut - 100:]), start=1)
    ]

    answer, sources = answer_profile("jordan patel", None, passages)
    education, experience, skills = answer.split("\n\n")
    assert education.startswith("Jordan Patel’s résumé lists an integrated B.Tech")
    assert "at Northbridge University, with graduation expected in May 2027." in education
    assert "Software Engineering Intern role at Example Labs from May to July 2026." in experience
    assert "Jordan Patel built a dashboard to monitor simulated base stations." in experience
    assert skills == "Listed skills include Analytics, Scenario modeling, KPI monitoring, and root-cause analysis. [3]"
    assert "|" not in answer
    assert "Analytics | Scenario modeling" in sources[2]["excerpt"]


def test_fictional_workspace_evaluation(company):
    workspace, _, accounts, key = company
    assert seed_demo(workspace, workspace.authenticate(key)) == len(DEMO_DOCUMENTS)
    employees = {
        group: workspace.authenticate(accounts[group]["Authorization"].split()[1])
        for group in ("everyone", "it", "hr")
    }
    misses = []
    for title, group, question, _ in DEMO_DOCUMENTS:
        answer = workspace.answer(employees[group], question)
        if not any(citation["title"] == title for citation in answer["citations"]):
            misses.append(title)
        if group != "everyone":
            public_answer = workspace.answer(employees["everyone"], question)
            assert all(citation["title"] != title for citation in public_answer["citations"])
    assert len(misses) <= 5, misses
    assert all(workspace.answer(employees["everyone"], question)["abstained"]
               for question in UNANSWERABLE_QUESTIONS)


def test_feedback_is_opt_in_and_only_admins_can_review_it(company):
    _, client, accounts, _ = company
    response = client.post("/api/workspace/feedback", headers=accounts["everyone"],
                           json={"query": "Where is the handbook?", "reason": "missing"})
    assert response.status_code == 204
    assert client.get("/api/workspace/feedback", headers=accounts["everyone"]).status_code == 403
    rows = client.get("/api/workspace/feedback", headers=accounts["admin"]).json()
    assert rows[0]["question"] == "Where is the handbook?"
    path = f"/api/workspace/feedback/{rows[0]['id']}/resolve"
    assert client.post(path, headers=accounts["everyone"]).status_code == 403
    assert client.post(path, headers=accounts["admin"]).status_code == 204
    assert client.get("/api/workspace/feedback", headers=accounts["admin"]).json() == []
