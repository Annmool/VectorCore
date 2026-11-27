"""HTTP endpoints for the company workspace."""

from datetime import date
from functools import lru_cache
import ntpath
import os
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.workspace import Account, MAX_FILE_BYTES, Workspace, WorkspaceError
from app.workspace_directory import WorkspaceDirectory, get_workspace_directory, public_signup, workspaces_only


router = APIRouter(prefix="/api/workspace", tags=["workspace"])
bearer = HTTPBearer(auto_error=False)
DirectoryDependency = Annotated[WorkspaceDirectory, Depends(get_workspace_directory)]
WorkspaceHeader = Annotated[str | None, Header(alias="X-VectorCore-Workspace", max_length=40)]


@lru_cache(maxsize=1)
def get_workspace():
    return Workspace(
        os.environ.get("VECTORCORE_WORKSPACE_DIR", "./data/workspace"),
        revision=os.environ.get("VECTORCORE_EMBEDDING_REVISION"),
    )


async def workspace_error(request: Request, exc: WorkspaceError):
    return JSONResponse(
        {"detail": str(exc)}, status_code=exc.status,
        headers={"WWW-Authenticate": "Bearer"} if exc.status == 401 else None,
    )


def selected_workspace(
    legacy: Annotated[Workspace, Depends(get_workspace)], directory: DirectoryDependency,
    slug: WorkspaceHeader = None,
):
    if slug is None:
        return os.environ.get("VECTORCORE_WORKSPACE_NAME", "Company knowledge"), legacy
    return directory.resolve(slug)


def active_workspace(selection: Annotated[tuple, Depends(selected_workspace)]):
    return selection[1]


WorkspaceDependency = Annotated[Workspace, Depends(active_workspace)]


def account(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    workspace: WorkspaceDependency,
):
    if credentials is None or len(credentials.credentials) > 128:
        raise WorkspaceError(401, "Enter a valid workspace access key.")
    return workspace.authenticate(credentials.credentials)


def administrator(user: Annotated[Account, Depends(account)]):
    if not user.admin:
        raise WorkspaceError(403, "Only document administrators can publish.")
    return user


SignedIn = Annotated[Account, Depends(account)]
Administrator = Annotated[Account, Depends(administrator)]


@router.get("/onboarding")
def onboarding():
    return {"signup_enabled": public_signup(), "workspaces_only": workspaces_only()}


class NewWorkspace(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    slug: str = Field(min_length=3, max_length=40)
    owner: str = Field(min_length=1, max_length=80)


@router.post("/provision", status_code=201)
def provision(workspace: NewWorkspace, directory: DirectoryDependency):
    if not public_signup():
        raise WorkspaceError(403, "Workspace creation is disabled on this host.")
    key = directory.create(workspace.slug, workspace.name, workspace.owner)
    return {"slug": workspace.slug, "access_key": key}


class InviteMember(BaseModel):
    username: str = Field(min_length=1, max_length=80, pattern=r"^[\w.@-]+$")
    group: Literal["everyone", "it", "hr"]


class RedeemInvitation(BaseModel):
    invitation: str = Field(min_length=20, max_length=128)


@router.post("/invitations", status_code=201)
def invite_member(invite: InviteMember, user: Administrator, workspace: WorkspaceDependency,
                  slug: WorkspaceHeader = None):
    if slug is None:
        raise WorkspaceError(404, "Workspace unavailable.")
    return {"invitation": workspace.invite(user, invite.username, invite.group)}


@router.post("/join", status_code=201)
def join_workspace(invite: RedeemInvitation, workspace: WorkspaceDependency,
                   slug: WorkspaceHeader = None):
    if slug is None:
        raise WorkspaceError(404, "Workspace unavailable.")
    return {"access_key": workspace.join(invite.invitation)}


@router.get("/members")
def list_members(user: Administrator, workspace: WorkspaceDependency):
    return workspace.members(user)


@router.delete("/members/{username}", status_code=204)
def remove_member(username: str, user: Administrator, workspace: WorkspaceDependency):
    workspace.remove_member(user, username)


@router.get("/me")
def me(user: SignedIn, selection: Annotated[tuple, Depends(selected_workspace)]):
    return {
        "username": user.username,
        "group": user.group,
        "admin": user.admin,
        "workspace_name": selection[0],
    }


@router.get("/documents")
def list_documents(user: SignedIn, workspace: WorkspaceDependency):
    return workspace.list_documents(user)


@router.post("/documents", status_code=202)
async def upload_document(
    user: Administrator, workspace: WorkspaceDependency,
    file: Annotated[UploadFile, File()],
    effective_date: Annotated[date, Form()],
    title: Annotated[str, Form(max_length=160)] = "",
    visibility: Annotated[Literal["everyone", "it", "hr"], Form()] = "everyone",
):
    return await queue_upload(workspace, user, file, effective_date, title=title, visibility=visibility)


@router.post("/documents/{document_id}/versions", status_code=202)
async def replace_document(
    document_id: str, user: Administrator, workspace: WorkspaceDependency,
    file: Annotated[UploadFile, File()], effective_date: Annotated[date, Form()],
):
    return await queue_upload(workspace, user, file, effective_date, document_id=document_id)


async def queue_upload(workspace, user, file, effective_date, **options):
    filename = ntpath.basename(file.filename or "").strip()
    if not filename or len(filename) > 200 or any(ord(char) < 32 for char in filename):
        raise WorkspaceError(422, "Choose a file with a valid name.")
    original = await file.read(MAX_FILE_BYTES + 1)
    document_id, number = await run_in_threadpool(
        workspace.queue, user, filename, original, effective_date, **options
    )
    workspace.submit(document_id, number)
    return {"id": document_id, "version": number, "status": "queued"}


@router.delete("/documents/{document_id}", status_code=204)
def retire_document(document_id: str, user: Administrator, workspace: WorkspaceDependency):
    workspace.retire(user, document_id)


class Visibility(BaseModel):
    group: Literal["everyone", "it", "hr"]


@router.patch("/documents/{document_id}/visibility", status_code=204)
def change_visibility(document_id: str, visibility: Visibility, user: Administrator,
                      workspace: WorkspaceDependency):
    workspace.change_visibility(user, document_id, visibility.group)


@router.get("/documents/{document_id}/versions/{number}/file")
def download_document(document_id: str, number: int, user: SignedIn, workspace: WorkspaceDependency):
    source = workspace.source(user, document_id, number)
    return Response(
        source["original"], media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(source['filename'], safe='')}",
            "X-Content-Type-Options": "nosniff",
        },
    )


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=1500)


@router.post("/ask")
def ask(question: Question, user: SignedIn, workspace: WorkspaceDependency):
    query = question.query.strip()
    if not query:
        raise WorkspaceError(422, "Enter a question.")
    return workspace.answer(user, query)


class Feedback(Question):
    reason: Literal["missing", "outdated"]


@router.post("/feedback", status_code=204)
def report_feedback(feedback: Feedback, user: SignedIn, workspace: WorkspaceDependency):
    question = feedback.query.strip()
    if not question:
        raise WorkspaceError(422, "Enter a question.")
    workspace.report_feedback(user, question, feedback.reason)


@router.get("/feedback")
def pending_feedback(user: Administrator, workspace: WorkspaceDependency):
    return workspace.pending_feedback(user)


@router.post("/feedback/{feedback_id}/resolve", status_code=204)
def resolve_feedback(feedback_id: str, user: Administrator, workspace: WorkspaceDependency):
    workspace.resolve_feedback(user, feedback_id)
