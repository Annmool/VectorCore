"""Provision workspace access and load the fictional pilot corpus."""

import argparse
from datetime import date

from app.workspace import GROUPS, WorkspaceError
from app.workspace_api import get_workspace
from app.workspace_directory import get_workspace_directory
from vectordb.evaluation.workspace_demo import DEMO_DOCUMENTS


def seed_demo(workspace, account):
    if workspace.list_documents(account):
        raise ValueError("Use a fresh workspace directory for the fictional demo corpus.")
    for title, group, _, text in DEMO_DOCUMENTS:
        job = workspace.queue(account, f"{title}.txt", text.encode("utf-8"), date.today(),
                              title=title, visibility=group)
        workspace.index_version(*job)
    docs = workspace.list_documents(account)
    failures = [doc["title"] for doc in docs if doc["status"] != "ready"]
    if failures:
        raise ValueError(f"Indexing failed for {', '.join(failures)}.")
    return len(docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", metavar="SLUG", help="Target a workspace created through the signup page.")
    commands = parser.add_subparsers(dest="command", required=True)
    issue = commands.add_parser("issue-key", help="Create an account or rotate its access key.")
    issue.add_argument("username")
    issue.add_argument("--group", choices=GROUPS, default="everyone")
    issue.add_argument("--admin", action="store_true")
    revoke = commands.add_parser("revoke", help="Revoke access for an account.")
    revoke.add_argument("username")
    commands.add_parser("seed-demo", help="Populate a fresh workspace with fictional policies.")
    args = parser.parse_args()
    try:
        workspace = get_workspace_directory().resolve(args.workspace)[1] if args.workspace else get_workspace()
        if args.command == "issue-key":
            print(workspace.issue_key(args.username, args.group, args.admin))
        elif args.command == "revoke":
            if not workspace.revoke(args.username):
                parser.error("Account unavailable.")
        else:
            # The importer uses a temporary credential and removes it on exit.
            from uuid import uuid4
            username = f"demo-import-{uuid4().hex}"
            key = workspace.issue_key(username, "everyone", admin=True)
            try:
                print(f"Published {seed_demo(workspace, workspace.authenticate(key))} fictional documents.")
            finally:
                workspace.revoke(username)
    except (ValueError, WorkspaceError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
