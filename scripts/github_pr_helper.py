#!/usr/bin/env python3
"""Maker/Checker GitHub PR helper and lingering-branch auditor (gh CLI + httpx REST fallback)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

import httpx

GITHUB_API_BASE = "https://api.github.com"
REMOTE_SLUG_RE = re.compile(r"github\.com[:/](?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?$")


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _has_gh_cli() -> bool:
    return shutil.which("gh") is not None


def _get_repo_slug() -> str:
    res = _run(["git", "remote", "get-url", "origin"])
    if res.returncode != 0:
        raise RuntimeError(f"git remote get-url origin failed: {res.stderr.strip()}")
    match = REMOTE_SLUG_RE.search(res.stdout.strip())
    if match is None:
        raise RuntimeError(
            f"Could not parse GitHub owner/repo from origin URL: {res.stdout.strip()!r}"
        )
    return match.group("slug")


def _current_branch() -> str:
    res = _run(["git", "branch", "--show-current"])
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("Could not determine current git branch.")
    return res.stdout.strip()


def _github_headers() -> dict[str, str]:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "BeliefAudit-PR-Helper",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _list_open_prs_rest() -> list[dict[str, Any]]:
    slug = _get_repo_slug()
    resp = httpx.get(
        f"{GITHUB_API_BASE}/repos/{slug}/pulls",
        params={"state": "open", "per_page": 50},
        headers=_github_headers(),
        timeout=20.0,
    )
    resp.raise_for_status()
    raw = resp.json()
    return [
        {
            "number": item["number"],
            "title": item["title"],
            "headRefName": item["head"]["ref"],
        }
        for item in raw
    ]


def audit_prs() -> int:
    """Verify zero open PRs and zero lingering remote feature branches."""
    _run(["git", "fetch", "--prune", "origin"])
    if _has_gh_cli():
        pr_res = _run(["gh", "pr", "list", "--state", "open", "--json", "number,title,headRefName"])
        if pr_res.returncode != 0:
            sys.stderr.write(f"gh pr list failed: {pr_res.stderr}\n")
            return 1
        open_prs = json.loads(pr_res.stdout or "[]")
    else:
        try:
            open_prs = _list_open_prs_rest()
        except Exception as exc:
            sys.stderr.write(f"GitHub REST PR list failed: {exc}\n")
            return 1

    br_res = _run(["git", "branch", "-r", "--format=%(refname:short)"])
    if br_res.returncode != 0:
        sys.stderr.write(f"git branch -r failed: {br_res.stderr}\n")
        return 1
    remote_branches = [
        line.strip()
        for line in (br_res.stdout or "").splitlines()
        if line.strip() and line.strip() not in {"origin/main", "origin/HEAD", "origin"}
    ]

    if open_prs:
        sys.stderr.write(f"Found open PRs: {open_prs}\n")
        return 1
    if remote_branches:
        sys.stderr.write(f"Found lingering remote feature branches: {remote_branches}\n")
        return 1

    print("Audit passed: Zero open pull requests, Zero lingering remote feature branches.")
    return 0


def create_pr(title: str, body: str, base: str = "main") -> int:
    """Create a GitHub PR via gh CLI or GitHub REST API."""
    if _has_gh_cli():
        res = _run(["gh", "pr", "create", "--base", base, "--title", title, "--body", body])
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        return res.returncode

    try:
        slug = _get_repo_slug()
        head = _current_branch()
        resp = httpx.post(
            f"{GITHUB_API_BASE}/repos/{slug}/pulls",
            headers=_github_headers(),
            json={"title": title, "body": body, "head": head, "base": base},
            timeout=20.0,
        )
        if resp.status_code >= 400:
            sys.stderr.write(f"GitHub PR create failed ({resp.status_code}): {resp.text}\n")
            return 1
        data = resp.json()
        print(f"Created PR #{data['number']}: {data['html_url']}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"GitHub PR create error: {exc}\n")
        return 1


def comment_pr(pr_number: int, body: str) -> int:
    """Post a Checker Review comment on a GitHub PR."""
    if _has_gh_cli():
        res = _run(["gh", "pr", "comment", str(pr_number), "--body", body])
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        return res.returncode

    try:
        slug = _get_repo_slug()
        resp = httpx.post(
            f"{GITHUB_API_BASE}/repos/{slug}/issues/{pr_number}/comments",
            headers=_github_headers(),
            json={"body": body},
            timeout=20.0,
        )
        if resp.status_code >= 400:
            sys.stderr.write(f"GitHub PR comment failed ({resp.status_code}): {resp.text}\n")
            return 1
        print(f"Posted review comment on PR #{pr_number}: {resp.json().get('html_url', '')}")
        return 0
    except Exception as exc:
        sys.stderr.write(f"GitHub PR comment error: {exc}\n")
        return 1


def merge_pr(pr_number: int, *, delete_branch: bool = True) -> int:
    """Squash-merge a GitHub PR via gh CLI or GitHub REST API."""
    if _has_gh_cli():
        cmd = ["gh", "pr", "merge", str(pr_number), "--squash"]
        if delete_branch:
            cmd.append("--delete-branch")
        res = _run(cmd)
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        return res.returncode

    try:
        slug = _get_repo_slug()
        headers = _github_headers()
        pr_info = httpx.get(
            f"{GITHUB_API_BASE}/repos/{slug}/pulls/{pr_number}",
            headers=headers,
            timeout=20.0,
        )
        pr_info.raise_for_status()
        head_ref = str(pr_info.json()["head"]["ref"])

        merge_resp = httpx.put(
            f"{GITHUB_API_BASE}/repos/{slug}/pulls/{pr_number}/merge",
            headers=headers,
            json={"merge_method": "squash"},
            timeout=20.0,
        )
        if merge_resp.status_code >= 400:
            sys.stderr.write(
                f"GitHub PR merge failed ({merge_resp.status_code}): {merge_resp.text}\n"
            )
            return 1
        print(f"Squash-merged PR #{pr_number}.")

        if delete_branch and head_ref and head_ref != "main":
            del_resp = httpx.delete(
                f"{GITHUB_API_BASE}/repos/{slug}/git/refs/heads/{head_ref}",
                headers=headers,
                timeout=20.0,
            )
            if del_resp.status_code not in {204, 422}:
                sys.stderr.write(
                    f"Warning: remote branch delete returned {del_resp.status_code}: {del_resp.text}\n"
                )
            else:
                print(f"Deleted remote branch {head_ref}.")
        return 0
    except Exception as exc:
        sys.stderr.write(f"GitHub PR merge error: {exc}\n")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="BeliefAudit Maker/Checker PR helper")
    parser.add_argument("--audit", action="store_true", help="Audit open PRs and remote branches")
    parser.add_argument("--create", action="store_true", help="Create a PR")
    parser.add_argument("--comment", action="store_true", help="Post a review comment on a PR")
    parser.add_argument("--merge", action="store_true", help="Squash-merge a PR")
    parser.add_argument("--pr", type=int, help="Pull request number for --merge or --comment")
    parser.add_argument("--title", default="", help="PR title for --create")
    parser.add_argument("--body", default="", help="PR/comment body")
    parser.add_argument("--body-file", default="", help="Path to file containing PR/comment body")
    parser.add_argument("--base", default="main", help="Base branch for --create")
    parser.add_argument(
        "--delete-branch", action="store_true", help="Delete remote branch on merge"
    )
    args = parser.parse_args()

    body = args.body
    if args.body_file:
        with open(args.body_file, encoding="utf-8") as fh:
            body = fh.read()

    if args.audit:
        return audit_prs()
    if args.create:
        if not args.title:
            sys.stderr.write("--title is required with --create\n")
            return 2
        return create_pr(args.title, body, base=args.base)
    if args.comment:
        if args.pr is None or not body:
            sys.stderr.write("--pr and --body/--body-file are required with --comment\n")
            return 2
        return comment_pr(args.pr, body)
    if args.merge:
        if args.pr is None:
            sys.stderr.write("--pr is required with --merge\n")
            return 2
        return merge_pr(args.pr, delete_branch=args.delete_branch)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
