"""Clone public GitHub repositories into an isolated local cache."""

from __future__ import annotations

import hashlib
import difflib
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse


class GitHubRepoError(ValueError):
    """A user-facing repository URL or Git operation error."""


def parse_github_url(value: str) -> dict[str, str | None]:
    parsed = urlparse(value.strip())
    try:
        port = parsed.port
    except ValueError as exc:
        raise GitHubRepoError("Enter a valid GitHub URL.") from exc
    if parsed.scheme != "https" or parsed.hostname not in {"github.com", "www.github.com"} or port not in {None, 443} or parsed.username or parsed.password:
        raise GitHubRepoError("Enter an HTTPS URL from github.com.")
    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        raise GitHubRepoError("Use a repository link such as https://github.com/owner/repository.")
    owner = parts[0]
    repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
    if not re.fullmatch(r"[A-Za-z0-9-]{1,39}", owner) or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", repo) or repo in {".", ".."}:
        raise GitHubRepoError("The owner or repository name in that link is invalid.")
    branch = parts[3] if len(parts) >= 4 and parts[2] == "tree" else None
    if branch and not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", branch):
        raise GitHubRepoError("Branch names with slashes are not supported in links yet. Use the repository URL instead.")
    return {"owner": owner, "repo": repo, "branch": branch,
            "url": f"https://github.com/{owner}/{repo}",
            "clone_url": f"https://github.com/{owner}/{repo}.git"}


def _git(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise GitHubRepoError("Git is not installed or is missing from PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitHubRepoError("GitHub operation timed out. Check your connection and try again.") from exc


def _git_output(args: list[str], cwd: Path) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20)
    except FileNotFoundError as exc:
        raise GitHubRepoError("Git is not installed or is missing from PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitHubRepoError("Local Git operation timed out.") from exc
    if result.returncode != 0:
        raise GitHubRepoError("Could not inspect the local repository with Git.")
    return result.stdout.strip()


def connect_github_repo(value: str) -> dict:
    """Clone/update a public repo, preserving any local agent edits in the cache."""
    info = parse_github_url(value)
    cache_root = Path(tempfile.gettempdir()) / "dual-weilding-agents" / "repositories"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{info['clone_url']}#{info['branch'] or ''}".encode()).hexdigest()[:12]
    target = cache_root / f"{info['owner']}-{info['repo']}-{cache_key}"
    action = "cloned"

    if (target / ".git").is_dir():
        origin = _git_output(["remote", "get-url", "origin"], target).removesuffix(".git")
        expected = str(info["clone_url"]).removesuffix(".git")
        if origin.casefold() != expected.casefold():
            raise GitHubRepoError("The cached checkout does not match that repository URL.")
        dirty = _git_output(["status", "--porcelain"], target)
        if dirty:
            action = "kept_local_changes"
        else:
            pull = subprocess.run(["git", "pull", "--ff-only"], cwd=target, capture_output=True, text=True, timeout=120)
            if pull.returncode != 0:
                action = "kept_existing_checkout"
            else:
                action = "updated"
    else:
        command = ["clone", "--depth", "1"]
        if info["branch"]:
            command.extend(["--branch", str(info["branch"])])
        command.extend([str(info["clone_url"]), str(target)])
        clone = _git(command)
        if clone.returncode != 0:
            if target.exists():
                import shutil
                shutil.rmtree(target, ignore_errors=True)
            detail = (clone.stderr or clone.stdout).strip().splitlines()
            message = detail[-1] if detail else "Git clone failed."
            if "authentication" in message.casefold() or "not found" in message.casefold():
                message = "Could not access that public repository. Check the link; private repositories are not supported yet."
            raise GitHubRepoError(message[:400])

    branch_name = _git_output(["branch", "--show-current"], target)
    commit = _git_output(["rev-parse", "--short", "HEAD"], target)
    changes = _git_output(["status", "--porcelain"], target)
    return {**info, "workspace": str(target), "branch_name": branch_name,
            "commit": commit, "dirty": bool(changes), "change_count": len(changes.splitlines()),
            "action": action}


def get_local_checkout_changes(workspace: str | Path) -> tuple[list[str], str]:
    """Return a reviewable patch for tracked edits and untracked text files."""
    root = Path(workspace).expanduser().resolve()
    status = _git_output(["status", "--short", "--untracked-files=all"], root)
    names = [line[3:].strip() for line in status.splitlines() if len(line) > 3]
    tracked = subprocess.run(["git", "diff", "--no-ext-diff", "HEAD", "--", "."], cwd=root,
                             capture_output=True, text=True, timeout=20)
    if tracked.returncode != 0:
        raise GitHubRepoError("Could not create a diff for the local checkout.")
    parts = [tracked.stdout] if tracked.stdout.strip() else []
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=root,
                               capture_output=True, text=True, timeout=20)
    if untracked.returncode != 0:
        raise GitHubRepoError("Could not list new files in the local checkout.")
    for raw_name in untracked.stdout.split("\0"):
        if not raw_name:
            continue
        relative = Path(raw_name)
        path = (root / relative).resolve()
        if root not in path.parents or path.name.lower().startswith(".env") or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
            continue
        try:
            if not path.is_file() or path.stat().st_size > 160_000:
                continue
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lines = content.splitlines()
        patch = "\n".join(difflib.unified_diff([], lines, fromfile="/dev/null", tofile=f"b/{relative.as_posix()}", lineterm=""))
        if patch:
            parts.append(patch)
    return names, "\n\n".join(parts)[:100_000]

