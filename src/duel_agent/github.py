"""Clone public GitHub repositories into an isolated local cache."""

from __future__ import annotations

import hashlib
import difflib
import base64
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse


class GitHubRepoError(ValueError):
    """A user-facing repository URL or Git operation error."""


SENSITIVE_COMMIT_NAMES = {
    ".npmrc", ".pypirc", ".netrc", ".dockerconfigjson", "credentials", "credentials.json",
    "secrets.json", "id_rsa", "id_ed25519", "terraform.tfstate", "terraform.tfstate.backup",
}
SENSITIVE_COMMIT_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"}


def get_github_token() -> str | None:
    """Return the optional GitHub write token without exposing it to the UI."""
    return os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")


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


def connect_github_repo(value: str, *, cache_root: Path | None = None) -> dict:
    """Clone/update a public repo, preserving any local agent edits in the cache."""
    info = parse_github_url(value)
    cache_root = cache_root or Path(tempfile.gettempdir()) / "dual-weilding-agents" / "repositories"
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
    base_commit = _git_output(["rev-parse", "HEAD"], target)
    changes = _git_output(["status", "--porcelain"], target)
    return {**info, "workspace": str(target), "branch_name": branch_name,
            "commit": commit, "base_commit": base_commit, "dirty": bool(changes), "change_count": len(changes.splitlines()),
            "action": action}


def _run_git_with_token(args: list[str], root: Path, token: str, *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """Pass GitHub HTTPS credentials through process environment, never the remote URL or disk."""
    auth = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    env = os.environ.copy()
    env.update({
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_LITERAL_PATHSPECS": "1",
    })
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except FileNotFoundError as exc:
        raise GitHubRepoError("Git is not installed or is missing from PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitHubRepoError("The GitHub commit operation timed out. Any local commit is preserved.") from exc
    except OSError as exc:
        raise GitHubRepoError(f"Could not start the GitHub push: {exc}") from exc


def _run_local_git(args: list[str], root: Path, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_LITERAL_PATHSPECS"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except FileNotFoundError as exc:
        raise GitHubRepoError("Git is not installed or is missing from PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitHubRepoError("A local Git commit operation timed out; inspect the checkout before retrying.") from exc
    except OSError as exc:
        raise GitHubRepoError(f"Could not start the local Git commit: {exc}") from exc


def commit_forge_changes(workspace: str | Path, repo_info: dict, paths: list[str], task: str,
                         token: str | None = None) -> dict:
    """Commit only Forge-touched files, then push one non-forced update to the connected branch."""
    token = token or get_github_token()
    if not token:
        raise GitHubRepoError("Set GITHUB_TOKEN with repository Contents: write permission to enable manual pushes.")
    root = Path(workspace).expanduser().resolve()
    if not root.is_dir():
        raise GitHubRepoError("The connected repository workspace is no longer available.")
    expected_remote = str(repo_info.get("clone_url") or "")
    origin = _git_output(["remote", "get-url", "origin"], root)
    if origin.removesuffix(".git").casefold() != expected_remote.removesuffix(".git").casefold():
        raise GitHubRepoError("The checkout remote does not match the connected GitHub repository.")

    branch = str(repo_info.get("branch_name") or _git_output(["branch", "--show-current"], root))
    if _git_output(["branch", "--show-current"], root) != branch:
        raise GitHubRepoError("The checkout branch changed during the Forge run; no commit was made.")
    ref_check = _run_local_git(["check-ref-format", f"refs/heads/{branch}"], root, timeout=10)
    if ref_check.returncode != 0:
        raise GitHubRepoError("The connected branch name is not valid for a Git commit.")

    if repo_info.get("base_commit") and _git_output(["rev-parse", "HEAD"], root) != repo_info["base_commit"]:
        raise GitHubRepoError("The branch moved since the repository was connected. Reconnect and review the checkout.")
    safe_paths: list[str] = []
    for raw_path in paths:
        normalized = str(raw_path).replace("\\", "/")
        parts = normalized.split("/")
        if not normalized or normalized.startswith("/") or any(part in {"", ".", ".."} for part in parts):
            raise GitHubRepoError("A changed path is not a safe repository-relative file path.")
        if any(part.lower() in {".git", ".venv", "venv", "node_modules", "dist", "build", "target"} for part in parts):
            raise GitHubRepoError("Generated or version-control files cannot be included in a Forge commit.")
        name = parts[-1].lower()
        if ((name.startswith(".env") and name != ".env.example") or name in SENSITIVE_COMMIT_NAMES or name.startswith(("secrets.", "credentials."))
                or Path(name).suffix in SENSITIVE_COMMIT_SUFFIXES):
            raise GitHubRepoError("Credential and key files cannot be committed by Forge.")
        candidate = root
        for part in parts:
            candidate = candidate / part
            if candidate.is_symlink():
                raise GitHubRepoError("Symlink paths cannot be included in a Forge commit.")
        path = candidate.resolve()
        if root not in path.parents or not path.is_file():
            raise GitHubRepoError(f"Changed file is missing or outside the checkout: {normalized}")
        safe_paths.append("/".join(parts))
    safe_paths = sorted(set(safe_paths))
    if not safe_paths:
        raise GitHubRepoError("Forge did not produce any files to commit.")

    existing_staged = _git_output(["diff", "--cached", "--name-only"], root)
    if existing_staged.strip():
        raise GitHubRepoError("The checkout already has staged changes; commit stopped to preserve them.")
    add = _run_local_git(["add", "--", *safe_paths], root)
    if add.returncode != 0:
        _run_local_git(["reset", "-q", "HEAD", "--", *safe_paths], root, timeout=20)
        detail = (add.stderr or add.stdout).strip().replace(token, "[redacted]")
        raise GitHubRepoError(f"Could not stage Forge's files: {detail[-500:]}")
    staged_result = _run_local_git(["diff", "--cached", "--name-only", "-z"], root, timeout=20)
    if staged_result.returncode != 0:
        _run_local_git(["reset", "-q", "HEAD", "--", *safe_paths], root, timeout=20)
        raise GitHubRepoError("Could not verify which files were staged for the commit.")
    staged_paths = {path for path in staged_result.stdout.split("\0") if path}
    if staged_paths != set(safe_paths):
        _run_local_git(["reset", "-q", "HEAD", "--", *safe_paths], root, timeout=20)
        raise GitHubRepoError("The staged files did not match Forge's change list; no commit was made.")

    title = " ".join("".join(char for char in task if char.isprintable()).split())[:64]
    message = f"Forge: {title or 'Implement requested changes'}"
    head_before = _git_output(["rev-parse", "HEAD"], root)
    try:
        commit = _run_local_git(["-c", "user.name=Penthara Forge", "-c", "user.email=forge@users.noreply.github.com",
                                 "commit", "-m", message], root, timeout=120)
    except GitHubRepoError:
        if _git_output(["rev-parse", "HEAD"], root) == head_before:
            _run_local_git(["reset", "-q", "HEAD", "--", *safe_paths], root, timeout=20)
            raise
        commit = None
    if commit is not None and commit.returncode != 0:
        _run_local_git(["reset", "-q", "HEAD", "--", *safe_paths], root, timeout=20)
        detail = (commit.stderr or commit.stdout).strip()
        raise GitHubRepoError(f"Git could not create the Forge commit: {detail[-500:] or 'commit failed'}")

    commit_sha = _git_output(["rev-parse", "HEAD"], root)
    push_args = ["push", "--porcelain", "origin", f"HEAD:refs/heads/{branch}"]
    try:
        with tempfile.TemporaryDirectory(prefix="penthara-git-hooks-") as hooks_dir:
            push = _run_git_with_token(["-c", f"core.hooksPath={Path(hooks_dir).as_posix()}", *push_args], root, token, timeout=120)
        push_error = "" if push.returncode == 0 else (push.stderr or push.stdout).strip().replace(token, "[redacted]")[-500:]
    except GitHubRepoError as exc:
        push_error = str(exc)
    if push_error:
        return {"status": "local_only", "commit": commit_sha,
                "message": f"Local commit {commit_sha[:10]} was created, but GitHub did not accept the push. It remains in this checkout. {push_error}"}
    owner, repository = str(repo_info.get("owner", "")), str(repo_info.get("repo", ""))
    return {"status": "pushed", "commit": commit_sha,
            "url": f"https://github.com/{owner}/{repository}/commit/{commit_sha}",
            "branch": branch, "message": f"Commit {commit_sha[:10]} pushed to {branch}."}


def checkout_paths(workspace: str | Path) -> list[str]:
    """Preserve the leading space in Git's two-column status and literal path characters."""
    result = _run_local_git(["status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all"], Path(workspace))
    if result.returncode:
        raise GitHubRepoError("Git could not read the working tree.")
    return sorted(record[3:] for record in result.stdout.split("\0") if record)


def checkout_signature(workspace: str | Path, paths: list[str]) -> str:
    """Bind review to the exact file contents, including untracked files."""
    root = Path(workspace).resolve()
    digest = hashlib.sha256()
    for name in sorted(paths):
        path = root / name
        if path.is_symlink() or path.resolve() != path or root not in path.parents or not path.is_file():
            raise GitHubRepoError("A changed file was moved or deleted. Review the checkout before committing.")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def get_local_checkout_changes(workspace: str | Path) -> tuple[list[str], str]:
    """Return a reviewable patch for tracked edits and untracked text files."""
    root = Path(workspace).expanduser().resolve()
    names = checkout_paths(root)
    if not names:
        return [], ""
    tracked = _run_local_git(["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", "."], root, timeout=20)
    if tracked.returncode != 0:
        raise GitHubRepoError("Could not create a diff for the local checkout.")
    parts = [tracked.stdout] if tracked.stdout.strip() else []
    untracked = _run_local_git(["ls-files", "--others", "--exclude-standard", "-z"], root, timeout=20)
    if untracked.returncode != 0:
        raise GitHubRepoError("Could not list new files in the local checkout.")
    for raw_name in untracked.stdout.split("\0"):
        if not raw_name:
            continue
        relative = Path(raw_name)
        path = (root / relative).resolve()
        name = path.name.lower()
        if (root not in path.parents or path != root / relative or name in SENSITIVE_COMMIT_NAMES
                or (name.startswith(".env") and name != ".env.example")
                or name.startswith(("secrets.", "credentials.")) or path.suffix.lower() in SENSITIVE_COMMIT_SUFFIXES):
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
    return names, "\n\n".join(parts)

