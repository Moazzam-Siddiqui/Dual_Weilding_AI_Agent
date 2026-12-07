from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from duel_agent.agent import MODEL_DEFAULT, get_api_key, run_agent  # noqa: E402
from duel_agent.github import GitHubRepoError, commit_forge_changes, connect_github_repo, get_github_token, get_local_checkout_changes  # noqa: E402
from duel_agent.harness import run_harness  # noqa: E402

st.set_page_config(page_title="Dual Weilding | Code Agents", page_icon="DW", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
  :root { --ink:#172b43; --muted:#52667c; --line:#d5dfe9; --panel:#ffffff; --accent:#08745f; --blue:#2858a8; }
  .stApp {background:linear-gradient(180deg,#f8fafc 0%,#eef3f8 100%); color:var(--ink);}
  .block-container {max-width:1320px; padding:2.2rem clamp(1rem,3vw,2.5rem) 4rem;}
  [data-testid="stHeader"] {background:rgba(248,250,252,.92);}
  [data-testid="stToolbar"] {right:1rem;}
  .brand {display:flex; align-items:center; gap:11px; color:#344a62; font-size:.76rem; font-weight:700; letter-spacing:.19em; text-transform:uppercase;}
  .brand-mark {display:grid; place-items:center; width:30px; height:30px; border:1px solid #8eaaa7; border-radius:9px; color:var(--accent); font-size:.67rem; letter-spacing:0; background:#fff;}
  .hero {display:grid; grid-template-columns:1fr auto; align-items:end; gap:24px; padding:1.8rem 0 1.7rem;}
  .eyebrow {color:#08745f; font-size:.72rem; font-weight:750; letter-spacing:.16em; text-transform:uppercase; margin:0 0 .7rem;}
  .hero h1 {font-size:clamp(2.4rem,5vw,4.15rem); line-height:1.02; letter-spacing:-.055em; font-weight:700; margin:0; color:#14283f;}
  .hero p {color:#4d6279; font-size:1rem; line-height:1.65; max-width:640px; margin:.8rem 0 0;}
  .hero-tag {border:1px solid #c4d2df; background:#fff; border-radius:999px; padding:.55rem .85rem; color:#344a62; font-size:.75rem; white-space:nowrap; margin-bottom:.35rem;}
  div[data-testid="stVerticalBlockBorderWrapper"] {background:linear-gradient(145deg,#fff,#f9fbfd); border-color:#d7e1ea; border-radius:16px; box-shadow:0 12px 32px rgba(31,52,73,.07);}
  .section-label {color:#52667c; font-size:.72rem; letter-spacing:.13em; font-weight:750; text-transform:uppercase; margin:0 0 .85rem;}
  .repo-name {font-size:1.17rem; font-weight:700; color:#172b43; margin:0;}
  .repo-meta {font-size:.83rem; color:#52667c; margin:.28rem 0 0;}
  .agent-card {border:1px solid #d5dfe9; background:linear-gradient(145deg,#fff,#f4f8fb); border-radius:16px; padding:1.2rem 1.25rem 1rem; margin-bottom:1rem; min-height:118px; box-shadow:0 14px 36px rgba(31,52,73,.07);}
  .agent-kicker {color:#08745f; font-size:.7rem; font-weight:750; letter-spacing:.14em; text-transform:uppercase;}
  .agent-title {color:#172b43; font-size:1.25rem; font-weight:700; margin:.4rem 0 .3rem;}
  .agent-copy {color:#4d6279; font-size:.9rem; line-height:1.55; margin:0;}
  .stApp, .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"], .stApp label {color:#172b43;}
  .stApp [data-testid="stWidgetLabel"] p {color:#344a62 !important; font-weight:600;}
  .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {color:#52667c !important;}
  .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {background:#08745f; color:#fff; border:1px solid #08745f; font-weight:700; border-radius:9px; min-height:2.8rem;}
  .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {background:#065d4d; color:#fff; border-color:#065d4d;}
  .stButton > button, .stDownloadButton > button, .stLinkButton > a {background:#fff; color:#20374f; border:1px solid #b8c7d6; border-radius:9px; font-weight:600; transition:background .15s ease,border-color .15s ease,transform .15s ease;}
  .stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {background:#f1f6f9; color:#14283f; border-color:#08745f; transform:translateY(-1px);}
  .stButton > button:disabled {background:#e8edf2 !important; color:#617286 !important; border-color:#d3dce5 !important; opacity:1 !important;}
  .stTextInput input, .stTextArea textarea, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {background:#fff !important; color:#172b43 !important; border:1px solid #b8c7d6 !important; border-radius:9px; caret-color:#08745f;}
  .stTextInput input::placeholder, .stTextArea textarea::placeholder {color:#6a7b8e !important; opacity:1;}
  .stTextInput input:disabled, .stTextArea textarea:disabled {background:#edf1f5 !important; color:#52667c !important; opacity:1;}
  input[type="checkbox"], input[type="radio"] {accent-color:#08745f;}
  [data-baseweb="select"] > div {background:#fff !important; color:#172b43 !important; border-color:#b8c7d6 !important;}
  [role="listbox"], [role="option"] {background:#fff !important; color:#172b43 !important;}
  [data-testid="stMetric"] {background:linear-gradient(145deg,#fff,#f5f8fb); border:1px solid #d5dfe9; padding:.8rem 1rem; border-radius:12px;}
  [data-testid="stMetricLabel"] {color:#52667c !important;}
  [data-testid="stMetricValue"] {color:#172b43 !important; font-size:1.4rem;}
  .stTabs [data-baseweb="tab-list"] {gap:.45rem; border-bottom:1px solid #cbd7e2;}
  .stTabs [data-baseweb="tab"] {color:#52667c !important; border-radius:8px 8px 0 0; padding:.65rem 1rem;}
  .stTabs [data-baseweb="tab"][aria-selected="true"] {color:#075d4d !important; border-bottom:3px solid #08745f; font-weight:700;}
  [data-testid="stExpander"] {border:1px solid #d5dfe9; border-radius:11px; background:#fff;}
  [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {color:#20374f !important;}
  [data-testid="stCode"] {border:1px solid #d5dfe9; border-radius:10px; background:#f2f5f8;}
  [data-testid="stStatusWidget"] {background:#fff; border:1px solid #d5dfe9; border-radius:12px;}
  .stAlert {border-radius:10px;}
  div[data-testid="stMarkdownContainer"] p {line-height:1.55;}
  @media (max-width:760px) {.hero {grid-template-columns:1fr; align-items:start; padding:1.2rem 0;} .hero-tag {width:max-content; margin-top:.25rem;} .brand {letter-spacing:.1em;}}
  footer {visibility:hidden;}
</style>
<div class="brand"><span class="brand-mark">DW</span><span>Dual Weilding · Engineering Studio</span></div>
<div class="hero"><div><div class="eyebrow">AI-assisted software delivery</div><h1>Build with focus.<br>Ship with confidence.</h1><p>Connect a GitHub repository, hand off a coding task, and get a focused change with checks and a reviewable patch.</p></div><div class="hero-tag">Groq-powered · repo-aware · test-first</div></div>
""", unsafe_allow_html=True)

key_ready = bool(get_api_key())

with st.container(border=True):
    st.markdown('<p class="section-label">01 &nbsp; Connect a repository</p>', unsafe_allow_html=True)
    with st.form("connect_repository", clear_on_submit=False):
        c_url, c_button = st.columns([5, 1.2], vertical_alignment="bottom")
        with c_url:
            github_url = st.text_input("GitHub repository URL", key="github_url", placeholder="https://github.com/owner/repository", label_visibility="collapsed")
        with c_button:
            connect_clicked = st.form_submit_button("Connect repo", type="primary", use_container_width=True)
    st.caption("Public GitHub repositories are cloned into a local workspace. Forge offers a commit button after checks pass; pushing requires `GITHUB_TOKEN` and your click.")
    if connect_clicked:
        if not github_url.strip():
            st.error("Paste a GitHub repository link first.")
        else:
            try:
                with st.spinner("Connecting to GitHub and preparing the repository…"):
                    repo_info = connect_github_repo(github_url)
                st.session_state["github_repo"] = repo_info
                for key in ("builder_result", "debugger_result", "standalone_report"):
                    st.session_state.pop(key, None)
                message = {"cloned": "Repository cloned.", "updated": "Repository updated.", "kept_local_changes": "Existing local agent changes were preserved.", "kept_existing_checkout": "Could not fast-forward; kept the existing checkout."}.get(repo_info["action"], "Repository ready.")
                st.success(message)
            except GitHubRepoError as exc:
                st.error(str(exc))

repo = st.session_state.get("github_repo")
if repo:
    with st.container(border=True):
        repo_col, repo_action = st.columns([5, 1], vertical_alignment="center")
        with repo_col:
            st.markdown(f'<div class="repo-name">{repo["owner"]} / {repo["repo"]}</div><div class="repo-meta">{repo["branch_name"] or "default branch"} &nbsp;·&nbsp; {repo["commit"]} &nbsp;·&nbsp; {"local changes present" if repo["dirty"] else "working tree clean"}</div>', unsafe_allow_html=True)
        with repo_action:
            st.link_button("Open on GitHub", repo["url"], use_container_width=True)
    try:
        changed_paths, checkout_patch = get_local_checkout_changes(repo["workspace"])
        repo["dirty"] = bool(changed_paths)
        repo["change_count"] = len(changed_paths)
        if checkout_patch:
            with st.container(border=True):
                st.markdown(f'<p class="section-label">Local checkout · {len(changed_paths)} changed file(s)</p>', unsafe_allow_html=True)
                st.caption("Uncommitted edits stay in the local clone. Forge's commit button publishes only its verified file changes after you click it.")
                st.download_button("Download current patch", checkout_patch, file_name="github-repo-changes.patch", mime="text/x-diff", key="checkout_patch")
                with st.expander("Review local checkout diff"):
                    st.code(checkout_patch[:40000], language="diff")
    except GitHubRepoError as exc:
        st.caption(f"Could not inspect local changes: {exc}")
else:
    st.info("Connect a repository to enable the agents and harness.")

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Repository", f'{repo["owner"]}/{repo["repo"]}' if repo else "Not connected")
with m2:
    st.metric("Groq API", "Connected" if key_ready else "Add key to .env")
with m3:
    last_report = st.session_state.get("standalone_report")
    st.metric("Latest checks", ("PASS" if last_report["passed"] else "ISSUES") if last_report else "Not run")
if not key_ready:
    st.warning("Add `GROQ_API_KEYY` to the local `.env` file to run the coding agents. The repository harness works without an API key.")

st.markdown('<p class="section-label" style="margin-top:2rem">02 &nbsp; Choose a workflow</p>', unsafe_allow_html=True)
build_tab, debug_tab, checks_tab = st.tabs(["Build · Forge", "Debug · Sentinel", "Quality · Harness"])


def humanize_agent_event(event: str) -> str:
    if event.startswith("Workflow:"):
        return "Workflow: " + event[9:].strip()
    if event.startswith("Tool: list_files"):
        return "Mapping the repository structure"
    if event.startswith("Tool: read_file"):
        return "Opening a source file for inspection"
    if event.startswith("Tool: search_code"):
        return "Searching source for related code paths"
    if event.startswith("Tool: write_file"):
        return "Forge is preparing a code change"
    if event.startswith("Read "):
        return event
    if event.startswith("Wrote "):
        return "Changed " + event[6:]
    if event.startswith("Quick syntax scan") or event.startswith("Read-only syntax scan"):
        return "Checking source syntax and project structure"
    if event.startswith("Running full test suite"):
        return "Running the repository's configured tests"
    if event.startswith("Harness result:"):
        return event
    if event.startswith("GitHub commit:"):
        return event.removeprefix("GitHub commit: ").strip()
    if event.startswith("Feeding harness failures to Forge"):
        return "Sending failed checks to Forge for an automatic repair pass"
    if event.startswith("Preparing evidence-based audit summary"):
        return "Writing Sentinel's findings from collected evidence"
    if event.startswith("Preparing implementation summary"):
        return "Summarizing the implementation and verification"
    return event


def render_check_report(report: dict) -> None:
    checks = report.get("checks", [])
    counts = {status: sum(check.get("status") == status for check in checks) for status in ("passed", "failed", "skipped", "warning")}
    total_columns = st.columns(4)
    total_columns[0].metric("Checks", len(checks))
    total_columns[1].metric("Passed", counts["passed"])
    total_columns[2].metric("Failed", counts["failed"])
    total_columns[3].metric("Skipped", counts["skipped"] + counts["warning"])
    mode_label = report.get("mode", "read-only audit").replace("quick", "quick scan").replace("full", "full suite")
    st.caption(f"{mode_label.title()} · {report.get('root', '')}")
    ordered = sorted(checks, key=lambda check: {"failed": 0, "warning": 1, "skipped": 2, "passed": 3}.get(check.get("status"), 4))
    for check in ordered:
        with st.container(border=True):
            status_col, name_col, duration_col = st.columns([.8, 5, 1], vertical_alignment="center")
            status_col.markdown(f"**{check['status'].upper()}**")
            name_col.markdown(f"**{check['name']}**")
            duration_col.caption(f"{check.get('duration_seconds', 0):.2f}s")
            st.caption(check["summary"])
            if check.get("details"):
                with st.expander("View output"):
                    st.code(check["details"][-6000:], language="text")


def render_report(mode: str) -> None:
    result = st.session_state.get(f"{mode}_result")
    if not result:
        return
    st.divider()
    st.markdown("#### Sentinel findings" if mode == "debugger" else "#### Forge implementation")
    events = st.session_state.get(f"{mode}_events", [])
    workflow = next((event[9:].strip() for event in events if event.startswith("Workflow:")), "")
    if workflow:
        st.markdown("**Run workflow**")
        st.write(workflow)
    st.markdown(result["summary"] or "The agent completed its tool loop.")
    latest_report = result.get("iterations", [])[-1] if result.get("iterations") else {"checks": []}
    checks = latest_report.get("checks", [])
    passed_checks = sum(check.get("status") == "passed" for check in checks)
    skipped_checks = sum(check.get("status") in {"skipped", "warning"} for check in checks)
    if mode == "debugger":
        reviewed = {event.split(" lines ", 1)[0][5:] for event in st.session_state.get(f"{mode}_events", []) if event.startswith("Read ")}
        metrics = st.columns(3)
        metrics[0].metric("Files reviewed", len(reviewed))
        metrics[1].metric("Checks passed", passed_checks)
        metrics[2].metric("Checks skipped", skipped_checks)
    else:
        metrics = st.columns(3)
        metrics[0].metric("Files changed", len(result.get("changes", [])))
        metrics[1].metric("Checks passed", passed_checks)
        metrics[2].metric("Checks skipped", skipped_checks)
    if result.get("error"):
        st.warning(result["error"])
    elif mode == "debugger":
        st.info("Read-only audit complete. Sentinel did not modify repository files.")
    elif result["passed"]:
        skipped = sum(check["status"] == "skipped" for report in result["iterations"][-1:] for check in report["checks"])
        if skipped:
            st.warning(f"No harness failures. {skipped} check(s) were skipped; review their reasons below.")
        else:
            st.success("Harness checks passed.")
    else:
        st.error("Harness checks need attention. Review the output before using this change.")
    changes = result.get("changes", [])
    commit_result = result.get("commit_result")
    if commit_result:
        if commit_result.get("status") == "pushed":
            st.success(commit_result["message"])
            st.link_button("Open commit on GitHub", commit_result["url"])
        elif commit_result.get("status") == "local_only":
            st.warning(commit_result["message"])
        elif commit_result.get("status") == "skipped":
            st.info(commit_result["message"])
        else:
            st.error(commit_result.get("message", "The GitHub commit failed."))
    if changes:
        patch_text = "\n\n".join(change["diff"] for change in changes)
        st.download_button("Download patch", patch_text, file_name="agent-changes.patch", mime="text/x-diff", key=f"{mode}_download")
        with st.expander(f"Review changes · {len(changes)} files", expanded=True):
            for change in changes:
                st.markdown(f"**{change['path']}**")
                st.code(change["diff"], language="diff")
    report_title = "Sentinel's read-only verification" if mode == "debugger" else "Forge's harness verification"
    with st.expander(report_title, expanded=not result["passed"]):
        for pass_no, report in enumerate(result["iterations"], 1):
            pass_title = "Audit scan" if mode == "debugger" else f"Implementation pass {pass_no}"
            st.markdown(f"#### {pass_title} · {'PASS' if report['passed'] else 'CHECKS FAILED'}")
            render_check_report(report)
    with st.expander("Work trace", expanded=True):
        if events:
            for event in events:
                st.markdown(f"- {humanize_agent_event(event)}")
        else:
            st.caption("No tool activity recorded.")


def render_commit_action() -> None:
    """Keep the user-triggered commit action visible directly below Forge controls."""
    result = st.session_state.get("builder_result") or {}
    changes = result.get("changes", [])
    commit_result = result.get("commit_result") or {}
    already_committed = commit_result.get("status") in {"pushed", "local_only"}
    token_ready = bool(get_github_token())
    blocked_reason = result.get("commit_block_reason", "")
    blockers = []
    if not token_ready:
        blockers.append("Add GITHUB_TOKEN with repository Contents: write access")
    if blocked_reason:
        blockers.append(blocked_reason)
    if not changes:
        blockers.append("Run Forge to create changes")
    if result and (not result.get("passed") or result.get("error")):
        blockers.append("Forge must pass its checks")
    if changes and not result.get("commit_paths"):
        blockers.append("No verified Forge file paths are available")
    with st.container(border=True):
        st.markdown("**Commit changes**")
        clicked = st.button("Commit verified changes to GitHub", key="builder_commit", type="primary",
                            use_container_width=True, disabled=not repo or already_committed)
        if clicked:
            if blockers:
                result["commit_result"] = {"status": "skipped", "message": "Not committed. " + "; ".join(blockers) + "."}
            else:
                try:
                    with st.spinner("Creating commit and pushing to the connected branch…"):
                        commit_result = commit_forge_changes(
                            repo["workspace"], repo, result["commit_paths"],
                            result.get("commit_task", "Implement requested changes"), get_github_token(),
                        )
                    result["commit_result"] = commit_result
                    events = st.session_state.get("builder_events", [])
                    events.append("GitHub commit: " + commit_result["message"])
                    st.session_state["builder_events"] = events
                    if commit_result.get("commit"):
                        repo["commit"] = commit_result["commit"][:7]
                        repo["base_commit"] = commit_result["commit"]
                        dirty_paths, _ = get_local_checkout_changes(repo["workspace"])
                        repo["dirty"] = bool(dirty_paths)
                        repo["change_count"] = len(dirty_paths)
                        st.session_state["github_repo"] = repo
                except GitHubRepoError as exc:
                    result["commit_result"] = {"status": "failed", "message": str(exc)}
            st.session_state["builder_result"] = result

        if not repo:
            st.caption("Connect a repository first.")
        elif already_committed:
            st.caption("This change already has a local commit or has been pushed.")
        elif blockers:
            st.caption("Clicking will only show what is missing; it will not push until ready. " + "; ".join(blockers) + ".")


def render_agent(mode: str, kicker: str, title: str, description: str, placeholder: str) -> None:
    st.markdown(f'<div class="agent-card"><div class="agent-kicker">{kicker}</div><div class="agent-title">{title}</div><p class="agent-copy">{description}</p></div>', unsafe_allow_html=True)
    if mode == "debugger":
        with st.container(border=True):
            st.markdown("#### Sentinel prompt")
            st.caption("Describe the bug or behavior you want investigated. Sentinel returns a fix plan; Forge can apply it afterward.")
            task = st.text_area(
                "What should Sentinel investigate?", key="debugger_task", height=115,
                placeholder="Example: The API returns 500 when DATABASE_URL is missing. Find the root cause, give steps to reproduce it, recommend the smallest safe fix, and say which tests should verify it.",
                disabled=not repo,
            )
            st.caption("Sentinel is read-only. Its report includes evidence, reproduction steps, a recommended fix, and verification steps.")
    else:
        task = st.text_area("Build request", key="builder_task", height=115, placeholder=placeholder,
                            disabled=not repo, help="Forge edits code. Sentinel only reads the repository and reports prioritized findings.")
    with st.expander("Run controls"):
        col_model, col_passes = st.columns([3, 1])
        with col_model:
            model = st.text_input("Groq model", value=MODEL_DEFAULT, key=f"{mode}_model")
        if mode == "builder":
            with col_passes:
                iterations = st.slider("Repair passes", 1, 4, 3, key=f"{mode}_iterations")
        else:
            iterations = 1
            st.caption("Read-only: Sentinel cannot apply changes.")
    effective_task = task.strip() or "Perform a read-only bug and debug-readiness audit. For each confirmed bug, report priority, exact file and line evidence, root cause, impact, steps to reproduce, the smallest safe fix, and tests or commands to verify the fix. Separate workarounds from permanent fixes."
    disabled = not (repo and key_ready and (task.strip() or mode == "debugger"))
    action_label = "Run Forge" if mode == "builder" else "Run Sentinel audit"
    if st.button(action_label, key=f"{mode}_run", type="primary", use_container_width=True, disabled=disabled):
        events: list[str] = []
        try:
            previous_result = st.session_state.get("builder_result") if mode == "builder" else None
            previous_paths = {change.get("path") for change in (previous_result or {}).get("changes", []) if change.get("path")}
            previous_commit = (previous_result or {}).get("commit_result", {}).get("status")
            if previous_commit in {"pushed", "local_only"}:
                previous_paths.clear()
            dirty_before, _ = get_local_checkout_changes(repo["workspace"])
            unrelated_before = set(dirty_before) - previous_paths
            action = "Inspecting the repository" if mode == "builder" else "Reviewing code for bugs (read-only)"
            with st.status(f"{title}: {action}", expanded=True) as run_status:
                def report_event(event: str) -> None:
                    events.append(event)
                    run_status.write(humanize_agent_event(event))
                    run_status.update(label=f"{title}: {humanize_agent_event(event)}", state="running", expanded=True)

                try:
                    result = run_agent(mode, effective_task, repo["workspace"], model=model, max_iterations=iterations, on_event=report_event)
                except Exception:
                    run_status.update(label=f"{title} stopped with an error", state="error", expanded=True)
                    raise
                if mode == "builder":
                    result["commit_paths"] = sorted((previous_paths & set(dirty_before)) | {change["path"] for change in result.get("changes", [])})
                    result["commit_task"] = effective_task
                    if unrelated_before:
                        result["commit_block_reason"] = "The commit button is disabled because the checkout contained unrelated local edits before this run. Those edits were preserved."
                run_status.update(label=f"{title} finished", state="complete", expanded=False)
            st.session_state[f"{mode}_result"] = result
            st.session_state[f"{mode}_events"] = events
            dirty_paths, _ = get_local_checkout_changes(repo["workspace"])
            repo["dirty"] = bool(dirty_paths)
            repo["change_count"] = len(dirty_paths)
            st.session_state["github_repo"] = repo
        except Exception as exc:
            st.session_state[f"{mode}_events"] = events
            st.error(f"Agent stopped: {exc}")
    if not repo:
        st.caption("Connect a GitHub repository before starting this agent.")
    elif not key_ready:
        st.caption("Add your Groq key to `.env` to start this agent.")
    if mode == "builder":
        render_commit_action()
    render_report(mode)


with build_tab:
    render_agent("builder", "Agent 01 · Writes code", "Forge", "Implements the feature or fix you ask for. Forge is the only agent that can change repository files, then it checks the result.", "Example: Add CSV export to the monthly report. Handle empty data and include tests.")
with debug_tab:
    render_agent("debugger", "Agent 02 · Read-only review", "Sentinel", "Finds and prioritizes bugs, explains the evidence and impact, and tells you exactly what to reproduce, debug, fix, or test next. Sentinel never edits files.", "Optional: focus on a specific module, error, or risk. Leave blank for a repository-wide bug audit.")
with checks_tab:
    st.markdown('<div class="agent-card"><div class="agent-kicker">Quality gate · local checks</div><div class="agent-title">Production Harness</div><p class="agent-copy">Run the checks discoverable from this repository and inspect exact failures before shipping.</p></div>', unsafe_allow_html=True)
    check_level = st.radio("Check level", ["Quick scan", "Full suite"], horizontal=True, key="check_level",
                           help="Quick scan checks source syntax and skips project tests. Full suite runs all discovered tests.")
    run_full_suite = check_level == "Full suite"
    if run_full_suite:
        st.caption("Full suite runs available automated test commands. If the repository has no real tests configured, the report will say so.")
    else:
        st.caption("Quick scan checks source syntax and configuration without running automated tests.")
    button_text = "Run full suite" if run_full_suite else "Run quick scan"
    if st.button(button_text, type="primary", use_container_width=True, disabled=not repo):
        try:
            with st.spinner("Running discovered checks…"):
                report = run_harness(repo["workspace"], full=run_full_suite)
            st.session_state["standalone_report"] = report.to_dict()
            st.rerun()
        except Exception as exc:
            st.error(f"Harness stopped: {exc}")
    if not repo:
        st.caption("Connect a GitHub repository to run its checks.")
    report = st.session_state.get("standalone_report")
    if report:
        st.divider()
        mode_label = "Full suite" if report.get("mode") == "full" else "Quick scan"
        if report["passed"]:
            skipped = sum(check["status"] == "skipped" for check in report["checks"])
            if skipped:
                st.warning(f"{mode_label}: no check failures. {skipped} check(s) were skipped; see the report for why.")
            else:
                st.success(f"{mode_label}: all discovered checks passed.")
        else:
            st.error("Some checks failed. Review the details below.")
        render_check_report(report)
        report_text = report["root"] + "\n\n" + "\n".join(f"{check['status'].upper()} {check['name']}: {check['summary']}\n{check.get('details', '')}" for check in report["checks"])
        st.download_button("Download report", report_text, file_name="harness-report.txt", key="download_harness_report")

st.markdown("<div style='height:2rem'></div><p style='color:#52667c;font-size:.76rem'>Changes stay in the local checkout until you click Forge's GitHub commit button.</p>", unsafe_allow_html=True)
