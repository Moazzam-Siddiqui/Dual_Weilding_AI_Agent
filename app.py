"""Streamlit workbench for building, investigating and verifying GitHub changes."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from duel_agent.agent import FALLBACK_MODEL, MODEL_DEFAULT, get_api_key, run_agent, task_budget
from duel_agent.budget import DEFAULT_DEPTH, RESEARCH
from duel_agent.evaluation import evaluate_answer
from duel_agent.rate_limits import MAX_WAIT_SECONDS, duration
from duel_agent.github import (
    GitHubRepoError, checkout_paths, checkout_signature, commit_forge_changes,
    connect_github_repo, get_github_token, get_local_checkout_changes,
)
from duel_agent.harness import run_harness
from duel_agent.prompts import (
    AUDIT_TASK, PRESETS, audit_request, case_request, failure_context, finding_drafts, repair_request, write_scope,
)

st.set_page_config(page_title="Dual Weilding · Code workbench", page_icon="⚡", layout="wide")
state = st.session_state
st.markdown(f"<style>{(ROOT / '.streamlit/workbench.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

VIEWS = {
    "Forge": ("build", "Implementation", "Build a change", "Describe the result you want. Forge edits the checkout, runs checks and prepares a patch for review.",
              '<path d="M80 47 35 85l45 38m70-76 45 38-45 38M131 28 99 142"/>'),
    "Sentinel": ("audit", "Read-only audit", "Investigate a bug", "Trace a symptom to the code, get steps to reproduce it and prepare a fix request for Forge.",
                 '<circle cx="100" cy="72" r="45"/><path d="m134 106 38 38M80 72h40M100 52v40"/>'),
    "Harness": ("checks", "Quality checks", "Check the repository", "Inspect source and configuration or run the available project tests. Send any failures to either agent.",
                '<path d="m54 52 11 11 20-24m-31 70 11 11 20-24M105 53h70m-70 56h70"/>'),
}


def badge(label: str, ready: bool) -> str:
    return f'<span class="dw-status {"on" if ready else ""}">{label}</span>'


def banner(view: str) -> None:
    style, label, title, copy, glyph = VIEWS[view]
    st.markdown(f"""<div class="dw-hero {style}">
      <div class="dw-label">{view} &nbsp; / &nbsp; {label}</div>
      <div class="dw-title" role="heading" aria-level="1">{title}</div><div class="dw-body">{copy}</div>
      <svg viewBox="0 0 230 170" fill="none" stroke="currentColor" aria-hidden="true">
        <g opacity=".14"><circle cx="115" cy="85" r="81"/><circle cx="115" cy="85" r="101"/>
        <path d="M0 85h230M115 0v170" stroke-dasharray="4 5"/></g>
        <g stroke-width="9" stroke-linecap="round" stroke-linejoin="round">{glyph}</g>
      </svg></div>""", unsafe_allow_html=True)


def open_draft(view: str, prompt: str) -> None:
    # Streamlit callbacks run before the next widget render. Only the Run button starts work.
    key = "builder_task" if view == "Forge" else "debugger_task"
    if state.get(key) and state[key] != prompt:
        state[key + "_undo"] = state[key]
    state[key] = prompt
    state.workflow = view


def request_run(mode: str) -> None:
    # Streamlit executes callbacks before rendering the repository selector.
    state.requested_run = mode


def preview_budget(mode: str, task: str):
    model = state.get(mode + "_model", MODEL_DEFAULT).strip()
    return task_budget(mode, task.strip(), model, state.get("groq_limits"))


def agent_blocker(mode: str) -> str:
    if not groq_ready:
        return "Set GROQ_API_KEYY in .env or the service environment to run agents. Harness works without it."
    if not state.get(mode + "_model", MODEL_DEFAULT).strip():
        return "Enter a Groq model under Run settings."
    if mode == "builder" and not state.get("builder_task", "").strip():
        return "Describe a change above or select a preset to run Forge."
    deadlines = state.get("groq_cooldowns", {})
    selected = state.get(mode + "_model", MODEL_DEFAULT).strip()
    wait = min(deadlines.get(selected, 0), deadlines.get(FALLBACK_MODEL, 0)) - time.monotonic()
    if wait > MAX_WAIT_SECONDS:
        return (f"Groq needs about {duration(wait)} before another request. Your draft and last result are saved. "
                "You can run Harness while you wait.")
    return preview_budget(mode, state.get(mode + "_task", "")).warning


def connect(requested_run: str | None) -> dict | None:
    repo = state.get("github_repo")
    with st.container(border=True):
        col, action = st.columns([4, 1], vertical_alignment="bottom")
        url = col.text_input("GitHub repository", key="github_url", placeholder="https://github.com/owner/repository").strip()
        clicked = action.button("Connect repo", key="connect_repo", use_container_width=True)
    current = repo and url == state.get("connected_url") and Path(repo["workspace"]).is_dir()
    if clicked or (requested_run and not current):
        try:
            if not url:
                raise GitHubRepoError("Paste a GitHub repository link above, then click Run.")
            cache = None
            if os.getenv("RENDER"):
                if "checkout_cache" not in state:
                    state.checkout_cache = tempfile.TemporaryDirectory(prefix="forge-session-")
                cache = Path(state.checkout_cache.name)
            with st.spinner("Preparing checkout…"):
                connected = connect_github_repo(url, cache_root=cache)
            same = repo and repo["workspace"] == connected["workspace"] and repo["base_commit"] == connected["base_commit"]
            if not same and repo:
                for key in ("builder_result", "debugger_result", "standalone_report", "builder_task", "debugger_task",
                            "builder_task_undo", "debugger_task_undo", "latest_report", "commit_title"):
                    if key != f"{requested_run}_task":
                        state.pop(key, None)
            state.github_repo = repo = connected
            state.connected_url = url
            if repo["action"] == "kept_existing_checkout":
                st.warning("Git could not fast-forward this checkout. Review the branch before editing.")
        except (GitHubRepoError, OSError) as exc:
            st.error(str(exc))
            return None
    elif not current:
        st.caption("Run connects the GitHub link above automatically. Use Connect repo to preview the checkout first.")
        return None
    if repo:
        col, link = st.columns([4, 1], vertical_alignment="center")
        col.markdown(f"**{repo['owner']} / {repo['repo']}** &nbsp; · &nbsp; `{repo['branch_name']}` &nbsp; · &nbsp; `{repo['commit']}`")
        link.link_button("View on GitHub ↗", repo["url"], use_container_width=True)
        with st.expander("Checkout details" + (" · Local changes" if repo["dirty"] else " · Clean")):
            st.caption("Forge edits files in this folder. Download pending work before leaving a hosted session.")
            st.code(repo["workspace"], language="text")
            if repo["dirty"] and st.checkbox("Load current checkout diff", key="load_checkout_diff"):
                try:
                    _, patch = get_local_checkout_changes(repo["workspace"])
                    if patch:
                        st.download_button("Download checkout patch", patch, "checkout.patch", key="checkout_download")
                        st.code(patch[:40000], language="diff")
                except GitHubRepoError as exc:
                    st.warning(str(exc))
    return repo


def refresh_checkout() -> list[str]:
    paths = checkout_paths(repo["workspace"])
    repo.update(dirty=bool(paths), change_count=len(paths))
    return paths


def pending_paths(previous: dict) -> set[str]:
    if previous.get("commit_result", {}).get("status") in {"pushed", "local_only"}:
        return set()
    return set(previous.get("commit_paths", []))


def save_review(result: dict, previous: dict, before: list[str], after: list[str]) -> None:
    """Keep all uncommitted Forge edits visible across repairs, including a no-op retry."""
    known = pending_paths(previous)
    touched = {change["path"] for change in result["changes"]}
    paths = sorted((known | touched) & set(after))
    result["commit_paths"] = paths
    if set(before) - known or set(after) - set(paths) or (previous.get("blocked") and before):
        result["blocked"] = "This checkout includes unrelated edits. Save them separately and reconnect a clean checkout."
    elif paths:
        _, result["patch"] = get_local_checkout_changes(repo["workspace"])
        result["signature"] = checkout_signature(repo["workspace"], paths)
        if not result["patch"]:
            result["blocked"] = "Git could not prepare a reviewable text patch."


def ensure_current(result: dict) -> None:
    paths = result["commit_paths"]
    root = repo["workspace"]
    if checkout_paths(root) != paths or checkout_signature(root, paths) != result.get("signature"):
        raise GitHubRepoError("Files changed since the last review. Run Forge again on a clean checkout.")


def recheck(result: dict) -> None:
    """Re-run the original level of verification without spending a model request."""
    ensure_current(result)
    full = result["iterations"][-1]["mode"] == "full"
    with st.spinner("Checking the pending changes…"):
        report = run_harness(repo["workspace"], full=full).to_dict()
    ensure_current(result)
    result["recheck"] = report
    result["passed"] = report["passed"] and not result["error"]
    if not result["error"]:
        result["evaluation"] = evaluate_answer("builder", result, write_scope(result["task"]))
        result["passed"] &= result["evaluation"]["status"] != "blocked"
    result["events"].append("Manual verification · " + checks_summary(report))
    state.latest_report = report
    st.rerun()


def commit_panel() -> None:
    result = state.get("builder_result", {}) if repo else {}
    paths = result.get("commit_paths", [])
    published = result.get("commit_result", {})
    finished = published.get("status") in {"pushed", "local_only"}
    reasons = []
    if not repo:
        reasons.append("Connect a repository.")
    elif not paths:
        reasons.append("Run Forge to prepare a change.")
    if not get_github_token():
        reasons.append("Set GITHUB_TOKEN with write access and restart the app.")
    if result.get("blocked"):
        reasons.append(result["blocked"])
    if result.get("error"):
        reasons.append("The run was incomplete. Review the edits and finish the task in Forge.")
    elif result and not result["passed"]:
        reasons.append("Resolve the failed checks below.")
    if paths and not result.get("signature"):
        reasons.append("The checkout has no verified snapshot.")
    with st.container(border=True):
        st.markdown("#### Publish changes")
        if finished:
            if published["status"] == "pushed":
                st.success(published["message"])
                st.link_button("Open commit ↗", published["url"], use_container_width=True)
            else:
                st.warning(published["message"])
            return
        if paths and repo:
            st.caption(f"{len(paths)} file(s) on {repo['branch_name']} · Review the diff below before pushing.")
            for path in paths[:5]:
                st.text(path)
            title = st.text_input("Commit message", key="commit_title", max_chars=64,
                                  placeholder="Describe the change")
            if not title.strip():
                reasons.append("Enter a commit message.")
            if result.get("signature") and not result.get("blocked") and not result.get("error"):
                if st.button("Run checks again", use_container_width=True):
                    try:
                        recheck(result)
                    except (OSError, ValueError, RuntimeError) as exc:
                        st.error(str(exc))
        if reasons:
            for reason in reasons:
                st.caption(reason)
        else:
            st.success("Checks passed. Ready for review.")
        if st.button("Commit to GitHub", key="builder_commit", type="primary", disabled=not repo, use_container_width=True):
            if reasons:
                st.warning("No commit made. " + " ".join(reasons))
            else:
                try:
                    ensure_current(result)
                    with st.spinner("Committing and pushing…"):
                        outcome = commit_forge_changes(repo["workspace"], repo, paths, title, get_github_token())
                    result["commit_result"] = outcome
                    repo.update(commit=outcome["commit"][:7], base_commit=outcome["commit"])
                    refresh_checkout()
                    st.rerun()
                except (GitHubRepoError, OSError) as exc:
                    st.error(str(exc))
        st.caption("Only this button can commit and push your edits.")


def run_workflow(mode: str, task: str, model: str, passes: int) -> None:
    builder = mode == "builder"
    previous = state.get("builder_result", {})
    root = repo["workspace"]
    before = refresh_checkout()
    if builder and pending_paths(previous) and previous.get("signature"):
        ensure_current(previous)
    events = []
    with st.status("Opening repository…", expanded=True) as progress:
        def log(event: str) -> None:
            events.append(event)
            if not event.startswith(("Tool:", "Workflow:")):
                progress.update(label=event[:130])
                progress.text(event)

        cases = state.get("debugger_result", {}).get("regression_cases", [])
        selected = next((case for case in cases if builder and task == case_request(case)), None)
        result = run_agent(mode, task, root, model=model, max_iterations=passes, on_event=log,
                           previous_report=state.get("latest_report"), regression_case=selected,
                           model_limits=state.setdefault("groq_limits", {}),
                           model_cooldowns=state.setdefault("groq_cooldowns", {}),
                           research_depth=state["research_depth"])
        result.update(events=events, task=task)
        state[mode + "_result"] = result
        state.latest_report = result["iterations"][-1]
        if builder:
            state.pop("debugger_result", None)
            state.pop("standalone_report", None)
            save_review(result, previous, before, refresh_checkout())
            paths = result["commit_paths"]
            if paths:
                state.commit_title = ("Update " + ", ".join(paths))[:64]
        progress.update(label="Run complete", state="complete" if result["passed"] else "error", expanded=False)
    st.rerun()


def checks_summary(report: dict) -> str:
    counts = {status: sum(c["status"] == status for c in report["checks"])
              for status in ("passed", "failed", "warning", "skipped")}
    return " · ".join(f"{n} {key}" for key, n in counts.items() if n) or "No checks discovered"


def show_checks(report: dict, key: str, *, handoff: bool = True) -> None:
    checks = report["checks"]
    st.markdown("**" + ("Full suite" if report["mode"] == "full" else "Quick scan") + "**")
    st.caption(checks_summary(report))
    order = {"failed": 0, "warning": 1, "skipped": 2, "passed": 3}
    icons = {"failed": "🔴", "warning": "🟠", "skipped": "⚪", "passed": "🟢"}
    for check in sorted(checks, key=lambda c: order[c["status"]]):
        status = check["status"]
        with st.expander(f"{icons[status]}  {check['name']}  ·  {status.title()}  ·  {check['duration_seconds']:.2f}s",
                         expanded=status == "failed"):
            if comparison := check.get("comparison"):
                st.caption(comparison)
            st.write(check["summary"])
            if check["details"]:
                st.code(check["details"][-6000:], language="text")
    evidence = failure_context(checks)
    if handoff and evidence:
        left, right = st.columns(2)
        left.button("Investigate in Sentinel", key=key + "_audit", on_click=open_draft,
                    args=("Sentinel", "Diagnose these checks. Distinguish project bugs from missing setup.\n\n" + evidence),
                    use_container_width=True)
        right.button("Prepare Forge repair", key=key + "_repair", on_click=open_draft,
                     args=("Forge", repair_request(evidence)), use_container_width=True)


def show_sources(result: dict, builder: bool) -> None:
    files = result.get("inspected", [])
    citations = result.get("citations", [])
    if traces := result.get("traces"):
        with st.expander(f"Definitions, callers and tests · {len(traces)} symbol lookups"):
            st.caption("Candidate matches at the time of each lookup. Different functions can share a name.")
            for trace in traces:
                st.text(trace["label"])
                if trace["rows"]:
                    st.code("\n".join(trace["rows"]), language="text", wrap_lines=True)
    if builder:
        if files:
            with st.expander(f"Source files inspected · {len(files)}"):
                st.text("\n".join(files))
        return
    matched = sum(item["matched"] for item in citations)
    if not citations:
        st.info("No source locations could be matched. Treat any diagnosis as a lead until reproduced.")
    elif matched < len(citations):
        st.warning(f"Unverified source locations · {len(citations) - matched}. Check these before editing.")
    with st.expander(f"Source evidence · {matched}/{len(citations)} locations matched · {len(files)} files inspected",
                     expanded=bool(citations) and matched < len(citations)):
        st.caption("A match means the cited lines were collected locally. Reproduce the behavior to confirm the diagnosis.")
        for item in citations:
            st.text(item["location"] + ("  ·  Inspected" if item["matched"] else "  ·  Unverified"))
            if item["matched"]:
                st.code(item["snippet"], language="text", wrap_lines=True)
        if files:
            st.caption("Files with source excerpts")
            st.text("\n".join(files))
        if matched < len(citations):
            missing = ", ".join(item["location"] for item in citations if not item["matched"])
            follow_up = (f"Recheck these source locations first: {missing}. Inspect the current code and its callers. "
                         "Correct inaccurate references and drop unsupported claims.\n\nPrior report to verify:\n" +
                         result["summary"])
            st.button("Draft a follow-up audit", key="recheck_sources", on_click=open_draft,
                      args=("Sentinel", follow_up))


def show_report(mode: str, result: dict) -> None:
    builder = mode == "builder"
    reports = result["iterations"]
    latest = result.get("recheck", reports[-1])
    published = result.get("commit_result", {}).get("status") in {"pushed", "local_only"}
    with st.container(border=True):
        heading = "Forge changes" if builder else "Sentinel findings"
        passes = "1 pass" if len(reports) == 1 else f"{len(reports)} passes"
        st.markdown(f"""<div class="dw-outcome"><b>{heading}</b>
          <span>{result['seconds']:.1f}s &nbsp; · &nbsp; {result['tool_calls']} tool calls &nbsp; · &nbsp; {passes}</span></div>""",
                    unsafe_allow_html=True)
        with st.expander("Original request"):
            st.text(result["task"])
        if depth := result.get("research_depth"):
            st.caption(f"{depth} research · {len(result['inspected']):,} files · "
                       f"{result['source_lines']:,} source lines collected")
        if result["error"]:
            st.error(result["error"])
        elif not latest["passed"]:
            st.warning("Failed checks need attention. See the output below.")
        elif builder and not result.get("commit_paths"):
            st.info("No pending Forge changes. Review the summary for missing context.")
        else:
            st.caption(checks_summary(latest))
        if evaluation := result.get("evaluation"):
            verdict = {"supported": "Evidence matched", "review": "Review needed", "blocked": "Blocked"}[evaluation["status"]]
            with st.expander("Answer checks · " + verdict, expanded=evaluation["status"] != "supported"):
                for check in evaluation["checks"]:
                    st.write(f"**{check['name']}** · {check['detail']}")
                st.caption("These checks compare claims with recorded evidence. Confirm behavior with a regression test.")
        if result.get("local_summary"):
            st.warning("No usable model report. These local results show what ran. Review them before continuing.")
            st.text(result["summary"])
        elif result["summary"] != result["error"]:
            st.markdown(result["summary"])
        if result.get("review_note"):
            st.caption(result["review_note"])
        if not builder and result["task"] == AUDIT_TASK:
            suites = [c["name"] for c in latest["checks"] if " tests" in c["name"].lower()]
            if suites:
                st.caption("Test suites detected · " + ", ".join(dict.fromkeys(suites)) +
                           ". Use Harness → Full suite on a trusted repository to run available tests.")
            else:
                st.caption("No supported automated test suite was detected. This audit uses source and configuration checks.")
        if not builder and (cases := result.get("regression_cases")):
            with st.expander(f"Suggested regression tests · {len(cases)}", expanded=True):
                st.caption("These cases come from static source inspection. Sentinel did not run the app or send requests.")
                for i, case in enumerate(cases, 1):
                    st.text(f"{i}. {case['title']}")
                    st.write(case["risk"])
                    st.write(case["test"])
                    refs = ", ".join(f"{path}:{line}" for path, lines in case["lines"].items() for line in lines)
                    st.code(refs, language="text", wrap_lines=True)
                    st.button("Review this case in Forge", key=f"case_forge_{i}", on_click=open_draft,
                              args=("Forge", case_request(case)))
        if builder or not result["error"]:
            show_sources(result, builder)
        if not builder and not result["error"]:
            with st.container(border=True):
                draft = result.get("fix_prompt", "")
                audit = audit_request(result["task"], result["summary"], draft)
                supported = result.get("fix_supported", False)
                if draft:
                    st.markdown("#### Suggested fix for Forge")
                    if not supported:
                        st.warning("The repair lacks a matching source reference. Open the full audit so Forge can investigate first.")
                    st.code(draft, language="text", wrap_lines=True)
                else:
                    st.markdown("#### Follow up in Forge")
                destination = preview_budget("builder", audit)
                if destination.warning:
                    st.warning("Forge · " + destination.warning)
                    if supported and not preview_budget("builder", draft).warning:
                        st.caption("The suggested fix fits on its own. Use Send fix only for a focused draft.")
                    sections = [item for item in finding_drafts(result["task"], result["summary"])
                                if not preview_budget("builder", item[1]).warning]
                    if sections:
                        selected = st.selectbox("Choose one section that fits", range(len(sections)),
                                                format_func=lambda i: f"{i + 1}. {sections[i][0]}")
                        st.button("Open selected section in Forge", on_click=open_draft,
                                  args=("Forge", sections[selected][1]), key="handoff_section")
                actions = st.columns(2 if supported else 1)
                actions[0].button("Open audit in Forge", type="primary", on_click=open_draft,
                                  args=("Forge", audit), key="handoff", use_container_width=True)
                if supported:
                    actions[1].button("Send fix only", on_click=open_draft, args=("Forge", draft),
                                      key="handoff_fix", use_container_width=True)
                st.caption(f"Full audit draft · {len(audit):,} characters, including the original request. "
                           "Review and edit in Forge before running.")
        if builder:
            patch = result.get("patch") or "\n\n".join(c["diff"] for c in result["changes"])
            if patch:
                st.download_button("Download patch", patch, "forge.patch", mime="text/x-diff")
                with st.expander("Review changes", expanded=True):
                    st.code(patch[:50000], language="diff")
                    if len(patch) > 50000:
                        st.caption("The preview is truncated. Download the patch for the full diff.")
        st.markdown("#### Verification")
        show_checks(latest, mode, handoff=not published)
        earlier = reports if "recheck" in result else reports[:-1]
        if earlier:
            with st.expander("Earlier passes"):
                for i, report in enumerate(earlier, 1):
                    st.write(f"Pass {i} · {checks_summary(report)}")
                    if failures := failure_context(report["checks"]):
                        st.code(failures, language="text")
        with st.expander("Activity log"):
            st.text("\n".join(result["events"]))


def agent_panel(mode: str) -> None:
    builder = mode == "builder"
    label = "Forge" if builder else "Sentinel"
    key = mode + "_task"
    main, side = st.columns([2.1, 1], gap="medium")
    with main:
        with st.container(border=True):
            st.markdown("#### " + ("Build request" if builder else "What should Sentinel investigate?"))
            for column, (title, prompt) in zip(st.columns(3), PRESETS[mode].items()):
                column.button(title, key=mode + title, use_container_width=True, on_click=open_draft, args=(label, prompt))
            task = st.text_area("Task for " + label, key=key, label_visibility="collapsed",
                                height=320 if len(state.get(key, "")) > 800 else 150,
                                placeholder=("Describe the change, where it belongs and what success looks like." if builder else
                                "Paste an error or describe what happened and what you expected. Leave blank for a repository audit."))
            if task:
                st.caption(f"{len(task):,} characters")
            if builder and (scope := write_scope(task)):
                st.info("Forge can edit only " + ", ".join(scope) + ". Other files are read-only for Forge.")
            if state.get(key + "_undo"):
                st.button("Restore previous prompt", key=key + "_restore", on_click=open_draft,
                          args=(label, state[key + "_undo"]))
            if not builder:
                st.caption("Leave blank and click Run Sentinel to find likely bugs and suggest regression tests automatically.")
            state.setdefault("research_depth", DEFAULT_DEPTH)
            depth = st.radio("Research depth", list(RESEARCH), key="research_depth", horizontal=True)
            research = RESEARCH[depth]
            st.caption(f"Up to {research.initial:,} characters of initial source and {research.dialogue:,} "
                       "characters of working context. Both agents share this setting. Groq limits still apply.")
            with st.expander("Run settings"):
                state.setdefault(mode + "_model", MODEL_DEFAULT)
                model = st.text_input("Groq model", key=mode + "_model")
                state.setdefault("passes", 3)
                passes = st.slider("Maximum passes including the initial edit", 1, 4, key="passes") if builder else 1
                budget = preview_budget(mode, task)
                st.caption(f"Estimated input with context reserve · {budget.input_estimate:,} of {budget.total:,} tokens. "
                           f"Planned response · up to {budget.output:,} tokens. Actual usage depends on the model and source excerpts.")
            st.button("Run " + label, type="primary", key=mode + "_run", use_container_width=True,
                      on_click=request_run, args=(mode,))
            if blocker := agent_blocker(mode):
                if requested_run == mode or not groq_ready or budget.warning:
                    st.warning(blocker)
                else:
                    st.caption(blocker)
            elif requested_run == mode and repo:
                try:
                    run_workflow(mode, task.strip() or AUDIT_TASK, model.strip(), passes)
                except (RuntimeError, OSError, ValueError) as exc:
                    st.error(f"{label} stopped. {exc}")
    with side:
        if builder:
            commit_panel()
        else:
            with st.container(border=True):
                st.markdown("#### Audit scope")
                st.caption("Sentinel has read-only tools. It can inspect code and run a quick scan.")
                st.markdown("**01** &nbsp; Trace the symptom\n\n**02** &nbsp; Locate file and line evidence\n\n**03** &nbsp; Propose a fix and a regression check")
                st.caption("Review the recommendation before sending it to Forge.")
        if repo and (report := state.get("latest_report")):
            with st.container(border=True):
                st.markdown("**Latest checks**")
                st.caption(("Quick scan" if report["mode"] == "quick" else "Full suite") + " · " + checks_summary(report))
    if repo and (result := state.get(mode + "_result")):
        show_report(mode, result)


def harness_panel() -> None:
    with st.container(border=True):
        level = st.radio("Check level", ["Quick scan", "Full suite"], horizontal=True, key="check_level")
        full = level == "Full suite"
        st.caption("Runs syntax checks and discovered test commands on this host. Use trusted repositories." if full else
                   "Checks source and configuration without running project tests. No Groq key required.")
        st.button("Run Harness", type="primary", key="harness_run", use_container_width=True,
                  on_click=request_run, args=("harness",))
        if requested_run == "harness" and repo:
            try:
                started = time.monotonic()
                with st.spinner("Running checks…"):
                    report = run_harness(repo["workspace"], full=full)
                state.standalone_report = (report.to_dict(), report.to_markdown(), time.monotonic() - started)
                state.latest_report = state.standalone_report[0]
                refresh_checkout()
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Checks stopped. {exc}")
    if repo and (saved := state.get("standalone_report")):
        report, markdown, elapsed = saved
        with st.container(border=True):
            st.markdown(f"#### Check results · {elapsed:.1f}s")
            show_checks(report, "harness")
            st.download_button("Download report", markdown, "harness-report.md", mime="text/markdown")


groq_ready = bool((get_api_key() or "").strip())
github_ready = bool(get_github_token())
st.markdown(f"""<div class="dw-head">
  <div class="dw-brand"><svg width="38" height="38" viewBox="0 0 40 40" aria-hidden="true">
    <rect width="40" height="40" rx="11" fill="#3945ca"/>
    <path d="m8 11 9 9-9 9m12-18 9 9-9 9" stroke="white" fill="none" stroke-width="4" stroke-linejoin="round"/>
  </svg>Dual Weilding <small>Code workbench</small></div>
  <div class="dw-tags">{badge("Groq key set" if groq_ready else "Groq key missing", groq_ready)}
    {badge("GitHub token set" if github_ready else "GitHub token missing", github_ready)}</div>
</div>""", unsafe_allow_html=True)

# Keep drafts when their widgets are temporarily hidden by a workflow switch.
for draft_key in ("builder_task", "debugger_task", "builder_model", "debugger_model", "passes", "check_level", "commit_title", "research_depth"):
    if draft_key in state:
        state[draft_key] = state[draft_key]

requested_run = state.pop("requested_run", None)
blocked = requested_run in ("builder", "debugger") and agent_blocker(requested_run)
repo = connect(None if blocked else requested_run)
view = st.radio("Workflow", list(VIEWS), key="workflow", horizontal=True, label_visibility="collapsed")
banner(view)
if view == "Harness":
    harness_panel()
else:
    agent_panel("builder" if view == "Forge" else "debugger")
