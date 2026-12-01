from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from duel_agent.agent import MODEL_DEFAULT, get_api_key, run_agent  # noqa: E402
from duel_agent.harness import run_harness  # noqa: E402

st.set_page_config(page_title="Dual Weilding AI Agents", page_icon="🛠️", layout="wide")

st.markdown("""
<style>
  .block-container {max-width: 1180px; padding-top: 2rem;}
  .hero {padding: 1.6rem 1.8rem; border: 1px solid #263548; border-radius: 18px; background: linear-gradient(120deg,#101d2d,#15283b); margin-bottom: 1.25rem;}
  .hero h1 {margin: 0; font-size: 2.1rem;}
  .hero p {color: #b9c9d8; margin: .5rem 0 0;}
  [data-testid="stMetric"] {background: #111d2a; padding: 1rem; border-radius: 12px; border: 1px solid #263548;}
</style>
<div class="hero"><h1>Dual Weilding AI Agents</h1><p>One agent builds. One agent hunts bugs. Both verify work with a bounded repair loop.</p></div>
""", unsafe_allow_html=True)

key_ready = bool(get_api_key())
left, right = st.columns([3, 1])
with left:
    workspace = st.text_input("Repository folder", value=str(ROOT), help="The agents can read and edit files only inside this folder.")
with right:
    st.metric("Groq connection", "Ready" if key_ready else "Key needed")
if not key_ready:
    st.info("For local use, copy `.env.example` to `.env` and add `GROQ_API_KEYY`. The standard `GROQ_API_KEY` name also works. Never commit `.env`.")

builder_tab, debugger_tab, harness_tab = st.tabs(["⚒️ Forge · Build Agent", "🛡️ Sentinel · Bug Hunter", "🧪 Production Harness"])

def agent_panel(mode: str, title: str, hint: str) -> None:
    st.subheader(title)
    st.caption(hint)
    task = st.text_area("What should the agent do?", key=f"{mode}_task", height=110,
                        placeholder="Example: Add CSV export for the monthly report. Include tests and handle empty results.")
    c1, c2 = st.columns([2, 1])
    with c1:
        model = st.text_input("Groq model", value=MODEL_DEFAULT, key=f"{mode}_model", help="Uses a tool-capable Groq model. You can choose another compatible model here.")
    with c2:
        iterations = st.slider("Repair passes", min_value=1, max_value=4, value=3, key=f"{mode}_iterations")
    if st.button(f"Run {title}", type="primary", key=f"{mode}_run", use_container_width=True, disabled=not key_ready):
        try:
            events: list[str] = []
            with st.spinner("Agent is inspecting the repository, working, and checking its changes…"):
                result = run_agent(mode, task, workspace, model=model, max_iterations=iterations, on_event=events.append)
            st.session_state[f"{mode}_result"] = result
            st.session_state[f"{mode}_events"] = events
        except Exception as exc:
            st.error(f"Agent stopped: {exc}")
    result = st.session_state.get(f"{mode}_result")
    if result:
        st.markdown("#### Agent report")
        st.markdown(result["summary"] or "The agent completed its tool loop.")
        st.success("Latest harness run passed." if result["passed"] else "Harness checks still need attention.") if result["passed"] else st.warning("Harness checks still need attention.")
        with st.expander("Harness details", expanded=not result["passed"]):
            for pass_no, report in enumerate(result["iterations"], 1):
                st.markdown(f"**Pass {pass_no}** · {'PASS' if report['passed'] else 'FAIL'}")
                for check in report["checks"]:
                    icon = {"passed": "✅", "failed": "❌", "skipped": "⏭️", "warning": "⚠️"}.get(check["status"], "•")
                    st.markdown(f"{icon} **{check['name']}** — {check['summary']}")
                    if check.get("details"):
                        st.code(check["details"][-5000:], language="text")
        with st.expander("Agent activity"):
            st.code("\n".join(st.session_state.get(f"{mode}_events", [])) or "No tool activity recorded.", language="text")
        if result.get("changes"):
            with st.expander(f"Agent file changes ({len(result['changes'])})", expanded=True):
                for change in result["changes"]:
                    st.markdown(f"**{change['path']}**")
                    st.code(change["diff"], language="diff")
        try:
            import subprocess
            diff = subprocess.run(["git", "diff", "--no-ext-diff", "--", "."], cwd=Path(workspace).resolve(), capture_output=True, text=True, timeout=10)
            if diff.stdout.strip():
                with st.expander("Working tree diff"):
                    st.code(diff.stdout[:30000], language="diff")
        except (OSError, subprocess.SubprocessError):
            pass

with builder_tab:
    agent_panel("builder", "Forge", "Turns a feature or routine coding task into repository changes, then checks the result.")
with debugger_tab:
    agent_panel("debugger", "Sentinel", "Inspects failing behavior, looks for the root cause, applies a focused fix, and reruns checks.")
with harness_tab:
    st.subheader("Run production checks")
    st.caption("Detects project types, checks Python syntax, and runs available project tests. It never installs dependencies.")
    if st.button("Run harness", type="primary", key="standalone_harness"):
        try:
            report = run_harness(workspace)
            st.session_state["standalone_report"] = report.to_dict()
        except Exception as exc:
            st.error(f"Harness stopped: {exc}")
    report = st.session_state.get("standalone_report")
    if report:
        st.success("All discovered checks passed." if report["passed"] else "Some checks failed; review their output below.") if report["passed"] else st.error("Some checks failed; review their output below.")
        for check in report["checks"]:
            st.markdown(f"**{check['status'].upper()} · {check['name']}** — {check['summary']}")
            if check.get("details"):
                st.code(check["details"], language="text")
        st.download_button("Download harness report", data=report["root"] + "\n" + "\n".join(f"{c['status'].upper()} {c['name']}: {c['summary']}\n{c.get('details','')}" for c in report["checks"]), file_name="harness-report.txt")

st.divider()
st.caption("Agent file changes are made inside the selected repository. Review the working tree diff and harness report before committing or shipping.")
