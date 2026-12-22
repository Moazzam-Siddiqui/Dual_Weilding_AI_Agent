# Dual Weilding AI Agents

A practical coding workbench with two Groq-powered agents and a lightweight production-code harness. Paste a public GitHub repository URL in the app to clone it into an isolated local workspace.

- **Forge (Build Agent):** implements a feature or routine coding request in the selected repository, then checks the change.
- **Sentinel (Bug Auditor):** read-only review that reports prioritized bugs with file/line evidence, root cause, repro steps, a recommended fix, and tests to verify it. Sentinel cannot write files.
- **Production Harness:** discovers project checks, checks Python syntax, runs available tests, and returns readable failure output.

Both agents use Groq tool calling to inspect repository files. Only Forge can write files. It can create files or replace one matching block of text in an existing file. After each Forge pass, the harness runs and its failures are sent back for up to four bounded passes. Sentinel runs a read-only syntax scan and reports findings without running project tests or changing files. File operations are confined to the selected repository, credential files are protected, and the app never installs project dependencies. Forge shows the target branch, pending paths, editable commit message and any blockers. Only clicking **Commit to GitHub** can publish changes.

## Run locally

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your Groq key in `.env` as `GROQ_API_KEYY=...` (or use the conventional `GROQ_API_KEY`). To enable Forge's commit button, also set `GITHUB_TOKEN=...` using a [fine-grained token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) with **Contents: read and write** access to the repository. `GH_TOKEN` is also accepted. `.env` is ignored by Git. Then start the workbench:

```powershell
streamlit run app.py
```

The same environment variable can be configured as a deployment secret. The app reads it from the process environment; never put a key in source control.

## Deploy to Render

The root `render.yaml` is a Render Blueprint for the native Python runtime. It installs `requirements.txt`, starts Streamlit on Render's `PORT` bound to `0.0.0.0`, and uses Streamlit's health endpoint. The `.python-version` file selects the same Python version for Render and GitHub Actions.

1. Push the `main` branch to GitHub.
2. In Render, create a new Blueprint from this repository and apply `render.yaml`.
3. Add `GROQ_API_KEYY` and `GITHUB_TOKEN` as secrets when prompted (or set them in the service's Environment page). The keys are not stored in Git. The GitHub token needs repository Contents: read and write access for repositories you connect.

Local runs continue to use `.env`; Render uses its environment variable. See [Render Blueprints](https://render.com/docs/blueprint-spec) and [Streamlit deployment guidance](https://render.com/articles/deploy-streamlit-gradio-localhost-to-live).

## Live demo walkthrough

1. Paste a public GitHub repository link. **Run Forge**, **Run Sentinel** and **Run Harness** connect it automatically. Use **Connect repo** to preview the checkout first. Open **Checkout details** to see the folder and any pending changes.
2. Choose **Harness → Quick scan** and click **Run Harness**. A failure expands automatically. Select **Investigate in Sentinel** to carry its output into the audit prompt. Alternatively choose **Sentinel → Startup failure** and enter a symptom.
3. Run Sentinel and expand **Source evidence**. Compare the diagnosis with the numbered lines Sentinel read. **Open audit in Forge** copies the original investigation request, all findings and any suggested repair into one editable draft. **Send fix only** is available when the repair cites lines Sentinel inspected.
4. Review the request and click **Run Forge**. Follow the file activity, then show the elapsed time, tool calls, patch and verification. **Run checks again** retries the same verification level without calling Groq. **Prepare Forge repair** drafts a new request from the failures.
5. Review the diff and the target branch. Edit the proposed message and click **Commit to GitHub** when ready. A failed verification, stale file contents, missing credentials or unrelated edits block publishing. You can download the patch instead.

For an independent configuration demo, choose **Forge → Render config**. Forge looks for startup clues in the file index and checks selected start command arguments in a root `render.yaml`. A passing scan does not verify a live deployment.

## Hosting and access

On Render the app creates a separate temporary checkout directory per Streamlit session. Download a patch before leaving the session. Local runs reuse cached checkouts under the system temporary directory. Reconnecting preserves local edits, but a new session cannot establish which old edits were verified by Forge.

Use a trusted deployment for write access. The configured GitHub token is shared by app users. Harness subprocesses omit the configured GitHub and Groq token variables. Project tests still run code on the host and the app does not provide an execution sandbox.

## Harness behavior and limits

The harness prunes generated folders such as `.git`, `node_modules`, and build outputs while scanning. It discovers nested Node, Python, Go, Rust, Maven, Gradle, and .NET manifests; Dockerfiles; Jenkins pipelines; and GitHub Actions workflows. It checks Python/JavaScript/shell syntax, JSON/YAML/TOML configuration syntax, basic Dockerfile structure, HTML structure/local links, and CSS delimiter balance. Full mode runs discovered Python, Node, Go, Rust, Maven, Gradle, and .NET test commands when their toolchains are installed. Placeholder npm test scripts and unavailable linters are reported as skipped, not passed. Optional Dockerfile lint runs only when `hadolint` is installed; Jenkins pipeline validation is reported as unavailable. Independent checks run concurrently; each subprocess has a 90-second timeout. It does not install tools or build/deploy containers. Projects needing database services, secrets, browsers, or special setup may need their normal CI checks configured separately.

Run a fast scan locally with `python scripts/check_repo.py . --quick`; use `python scripts/check_repo.py .` for the full suite. A GitHub Actions workflow runs full checks on pushes and pull requests; it does not need the Groq key.

## GitHub repositories

Paste a public repository link into the app, for example `https://github.com/owner/repository`. A link to a branch under `/tree/branch` selects that branch. The app clones the repo under the operating system's temporary directory and runs the harness or agents against that checkout. Private repositories and branch names containing slashes are not supported yet. After a passing harness run, click **Commit to GitHub** to commit only Forge's changed files and push to the connected branch. The push is non-forced; branch protection, missing write permission, or a remote update will stop it. A local commit is retained if GitHub rejects the push. Uncommitted unrelated changes prevent the button from committing and remain available in the patch download.

Forge allows up to four passes of ten tool calls each. Sentinel has one pass of up to seven calls. Tool calls are local to the selected workspace. Review the harness commands before running them on untrusted repositories.

## Research depth

Choose **Research depth** below the prompt. **Expanded** is the default. The selection follows you between Sentinel and Forge. Use **Deep** to inspect larger files, distant citations, callers and related tests. **Compact** keeps requests smaller when the account has limited throughput.

| Depth | Initial source | Each source read | Working context | Local symbol search | Web flow scan | Caller trace |
|---|---:|---:|---:|---:|---:|---:|
| Compact | 1,900 | 2,700 | 6,000 | 160 files | 200 files | 600 files |
| Expanded | 6,500 | 5,500 | 15,000 | 320 files | 400 files | 1,200 files |
| Deep | 12,000 | 9,000 | 30,000 | 640 files | 800 files | 2,400 files |

The first three columns are character ceilings. Local searches also stop at their character budgets. The app preserves the task and fits a selection of the collected evidence into each Groq request. It can shorten history or source material to leave room for the answer. A larger setting can cost more tokens and take longer. The result shows how many files and source lines were collected locally. A whole-file replacement still requires a complete excerpt delivered to Forge. The write limit stays at 160,000 bytes even when Deep can read a larger file.

## Groq limits and handoffs

Both agents use the same request budget. Set `GROQ_REQUEST_TOKEN_BUDGET` in the environment or `.env` to change the default of 8,000 tokens per request. The estimate uses serialized UTF-8 bytes divided by three, plus framing overhead. It includes instructions, tool schemas and the response. Run settings reserve some space for repository context. The app recalculates the estimate with actual excerpts before each request. This is an estimate. Groq can still enforce a different token count or a cumulative per-minute limit.

Tool requests allow up to 2,000 response tokens and final reports allow up to 1,500. When Groq reports a lower output ceiling, such as 512, the app retries once at that ceiling and remembers it for that model across both agents in the current session. Truncated actions are discarded. The app can trim tool history and source excerpts while keeping the complete task.

When Groq returns HTTP 429, both agents remember that model's cooldown for this session. They use the available fallback model first. If all models are busy, the app uses Groq's retry delay or an estimate of five seconds when none is supplied. It can pause once per request with a combined cooldown budget of 60 seconds per run. Only the rejected model request is retried. Completed file edits are never replayed by the retry logic.

If the wait is longer or the retry fails, check the suggested retry time and review the patch before starting a new run. Keep the same browser session open to retain the draft and pending changes. Harness remains available without Groq. The workbench cannot raise provider quotas.

Sentinel checks the assembled audit against Forge's settings. **Open audit in Forge** always preserves the full editable draft. If it is too large, the app stops before sending it. Choose a smaller Markdown section when available, use **Send fix only** for a source-linked repair, or edit the draft. Opening a draft never starts a run or publishes changes.

## Answer checks and evaluations

Expand **Answer checks** after a run. Sentinel compares locations against inspected lines. A repair shortcut requires the cited repair locations to overlap the findings. Forge compares reported work with recorded changes, explicit write limits and test results. Skipped tests and missing evidence prompt review. The app rejects malformed tool arguments and blocks recognized unsupported claims such as a completed edit with no diff, a push, or passing tests that never ran. The patch stays available for review. These checks use source references, observed actions and text patterns. They can miss incorrect reasoning or flag valid wording.

Run `python scripts/evaluate_agents.py` for a deterministic evaluation with simulated Groq responses. CI runs this alongside the full harness without credentials. Run `python scripts/evaluate_agents.py --live` to exercise Groq with your configured key. Add `--model MODEL_ID` to choose a model. Both commands print JSON and exit nonzero on failure.

The disposable project contains a discount bug at exactly ten items. Sentinel starts with a blank prompt. Forge receives the resulting audit and a file limit. The evaluation checks the cited line, boundary diagnosis, absence of audit edits, linked repair, changed path and corrected Python syntax tree against a small set of accepted solutions. It never imports the generated file or pushes changes. An equivalent rewrite outside that set can fail the evaluation. The offline run also checks misleading answers and a wrong repair.

### How the agents choose what to inspect

Both agents rank files locally before contacting Groq. Paste a location such as `src/orders.py:143`, a Python traceback, or a function name such as `calculateTotal()` to focus the initial excerpts. The ranking considers entry points, manifests, task terms and symbol matches. Local symbol lookup scans ranked candidates with character budgets of about two, four or eight million depending on depth. Follow-up searches can inspect other files. Repeated identical reads trigger an early summary.

### Run Sentinel without a prompt

Leave the investigation box empty and click **Run Sentinel**. The audit checks syntax, identifies available test suites and looks for reproducible failures. It can use failures from the previous full suite on the same checkout as leads. It does not import project modules, launch a web server or execute project tests. Use **Harness → Full suite** for test execution on trusted projects.

For Flask-style applications, Sentinel looks for unchecked string operations on JSON fields and browser requests that parse JSON after a redirect to HTML. The scan has a character budget of about three, six or twelve million depending on depth. When it finds these patterns, it sends the related source lines together for a focused review. If the complete eligible project fits in the initial excerpts, Sentinel can also go straight to reporting. Otherwise it uses the general repository investigation loop. These are static checks with limited coverage. A clean result cannot rule out runtime bugs.

**Suggested regression tests** lists candidate triggers and expected outcomes. **Review this case in Forge** opens a scoped draft. Run Forge to apply the repair and recheck the pattern. Disappearance of the pattern is a static signal. Confirm the behavior with the proposed regression test. Template metadata suggestions appear as warnings. Literal Flask routes and dynamic template expressions are excluded from missing-file checks, while missing static assets still fail verification.

For cross-file bugs, try **Trace discount_rate through its callers and tests. Explain why exactly ten items receive no discount.** Both agents can use `trace_symbol` to group likely definitions, calls, imports and tests. Python tracing uses the syntax tree and follows direct import aliases. Other languages use text patterns. Results are candidates, especially when names overlap. The character budget per lookup is roughly six, twelve or twenty-four million depending on depth. Expand **Definitions, callers and tests** to review the matches.

Sentinel runs a quick scan first and uses failing checks as investigation leads. It compares report citations with the numbered source lines supplied during the audit. A match confirms the location was inspected. Reproducing the behavior is still necessary to establish the cause. Missing or unmatched references are flagged for review.

When a citation points to available lines outside Sentinel's original excerpts, it can make one extra text-only Groq request to reconsider the findings. If that request fails or returns unresolved citations, the original audit and its evidence flags remain visible.

If the agent reaches its action limit without a summary, the app finishes verification and any repair passes first. It then sends a separate text-only request with the original task and a bounded selection of source lines, changes or failed checks. If Groq cannot produce a usable report, a labeled local summary shows recorded activity and verification results. This fallback cannot execute a generated action or override a failed check.

To limit Forge's edits, add a separate sentence such as **Change only prices.py.** or **Only edit src/api.ts and tests/api.spec.ts.** The editor displays the recognized list before the run. Both write tools enforce the list across repair passes. Use simple repository-relative paths and check the displayed list. Free-form scope descriptions may be treated as ordinary instructions. This restriction covers Forge's tools. Project tests still run with host permissions.

Forge receives a short diff read back from disk after each write. An ambiguous block replacement returns possible line numbers for inspection. If the model tries to finish after a rejected edit with no changes, Forge gives it one opportunity to recover or explain the blocker.

Forge requires a complete read of the current file in one excerpt before replacing it wholesale. Larger files use unique block edits. Configuration and documentation changes get a quick scan. Source edits trigger the full suite. If a previous report is available for this checkout, Forge compares failure output and prioritizes checks that previously passed. It loads fresh source around reported failure locations for the next repair pass. Every failed check still blocks publishing. If a model or harness call fails after an edit, Forge returns the touched-file diff and marks the result incomplete.

Forge never commits during its run. After successful verification, click the commit button to publish the displayed changes. Review the diff and commit result in the UI. Sentinel remains read-only. Project-specific services, secrets, package installation, and deployment checks remain configured by the repository owner; the app does not run unconfigured setup commands or open pull requests.

## Configuration

- `GROQ_API_KEYY` preferred for this project; `GROQ_API_KEY` is also accepted.
- `GITHUB_TOKEN` enables Forge's manual commit button; `GH_TOKEN` is also accepted.
- Model can be selected in the UI. Default: `openai/gpt-oss-120b`.
- The Groq key is sent to Groq to make agent requests. The first request may include file names, small files named in the prompt and deployment clues. The model also receives relevant tool results and failure excerpts.
- The GitHub token is used only for authenticated Git pushes and is not saved in the checkout or remote URL.
