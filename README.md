# Dual Weilding AI Agents

A practical coding workbench with two Groq-powered agents and a lightweight production-code harness. Paste a public GitHub repository URL in the app to clone it into an isolated local workspace.

- **Forge (Build Agent):** implements a feature or routine coding request in the selected repository.
- **Sentinel (Bug Hunter):** investigates a failure, fixes the likely root cause, and checks for regressions.
- **Production Harness:** discovers project checks, checks Python syntax, runs available tests, and returns readable failure output.

Both agents use Groq tool calling to inspect files and make repository-relative edits. After each agent pass, the harness runs and its failures are sent back to the agent for up to four bounded passes. File operations are confined to the selected repository, credential files are protected, and the app never installs project dependencies. Review the displayed diff and report before committing.

## Run locally

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your Groq key in `.env` as `GROQ_API_KEYY=...` (or use the conventional `GROQ_API_KEY`). `.env` is ignored by Git. Then start the workbench:

```powershell
streamlit run app.py
```

The same environment variable can be configured as a deployment secret. The app reads it from the process environment; never put a key in source control.

## Live demo walkthrough

1. Open **Production Harness** and run the checks against this repo or a sample project. Point out the check status and exact output.
2. Open **Forge** and ask for a small, visible change in a demo repository. Show the file activity, harness result, and working-tree diff.
3. Open **Sentinel** on a repository with an intentional failing test or describe a reproducible bug. Show its root-cause inspection, repair pass, and rerun.
4. Explain that the harness performs repeatable checks, while the agents reduce time spent reading unfamiliar files and chasing failures manually.

## Harness behavior and limits

The harness prunes generated folders such as `.git`, `node_modules`, and build outputs while scanning. Its quick mode parses Python source without writing bytecode and skips test suites. Full mode also runs `pytest`, an npm test script, or Node's built-in test runner when discovered. Independent Python and Node suites run concurrently; each subprocess has a 90-second timeout. It does not install tools or dependencies. Projects needing database services, secrets, browsers, or special setup may need their normal CI checks configured separately.

Run a fast scan locally with `python scripts/check_repo.py . --quick`; use `python scripts/check_repo.py .` for the full suite. A GitHub Actions workflow runs full checks on pushes and pull requests; it does not need the Groq key.

## GitHub repositories

Paste a public repository link into the app, for example `https://github.com/owner/repository`. A link to a branch under `/tree/branch` selects that branch. The app clones the repo under the operating system's temporary directory and runs the harness or agents against that checkout. Private repositories and branch names containing slashes are not supported yet. Agent edits stay in the local clone; the app shows a diff and offers a patch download, but does not push changes or open a pull request.

The agent loop is bounded (maximum four passes, ten tool calls per pass) and keeps recent repository context within a small request budget for Groq's on-demand TPM limits. Large files are read in line ranges; earlier tool history is compacted automatically. Tool calls are local to the selected workspace; the agent cannot execute arbitrary shell commands. Harness commands are discovered from project manifests and should be reviewed before running on untrusted repositories.

## Configuration

- `GROQ_API_KEYY` preferred for this project; `GROQ_API_KEY` is also accepted.
- Model can be selected in the UI. Default: `openai/gpt-oss-120b`.
- The Groq key is sent to Groq to make agent requests. Workspace source snippets are included in model requests only when the agent reads them.
