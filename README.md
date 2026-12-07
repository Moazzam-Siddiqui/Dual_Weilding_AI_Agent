# Dual Weilding AI Agents

A practical coding workbench with two Groq-powered agents and a lightweight production-code harness. Paste a public GitHub repository URL in the app to clone it into an isolated local workspace.

- **Forge (Build Agent):** implements a feature or routine coding request in the selected repository, then checks the change.
- **Sentinel (Bug Auditor):** read-only review that reports prioritized bugs with file/line evidence, root cause, repro steps, a recommended fix, and tests to verify it. Sentinel cannot write files.
- **Production Harness:** discovers project checks, checks Python syntax, runs available tests, and returns readable failure output.

Both agents use Groq tool calling to inspect repository files. Only Forge receives the file-writing tool. After each Forge pass, the harness runs and its failures are sent back for up to four bounded passes. Sentinel runs a read-only syntax scan and reports findings without running project tests or changing files. File operations are confined to the selected repository, credential files are protected, and the app never installs project dependencies. After checks pass, Forge offers a commit button; a remote commit happens only when you click it.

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

1. Open **Production Harness** and run the checks against this repo or a sample project. Point out the check status and exact output.
2. Open **Forge** and ask for a small, visible change in a demo repository. Show the file activity, harness result, and working-tree diff.
3. Open **Sentinel** and run a repository-wide audit or focus it on a bug. Show the prioritized findings, file/line evidence, repro steps, impact, and required debugging or fix actions. Confirm that no files changed.
4. Explain that Forge implements the selected fix, Sentinel tells the team what to investigate, and the harness runs repeatable checks.

## Harness behavior and limits

The harness prunes generated folders such as `.git`, `node_modules`, and build outputs while scanning. It discovers nested Node, Python, Go, Rust, Maven, Gradle, and .NET manifests; Dockerfiles; Jenkins pipelines; and GitHub Actions workflows. It checks Python/JavaScript/shell syntax, JSON/YAML/TOML configuration syntax, basic Dockerfile structure, HTML structure/local links, and CSS delimiter balance. Full mode runs discovered Python, Node, Go, Rust, Maven, Gradle, and .NET test commands when their toolchains are installed. Placeholder npm test scripts and unavailable linters are reported as skipped, not passed. Optional Dockerfile lint runs only when `hadolint` is installed; Jenkins pipeline validation is reported as unavailable. Independent checks run concurrently; each subprocess has a 90-second timeout. It does not install tools or build/deploy containers. Projects needing database services, secrets, browsers, or special setup may need their normal CI checks configured separately.

Run a fast scan locally with `python scripts/check_repo.py . --quick`; use `python scripts/check_repo.py .` for the full suite. A GitHub Actions workflow runs full checks on pushes and pull requests; it does not need the Groq key.

## GitHub repositories

Paste a public repository link into the app, for example `https://github.com/owner/repository`. A link to a branch under `/tree/branch` selects that branch. The app clones the repo under the operating system's temporary directory and runs the harness or agents against that checkout. Private repositories and branch names containing slashes are not supported yet. After a passing harness run, click **Commit verified changes to GitHub** to commit only Forge's changed files and push to the connected branch. The push is non-forced; branch protection, missing write permission, or a remote update will stop it. A local commit is retained if GitHub rejects the push. Uncommitted unrelated changes prevent the button from committing and remain available in the patch download.

The agent loop is bounded (maximum four passes, ten tool calls per pass) and keeps recent repository context within a small request budget for Groq's on-demand TPM limits. Large files are read in line ranges; earlier tool history is compacted automatically. Tool calls are local to the selected workspace; the agent cannot execute arbitrary shell commands. Harness commands are discovered from project manifests and should be reviewed before running on untrusted repositories.

Forge starts with a compact repository index and skips a separate planning request. When the task names a small target file, Forge includes that file in the first model request; a new standalone configuration file can be created without inspecting unrelated source. Forge runs a quick scan for configuration and documentation changes, and runs the discovered test suite for source-code changes. Failures feed into bounded repair passes. The UI streams the workflow, file activity, verification results, and repair steps. If a model or harness call fails after an edit, Forge still returns the touched-file diff and marks the result incomplete. Diff tracking records only files Forge writes, so it does not need to snapshot the entire checkout. Repository listing and search skip common dependency and build directories. Sentinel follows a read-only audit workflow.

Forge never commits during its run. After successful verification, click the commit button to publish the displayed changes. Review the diff and commit result in the UI. Sentinel remains read-only. Project-specific services, secrets, package installation, and deployment checks remain configured by the repository owner; the app does not run unconfigured setup commands or open pull requests.

## Configuration

- `GROQ_API_KEYY` preferred for this project; `GROQ_API_KEY` is also accepted.
- `GITHUB_TOKEN` enables Forge's manual commit button; `GH_TOKEN` is also accepted.
- Model can be selected in the UI. Default: `openai/gpt-oss-120b`.
- The Groq key is sent to Groq to make agent requests. Workspace source snippets are included in model requests only when the agent reads them.
- The GitHub token is used only for authenticated Git pushes and is not saved in the checkout or remote URL.
