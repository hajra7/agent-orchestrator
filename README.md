# Research & Write Assistant — a local multi-agent orchestrator

A local chat app that answers research questions with cited sources. A hand-written
orchestrator plans each request, then runs three Claude Agent SDK workers in a fixed order
(**Researcher → Writer → Reviewer**) and shows every step live: the plan, tool calls, timings, cost and errors.

## Quick start

```bash
git clone https://github.com/hajra7/agent-orchestrator.git && cd agent-orchestrator
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then put your ANTHROPIC_API_KEY in .env
streamlit run app.py              # opens http://localhost:8501
```

On Windows, use the PowerShell commands in [Setup](#setup).

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Run](#run)
- [Tests](#tests)
- [Example questions](#example-questions)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [How the orchestration works](#how-the-orchestration-works)
- [Assignment requirements](#assignment-requirements)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Known limitations](#known-limitations)
- [Project structure](#project-structure)

## Requirements

- Python 3.10 or newer
- An Anthropic API key

Node.js is **not** needed: the `claude-agent-sdk` package includes the Claude Code CLI it uses.

## Setup

**Windows (PowerShell)**

```powershell
git clone https://github.com/hajra7/agent-orchestrator.git
cd agent-orchestrator
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env                      # put your ANTHROPIC_API_KEY in it
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
first; this changes the policy for the current window only.

**macOS / Linux**

```bash
git clone https://github.com/hajra7/agent-orchestrator.git
cd agent-orchestrator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # put your ANTHROPIC_API_KEY in it
```

**`.env` settings**

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | yes | — | Your Anthropic API key. |
| `CLAUDE_MODEL` | no | `claude-haiku-5-5` | The model every agent session uses. |

## Run

**Chat UI**

```bash
streamlit run app.py
```

Open http://localhost:8501 and ask a question. While a run is active you see the pipeline
(`Planner ✅ → Researcher ⏳ → Writer ⬜ → Reviewer ⬜`) and one line per event. Under each answer
there is a one-line run summary and an **Orchestration trace** expander with the full details
and a **Download run log** button.

**Command line**

```bash
python cli.py "Compare LangChain and LangGraph"            # prints every event, then the answer
python cli.py --verbose "Compare LangChain and LangGraph"  # also prints full step inputs and outputs
python cli.py --check-tools                                 # checks that tools=[] really gives a session no tools
```

The CLI exits with code 0 when the run completed and 1 when it failed.

Every run, from the UI or the CLI, is saved as `runs/<run_id>.json` (the full state plus every event).

## Tests

The tests run offline: every Claude call is replaced by a scripted fake, so they need no API key
and cost nothing. They use the standard library's `unittest`, so there is nothing extra to install.

```bash
python -m unittest discover -s tests -v
```

They cover plan JSON parsing, plan validation and reordering, the planner's retry and fallback,
the citation check, the pipeline-view helpers in the UI, and whole orchestrator runs: the happy
path, chitchat, a retry that succeeds, a step that fails after its retry, a timeout, a Reviewer
failure (labelled partial answer), and an unexpected error (the run still ends and is saved).

## Example questions

| Question | What happens |
|---|---|
| `hi` | Short-circuit: the planner replies directly; no workers run. |
| `Compare LangChain and LangGraph` | Researcher → Writer → Reviewer; a cited answer. |
| `Compare PostgreSQL and MongoDB for a small startup and recommend one.` | Full pipeline, ends with a recommendation. |
| `Explain what a vector database is and list three popular options with pros and cons.` | Full pipeline. |
| `Write a haiku about rain` | Writer only: nothing to research or fact-check. |

## Screenshots

A run in progress (live pipeline and events):

![Live run](docs/screenshot-live.png)

A finished answer with its run summary and orchestration trace:

![Orchestration trace](docs/screenshot-trace.png)

## Architecture

```mermaid
flowchart TD
    UI["Chat UI<br/>app.py (Streamlit)"] -->|question| ORCH
    CLI["CLI<br/>cli.py"] -->|question| ORCH

    subgraph ORCH["orchestrator.run() — hand-written"]
        direction TB
        P["Planner<br/>planner.py"] -->|"chitchat"| DR["Direct reply<br/>(no workers)"]
        P -->|"task: steps to run"| R["Step 1: Researcher<br/>WebSearch, WebFetch"]
        R -->|notes + numbered sources| W["Step 2: Writer<br/>no tools"]
        W -->|"draft with [n] citations"| V["Step 3: Reviewer<br/>no tools"]
        V -->|final answer| C["Citation check<br/>(plain Python)"]
    end

    ORCH -.->|"events"| UI
    ORCH -.->|"events"| CLI
    ORCH -->|"full state + events"| LOG[("runs/*.json<br/>run logs")]

    P & R & W & V --> SDK["sdk_helper.run_agent()<br/>the only Claude Agent SDK caller"]
    SDK --> API(["Claude API"])
```

Everything runs on one computer; only the Claude API is remote.

## How the orchestration works

The whole flow is plain, sequential Python in [orchestrator.py](orchestrator.py) and
[planner.py](planner.py). Each worker is a separate Claude Agent SDK session
(`ClaudeSDKClient`) with its own system prompt and tool list ([workers.py](workers.py)).

**1. Plan.** One Claude call (no tools, 60 s timeout) returns JSON:
`{"intent": "task" | "chitchat", "steps": [...], "reason": "...", "direct_reply": "..."}`.

- The order is fixed: researcher → writer → reviewer. The planner may only **drop** steps; our
  code puts the steps back in the fixed order, so it can never reorder them.
- Validation: known worker names, no duplicates, at least one step for a task, reviewer needs
  writer, and chitchat needs `steps: []` plus a `direct_reply`.
- If the reply is invalid, the planner is asked once more, with the error message. If that also
  fails, the default plan (all three steps) is used and marked as a fallback in the trace.
- Chitchat (e.g. "hi") ends here: the direct reply is the answer and no workers run.

**2. Execute.** The planned steps run one after another. Each step gets the user question plus
the outputs of the earlier steps: the Writer gets the research notes, the Reviewer gets the notes
and the draft.

**3. Reliability.** Each step has a 180 s timeout and one retry. If the retry also fails, the run
stops and the answer says which step failed and why. If an earlier step succeeded, its output is
shown, clearly labelled (for example "Reviewer failed (…). Showing the unreviewed draft from writer").
An unexpected error or Ctrl+C still ends the run properly: `run_done` is emitted and the log is saved.

**4. Result.** The last successful step's output is the final answer. A citation check in plain
Python (no Claude call) counts the sources in the Researcher's numbered `## Sources` list and the
`[n]` citations in the answer, and flags citation numbers with no matching source and duplicate
URLs, e.g. `5 sources · 7 citations · all valid`.

**5. Events.** Every state change emits an event. The UI shows them live, the CLI prints them,
and all of them are saved in the run log.

| Event | Data |
|---|---|
| `run_started` | run_id, question |
| `plan_created` | steps, intent, reason, used_fallback |
| `step_started` | step, worker, attempt, input (the prompt sent to the worker) |
| `tool_called` | step, worker, tool name, tool input |
| `step_done` | step, worker, duration_s, cost_usd, tokens, output |
| `step_failed` | step, worker, attempt, error, will_retry |
| `run_done` | status, steps completed/planned, total duration, total cost, citation check, final answer, failed step, error |

**6. Run log.** At the end, the full state (plan, each step's input, output, attempts, tool calls,
cost and tokens, all events and the outcome) is written to `runs/<run_id>.json`.

## Assignment requirements

| Requirement | Where the project meets it |
|---|---|
| Run all components on one computer. | Python + Streamlit on `localhost`; run logs are JSON files in `runs/`; no database or other service. Only the Claude API is remote. |
| Build the orchestration layer from scratch. | [planner.py](planner.py) and [orchestrator.py](orchestrator.py) are hand-written. No LangGraph, LangChain, CrewAI or AutoGen, and no SDK subagents, `agents=` or handoffs. |
| Build at least two workers with the Claude Agent SDK. | Three workers in [workers.py](workers.py): Researcher, Writer, Reviewer. Each is its own `ClaudeSDKClient` session, started by `run_agent()` in [sdk_helper.py](sdk_helper.py), with its own system prompt and tool list. |
| Complete at least one workflow with three or more steps and two or more workers. | Research → Write → Review: 3 steps, 3 workers, each using the earlier outputs. |
| Provide visibility into the orchestration process and outcome. | **Process:** live pipeline view and event lines while a run is active; a trace per answer with the plan and the planner's reason, a step table (status, attempts, duration, tool calls, cost), each step's input and output, the tool calls, and the raw event log with a download button. **Outcome:** a run summary under each answer (completed/failed and where, steps completed, total time, cost, citation check). Every run is saved to `runs/<run_id>.json`. |
| Include a chat interface for submitting requests and viewing results. | [app.py](app.py): Streamlit `st.chat_input` / `st.chat_message` with the session's chat history. |

## Design decisions and trade-offs

- **A hand-written loop instead of a framework.** The flow is short and fixed, so a plain `for`
  loop over the planned steps is easier to read, test and debug than a graph framework. The cost:
  features such as parallel branches or persistence would have to be written by hand.
- **One place calls the SDK.** Only [sdk_helper.py](sdk_helper.py) imports `claude_agent_sdk`.
  Every agent (planner and workers) goes through `run_agent()`, which collects text, tool calls,
  cost and tokens the same way. This also makes the whole orchestrator easy to test with a fake.
- **Isolated sessions.** Each session uses `setting_sources=[]` (no local Claude settings are
  loaded), `permission_mode="dontAsk"` (anything not allowed is denied) and an exact tool list.
  The Writer, Reviewer and planner get `tools=[]`; `python cli.py --check-tools` checks that this
  really leaves the session with no tools.
- **A drop-only planner.** The planner can skip work (chitchat, pure writing) but cannot change
  the order, so a bad plan can never produce a broken pipeline. Invalid output gets one retry and
  then a safe default plan.
- **Sequential steps.** Each step needs the previous step's output, so running them in parallel
  would not help this workflow. Simple and predictable, but a full run takes as long as all steps together.
- **The citation check is plain Python.** It is free, instant and deterministic. It checks that
  citation numbers match sources, not that a source really supports a claim; that is the Reviewer's job.
- **A partial answer instead of nothing.** If the Reviewer fails, the user still gets the Writer's
  draft, clearly labelled as unreviewed.
- **JSON files instead of a database.** One file per run is enough to inspect and download runs,
  and needs no setup.
- **Streamlit with a background thread and a queue.** The orchestrator runs in a thread and puts
  its events in a `queue.Queue`; the page reads the queue and updates the status box. This keeps
  the orchestrator independent of the UI (the CLI uses the same `run()`).
- **Haiku by default.** Fast and cheap for a demo; set `CLAUDE_MODEL` in `.env` to use another model.

## Known limitations

- **No conversation memory.** Each question is handled on its own. The chat shows earlier
  messages, but the orchestrator does not use them, so follow-up questions such as "and the second one?" do not work.
- **Steps run one after another.** There is no parallel research, so a full run takes the sum of all step times.
- **A timeout takes a little longer than the limit.** When a step times out, closing the SDK's
  CLI process takes about 5 s more before the retry starts.
- **Failed attempts report no cost.** A step's cost is read from the session's final result, so a
  worker attempt that times out or errors adds nothing to the total. A failed run's total cost is therefore slightly understated.
- **Refreshing the browser during a run loses the live answer.** If you press F5 while a run is
  active, the page starts a new session and the answer does not appear in the chat. The run still
  finishes in the background and is saved in `runs/`, and it appears in the sidebar's last runs.

## Project structure

```
agent-orchestrator/
├── app.py              # Streamlit chat UI: live pipeline, run summary, orchestration trace
├── cli.py              # Run one question from the terminal and print every event
├── orchestrator.py     # run(question, on_event): plan → steps → final answer, events, run log, citation check
├── planner.py          # One Claude call → validated, fixed-order step list (+ retry, fallback)
├── workers.py          # Researcher, Writer, Reviewer: system prompts, tools, prompt builders
├── sdk_helper.py       # run_agent(): the only module that uses the Claude Agent SDK
├── tests/              # Offline unittest suite (fake run_agent; no API key, no cost)
├── docs/               # Screenshots used in this README
├── runs/               # Saved run logs, one JSON file per run (git-ignored)
├── requirements.txt    # claude-agent-sdk, streamlit, python-dotenv
├── .env.example        # Template for .env: ANTHROPIC_API_KEY, CLAUDE_MODEL
└── README.md
```
