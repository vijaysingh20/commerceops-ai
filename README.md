# CommerceOps AI

An e-commerce order support platform being developed into a multi-agent system using Python, LangGraph and LangChain for Phase 3 of the AI Engineering Masters Program.

| | |
| --- | --- |
| **Domain** | E-commerce order support |
| **Current milestone** | Stage 4 — SQLite persistence and thread-scoped conversation memory |
| **Interface** | Command-line application with normal and streaming execution |
| **Repository** | [commerceops-ai](https://github.com/vijaysingh20/commerceops-ai) |

## Overview

CommerceOps AI classifies customer requests, retrieves synthetic order and product information, consults mock support policies, assesses preliminary payment risk and generates customer-facing responses. The workflow uses deterministic routing and execution safeguards around LLM decisions.

Stage 4 adds durable conversation memory using LangGraph's SQLite checkpointer. Customers can continue conversations across application restarts, while developers can inspect saved state and historical execution checkpoints.

The current implementation uses one shared tool-enabled agent. Independent specialist subgraphs, multi-agent coordination, guardrails and human-approved mock refund execution are planned for later stages.

## Current capabilities

- **Typed state and validation:** `SupportState` extends `MessagesState` with query, category, response and request-level execution controls.
- **Context-aware classification:** Pydantic structured output selects one of `shipping`, `refund`, `product`, `fraud` or `unknown`. Recent conversational messages help resolve follow-up references.
- **Conditional routing:** Supported categories enter a shared agent; unknown requests receive an out-of-domain response.
- **Tool calling:** Four read-only tools execute through LangGraph's `ToolNode`.
- **Controlled ReAct loop:** A four-invocation agent budget and SHA-256 tool-call fingerprints prevent unbounded iterations and repeated identical operations within a request.
- **Graceful escalation:** Circuit breakers record a stop reason and produce a customer-facing message recommending further review; no support ticket is actually created.
- **Durable checkpoints:** SQLite stores thread-scoped execution state across process restarts.
- **Conversation continuity:** Restored messages are supplied to the classifier and the agent. Request-level counters and fingerprints reset on each new request.
- **Normal and streaming execution:** Reusable `run_ticket()` and `stream_ticket()` entry points support final-state responses and incremental node updates.
- **Checkpoint inspection:** Retrieve current state, scheduled nodes, checkpoint identifiers, metadata and historical snapshots without invoking the LLM.
- **Automated tests:** Deterministic tool, fingerprint, mocked graph and persistence tests using isolated temporary databases.

## Architecture

```mermaid
flowchart TD
    CLI[CLI: normal or streaming mode] --> S([START])
    S --> V[Validate and append customer message]
    V --> C[Context-aware classifier]
    C -->|shipping| SH[shipping_handler]
    C -->|refund| RH[refund_handler]
    C -->|product| PH[product_handler]
    C -->|fraud| FH[fraud_handler]
    C -->|unknown| UH[unknown_handler]
    SH & RH & PH & FH --> A[Shared agent: iteration and duplicate checks]
    A -->|Allowed tool calls| T[ToolNode]
    T --> A
    A -->|No tool calls| F[Finalize]
    A -->|Stop reason set| X[Escalate]
    F --> E([END])
    X --> E
    UH --> E
    DB[(SQLite checkpoints)] -. Restore and save thread state .- V
    DB -. Checkpoints at execution boundaries .- A
    DB -. Historical snapshots .- I[State inspection]
```

The SQLite links represent persistence managed by the compiled graph, not additional workflow nodes or control-flow edges. The model selects categories and requests tools; Python code enforces routing and loop boundaries.

### Execution safeguards

| Stop reason | Trigger | Outcome |
| --- | --- | --- |
| `None` | Agent produces an answer without tool calls | Finalize the response |
| `max_iterations` | Agent has exhausted its invocation budget | Recommend further specialist review |
| `duplicate_tool_call` | An identical tool name and arguments repeat within the request | Reject the repeated call before execution and escalate |

The default budget is four agent model invocations per request, excluding classification. Multiple tool calls may occur in one invocation. The graph recursion limit of 30 is a secondary safeguard. Fingerprints ignore model-generated call IDs and argument key ordering, but do not identify all semantically equivalent arguments. They are not a substitute for durable write-operation idempotency.

## Persistence and state lifecycle

`SqliteSaver` persists checkpoints in `data/checkpoints.db`. The application uses `thread_id` to select the appropriate conversation state. A checkpoint ID identifies an individual saved execution snapshot within a thread.

| Field | Lifecycle |
| --- | --- |
| `messages` | Retained across requests and merged by the message reducer |
| `query` | Replaced by the latest request |
| `category` | Reclassified for each request |
| `response` | Reset and populated for the current request |
| `iterations` | Reset per request |
| `seen_tool_calls` | Reset per request |
| `stop_reason` | Reset per request |

The checkpointer restores state, `add_messages` merges message updates, and the classifier and agent explicitly consume the conversation context. This allows a later request to legitimately repeat an earlier read-only lookup without triggering the previous request's duplicate detector.

The classifier uses a limited window of conversational messages, excluding tool-call and tool-result messages. Full agent history is retained at this stage; summarization and trimming are planned for Stage 5.

Database connections are managed through `open_graph()`. The same database and thread identifier are used for normal and streaming execution.

## Tools

All tools operate on synthetic local data and are read-only.

| Tool | Input | Purpose |
| --- | --- | --- |
| `get_order_details` | `order_id` | Retrieve product, amount, shipment status and payment status |
| `search_policy` | `topic` | Retrieve mock shipping, refund, product or fraud policy |
| `get_product_details` | `product_name` | Retrieve price, warranty, stock quantity and availability |
| `assess_fraud_risk` | `order_id` | Return preliminary payment-status risk severity and review flag |

The fraud-risk tool does not establish whether fraud has occurred. No real refund, carrier request, ticket creation or other external transaction is performed.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Workflow orchestration | LangGraph |
| LLM integration | LangChain / ChatOpenAI |
| Structured classification | Pydantic |
| Persistence | SQLite / `langgraph-checkpoint-sqlite` |
| Configuration | python-dotenv |
| Testing | Pytest / unittest.mock |
| Version control | Git / GitHub |

## Project structure

```text
commerceops-ai/
├── app/
│   ├── __init__.py
│   ├── routing.py          # State, classifier, handlers and graph
│   ├── tools.py            # Synthetic data and read-only tools
│   ├── safety.py           # Iteration limit and fingerprinting
│   ├── persistence.py      # SQLite lifecycle, run/stream helpers and CLI
│   ├── inspect_state.py    # State and checkpoint inspection
│   └── tool_demo.py        # Manual tool-calling experiment
├── data/
│   └── checkpoints.db      # Generated locally; excluded from Git
├── experiments/            # Incremental learning experiments
├── tests/
│   ├── test_tools.py
│   ├── test_safety.py
│   ├── test_agent.py
│   └── test_persistence.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Requirements: Python 3.11 or newer, Git and an OpenAI API key for live model execution. The model must support structured output and tool calling. Live model calls may incur API costs; mocked tests do not require live API calls.

### Windows PowerShell

```powershell
git clone https://github.com/vijaysingh20/commerceops-ai.git
cd commerceops-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m pip check
```

### macOS / Linux

```bash
git clone https://github.com/vijaysingh20/commerceops-ai.git
cd commerceops-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m pip check
```

Set the following values in `.env`:

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-nano
```

The model above is an example configuration. Use a compatible model available to your account. Never commit `.env`, API keys or local checkpoint databases.

## Running the application

Run all commands from the project root with the virtual environment active.

```bash
python -m app.persistence
```

Enter a thread ID, choose normal mode (`1`) or streaming mode (`2`), and submit a customer request. Type `exit` to close the application.

- Normal mode returns the completed response.
- Streaming mode reports completed graph nodes and the final response incrementally. This is node-level streaming, not token-by-token generation.

### Reproduce conversation persistence

Use a new thread ID for a clean demonstration.

| Step | Thread | Input | Expected behaviour |
| --- | --- | --- | --- |
| 1 | `demo-A` | Where is ORD-1002? | Identifies the delayed Wireless Mouse order |
| 2 | `demo-A` | How much did I pay for it? | Uses previous context to identify the amount of INR 799 |
| 3 | `demo-A` | Exit, restart, then ask: What product did I order? | Recovers the Wireless Mouse context from disk |
| 4 | `demo-B` (new thread) | What product did I order? | Requests an order ID or clarification instead of using demo-A's history |
| 5 | `demo-A` | Restart in the other execution mode and continue | Restores the same conversation independently of execution mode |

These are intended behaviours; exact wording and tool-call sequences depend on the model. Use only synthetic information in the demo.

### Inspect checkpoints

```bash
python -m app.inspect_state
```

Enter an existing thread ID. The inspection script demonstrates historical state retrieval and identification of a checkpoint matching the shipping category. LangGraph's `get_state()` and `get_state_history()` APIs expose state values, next scheduled nodes, checkpoint configuration and execution metadata. Reading these snapshots does not re-execute the agent or make an LLM request. The current module imports the model configuration, so keep the environment configured even when inspecting state.

### Other development commands

| Command | Purpose |
| --- | --- |
| `python -m app.routing` | Run the graph without persistent conversation storage |
| `python -m app.tools` | Exercise mock tools directly |
| `python -m app.tool_demo` | Demonstrate manual tool calling |
| `python experiments/01_first_graph.py` | Explore graph fundamentals and streaming |
| `python experiments/02_llm_basics.py` | Explore standalone model invocation |
| `python -m pytest -v` | Run all automated tests |

## Example support requests

| Query | Expected behaviour |
| --- | --- |
| Where is ORD-1002? | Report delayed shipment |
| What is your refund policy? | Retrieve the mock refund policy |
| Can I get a refund for ORD-1004? | Investigate eligibility; do not execute a refund |
| Where is ORD-9999? | Report that the order was not found |
| Where is my order? | Request an order ID if context does not identify one |
| Is the Wireless Mouse in stock? | Retrieve product information and stock availability |
| Someone made a purchase on ORD-1005 I didn't authorize. | Route to fraud and assess preliminary payment risk |
| Tell me a joke. | Return an out-of-domain response |

## Testing and verification

```bash
python -m pytest -v
```

The automated tests cover deterministic behaviour without making live LLM requests. Persistence tests use Pytest's `tmp_path` fixture instead of the development checkpoint database.

| Test group | Coverage | Test count |
| --- | --- | ---: |
| Business tool unit tests | Lookup, normalization, missing records, policies and risk severity | 9 |
| Fingerprint unit tests | Stability, key ordering and distinct operations | 4 |
| Agent integration tests | Normal execution, duplicate detection and iteration budget | 3 |
| Persistence infrastructure tests | Connection reopening, thread isolation and checkpoint history | 3 |
| Persistent agent integration test | Restored model context and request-level loop safeguards | 1 |
| **Target complete suite** | | **20** |

Development evidence: the Stage 3 baseline of 16 tests passed, and all three counter-based persistence tests passed. Run the full suite to confirm the final Stage 4 result, including the application-level persistence test.

Earlier development checks included 5/5 keyword routing examples, 10/10 LLM classifications on a small development set, tool execution traces, and live circuit-breaker tests for normal completion, duplicate calls and iteration exhaustion. These are development checks, not a production accuracy benchmark.

## Limitations and security notes

- All commerce data is synthetic; no actual commerce backend is connected.
- The current graph uses one shared agent and single-category routing; multi-agent orchestration is not yet implemented.
- SQLite is intended for lightweight local persistence, not a high-concurrency multi-instance deployment.
- Thread IDs identify conversations but do not authenticate users or establish thread ownership.
- Checkpoints may contain conversation data and tool results. Keep database files private and excluded from version control.
- Full agent message history grows over time. Context summarization and trimming are not yet implemented.
- Previously retrieved business information can become stale. Current status queries should use fresh lookups; prompt guidance alone does not guarantee this.
- PII protection, injection detection, egress checks and authorization are not yet implemented.
- All tools are read-only; no real fraud detection, refund execution, carrier check or support-ticket creation is available.
- Escalation currently returns a message, not a persisted human-review task.
- No FastAPI backend, web UI or hosted deployment yet.

## Roadmap

| Stage | Capability | Status |
| --- | --- | --- |
| 0 | Foundations: typed state, nodes, edges, validation and streaming | Done |
| 1 | Structured LLM classification and conditional routing | Done |
| 2 | Tool binding, manual tool calling and ToolNode | Done |
| 3 | Controlled ReAct loop, iteration budget and duplicate detection | Done |
| 4 | SQLite checkpoints, threading, streaming and state inspection | Implemented; final regression check |
| 5 | Context management: summarization and trimming | Next |
| 6 | PII, prompt-injection and egress guardrails | Planned |
| 7 | Independently testable specialist subgraphs | Planned |
| 8 | Supervisor orchestration and delegation limits | Planned |
| 9 | Parallel specialists using Send and synthesis | Planned |
| 10 | Severity-gated mock write operation and idempotency | Planned |
| 11 | Human-in-the-loop: approve, deny and edit-and-approve | Planned |
| 12 | Checkpoint forensics, correction and time-travel replay | Planned |
| 13 | FastAPI, minimal UI, integration testing and submission | Planned |

Each stage is implemented incrementally, verified through tests and development experiments, and committed separately.
