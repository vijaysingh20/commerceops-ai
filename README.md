# CommerceOps AI

An e-commerce order support platform being developed into a multi-agent system using Python, LangGraph and LangChain for Phase 3 of the AI Engineering Masters Program.

| | |
| --- | --- |
| **Domain** | E-commerce order support |
| **Current milestone** | Stage 5 — Context management and rolling conversation summaries |
| **Interface** | CLI with normal and node-level streaming execution |
| **Repository** | [commerceops-ai](https://github.com/vijaysingh20/commerceops-ai) |

## Overview

CommerceOps AI classifies customer requests, retrieves synthetic order and product information, consults mock support policies, assesses preliminary payment risk and generates customer-facing responses. Python code controls routing, tool execution and loop limits around LLM decisions.

Stage 4 introduced SQLite checkpoint persistence and thread-scoped conversation memory. Stage 5 adds automatic rolling summarization and turn-aware message removal, allowing long conversations to continue without repeatedly sending every historical message to the model.

The current workflow uses one shared tool-enabled agent. Independent specialist subgraphs, multi-agent orchestration, guardrails and human-approved mock refund execution are planned for later milestones.

## Current capabilities

- **Typed state:** `SupportState` extends `MessagesState` with request fields, loop controls and a persistent `summary` field.
- **Context-aware classification:** Pydantic structured output selects `shipping`, `refund`, `product`, `fraud` or `unknown`, using recent conversation and a historical summary when available.
- **Conditional routing:** Supported categories enter a shared agent through specialist placeholder nodes. Unknown requests receive an out-of-domain response.
- **Tool calling:** Four read-only tools execute through LangGraph's `ToolNode`.
- **Controlled ReAct loop:** Four agent model invocations per request and SHA-256 tool-call fingerprints limit iterations and reject repeated identical operations.
- **Graceful escalation:** Circuit breakers produce a message recommending specialist review; no real ticket is created.
- **Durable persistence:** SQLite saves thread-scoped state and checkpoints; request-level counters reset for each new query.
- **Context management:** Older complete customer turns are summarized and explicitly removed from active message state. The two most recent turns, including the current turn, remain intact.
- **Rolling summaries:** The previous summary and newly selected older messages form the input to a tool-free summarizer. Both classifier and agent receive the persisted summary as historical data.
- **Observability:** Node traces, active-message counts, summary presence and word count, and model-reported token usage support development debugging.
- **Execution and inspection:** Reusable normal/streaming functions and a checkpoint inspector support local demonstrations.

## Architecture

```mermaid
flowchart TD
    S([START]) --> V[Validate and append latest customer message]
    V --> M[Manage context]
    M --> C[Context-aware classifier]
    C -->|shipping| SH[shipping_handler]
    C -->|refund| RH[refund_handler]
    C -->|product| PH[product_handler]
    C -->|fraud| FH[fraud_handler]
    C -->|unknown| U[unknown_handler]
    SH & RH & PH & FH --> A[Shared agent: iteration and duplicate checks]
    A -->|Allowed tool calls| T[ToolNode]
    T --> A
    A -->|No tool calls| F[Finalize]
    A -->|Stop reason set| X[Escalate]
    F --> E([END])
    X --> E
    U --> E
    DB[(SQLite checkpoints)] -. Restore and save thread state .- V
    DB -. Persist summary and message updates .- M
    DB -. Historical snapshots .- I[Checkpoint inspector]
```

Dotted links describe persistence, not additional graph nodes or execution edges. The context-management node evaluates its threshold once per customer request, before classification and outside the agent's tool loop.

### Context-management workflow

```mermaid
flowchart TD
    A[Active messages including current query] --> B{At least 12 messages?}
    B -->|No| G[Continue to classifier]
    B -->|Yes| C[Split at customer-turn boundary]
    C --> D{Older turns exist?}
    D -->|No| G
    D -->|Yes| E[Summarize previous summary and older turns]
    E --> F{Nonempty summary?}
    F -->|Yes| H[Replace summary and remove older messages by ID]
    F -->|No or model failure| X[Raise error without deletion update]
    H --> G
```

| Setting in `app/context.py` | Default | Purpose |
| --- | ---: | --- |
| `SUMMARY_TRIGGER_MESSAGES` | 12 | Attempt summarization when the active message count reaches the threshold after validation |
| `KEEP_RECENT_TURNS` | 2 | Preserve the last two customer turns, including the current one |
| Summary length target | 200 words | Soft prompt guidance, not a guaranteed maximum |

`split_history()` identifies turn boundaries using `HumanMessage` positions rather than slicing arbitrary individual messages. Given a valid conversation history, this preserves the relationships between retained AI tool-call messages and corresponding tool results.

`build_summary_update()` serializes only the older messages, including relevant tool information, and combines them with the existing summary. After a nonempty summary is generated, it returns the replacement `summary` and `RemoveMessage` updates for the selected older message IDs. A failed summarization does not produce deletion updates; the current request may fail and require recovery.

`summary_context()` constructs a temporary model-input message containing the historical summary. It is not appended to the persisted message history. The classifier receives the summary and up to eight recent filtered conversational messages; the agent receives the summary and active conversation messages, including retained tool exchanges.

Historical summaries are lossy, untrusted context, not verified business records. Prompt guidance encourages exact identifiers and provenance preservation, but cannot guarantee either. Current business status should be checked using a fresh lookup when needed.

### Execution safeguards

| Stop reason | Trigger | Outcome |
| --- | --- | --- |
| `None` | Agent answers without requesting tools | Finalize response |
| `max_iterations` | Agent invocation budget exhausted | Recommend specialist review |
| `duplicate_tool_call` | Same tool name and arguments repeat within a request | Reject duplicate before execution and escalate |

The default budget is four agent invocations, excluding classification and summarization. Multiple tool calls can occur in a single invocation. The recursion limit of 30 is a secondary safeguard. Fingerprints ignore tool-call IDs and argument key ordering; they do not detect all semantically equivalent operations or provide durable write idempotency.

## Persistence and state lifecycle

`SqliteSaver` stores checkpoints in `data/checkpoints.db`. A `thread_id` selects conversation state; a checkpoint ID selects an individual saved execution snapshot.

| Field | Lifecycle |
| --- | --- |
| `messages` | Merge new messages with `add_messages`; explicitly remove summarized older messages |
| `summary` | Persist across requests; replace when summarization succeeds |
| `query` | Replace with latest customer request |
| `category` | Reclassify for each request |
| `response` | Reset and populate per request |
| `iterations` | Reset per request |
| `seen_tool_calls` | Reset per request |
| `stop_reason` | Reset per request |

Returning a shorter list of messages alone does not delete omitted messages because `add_messages` merges updates. `RemoveMessage` uses the message ID, not the tool-call ID.

Active-state trimming is not permanent data deletion: historical checkpoints may still contain the original messages. The database can continue to grow even when active model context becomes shorter. Thread IDs do not provide authentication or authorization.

`open_graph()` manages the SQLite connection and graph compilation. `run_ticket()` and `stream_ticket()` use the same thread configuration, allowing both execution modes to access the same saved conversation.

## Tools

All tools are read-only and use synthetic local data.

| Tool | Input | Purpose |
| --- | --- | --- |
| `get_order_details` | `order_id` | Retrieve product, amount, shipment and payment status |
| `search_policy` | `topic` | Retrieve mock shipping, refund, product or fraud policy |
| `get_product_details` | `product_name` | Retrieve price, warranty, stock quantity and availability |
| `assess_fraud_risk` | `order_id` | Assess preliminary payment-status risk and review flag |

The risk assessment does not establish that fraud occurred. No actual refund, carrier request, support ticket or other external transaction is performed.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Workflow orchestration | LangGraph |
| LLM integration | LangChain / ChatOpenAI |
| Structured classification | Pydantic |
| Context management | Rolling LLM summary, turn-aware splitting, `RemoveMessage` |
| Persistence | SQLite / `langgraph-checkpoint-sqlite` |
| Configuration | python-dotenv |
| Testing | Pytest / unittest.mock |
| Version control | Git / GitHub |

## Project structure

```text
commerceops-ai/
├── app/
│   ├── __init__.py
│   ├── routing.py          # Typed state, model nodes, routing and graph
│   ├── context.py          # Turn splitting, rolling summary and model context
│   ├── tools.py            # Synthetic data and read-only business tools
│   ├── safety.py           # Iteration limit and fingerprinting
│   ├── persistence.py      # SQLite lifecycle, execution helpers and CLI
│   └── inspect_state.py    # Latest state and checkpoint history inspection
├── data/
│   └── checkpoints.db     # Generated locally; ignored by Git
├── experiments/
│   ├── 01_first_graph.py
│   ├── 02_llm_basics.py
│   ├── 03_memory.py
│   ├── 04_sqlite_memory.py
│   ├── 05_sqlite_check.py
│   ├── 06_context_trimming.py
│   ├── 07_message_reducer.py
│   ├── 08_rolling_summary.py
│   └── tool_demo.py
├── tests/
│   ├── test_tools.py
│   ├── test_safety.py
│   ├── test_agent.py
│   ├── test_persistence.py
│   └── test_context.py     # Stage 5 context-management tests
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Requirements: Python 3.11+, Git and an OpenAI API key for live model execution. The configured model must support structured output and tool calling. Live model calls can incur API costs; mocked tests do not require live model calls.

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

Configure `.env`:

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-nano
```

Use a compatible model available to your account. Never commit `.env`, credentials or local checkpoint databases.

## Running the application

From the project root with the virtual environment active:

```bash
python -m app.persistence
```

Enter a thread ID, choose normal mode (`1`) or streaming mode (`2`), and enter customer requests. Type `exit` to quit. Streaming reports node-level updates, not individual generated tokens.

### Demonstrate rolling memory

Use a fresh thread ID, for example `stage5-demo-A`. Submit the following queries one at a time:

| Turn | Customer query |
| ---: | --- |
| 1 | Where is ORD-1002? |
| 2 | How much did I pay for it? |
| 3 | What product did I order? |
| 4 | What is its warranty? |
| 5 | What is your refund policy? |
| 6 | Do refunds require human approval? |
| 7 | Which order are we discussing? |

Watch for `manage_context` and summarization logs. If the message threshold has not been reached, continue the conversation until older turns are summarized. The triggering turn depends on tool usage and model responses.

Example trace (illustrative counts):

```text
[NODE] manage_context
[CONTEXT] Summarization completed
[CONTEXT] Before: 13
[CONTEXT] Removed: 10
[CONTEXT] After: 3
```

Exit, restart the CLI with the same thread ID, and ask `What was my original order ID?`. The intended answer is ORD-1002. Try another execution mode with the same thread, and use a different fresh thread to verify that it does not inherit the first conversation.

### Inspect saved state

```bash
python -m app.inspect_state
```

Enter an existing thread ID. The inspector displays the latest state fields (including the summary, if present), message count, scheduled nodes, checkpoint ID, metadata and historical snapshots. `get_state()` and `get_state_history()` do not re-execute the agent. The current module imports model configuration, so keep the environment configured. Use synthetic data only: inspection can expose saved conversation information.

### Learning experiments

| Command | Purpose |
| --- | --- |
| `python -m experiments.tool_demo` | Manual tool calling |
| `python -m experiments.01_first_graph` | Graph basics and streaming |
| `python -m experiments.02_llm_basics` | Standalone model invocation |
| `python -m experiments.03_memory` | In-memory checkpoints and threads |
| `python -m experiments.04_sqlite_memory` | SQLite counter persistence |
| `python -m experiments.05_sqlite_check` | Inspect local SQLite tables after creating the database |
| `python -m experiments.06_context_trimming` | Turn-aware message splitting |
| `python -m experiments.07_message_reducer` | Append, replace and remove message updates |
| `python -m experiments.08_rolling_summary` | Successive rolling summaries (live model calls) |

## Example requests

| Query | Expected behaviour |
| --- | --- |
| Where is ORD-1002? | Retrieve delayed shipment status |
| What is your refund policy? | Retrieve mock refund policy |
| Can I get a refund for ORD-1004? | Investigate; do not execute a refund |
| Where is ORD-9999? | Report that the order was not found |
| Where is my order? | Ask for the order ID if it cannot be resolved from context |
| Is the Wireless Mouse in stock? | Retrieve product details |
| Someone made a purchase on ORD-1005 I didn't authorize. | Route to fraud and assess preliminary payment risk |
| Tell me a joke. | Return an out-of-domain response |

## Testing and verification

```bash
python -m pytest -v
```

Mocked LLM responses make application tests deterministic and allow inspection of actual model inputs. Persistence tests use temporary SQLite databases via `tmp_path`, rather than the development database.

Stage 5 regression coverage targets:

| Test group | Coverage | Target count |
| --- | --- | ---: |
| Business tools | Lookup, normalization, missing records, policies and risk severity | 9 |
| Fingerprints | Stability, argument ordering and distinct operations | 4 |
| Agent loop | Normal execution, duplicate detection and iteration budget | 3 |
| Persistence infrastructure | Reopening, thread isolation and checkpoint history | 3 |
| Persistent conversation | Restored model context and request-scoped safeguards | 1 |
| Thread configuration | Valid configuration and empty thread rejection | 2 |
| Context management | Turn splitting, short history, invalid retention, payload and removal correctness, empty summary and exceptions | 6 |
| Persistent summary integration | Threshold, active-state removal, persisted summary and classifier/agent inputs | 1 |
| **Target suite** | | **29** |

The count is a target, not a verified pass result. Run the full suite to establish the actual final count and outcome. Mocked tests verify application plumbing, not live-model accuracy.

### Development evidence

- Stage 4: the three counter-based persistence tests were reported passing; tests cover separate connections, isolated threads and checkpoint history.
- Stage 5: a miniature rolling-summary experiment retained three recent messages after three summarizations. After correcting its input and transcript selection, the final summary preserved ORD-1002, INR 799 and a 12-month warranty, while distinguishing assistant statements from tool evidence.
- A subsequent CLI execution on the existing `stage5-context-A` thread answered that the original order was ORD-1002. The trace recorded 10 active messages, 12 messages supplied to the agent and 1,074 input tokens. This is a development observation, not independent proof that the ID existed only in the summary.

Earlier measurement recorded 15 active messages, 16 supplied messages and 1,050 input tokens on a different request. These observations illustrate that fewer messages do not necessarily mean fewer tokens. Establishing token savings requires a controlled comparison of identical conversations, including classification and summarization costs.

## Limitations and security notes

- Synthetic commerce data only; no real external business systems.
- Single shared agent and single-category routing; multi-agent orchestration is not yet implemented.
- The message-count threshold is not a hard token budget; long messages, tool results and summaries can still consume substantial context.
- Summarization can omit facts, introduce inaccuracies or drift across repeated updates. The word target is prompt guidance, not a deterministic bound.
- Structured, validated business memory and token-aware context budgeting are future improvements.
- Historical business facts may be stale; fresh tool lookups are needed for current information.
- Historical checkpoints may retain original messages after trimming. Production retention, deletion, encryption and access-control policies are not yet implemented.
- Thread IDs are not credentials. SQLite is intended for lightweight local persistence, not high-concurrency multi-instance deployment.
- PII anonymization, injection detection, safe logging and egress checks are planned for Stage 6. Use synthetic data only.
- All tools are read-only. No real fraud determination, refund execution or persisted human-review task is available.
- No FastAPI service, web UI or hosted deployment yet.

## Roadmap

| Stage | Capability | Status |
| --- | --- | --- |
| 0 | Typed state, nodes, edges, validation and streaming | Implemented |
| 1 | Structured LLM classification and conditional routing | Implemented |
| 2 | Tool binding, manual tool calling and ToolNode | Implemented |
| 3 | Controlled ReAct loop and circuit breakers | Implemented |
| 4 | SQLite checkpoints, threads, streaming and state inspection | Implemented |
| 5 | Rolling summarization and turn-aware message removal | Implemented; final regression verification |
| 6 | PII, prompt-injection and egress guardrails | Next |
| 7 | Independently testable specialist subgraphs | Planned |
| 8 | Supervisor orchestration and delegation limits | Planned |
| 9 | Parallel specialists with Send and synthesis | Planned |
| 10 | Severity-gated mock writes and idempotency | Planned |
| 11 | Human-in-the-loop approval, denial and edit-and-approve | Planned |
| 12 | Checkpoint forensics, correction and time-travel replay | Planned |
| 13 | FastAPI, minimal UI, integration testing and submission | Planned |

Each capability is built incrementally, tested and committed separately.
