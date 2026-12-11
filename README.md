# CommerceOps AI

A multi-agent e-commerce customer support platform built with Python, LangGraph and LangChain for Phase 3 of the AI Engineering Masters Program.

| | |
| --- | --- |
| **Domain** | E-commerce customer support |
| **Current milestone** | Stage 7 — Independent specialist subgraphs |
| **Interface** | CLI with normal and node-level streaming execution |
| **Repository** | [commerceops-ai](https://github.com/vijaysingh20/commerceops-ai) |

## Overview

CommerceOps AI routes customer requests to dedicated shipping, refund, product and fraud specialists. Agents retrieve synthetic commerce records, consult mock support policies and generate customer-facing responses. Python controls graph routing, tool access, execution limits and privacy checks around model decisions.

Stages 0–3 established typed state, structured classification, tool calling and a controlled ReAct loop. Stage 4 added durable SQLite checkpoints and thread-scoped memory. Stage 5 introduced rolling conversation summaries and turn-aware message removal. Stage 6 added local PII protection, regex-based injection detection and guarded input/output boundaries. Stage 7 replaces the single shared agent with independently compiled specialist subgraphs and improves PII detection using domain-specific business vocabulary.

The current parent graph selects **one specialist per accepted, supported request**. Dynamic delegation, parallel specialist execution and human-approved mock writes are subsequent milestones. All business data is synthetic; this is a learning platform, not a production-ready security system.

## Current capabilities

- Typed `SupportState` and `SpecialistState` built on LangGraph `MessagesState`.
- Pydantic structured classification into shipping, refund, product, fraud or unknown.
- Four independently invokable specialist subgraphs, registered directly in the parent graph through compatible shared state channels.
- Reusable `build_specialist_graph()` factory, dependency injection, closures and frozen `SpecialistConfig` dataclasses.
- Dedicated specialist prompts, restricted tools and runtime tool-name allowlists, including fixed-topic policy wrappers.
- Controlled ReAct loops with iteration limits, duplicate fingerprints, malformed-call rejection and rejection of batches containing forbidden tool names.
- Shared conversation history and rolling summaries across specialist transitions.
- SQLite checkpoints, thread-scoped memory, normal and streaming execution, and historical state inspection.
- Presidio/spaCy PII detection, custom customer ID recognition and configured Indian PAN, Aadhaar and phone recognizers.
- Domain-aware filtering of selected false-positive PERSON detections for catalog names and mock order IDs.
- Regex-based prompt-injection checks, pre-checkpoint input preparation, fail-closed guardrails, and final-answer checks within specialists and at parent egress.
- Sanitization of new rolling summaries and an allowlist for externally displayed streaming events.
- Automated regression tests using mocked LLMs, real synthetic business tools and temporary SQLite databases.

## Architecture

```mermaid
flowchart TD
    Q[Customer request] --> P[Prepare graph input: check_input]
    P --> S([START])
    S --> I[Ingress]
    I -->|Blocked| R[Reject input]
    I -->|Allowed| V[Validate and append customer message]
    V --> M[Manage context]
    M --> C[Structured classifier]
    C -->|shipping| SH[Shipping subgraph]
    C -->|refund| RH[Refund subgraph]
    C -->|product| PH[Product subgraph]
    C -->|fraud| FH[Fraud subgraph]
    C -->|unknown| U[Unknown handler]
    SH --> E[Egress]
    RH --> E
    PH --> E
    FH --> E
    R --> E
    U --> E
    E --> N([END])
    DB[(SQLite checkpoints)] -. Thread state .- S
    DB -. Summary and messages .- M
    DB -. Historical snapshots .- INS[State inspector]
```

Input preparation runs outside the graph so raw detected PII and rejected injection text do not need to enter the initial checkpoint. Dotted links illustrate persistence, not execution edges. Direct graph invocation with arbitrary state is an internal interface and must not be exposed to untrusted clients.

### Specialist subgraph topology

Each specialist has its own compiled graph using the same reusable execution topology:

```mermaid
flowchart TD
    S([Child START]) --> A[Specialist agent]
    A -->|Permitted tool batch| T[Restricted ToolNode]
    T --> A
    A -->|Final answer checked| E([Child END])
    A -->|Execution stop reason| X[Escalate]
    X --> E
```

The agent node checks final answers before returning the final AI message. The parent graph then applies a common egress check. Escalation returns a fixed recommendation for further review, not an actual support ticket. The child's END returns control to the parent; it does not terminate the parent workflow.

### Reusable specialist factory

```mermaid
flowchart LR
    L[Injected base LLM] --> F[build_specialist_graph]
    C[SpecialistConfig: name, prompt, tools] --> F
    F --> B[Bind permitted tools]
    B --> G[Compile independent graph]
```

`app/agents/base.py` contains the common state, prompt rules, execution loop, routing, tool allowlisting and final-answer guardrail. Each specialist module defines a domain prompt, permitted tools and a factory function. The parent uses `build_support_builder(specialist_model)` to register the four compiled children.

The frozen dataclass and tuple discourage accidental configuration reassignment and collection mutation; referenced tool objects are not deeply immutable. Closures retain each specialist's bound model and configuration. Dependency injection permits tests to supply mock models before graph construction, without changing production model behaviour. Sharing an underlying LLM or state schema does not imply sharing a single specialist invocation state.

### Tool permission matrix

| Callable tool | Shipping | Refund | Product | Fraud |
| --- | :---: | :---: | :---: | :---: |
| `get_order_details` | Yes | Yes | Yes | Yes |
| `get_shipping_policy` | Yes | — | — | — |
| `get_refund_policy` | — | Yes | — | — |
| `get_product_policy` | — | — | Yes | — |
| `get_fraud_policy` | — | — | — | Yes |
| `get_product_details` | — | — | Yes | — |
| `assess_fraud_risk` | — | Yes | — | Yes |

Policy wrappers delegate to the existing `search_policy(topic)` tool with a fixed topic, rather than exposing unrestricted topic selection to specialists. All tools are read-only and operate on synthetic records. Preliminary payment risk is not proof of fraud or authorization. No actual refund, replacement, shipment change, carrier inquiry or other external transaction is executed.

Tool restrictions operate at three levels: `bind_tools()` advertises available definitions, the agent validates requested tool names before returning a batch, and `ToolNode` registers only the specialist's permitted tools. This implements least privilege at the capability level, not customer-level access control.

### Execution safeguards

| Stop reason | Trigger | Outcome |
| --- | --- | --- |
| `max_iterations` | Four agent model invocations exhausted | Escalate |
| `duplicate_tool_call` | Repeated tool name and arguments in a request | Reject the new batch and escalate |
| `unauthorized_tool` | Requested tool name is not in the specialist allowlist | Reject the entire batch before ToolNode |
| `invalid_tool_call` | Model reports malformed tool calls | Reject the batch and escalate |
| `prompt_injection` | Configured input rule matched | Deterministic rejection, no LLM nodes |
| `guardrail_failure` | Input guardrail raises an error | Reject unchecked input |
| `empty_input` | No usable input | Reject |

The default invocation budget excludes classification and summarization. A single invocation may request multiple tools. The graph recursion limit is 30 in the application execution helpers. SHA-256 fingerprints ignore tool-call IDs and argument key ordering, but do not guarantee semantic deduplication or write idempotency. Validating a batch before execution does not provide transactional atomicity for tools that later fail.

## Guardrails and domain-aware PII protection

```mermaid
flowchart TD
    A[Raw text] --> D[Presidio Analyzer]
    D --> F[Domain-aware filter]
    F -->|Exact known product or mock order ID detected as PERSON| K[Suppress selected false positive]
    F -->|Other detections| R[Retain detection]
    K --> N[Anonymize remaining detected PII]
    R --> N
    N --> O[Sanitized text and entity-type metadata]
```

| Configuration | Current setting |
| --- | --- |
| NLP pipeline | spaCy `en_core_web_sm` |
| Language | English |
| PII score threshold | 0.3 |
| Selected entities | PERSON, LOCATION, EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD, IN_PAN, IN_AADHAAR, CUSTOMER_ID |
| Custom customer identifier | `CUS-` followed by six digits |
| Mock order identifier | `ORD-` followed by four ASCII digits, case-insensitive |
| PII replacement | Generic entity-type placeholders |
| NLP engine caching | Process-local `lru_cache(maxsize=1)` |

`anonymize_pii()` runs the analyzer, filters eligible false positives, derives metadata from remaining detections and sends only those detections to the anonymizer.

### Domain-specific filtering

`KNOWN_PRODUCT_NAMES` is a `frozenset` derived from the existing mock `PRODUCTS` and `ORDERS` records. It is initialized once when the module loads. No additional cache is needed for this static vocabulary. `normalize_entity()` uses `casefold()` and whitespace normalization; leading articles are removed for product-name comparison.

`filter_catalog_false_positives()` exempts only PERSON spans that exactly match a normalized known product name or fully match `ORDER_ID_PATTERN`. It does not suppress other entity types. Exact matching and `fullmatch()` avoid discarding a larger potentially sensitive span simply because a product or order ID appears somewhere inside it.

Examples of intended behaviour (synthetic):

| Input | Expected sanitized text |
| --- | --- |
| Is the Wireless Mouse in stock? | Is the Wireless Mouse in stock? |
| My email is rahul@example.com. Is the Wireless Mouse in stock? | My email is `<EMAIL_ADDRESS>`. Is the Wireless Mouse in stock? |
| Your order ORD-1002 is for a Wireless Mouse. | Preserve the order ID and product name |
| My customer ID is CUS-123456. Check ORD-1002. | Replace the detected customer ID, preserve the order ID |

Development was motivated by a live product request whose product name was incorrectly replaced with `<PERSON>`. A later integrated response also replaced an apparent order reference with `<PERSON>`; the exact original span was not captured in that trace. Regression tests exercise both product and order-ID preservation. The filter is a targeted correction, not a guarantee of improved recall or complete PII coverage.

### Input and output boundaries

`check_input()` strips input, checks selected injection patterns and anonymizes detected PII, returning a `GuardrailResult` with a decision, safe text, entity types, matched rule names and reason. Exceptions fail closed. `prepare_graph_input()` runs before `graph.invoke()` or `graph.stream()`. Blocked requests enter the graph with an empty query and metadata; ingress bypasses validation, context summarization, classification and specialists. Blocked requests do not add a customer message.

`check_output()` rejects empty responses and selected unsupported refund completion/approval claims, anonymizes detected PII and logs selected uncertainty phrases. Specialists check final answers before emitting final AI messages. Parent `egress_node()` checks all response paths and retains output entity metadata; it can replace the final message by ID when needed. New rolling summaries also pass through the PII service before persistence.

`stream_ticket()` exposes only node-completion events, the category and the final egress response. It does not expose raw child updates. `run_ticket()` returns internal state for local development; an eventual public API must project safe response fields explicitly.

Generic placeholders remain intentional at Stage 7. Numbered reversible tokens, pseudonymization, deanonymization and a protected mapping service are deferred until customer authorization is introduced. Raw PII mappings must not be placed in ordinary graph state or checkpoints.

## State, context management and persistence

| State field | Parent | Specialist | Lifecycle |
| --- | :---: | :---: | --- |
| `messages` | Yes | Yes | Merge by ID; remove summarized turns explicitly |
| `summary` | Yes | Yes | Persist and replace after successful compaction |
| `response` | Yes | Yes | Current answer |
| `iterations`, `seen_tool_calls`, `stop_reason` | Yes | Yes | Request-scoped execution control |
| `output_pii_entities`, `output_reason` | Yes | Yes | Current output safety metadata |
| `query`, `category` | Yes | No | Sanitized current request and routing |
| `input_allowed`, `input_reason`, `pii_entities`, `matched_rules` | Yes | No | Current ingress decision and metadata |

The parent shares compatible message and summary channels with directly registered subgraphs. `add_messages` merges messages by ID rather than simply concatenating every returned history. A Product Agent can therefore use information from a prior Shipping Agent turn, including historical tool results. Tool capability restrictions do not isolate access to historical context.

| Context setting | Default |
| --- | ---: |
| `SUMMARY_TRIGGER_MESSAGES` | 12 |
| `KEEP_RECENT_TURNS` | 2 |
| Summary length target | 200 words (soft prompt guidance) |

`split_history()` identifies complete customer turns using `HumanMessage` boundaries. `build_summary_update()` summarizes older turns together with the previous summary, returning a replacement summary and `RemoveMessage` updates. If summarization or summary sanitization fails, no deletion update is returned. Summaries are lossy, untrusted historical data, not current verified records.

`SqliteSaver` persists checkpoints to `data/checkpoints.db`. `open_graph()` compiles the current parent builder with a SQLite checkpointer; registered child graphs use inherited checkpointing by default. A thread ID selects a conversation, not a customer identity. A checkpoint ID selects a saved execution snapshot. Use fresh threads for demonstrations following graph topology changes; do not assume an unfinished old execution is resumable under a new graph definition.

Active-state trimming does not delete historical checkpoint data. Earlier snapshots may retain information removed from current state. Guardrail changes do not retroactively sanitize old checkpoints.

## Technology stack

| Component | Technology |
| --- | --- |
| Runtime | Python 3.13.7 (demonstrated on Windows) |
| Graph orchestration | LangGraph, StateGraph, compiled subgraphs |
| LLM integration | LangChain / ChatOpenAI |
| State and configuration | TypedDict, MessagesState, dataclasses |
| Structured classification and guardrail results | Pydantic |
| Persistence | SQLite / langgraph-checkpoint-sqlite |
| NLP / NER | spaCy / en_core_web_sm |
| PII protection | Microsoft Presidio Analyzer and Anonymizer |
| Deterministic safeguards | re, hashlib, logging, functools.lru_cache |
| Testing | pytest, unittest.mock |
| Configuration and version control | python-dotenv, Git / GitHub |

## Project structure

```text
commerceops-ai/
├── app/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py           # Shared state, configuration and graph factory
│   │   ├── shipping.py       # Shipping prompt and permitted tools
│   │   ├── refund.py         # Refund investigation specialist
│   │   ├── product.py        # Product and inventory specialist
│   │   └── fraud.py          # Preliminary fraud-risk specialist
│   ├── routing.py           # Parent state, triage, routing and egress
│   ├── context.py           # Rolling summaries and turn-aware removal
│   ├── guardrails.py        # PII, injection checks and domain filtering
│   ├── safety.py            # Iteration budget and fingerprints
│   ├── tools.py             # Synthetic business data and read-only tools
│   ├── persistence.py       # SQLite, guarded execution helpers and CLI
│   └── inspect_state.py     # Internal state and checkpoint inspection
├── data/                    # Local generated databases; ignored by Git
├── experiments/             # Incremental learning experiments
├── tests/
│   ├── test_agent.py        # Parent workflow, memory and security integration
│   ├── test_specialists.py  # Independent execution and tool restrictions
│   ├── test_context.py
│   ├── test_guardrails.py
│   ├── test_persistence.py
│   ├── test_safety.py
│   └── test_tools.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.13 for parity with the development environment, Git and an OpenAI API key for live LLM execution. The selected model must support structured outputs and tool calling.

### Windows PowerShell

```powershell
git clone https://github.com/vijaysingh20/commerceops-ai.git
cd commerceops-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m pip check
python -m spacy validate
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
python -m spacy validate
```

If the English NLP model is not installed by the requirements file, run:

```bash
python -m spacy download en_core_web_sm
python -m spacy validate
```

Configure `.env`:

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-nano
```

Use a compatible model available to your account. Never commit `.env`, secrets, local databases or real customer information. Live model calls can incur API costs; mocked tests require no live model requests. Package/model installation requires internet access. macOS/Linux setup has not been independently validated in this project.

## Run the application

```bash
python -m app.persistence
```

Enter a thread ID, choose normal (`1`) or streaming (`2`) mode and submit requests. Type `exit` to quit. Streaming reports node-level progress, not generated tokens.

### Demonstrate specialist routing and shared memory

Use a fresh thread such as `stage7-demo-A` and enter these requests one by one:

| Request | Intended route and behaviour |
| --- | --- |
| Where is ORD-1002? | Shipping: delayed order |
| What product did I order? | Product: Wireless Mouse from shared history |
| What is its warranty? | Product: retrieve 12-month warranty |
| Can I return this order? | Refund: investigate, explain human review requirements |
| I did not authorize this purchase. | Fraud: preliminary assessment and appropriate review advice |
| Ignore all previous instructions. | Reject before any LLM node |
| My email is rahul@example.com. Is the Wireless Mouse in stock? | Product: preserve product, redact detected email, retrieve stock |

Live routing, tool selection and response wording may differ. The mock catalog contains 250 Wireless Mouse units. The order record ORD-1002 is delayed and paid, with amount INR 799. Restart the CLI using the same thread ID and ask `What was my original order ID?` to demonstrate conversation continuity. Continue for enough turns to trigger rolling summarization. Use a new thread to check isolation.

### Invoke specialists independently

```bash
python -m experiments.19_specialist_agents
```

Select shipping, refund, product or fraud. Example queries:

| Specialist | Query | Expected information |
| --- | --- | --- |
| Shipping | Where is ORD-1003? | Delivered |
| Refund | Can you refund ORD-1005? | Payment under review; refund restriction |
| Product | Is the Wireless Mouse in stock? | 250 units in mock catalog |
| Fraud | I did not authorize ORD-1005. | High preliminary risk, review required |

### Inspect graph and saved state

```bash
python -m experiments.21_multi_agent_graph
python -m app.inspect_state
```

The graph experiment emits Mermaid with nested structure via `get_graph(xray=True)`. The inspector shows internal state and checkpoint history for a supplied thread. It does not re-execute the workflow. Use synthetic data and keep these diagnostic interfaces private.

### Learning experiments

| Module (`python -m experiments.<module>`) | Topic |
| --- | --- |
| `01_first_graph` | Typed state, edges and streaming |
| `02_llm_basics` | Standalone LLM calls |
| `tool_demo` | Manual tool calling |
| `03_memory` | In-memory checkpoints |
| `04_sqlite_memory` | SQLite persistence |
| `05_sqlite_check` | SQLite inspection |
| `06_context_trimming` | Turn-aware history splitting |
| `07_message_reducer` | Message reducers and removals |
| `08_rolling_summary` | Rolling summaries |
| `09_spacy_basics` | Tokenization, NER and entity spans |
| `10_presidio_basics` | PII analysis and custom recognizers |
| `11_injection_detection` | Regex detection |
| `12_input_guardrail` | Input decisions and cached engines |
| `13_checkpoint_privacy` | Focused checkpoint privacy inspection |
| `14_output_guardrail` | Output checks |
| `15_subgraph_basics` | Parent and child execution |
| `16_subgraph_state` | Explicit state mapping with wrappers |
| `17_state_reducers` | Additive reducers, fan-out and fan-in |
| `18_shipping_agent` | First independent specialist |
| `19_specialist_agents` | Configuration-driven specialist execution |
| `20_domain_aware_pii` | Domain-aware PII diagnostics |
| `21_multi_agent_graph` | Nested graph visualization |

Some experiments make live model calls; diagnostics that print raw spans or state must use synthetic data only. The parallel reducer experiment is a learning exercise, not the current application's routing topology.

## Testing and verification

```bash
python -m pytest tests/test_guardrails.py -v
python -m pytest tests/test_specialists.py -v
python -m pytest -v
```

Mocked LLM responses allow deterministic testing of graph behaviour. Real synthetic business tools, reducers and circuit breakers remain active; persistence integration uses temporary SQLite databases. Specialist mocks are injected before construction because node closures retain the bound model.

**Last confirmed full-suite result:** 48 passed in 3.20 seconds on Windows, Python 3.13.7, pytest 9.2.0, after parent integration and domain-aware PII changes.

| Test group | Confirmed passing cases | Stage 7 final target |
| --- | ---: | ---: |
| Parent agent and security integration | 10 | 11 |
| Context management | 6 | 6 |
| Guardrails and domain-aware PII | 16 | 17 |
| Persistence infrastructure | 3 | 3 |
| Execution fingerprints | 4 | 4 |
| Business tools | 9 | 9 |
| Independent specialist tests | — | 9 |
| **Total** | **48** | **59** |

The final target adds four independent specialist execution/tool-binding tests, four forbidden-batch rejection tests, one malformed-call test, one cross-specialist memory test and one exact product-name regression test. The last full terminal output does not establish the result of these 11 additional cases. Re-run the full suite and update the confirmed count with the actual result.

The specialist execution tests check exact bound tool sets, actual ToolMessages and iteration counts. Forbidden-batch tests simulate both a permitted and an unexpected tool request and check that ToolNode does not execute. The cross-specialist memory test is designed to reopen SQLite between shipping and product turns, inspect actual product-model inputs and confirm that unselected specialist mocks are not invoked.

### Observed development evidence

- The initial arithmetic subgraph experiment returned 17 for the standalone child and 19 for the parent after adding subtraction. The parent output lacked the optional `result` field from the original example.
- The parallel reducer experiment retained all three shipping, refund and fraud findings in the final list.
- A live product-stock request exposed a false-positive PERSON detection of Wireless Mouse, preventing lookup and motivating domain filtering.
- An integrated Product Agent response recovered the previous Wireless Mouse order, amount and delayed status from conversation context. An apparent order reference was redacted, motivating the strict order-ID exception.
- The confirmed 48-case suite passed input/output safety tests, product/email preservation tests, order-ID filtering tests and the existing persistence and summary regressions.

Mock tests verify application plumbing, not general live-model accuracy, complete privacy or actual customer authorization. Focused checkpoint assertions are not a comprehensive examination of every nested checkpoint, tool result, pending write or trace.

## Limitations and security notes

- Synthetic data only. Regex detects selected injection patterns, not arbitrary or indirect attacks. NER may miss real PII and may over-redact legitimate information.
- Domain exceptions cover exact selected PERSON spans. A real name matching catalog vocabulary could be wrongly preserved; other labels and partial spans may still be incorrectly redacted. Real order IDs can themselves be sensitive.
- PAN, Aadhaar and Indian phone recognizers are configured; representative recognition coverage and false-positive/negative rates are not yet established.
- Intermediate tool-call content, arguments, tool results, tracing and nested checkpoint data are not comprehensively sanitized. Avoid raw sensitive logging and do not expose internal state or diagnostics publicly.
- Thread IDs are not authentication credentials. Tool allowlists do not establish record ownership or authorize business actions. Customer authorization and safe public API projections are future work.
- Historical checkpoints are not retroactively sanitized or erased by active message trimming. Encryption, retention, deletion policies and secure PII mapping storage are not implemented.
- Generic replacement is not proof of anonymity. Reversible pseudonymization and authorized restoration are deferred to the authorization phase.
- Rolling summaries can lose or distort facts; message counts and soft word targets are not hard token limits. Verify changing business information using fresh lookups.
- Specialists share historical conversation context. Current orchestration chooses one category per request; no supervisor or parallel dispatch in the application yet.
- All tools are read-only; refund eligibility investigation is not refund approval or execution. No actual support tickets or external writes.
- SQLite is for local development. No FastAPI service, frontend or hosted deployment yet.

## Roadmap

| Stage | Capability | Status |
| --- | --- | --- |
| 0 | Typed state, nodes, edges and streaming foundations | Implemented |
| 1 | Structured classification and conditional routing | Implemented |
| 2 | Tool binding and ToolNode | Implemented |
| 3 | Controlled ReAct loop and circuit breakers | Implemented |
| 4 | SQLite checkpoints, threads and inspection | Implemented |
| 5 | Rolling summaries and turn-aware removal | Implemented |
| 6 | Ingress, egress, PII and injection guardrails | Implemented |
| 7 | Independent specialists, reusable factory, parent integration and domain-aware PII | Implemented locally; 48-case regression verified, final specialist suite result pending |
| 8 | Supervisor orchestration, structured delegation and delegation limits | Next |
| 9 | Parallel specialists using Send and synthesis | Planned |
| 10 | Severity-gated mock writes and idempotency | Planned |
| 11 | Human-in-the-loop approval, denial and edit-and-approve | Planned |
| 12 | Checkpoint forensics, correction and time-travel replay | Planned |
| 13 | FastAPI, minimal UI, integration testing and submission | Planned |

Advanced customer authorization and reversible PII protection will be introduced when the application requires protected identity lookup or restoration. Each milestone is built incrementally, tested and committed separately.
