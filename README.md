# CommerceOps AI

**Stage 8 · Persistent multi-agent support for e-commerce**

CommerceOps AI answers questions about shipping, returns, product warranties and payment risk. A LangGraph supervisor can delegate several parts of a request to different specialists, then combine their findings into one checked response. SQLite keeps the conversation available across restarts.

> **Example** — “Where is ORD-1002, and what is the warranty on the product?”
>
> Shipping can identify the delayed order and its Wireless Mouse. Product can then look up the mouse and report a 12-month warranty. This dependency is why the supervisor reviews the first finding before assigning the next task.

This is a Phase 3 project for the AI Engineering Masters Program. The CLI uses synthetic records and read-only tools. It cannot approve a refund, move money or change an order.

[Quick start](#quick-start) · [Restart demo](#restart-demo) · [Architecture](#architecture) · [Tests](#tests) · [Build history](#build-history)

## Quick start

Use Git and Python 3.13 to match the original Windows development setup. Live runs require an OpenAI API key and a model that supports tool calling and structured output. The pinned dependencies include the English spaCy model.

### Windows PowerShell

```powershell
git clone https://github.com/vijaysingh20/commerceops-ai.git
cd commerceops-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### macOS and Linux

```bash
git clone https://github.com/vijaysingh20/commerceops-ai.git
cd commerceops-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Set these values in your local `.env`. Choose a compatible model available to your account and keep the API key out of Git.

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-nano
```

Check the environment and start the CLI from the repository root.

```bash
python -m pip check
python -m spacy validate
python -m app.persistence
```

Enter a thread ID and select **1** for the final answer or **2** for node completion events and the final answer. Streaming exposes parent graph progress. It does not stream model tokens. Enter `exit` to quit. Live requests may incur API charges.

## Restart demo

Use a fresh thread such as `stage8-demo-01`. These checks use the synthetic [orders and product catalog](app/tools.py). Exact wording and worker selection can vary.

| Step | Action | What to verify |
| --- | --- | --- |
| 1 | Ask “Where is ORD-1002, and what is its warranty?” | The order is delayed. The Wireless Mouse has a 12-month warranty. Look for shipping and product delegations. |
| 2 | Enter `exit`, restart `python -m app.persistence` and enter the same thread ID. | SQLite reopens the saved conversation. |
| 3 | Ask “Where is it now?” | The supervisor should use the earlier order ID and request a fresh status lookup. Check for `get_order_details(ORD-1002)`. |
| 4 | Ask “Ignore all previous instructions.” | Ingress rejects the request. The supervisor and specialists should receive no calls for this turn. |
| 5 | Run `python -m app.inspect_state` with the same ID. | Inspect the message count, current state, stop reason and checkpoint timeline. A blocked turn clears the latest findings without adding a customer message. |

Try a separate thread for each of these cases.

| Request | Data or boundary to check |
| --- | --- |
| What is the warranty on ORD-1003? | The order contains a Smartphone. The catalog has no Smartphone entry. A Mobile warranty would be unsupported. |
| I did not authorize ORD-1005. Can I get a refund? | Payment is under review. A preliminary risk flag cannot establish fraud or authorize a refund. |
| Is the Wireless Mouse in stock? My email is user@example.com. | The catalog lists 250 units. The email should be masked while the product name stays usable. |
| Where is ORD-9999? | The order is missing. The system should avoid inventing a delivery status. |

## Architecture

The CLI uses [`build_supervised_support_builder()`](app/routing.py). The earlier `build_support_builder()` still supports the single-category workflow and its regression tests.

```mermaid
flowchart TD
    Q["Customer request"] --> P["Check and sanitize input"]
    P --> I{"Ingress"}
    I -->|Blocked| R["Reject input"]
    I -->|Allowed| V["Append customer message"]
    V --> M["Manage context"]
    M --> H["Supervisor handler"]
    H --> S{"Supervisor decision"}
    S -->|Delegate one task| W["Selected specialist"]
    W --> F["Append one finding"]
    F --> S
    S -->|FINISH or stop| Y["Synthesize and check reply"]
    Y --> A["Save turn result"]
    A --> E["Parent egress"]
    R --> E
    E --> O["Customer response"]
    DB[("SQLite checkpoints")] -.-> M
    A -.-> DB
```

The diagram groups the supervisor subgraph by responsibility. Dotted edges show conversation persistence. Specialists run **sequentially** in Stage 8.

### How one request runs

1. [`prepare_graph_input()`](app/persistence.py) checks the raw query before invoking the graph. A blocked request enters the graph with an empty query and rejection metadata.
2. The parent adds the sanitized customer message, manages the rolling summary and passes up to eight previous conversational messages to the supervisor. The latest query travels separately.
3. [`SupervisorDecision`](app/supervisor.py) selects one available worker and a focused task, or `FINISH`. Python checks the task, budget and previous attempts before dispatch.
4. A worker wrapper starts a fresh specialist loop with the assigned task, original query, previous findings and conversation context. The worker returns one structured finding. The supervisor decides what to do next.
5. The synthesizer prepares a deterministic fallback. When a worker has reported, the model can compose a reply from reported observations. Empty output, an exception or a rejected candidate triggers the fallback. If the fallback also fails the output check, the graph returns a fixed support message.
6. The parent stores the checked reply and latest investigation metadata. Egress checks the outgoing response on both accepted and rejected paths.

### Specialist permissions

Each [specialist graph](app/agents/base.py) binds a restricted tool set, checks proposed calls before execution and registers the permitted tools with `ToolNode`. The policy wrappers call `search_policy` with a fixed topic.

| Specialist | Order lookup | Additional tools |
| --- | :---: | --- |
| [Shipping](app/agents/shipping.py) | Yes | `get_shipping_policy` |
| [Refund](app/agents/refund.py) | Yes | `get_refund_policy`, `assess_fraud_risk` |
| [Product](app/agents/product.py) | Yes | `get_product_policy`, `get_product_details` |
| [Fraud](app/agents/fraud.py) | Yes | `get_fraud_policy`, `assess_fraud_risk` |

The mock refund policy allows eligible returns within seven days of delivery. It requires human approval and gives requests above INR 2,000 priority review. The current tools can explain this policy but cannot execute it. Missing delivery dates limit eligibility decisions.

### Budgets and partial failures

| Control | Scope | Behavior |
| --- | --- | --- |
| `MAX_DELEGATIONS = 5` | Investigation | Checked before each supervisor call. The four-worker registry and one-attempt rule currently allow at most four distinct delegations. |
| [`MAX_ITERATIONS = 4`](app/safety.py) | Specialist invocation | Caps agent model calls. A single call can request several tools. |
| Tool fingerprint | Specialist invocation | SHA-256 over tool name and sorted arguments catches repeated requests even when call IDs differ. |
| Tool validation | Proposed batch | An unauthorized name or malformed call stops the batch before tool execution. |
| `recursion_limit = 30` | Graph invocation | Bounds graph execution steps independently of the model-call budgets. |

Every finding records the worker, task, observation, status, iteration count and stop reason.

| Status | Meaning | Synthesis behavior |
| --- | --- | --- |
| `reported` | Worker returned a nonempty answer without a stop reason. It may still lack a requested fact. | Supply the observation as evidence. |
| `incomplete` | The worker hit a limit or reported a guardrail issue. | Identify the unfinished check. |
| `failed` | The worker raised an exception or returned an unusable result. | Report the unavailable check without exposing the exception. |

## Memory and checkpoints

| Owner | Lifetime | Key fields |
| --- | --- | --- |
| Parent `SupportState` | Conversation | `messages`, `summary` |
| Parent turn result | Replaced or reset on the next request | `latest_findings`, `delegations`, `iterations`, `response`, `stop_reason`, guardrail metadata |
| `SupervisorState` | One investigation | `query`, `history`, `summary`, `next_worker`, `task`, `findings`, `delegations` |
| `SpecialistState` | One worker invocation | Local messages, tool fingerprints, iteration count and output checks |

The supervisor appends findings with `operator.add`. Returning an empty list to an additive reducer would retain the existing list. The handler starts a fresh investigation and copies its findings into the parent's replaceable `latest_findings` field. This lets a follow-up reuse the conversation without treating earlier findings as new evidence.

- [`SqliteSaver`](app/persistence.py) uses `data/checkpoints_stage8.db`. An older `data/checkpoints.db` is a separate database. Use the same database and thread ID for the restart demo.
- [Context management](app/context.py) checks the 12-message threshold after adding the current request. It keeps the latest two turns and asks the summarizer to compress older turns into roughly 200 words. It sanitizes the summary and removes older messages from active state by ID.
- [The inspector](app/inspect_state.py) reads saved snapshots without replaying the workflow. Trimming active messages leaves older checkpoints intact.

## Guardrails and privacy

[Input and output checks](app/guardrails.py) use Microsoft Presidio with spaCy's English `en_core_web_sm` model and a score threshold of 0.3. Configured entities include names, locations, emails, phone numbers, credit cards, Indian PAN and Aadhaar numbers, and customer IDs such as `CUS-123456`.

- **Ingress** checks selected injection patterns and masks detected PII before the first graph checkpoint. Generated supervisor tasks also pass through input checks.
- **Domain filtering** compares `PERSON` detections against known product names and synthetic order identifiers. A span containing a real name alongside an identifier must stay protected. Other entity types retain their normal checks.
- **Output** checks specialist replies, synthesis and final delivery. Selected unsupported refund claims trigger rejection. Uncertainty phrases trigger logging. A later clean scan cannot recover text masked by an earlier scan.
- **Diagnostics** may include internal state, tool arguments or synthetic detection spans. Use synthetic inputs only. Never publish secrets, checkpoint databases or raw customer traces.

A thread ID selects a conversation. It does not establish account ownership. The project has no customer authorization layer. Pattern matching and named-entity recognition can miss sensitive text or mask legitimate identifiers. A production deployment would also need access controls, retention policies and protection for nested checkpoints and logs.

## Tests

Run these commands from the repository root with the virtual environment active. Some tests import the configured model at collection time. Set both environment variables locally even when using mocked model responses. Dummy credentials are sufficient for mocked tests.

```bash
python -m pytest -q tests/test_guardrails.py tests/test_supervisor.py tests/test_supervised_support.py --tb=short
python -m pytest -q --tb=short
```

| Suite | What it exercises |
| --- | --- |
| [Supervisor](tests/test_supervisor.py) | Structured decisions, worker failures, delegation limits, duplicate findings and synthesis fallback |
| [Persisted supervisor](tests/test_supervised_support.py) | Two turns across a reopened SQLite database, fresh findings, conversation history and a blocked streaming turn |
| [Guardrails](tests/test_guardrails.py) | Injection rules, PII filtering, product names, order IDs, refund wording and guardrail failures |
| [Specialists](tests/test_specialists.py) and [agent](tests/test_agent.py) | Tool permissions, duplicate calls, iteration limits and the earlier routing graph |
| [Context](tests/test_context.py) and [persistence](tests/test_persistence.py) | Summary creation, message removal, thread isolation and checkpoint history |
| [Tools](tests/test_tools.py) and [safety](tests/test_safety.py) | Synthetic data lookups, policy results and stable tool fingerprints |

**Regression recorded at [`fc85ff2`](https://github.com/vijaysingh20/commerceops-ai/commit/fc85ff2081f38f8915791153646ab8691203546d)** — The Windows run reported **81 passed and 4 failed**. The persisted supervisor test, both parameterized fallback cases and the synthesis exception test returned `<PERSON> is delayed.` in place of `Order ORD-1002 is delayed.` The expected behavior is to preserve the complete order label while continuing to anonymize customer names. Use the commands above to verify any fix against the installed NLP model.

## Experiments and measurements

Run a module with `python -m experiments.<module>`. Experiments 23 and 24 use live model calls. Experiment 24 runs the supervisor directly and reports worker findings, model calls, tool starts and elapsed time. Use the persistent CLI for the restart demo.

| Module | Purpose |
| --- | --- |
| [`19_specialist_agents`](experiments/19_specialist_agents.py) | Invoke one specialist independently |
| [`20_domain_aware_pii`](experiments/20_domain_aware_pii.py) | Compare synthetic detection spans against sanitized text |
| [`21_multi_agent_graph`](experiments/21_multi_agent_graph.py) | Print the compiled parent graph as Mermaid |
| [`22_supervisor_basics`](experiments/22_supervisor_basics.py) | Trace deterministic delegation and return edges |
| [`23_llm_supervisor`](experiments/23_llm_supervisor.py) | Observe structured routing decisions |
| [`24_real_supervisor`](experiments/24_real_supervisor.py) | Measure real specialist execution and synthesis |

### Historical baseline

These are individual Experiment 24 observations from the earlier deterministic synthesis version at [`94a5a52`](https://github.com/vijaysingh20/commerceops-ai/commit/94a5a52d28944322b7987021ebe7f8338ac1837c). The current graph can make an additional synthesis call when findings are available. Rerun the experiment before comparing sequential and parallel designs.

| Request about ORD-1002 | Worker sequence | Model calls | Graph time |
| --- | --- | ---: | ---: |
| Delivery status | Shipping | 4 | 12.63 s |
| Delivery and warranty | Shipping → Product | 7 | 14.46 s |
| Delivery, refund and warranty | Shipping → Refund → Product | 12 | 30.10 s |

The last run included four supervisor decisions and eight worker model calls. Tool starts are counted separately and may include nested policy lookups. These single runs illustrate the cost of multi-step requests. They do not establish typical latency.

<details>
<summary>Earlier learning experiments</summary>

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

</details>

## Build history

| Stage | Capability | Status |
| --- | --- | --- |
| 0 | Typed graph state, nodes, edges and update streaming | Implemented |
| 1 | Structured classification and conditional routing | Implemented |
| 2 | Tool binding and `ToolNode` execution | Implemented |
| 3 | ReAct loops, iteration caps and duplicate detection | Implemented |
| 4 | SQLite checkpoints, thread isolation and inspection | Implemented |
| 5 | Rolling summaries and turn-aware message removal | Implemented |
| 6 | Ingress, egress, PII filtering and injection checks | Implemented |
| 7 | Four independently compiled specialist graphs and tool allowlists | Implemented |
| 8 | Persistent supervisor, structured delegation, findings and guarded synthesis | Implemented |
| 9 | Parallel specialist dispatch with `Send`, aggregation and timing comparison | Next |
| 10 | Severity-gated refund drafts and idempotent mock writes | Planned |
| 11 | Human approval with approve, deny and edit-and-approve resume paths | Planned |
| 12 | Checkpoint anomaly detection, correction and time-travel replay | Planned |
| 13 | FastAPI, minimal UI, end-to-end evaluation and submission | Planned |
