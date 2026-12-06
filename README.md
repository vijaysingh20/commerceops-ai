# CommerceOps AI

A multi-agent e-commerce order support platform, built step by step with Python, LangGraph and LangChain for Phase 3 of the AI Engineering Masters Program.

| | |
| --- | --- |
| **Domain** | E-commerce order support agent |
| **Current milestone** | Stage 3: controlled ReAct loop with circuit breakers |

## Overview

CommerceOps AI classifies customer support requests, looks up orders, products and mock support policies, and answers from what it found. Later stages add specialist subagents, durable state, guardrails, human-approved mock refunds and checkpoint forensics.


## Current capabilities

- **Validation and typed state.** `SupportState` extends `MessagesState` and adds the query, category, response and loop-control fields.
- **LLM classification.** Each query is sorted into `shipping`, `refund`, `product`, `fraud` or `unknown`, using Pydantic structured output.
- **Conditional routing.** Shipping, refund, product and fraud queries go to a shared tool-enabled agent. Unknown queries get an out-of-domain reply.
- **Four read-only tools**, run through LangGraph's `ToolNode` (see [Tools](#tools)).
- **Controlled ReAct loop (Stage 3)** with two circuit breakers:
  - **Iteration limit.** The agent stops after `MAX_ITERATIONS` (default 4) model turns.
  - **Duplicate-call detection.** Each tool call gets a SHA-256 fingerprint of its tool name and arguments, with keys sorted, so call IDs and key order don't change it. A repeated fingerprint stops the loop.
  - A tripped breaker records a `stop_reason` and sends the request to an `escalate` node, which hands off to a human instead of guessing.
- **Unit tests** for the tools, the fingerprinting and the agent loop, using mocked LLMs so no API calls are made.

## Architecture

```mermaid
flowchart TD
    S([START]) --> V[validate]
    V --> C[classify<br/>LLM structured output]
    C -->|shipping| SH[shipping_handler]
    C -->|refund| RH[refund_handler]
    C -->|product| PH[product_handler]
    C -->|fraud| FH[fraud_handler]
    C -->|unknown| UH[unknown_handler]
    SH & RH & PH & FH --> A[agent<br/>iteration + duplicate checks]
    A -->|tool calls| T[ToolNode]
    T --> A
    A -->|no tool calls| F[finalize]
    A -->|stop_reason set| X[escalate]
    F --> E([END])
    X --> E
    UH --> E
```

The model picks the category and asks for tools. Application code owns the routing, runs the tools and enforces the loop limits. Tool results go back into the message history for the next agent turn.

| Stop reason | Trigger | Outcome |
| --- | --- | --- |
| `None` | Model answers without tool calls | `finalize` returns the model's answer |
| `max_iterations` | `iterations >= MAX_ITERATIONS` | `escalate` returns a hand-off message |
| `duplicate_tool_call` | A tool call repeats an earlier fingerprint | `escalate` returns a hand-off message |

LangGraph's `recursion_limit` (30 in `__main__`) is a second safety net if the custom breakers fail.

## Tools

| Tool | Input | Returns |
| --- | --- | --- |
| `get_order_details` | `order_id` (case-insensitive) | Status, product, amount, payment status, or `found: False` |
| `search_policy` | `topic`: shipping / refund / product / fraud | The mock policy text |
| `get_product_details` | `product_name` (case-insensitive exact match) | Price, warranty, stock and `in_stock`, or `found: False` |
| `assess_fraud_risk` | `order_id` | Severity `high` / `low` / `unknown` and `requires_review`, based on payment status. It never confirms fraud. |

The tools use the `@tool` decorator and are given to the model with `bind_tools()`. The model only produces structured call requests. `ToolNode` runs them and returns `ToolMessage` results tied to each call ID.

## Project structure

```text
commerceops-ai/
├── app/
│   ├── routing.py        # State, classifier, handlers, agent loop and graph
│   ├── tools.py          # Mock orders/products/policies and read-only tools
│   ├── safety.py         # MAX_ITERATIONS and tool-call fingerprinting
│   └── tool_demo.py      # Manual tool-calling experiment
├── experiments/
│   ├── 01_first_graph.py # Graph fundamentals and streaming
│   └── 02_llm_basics.py  # Standalone model call
├── tests/
│   ├── test_tools.py     # Tool behaviour, normalization, not-found cases
│   ├── test_safety.py    # Fingerprint stability and uniqueness
│   └── test_agent.py     # Normal run, duplicate call and iteration limit
├── .env.example
└── requirements.txt
```

## Setup

You need Python 3.11+, Git and an OpenAI API key for a model that supports structured output and tool calling. Model calls may cost money.

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt pytest
Copy-Item .env.example .env
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
cp .env.example .env
```

Then set your values in `.env`:

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-nano   # example; any compatible model
```

Never commit `.env`. Keep only placeholders in `.env.example`.

## Running

Run these from the project root with the virtual environment active:

| Command | Needs API key | What it does |
| --- | --- | --- |
| `python -m pytest -q` | No | Runs the test suite with mocked LLMs |
| `python -m app.tools` | No | Calls the mock tools directly |
| `python experiments/01_first_graph.py` | No | Graph basics and streaming modes |
| `python experiments/02_llm_basics.py` | Yes | Single model call |
| `python -m app.tool_demo` | Yes | Manual tool-calling loop |
| `python -m app.routing` | Yes | Full graph on a sample query. Prints iterations, stop reason and fingerprints. |

## Example queries

| Query | Expected behaviour |
| --- | --- |
| Where is ORD-1002? | Looks up the order and reports it as delayed |
| What is your refund policy? | Returns the mock refund policy |
| What is the status of ORD-1004 and can I get a refund? | Order and policy lookups; no refund is processed |
| Where is ORD-9999? | Reports that the order was not found |
| Where is my order? | Asks for an order ID instead of making one up |
| I don't want a refund, just tell me where ORD-1002 is. | Routes to shipping despite the word "refund" |
| Is the Wireless Mouse in stock? | Product lookup; reports price, warranty and stock |
| Someone made a purchase on ORD-1005 I didn't authorize. | Routes to fraud; risk check reports high severity |
| Who is the prime minister? | Out-of-domain reply |

## Verification

These are results from development runs, not an independent audit.

| Stage | Result |
| --- | --- |
| 0: keyword routing and streaming | 5/5 classification examples; node updates and state snapshots observed |
| 1: LLM routing | 10/10 categories matched on a small development set |
| 2: tool execution | 7 tool results recorded across 8 queries; product lookup now covered by tests |
| 3: circuit breakers | `test_tools.py` and `test_safety.py`: 13/13 pass. 

The classification set is a quick check, not evidence of production accuracy.

## Limitations

- In-memory synthetic data; no real commerce systems are connected.
- One shared agent instead of separate specialist subgraphs.
- Each query gets exactly one category; no multi-agent coordination yet.
- Product lookup needs an exact name match after lowercasing (for example, "mouse" will not find "wireless mouse").
- No checkpointing, authentication, PII or prompt-injection guardrails, or human approval yet.
- No write tools and no refund execution.
- No API layer, UI or deployment.

## Roadmap

| Stage | Capability | Status |
| --- | --- | --- |
| 0 | Foundations: state, nodes, edges, validation, streaming | ✅ Done |
| 1 | LLM classification and conditional routing | ✅ Done |
| 2 | Tool binding, manual tool calling, ToolNode | ✅ Done |
| 3 | Controlled ReAct loop: iteration limit and duplicate-call detection | ✅ Done |
| 4 | SQLite checkpoint persistence and threads | Next |
| 5 | Context management: summarizing and trimming | Planned |
| 6 | PII, prompt-injection and egress guardrails | Planned |
| 7 | Specialist subgraphs that can be tested on their own | Planned |
| 8 | Supervisor orchestration and delegation limits | Planned |
| 9 | Parallel specialists with `Send`, plus synthesis | Planned |
| 10 | Severity-gated mock write operation with idempotency | Planned |
| 11 | Human-in-the-loop: approve, deny, edit-and-approve | Planned |
| 12 | Checkpoint forensics, correction and time-travel replay | Planned |
| 13 | FastAPI, minimal UI, integration tests, submission | Planned |

Each stage is built, tested and committed separately, and this README is updated with it.
