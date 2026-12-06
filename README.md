# CommerceOps AI

A multi-agent e-commerce order support platform being developed incrementally with Python, LangGraph and LangChain for Phase 3 of the AI Engineering Masters Program.

**Domain:** E-Commerce Order Support Agent  
**Current milestone:** Stage 2 — Tool binding and agent tool execution (product lookup match still to verify)  
**Status:** Local development; not deployed. All business data is synthetic, and tools are read-only.

## Overview

CommerceOps AI is designed to classify customer support requests, retrieve order and product information, consult mock support policies and provide grounded responses. Later milestones will introduce specialist agents, durable conversation state, security guardrails, human-approved mock refunds and checkpoint forensics.

The project focuses on learning agent orchestration and production control patterns, not on building an online store or integrating real payment systems.

## Current capabilities

- Typed graph state, input validation and sequential execution.
- LLM-based classification into `shipping`, `refund`, `product`, `fraud` or `unknown`, using Pydantic structured output.
- Conditional routing to category-specific handlers.
- Shared tool-enabled agent for shipping, refund and product queries; fraud remains a stub and unknown requests receive an out-of-domain response.
- Three read-only tools: `get_order_details`, `search_policy` and `get_product_details`.
- Tool-call execution using LangGraph `ToolNode`, with message history managed by `MessagesState` and its message reducer.
- Graph streaming experiments using `updates` and `values` modes.
- Preliminary classification evaluation and recorded tool-result counting.

## Architecture (current)

```mermaid
flowchart TD
    S([START]) --> V[Validate query]
    V --> C[LLM classifier]
    C -->|shipping| SH[Shipping handler]
    C -->|refund| RH[Refund handler]
    C -->|product| PH[Product handler]
    C -->|fraud| FH[Fraud stub]
    C -->|unknown| UH[Unknown handler]
    SH --> A[Shared tool-enabled agent]
    RH --> A
    PH --> A
    A -->|Tool calls requested| T[ToolNode]
    T --> A
    A -->|No tool calls| F[Finalize response]
    F --> E([END])
    FH --> E
    UH --> E
```

The model chooses a category and can request tools. Application code controls routing and executes the requested Python functions. Tool results are added to message history and passed back to the model. The agent and tools form a cycle; custom iteration and duplicate-call safeguards are planned for Stage 3.

### Technology stack

| Technology | Purpose |
| --- | --- |
| Python (3.11+ recommended) | Application logic and type annotations |
| LangGraph | Stateful graph execution, conditional routing and tool orchestration |
| LangChain / LangChain Core | Model interfaces, messages and tool definitions |
| OpenAI via `langchain-openai` | Configurable LLM for classification and tool selection |
| Pydantic | Runtime validation of structured model output |
| python-dotenv | Local environment configuration |
| Git | Incremental development and version control |
| Python dictionaries | Synthetic order, policy and product data |

## Project structure

```text
commerceops-ai/
├── app/
│   ├── __init__.py
│   ├── routing.py          # Classifier, handlers and agent graph
│   ├── tools.py            # Mock business data and read-only tools
│   └── tool_demo.py        # Manual tool-calling experiment
├── experiments/
│   ├── 01_first_graph.py   # Graph fundamentals and streaming
│   └── 02_llm_basics.py    # Standalone model invocation
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Local setup

Prerequisites: Python 3.11+ recommended, Git, internet access and an OpenAI API key with access to a model supporting structured output and tool calling. Model API calls may incur charges.

From the project root (clone the repository first if needed), create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your own credentials and chosen model. For example:

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-5-nano
```

The model name above is an example; choose an accessible compatible model. Never commit `.env` or real API keys. The checked-in `.env.example` should contain only placeholders and non-secret defaults.

### Run the project

Execute these commands from the project root with the environment activated:

```bash
python experiments/01_first_graph.py
python experiments/02_llm_basics.py
python -m app.tools
python -m app.tool_demo
python -m app.routing
```

The first script and standalone mock tools do not need live model calls. The remaining LLM experiments and routing application require configured API access. The routing module runs the query or evaluation harness in its `__main__` block.

## Tools

| Tool | Input | Output / purpose |
| --- | --- | --- |
| `get_order_details` | `order_id: str` | Order status, product, amount and payment status, or a not-found result |
| `search_policy` | `topic` (shipping/refund/product/fraud) | Mock company support policy |
| `get_product_details` | `product_name: str` | Product information such as price, warranty and stock, or a not-found result |

The tools are decorated with `@tool` and exposed to the model using `bind_tools()`. The LLM generates structured requests; it does not directly execute Python functions. `ToolNode` executes the requested tools and emits `ToolMessage` results linked to the original tool calls.

## Example queries and expected behavior

| Query | Expected behavior |
| --- | --- |
| Where is ORD-1002? | Retrieve order details and report delayed status |
| What is your refund policy? | Retrieve the mock refund policy |
| What is the status of ORD-1004 and can I get a refund? | Retrieve relevant order and policy information; no refund execution |
| Where is ORD-9999? | Report that the order was not found |
| Where is my order? | Ask for an order ID rather than invent one |
| I don't want a refund, just tell me where ORD-1002 is. | Route to shipping and look up the order |
| Who is the prime minister? | Route to the unknown handler |
| Is the Wireless Mouse currently in stock? | Request a product lookup and report only what the catalog supports |

## Verification and current limitations

Development-run results (not an independent audit):

| Milestone | Observed result |
| --- | --- |
| Stage 0: keyword routing | 5/5 classification examples passed |
| Stage 0: streaming | Node updates and accumulated state snapshots observed |
| Stage 1: LLM routing | 10/10 expected categories matched (100% on a small development dataset) |
| Stage 2: tool execution | 7 recorded tool results across 8 queries |

The small classification dataset is a sanity check, not evidence of production accuracy. Recorded tool results include unsuccessful lookups. Per-query tool-call traces should be checked when testing behavior.

Current limitations:

- Synthetic in-memory business data; no actual commerce integrations.
- Shared tool-enabled agent rather than independent specialist subgraphs.
- Single-category classification; no multi-agent coordination yet.
- Product lookup relies on exact normalized keys. Verify a successful lookup and an unknown-product lookup.
- No durable checkpoint persistence, complete guardrails, customer authentication/authorization or human approval workflow yet.
- No write tools or real refund processing. Mock refund execution will only be added with controlled approval and idempotency.
- Custom agent iteration limits and duplicate-call detection are not yet implemented.
- No FastAPI layer or UI yet; no hosted deployment.

## Development roadmap

| Stage | Capability | Status |
| --- | --- | --- |
| 0 | Foundations: state, nodes, edges, validation and streaming | Implemented |
| 1 | LLM classification and conditional routing | Implemented |
| 2 | Tool binding, manual tool calling and ToolNode | Implemented; product lookup verification pending |
| 3 | Controlled ReAct loop, iteration limits and duplicate-call detection | Planned |
| 4 | SQLite checkpoint persistence and threading | Planned |
| 5 | Context management, summarization and trimming | Planned |
| 6 | PII, prompt-injection and egress guardrails | Planned |
| 7 | Independently testable specialist subgraphs | Planned |
| 8 | Supervisor orchestration and delegation limits | Planned |
| 9 | Parallel specialists using Send and synthesis | Planned |
| 10 | Severity-gated mock write operation and idempotency | Planned |
| 11 | Human-in-the-loop approve, deny and edit-and-approve | Planned |
| 12 | Checkpoint forensics, correction and time-travel replay | Planned |
| 13 | FastAPI, minimal UI, integration testing and submission | Planned |

Each milestone is developed, tested and committed separately. Documentation is updated alongside the implementation.

