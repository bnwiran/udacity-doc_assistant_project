# Document Assistant: Architecture and Implementation Guide

This project implements a multi-agent document assistant using LangChain + LangGraph. It is designed for three core capabilities:

- Q&A over document content
- Summarization of document sets
- Calculations grounded in retrieved documents

This README explains the implementation decisions in the current codebase, with special focus on state, memory, and structured outputs.

## What This Assistant Is Optimized For

- Financial and healthcare-like document tasks
- Tool-augmented reasoning (search, read, statistics, calculator)
- Deterministic workflow routing through an explicit graph
- Session-aware behavior using both graph checkpoint memory and JSON session persistence

## Quick Start

### Prerequisites

- Python 3.9+
- OpenAI-compatible API key

### Install

```bash
cd <repository_path>
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate
pip install -r requirements.txt
```

### Configure

Create a `.env` (or otherwise provide key via environment variables) with your OpenAI-compatible credentials.

### Run

```bash
python main.py
```

## Project Structure

```text
doc_assistant_project/
|-- src/
|   |-- schemas.py
|   |-- retrieval.py
|   |-- tools.py
|   |-- prompts.py
|   |-- agent.py
|   `-- assistant.py
|-- docs/
|-- logs/
|-- sessions/
|-- main.py
|-- requirements.txt
`-- README.md
```

## Architecture Overview

The graph flow is:

`classify_intent -> {qa | summarization | calculation} -> update_memory -> END`

### Why this design?

1. Intent-first routing reduces prompt ambiguity and keeps tool usage focused.
2. Separate agent nodes allow intent-specific system prompts and response schemas.
3. A shared memory update node centralizes summarization and document tracking logic.
4. The checkpointer allows graph state continuity across invocations.

## Implementation Decisions

## 1) State Is Explicit and Typed

The graph state in `AgentState` (in `src/agent.py`) is a `TypedDict` with fields for:

- User input and conversation messages
- Intent and routing control (`next_step`)
- Memory (`conversation_summary`, `active_documents`)
- Per-turn execution metadata (`tools_used`, `actions_taken`)
- Session identifiers

Two reducer-based fields are key:

- `messages` uses `add_messages` to merge message history properly.
- `actions_taken` uses `operator.add` to accumulate executed node names in order.

This gives you a simple, inspectable audit trail like:

`["classify_intent", "qa_agent"]`

for each turn.

## 2) Memory Uses Two Layers

The implementation intentionally uses both:

1. LangGraph checkpointer memory
2. File-based session persistence

### A. Graph-level memory (checkpointer)

- In `create_workflow`, the graph is compiled with `InMemorySaver()`.
- In `process_message`, `config["configurable"]["thread_id"]` is set to the current session id.
- Because the same `thread_id` is reused per session, graph state can be recalled between turns.

### B. Application-level memory (JSON sessions)

- `DocumentAssistant` stores sessions in `sessions/<session_id>.json`.
- Each successful turn appends the final state snapshot into `conversation_history`.
- `document_context` is updated with a deduplicated union of active documents.

### Why both?

- Checkpointer memory is ideal for graph execution continuity.
- JSON sessions are easy to inspect, backup, and resume independently of runtime memory.

## 3) Structured Outputs Are Enforced at Critical Steps

This project avoids free-form string parsing wherever possible.

### Intent classification

- `classify_intent` uses `llm.with_structured_output(UserIntent)`.
- Schema fields:
   - `intent_type`: one of `qa`, `summarization`, `calculation`, `unknown`
   - `confidence`: float in [0, 1]
   - `reasoning`: short rationale

This strongly stabilizes routing decisions.

### Task responses

- The agent invocation helper receives a response schema and passes it into `create_agent(..., response_format=response_schema)`.
- Current node behavior:
   - `qa_agent` uses `AnswerResponse`
   - `summarization_agent` and `calculation_agent` currently follow the same invocation pattern and state update contract as `qa_agent`

This keeps the pattern consistent and easy to refactor toward strictly intent-specific response schemas.

### Memory updates

- `update_memory` uses `llm.with_structured_output(UpdateMemoryResponse)`.
- It returns:
   - `summary` -> saved to `conversation_summary`
   - `document_ids` -> saved to `active_documents`

Net effect: memory shape remains predictable after every turn.

## 4) Prompt Strategy Is Intent-Aware

Prompt templates are selected by `get_chat_prompt_template(intent_type)` in `src/prompts.py`:

- `qa` -> `QA_SYSTEM_PROMPT`
- `summarization` -> `SUMMARIZATION_SYSTEM_PROMPT`
- `calculation` -> `CALCULATION_SYSTEM_PROMPT`
- fallback -> QA prompt

All prompts share the same message layout:

1. System prompt
2. Chat history (`MessagesPlaceholder`)
3. Current user input

That shared shape simplifies testing and behavior comparison across agents.

## 5) Tooling Choices and Safety

### Available tools

- `calculator(expression)`
- `document_search(...)`
- `document_reader(doc_id)`
- `document_statistics()`

### Calculator safety

The calculator tool permits only numeric characters, whitespace, and basic arithmetic symbols via regex validation before `eval`:

`^[\d\s\+\-\*\/\(\)\.]+$`

If validation fails, division by zero occurs, or syntax is invalid, the tool returns a structured error string and logs usage.

### Tool observability

`ToolLogger` auto-persists tool usage into `logs/` with timestamped JSON records that include:

- tool name
- input payload
- output/error snapshot
- timestamp

This is helpful for debugging bad retrievals, malformed expressions, or unexpected agent behavior.

## State Flow per Turn

Each call to `process_message`:

1. Creates config with:
    - `thread_id` = current `session_id`
    - `llm`
    - `tools`
2. Builds initial state including user input, prior summary/history, session ids, and empty per-turn fields.
3. Invokes graph.
4. Saves resulting state into session file on success.
5. Returns a user-friendly response payload:
    - success/error
    - final response text
    - intent
    - tools used
    - sources
    - actions taken
    - updated summary

## Example Conversations

Below are illustrative conversations showing all core features.

## A) Q&A Flow

User:
`What is the policy number in the insurance claim document?`

Expected internal behavior:

1. `classify_intent` -> `qa`
2. QA agent calls `document_search` and/or `document_reader`
3. Structured answer produced with sources
4. `update_memory` stores summary + referenced docs

Representative response:

`The policy number is POL-456789 from document CLM-001.`

Representative metadata:

```json
{
   "intent": {
      "intent_type": "qa",
      "confidence": 0.96,
      "reasoning": "The user asks for a specific factual field from a document."
   },
   "actions_taken": ["classify_intent", "qa_agent"],
   "tools_used": ["document_search", "document_reader"],
   "sources": ["CLM-001"]
}
```

## B) Summarization Flow

User:
`Summarize the service agreement and highlight key obligations.`

Expected internal behavior:

1. `classify_intent` -> `summarization`
2. Summarization agent retrieves contract content
3. Structured summary output with key points
4. `update_memory` refreshes conversation summary and active documents

Representative response:

`Summary of CON-001: 12-month agreement between DocDacity Solutions Inc. and Healthcare Partners LLC, including platform access, support, analytics, and compliance monitoring; monthly fee is $15,000 and total contract value is $180,000; either party can terminate with 60 days notice.`

Representative metadata:

```json
{
   "intent": {
      "intent_type": "summarization",
      "confidence": 0.94,
      "reasoning": "The user explicitly requests a summary and key obligations."
   },
   "actions_taken": ["classify_intent", "summarization_agent"],
   "tools_used": ["document_search", "document_reader"],
   "sources": ["CON-001"]
}
```

## C) Calculation Flow

User:
`What is the combined total of invoices INV-002 and INV-003?`

Expected internal behavior:

1. `classify_intent` -> `calculation`
2. Calculation agent retrieves both invoices
3. Agent uses `calculator` tool with an expression like `69300 + 214500`
4. Returns numeric result and explanation
5. `update_memory` records docs used and updated summary

Representative response:

`The combined total is $283,800.00 (69,300 + 214,500).`

Representative metadata:

```json
{
   "intent": {
      "intent_type": "calculation",
      "confidence": 0.98,
      "reasoning": "The request requires arithmetic over document values."
   },
   "actions_taken": ["classify_intent", "calculation_agent"],
   "tools_used": ["document_reader", "calculator"],
   "sources": ["INV-002", "INV-003"]
}
```

## D) Multi-turn Memory Example

Turn 1:
`Summarize the contract with Healthcare Partners.`

Turn 2:
`Now compare its monthly fee with the claim total.`

What memory contributes:

- Conversation summary preserves that the contract document was already discussed.
- Active documents keep contract and claim ids available as context.
- Shared `thread_id` allows checkpointer-backed continuity between turns.

Expected result:

- Turn 2 is correctly routed to `calculation` (comparison requires math).
- The assistant can reuse conversation context rather than starting from scratch.

## Testing Guidance

Use these validation checks after changes:

1. Intent classification sanity checks:
    - QA prompt examples route to `qa`
    - Summary requests route to `summarization`
    - Numeric computation routes to `calculation`
2. Tool-path checks:
    - Calculations always call `calculator`
    - Document-specific requests call `document_search`/`document_reader`
3. State checks:
    - `actions_taken` includes executed nodes
    - `tools_used` is populated when tools are called
4. Memory checks:
    - Session JSON grows by one entry per successful turn
    - `conversation_summary` and `active_documents` update after `update_memory`

## Known Practical Notes

- The intent prompt asks for key `intent` in its JSON example, while the schema expects `intent_type`; structured output still enforces the schema shape at runtime.
- Summarization and calculation nodes currently follow the same state update contract as QA, which keeps behavior uniform and easy to extend.

## Summary

This assistant combines graph-based control flow, schema-constrained LLM outputs, tool-based retrieval/calculation, and dual-layer memory to produce reliable document interactions across turns. The implementation is intentionally modular so prompts, tools, schemas, or node logic can be evolved independently.