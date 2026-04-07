# Learn Guardrails with LangGraph

A beginner-friendly project to understand **AI guardrails** by building a customer support agent step by step using [LangGraph](https://github.com/langchain-ai/langgraph).

## What Are Guardrails?

LLMs can produce outputs that are wrong, unsafe, or off-format. **Guardrails** are validation layers that check LLM outputs before they reach the user — and retry or escalate when something goes wrong.

## What Is LangGraph?

LangGraph lets you build AI workflows as **graphs** — nodes (steps) connected by edges (transitions). Unlike a single LLM call, graphs support branching, loops, tool usage, and human-in-the-loop.

## Project Structure

```
examples/
├── 01_simple_graph.py    ← Simplest graph: question → LLM → answer
├── 02_branching.py       ← Adds conditional routing by intent
└── 03_full_agent.py      ← Full agent with tools, guardrails, and retry
```

Each example builds on the previous one. Start with 01 and work your way up.

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/learnguardrails.git
cd learnguardrails
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 5. Run the examples

```bash
python examples/01_simple_graph.py
python examples/02_branching.py
python examples/03_full_agent.py
```

## Examples Walkthrough

### Example 01 — Simple Graph

The absolute minimum. A user asks a question, the LLM answers it.

```
User Question → LLM → Response
```

**Concepts introduced:** State, Nodes, Edges, `StateGraph`

### Example 02 — Conditional Branching

The LLM classifies the question first, then routes to a specialized handler.

```
User Question → Classify Intent
                    ├─ billing   → Billing Handler
                    ├─ technical → Technical Handler
                    └─ general   → General Handler
```

**Concepts introduced:** Conditional edges, routing functions

### Example 03 — Full Agent with Guardrails

The complete customer support agent:

```
User Question → Classify Intent
                    ├─ billing   → Look Up Account → Generate Response
                    ├─ technical → Search KB        → Generate Response
                    └─ general   → Generate Response
                                        │
                                   Validate Response
                                        ├─ Pass → Return to user
                                        ├─ Fail → Retry (up to 2x)
                                        └─ Max retries → Escalate to human
```

**Concepts introduced:** Tool usage, output validation (guardrails), retry loops, human escalation

## Key Concepts

| Concept | What It Means |
|---|---|
| **State** | Shared data that flows through the graph |
| **Node** | A function that reads state, does work, and updates state |
| **Edge** | A connection between nodes (defines the flow) |
| **Conditional Edge** | An edge that routes to different nodes based on state |
| **Guardrail** | A validation node that checks if the output is acceptable |
| **Retry Loop** | When validation fails, loop back and try again |
| **Escalation** | When retries are exhausted, hand off to a human |

## When Do You Need This?

A single LLM call is fine for simple tasks. Use LangGraph when you need:

- Different logic paths for different inputs
- Validation and retry on bad outputs
- Tool/API calls between LLM steps
- Human approval before proceeding
- Persistent state across steps

## License

MIT
