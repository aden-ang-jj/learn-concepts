"""
Example 02 — Conditional Branching

Building on Example 01, we now add BRANCHING.
The LLM classifies the user's question into a category,
then routes to a different handler based on that category.

WHY THIS MATTERS?
This is where LangGraph starts to shine over a single LLM call.
Different questions need different handling — you can't do that
reliably in one prompt.

GRAPH:
    User Question → Classify Intent
                        │
                        ├─ "billing"   → Handle Billing
                        ├─ "technical" → Handle Technical
                        └─ "general"   → Handle General
                        │
                        ▼
                      Response

RUN:
    python examples/02_branching.py
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

load_dotenv()

# =============================================================================
# STEP 1: State now includes the intent category
# =============================================================================

class State(TypedDict):
    question: str
    intent: str     # NEW: "billing", "technical", or "general"
    answer: str


# =============================================================================
# STEP 2: Nodes — one classifier + three handlers
# =============================================================================

llm = ChatOpenAI(
    model="google/gemma-3-4b-it:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0,
)

def classify_intent(state: State) -> dict:
    """Ask the LLM to classify the question into a category."""
    response = llm.invoke(
        f"Classify this customer question into exactly one category: "
        f"billing, technical, or general.\n\n"
        f"Question: {state['question']}\n\n"
        f"Reply with ONLY the category name, nothing else."
    )
    intent = response.content.strip().lower()

    # Fallback to "general" if the LLM returns something unexpected
    if intent not in ("billing", "technical", "general"):
        intent = "general"

    print(f"[Classified as: {intent}]")
    return {"intent": intent}


def handle_billing(state: State) -> dict:
    """Handle billing-related questions with billing-specific context."""
    response = llm.invoke(
        f"You are a billing support agent. Be helpful and specific about "
        f"pricing, invoices, and payment issues.\n\n"
        f"Customer question: {state['question']}"
    )
    return {"answer": response.content}


def handle_technical(state: State) -> dict:
    """Handle technical questions with technical context."""
    response = llm.invoke(
        f"You are a technical support agent. Be precise and suggest "
        f"troubleshooting steps when appropriate.\n\n"
        f"Customer question: {state['question']}"
    )
    return {"answer": response.content}


def handle_general(state: State) -> dict:
    """Handle general questions with a friendly tone."""
    response = llm.invoke(
        f"You are a friendly customer support agent. Answer the question "
        f"in a helpful, conversational way.\n\n"
        f"Customer question: {state['question']}"
    )
    return {"answer": response.content}


# =============================================================================
# STEP 3: Build the graph with CONDITIONAL edges
#
# The key new concept: after classify_intent, the NEXT node depends
# on the value of state["intent"]. This is a conditional edge.
# =============================================================================

def route_by_intent(state: State) -> Literal["handle_billing", "handle_technical", "handle_general"]:
    """Decide which handler to run based on the classified intent."""
    if state["intent"] == "billing":
        return "handle_billing"
    elif state["intent"] == "technical":
        return "handle_technical"
    else:
        return "handle_general"


graph = StateGraph(State)

# Add all nodes
graph.add_node("classify_intent", classify_intent)
graph.add_node("handle_billing", handle_billing)
graph.add_node("handle_technical", handle_technical)
graph.add_node("handle_general", handle_general)

# Start → classify
graph.add_edge(START, "classify_intent")

# Classify → route to the right handler (CONDITIONAL EDGE)
graph.add_conditional_edges("classify_intent", route_by_intent)

# All handlers → end
graph.add_edge("handle_billing", END)
graph.add_edge("handle_technical", END)
graph.add_edge("handle_general", END)

app = graph.compile()


# =============================================================================
# STEP 4: Try it with different types of questions
# =============================================================================

if __name__ == "__main__":
    test_questions = [
        "Why was I charged twice this month?",
        "My app keeps crashing when I try to upload files",
        "What are your office hours?",
    ]

    for question in test_questions:
        print(f"\nQuestion: {question}")
        print("---")
        result = app.invoke({"question": question})
        print(f"Answer: {result['answer'][:200]}...")  # truncate for readability
        print("=" * 60)
