"""
Example 01 — Simplest Possible LangGraph

This is the "hello world" of LangGraph.
We build a graph with just 2 steps:
  1. Take the user's question
  2. Send it to an LLM and return the response

WHY START HERE?
This shows the basic building blocks: State, Nodes, and Graph.
Every LangGraph app uses these three things.

GRAPH:
    User Question → LLM → Response

RUN:
    python examples/01_simple_graph.py
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

load_dotenv()

# =============================================================================
# STEP 1: Define the State
#
# State is the data that flows through your graph.
# Think of it as a shared notebook that every step can read and write to.
# =============================================================================

class State(TypedDict):
    question: str   # what the user asked
    answer: str     # what the LLM responded


# =============================================================================
# STEP 2: Define the Nodes
#
# Nodes are functions. Each node:
#   - Receives the current state
#   - Does some work
#   - Returns updates to the state
# =============================================================================

llm = ChatOpenAI(
    model="google/gemma-3-4b-it:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0,
)

def answer_question(state: State) -> dict:
    """Send the user's question to the LLM and get an answer."""
    response = llm.invoke(state["question"])
    return {"answer": response.content}


# =============================================================================
# STEP 3: Build the Graph
#
# Connect the nodes with edges to define the flow.
# START → answer_question → END
# =============================================================================

graph = StateGraph(State)

# Add the node
graph.add_node("answer_question", answer_question)

# Connect the edges
graph.add_edge(START, "answer_question")  # start here
graph.add_edge("answer_question", END)    # then end

# Compile the graph (makes it runnable)
app = graph.compile()


# =============================================================================
# STEP 4: Run it!
# =============================================================================

if __name__ == "__main__":
    question = "What is LangGraph in 2 sentences?"

    print(f"Question: {question}")
    print("---")

    result = app.invoke({"question": question})

    print(f"Answer: {result['answer']}")
