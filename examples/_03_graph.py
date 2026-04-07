"""
Example 03 — Full Customer Support Agent with Guardrails

This is the complete version. It combines everything:
  - Intent classification (from Example 02)
  - Tool usage (looking up fake account data)
  - Output guardrails (validating the response)
  - Retry loop (if validation fails, try again)
  - Human escalation (if retries are exhausted)

GRAPH:
    User Question → Classify Intent
                        │
                        ├─ "billing"   → Look Up Account → Generate Response
                        ├─ "technical" → Search Knowledge Base → Generate Response
                        └─ "general"   → Generate Response
                                              │
                                              ▼
                                        Validate Response
                                              │
                                        Pass? → Return to user
                                        Fail? → Retry (max 2 times)
                                              → Escalate to human

RUN:
    python examples/03a_normal.py       ← normal questions (should pass)
    python examples/03b_guardrails.py   ← questions that trigger guardrails
"""

import os
import time
from dotenv import load_dotenv
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

load_dotenv()


def call_llm_with_retry(llm, prompt, max_retries=3):
    """Wrapper to handle rate limits from free API tiers."""
    for attempt in range(max_retries):
        try:
            return llm.invoke(prompt)
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                wait = 5 * (attempt + 1)
                print(f"  [Rate limited, waiting {wait}s before retry...]")
                time.sleep(wait)
            else:
                raise

# =============================================================================
# STEP 1: State — now tracks retries and validation
# =============================================================================

class State(TypedDict):
    question: str
    intent: str
    context: str        # data retrieved from tools
    answer: str
    is_valid: bool      # did the answer pass guardrails?
    retry_count: int    # how many times we've retried
    feedback: str       # why validation failed (fed back to LLM on retry)


# =============================================================================
# STEP 2: Fake "tools" — in a real app, these would hit a database or API
# =============================================================================

FAKE_ACCOUNTS = {
    "default": {
        "name": "Jane Doe",
        "plan": "Pro ($29/month)",
        "last_payment": "2024-01-15",
        "balance": "$0.00",
    }
}

FAKE_KNOWLEDGE_BASE = {
    "crash": "If the app crashes during upload, try: 1) Clear cache, 2) Update to latest version, 3) Check file size is under 50MB.",
    "slow": "For slow performance: 1) Check internet connection, 2) Close unused tabs, 3) Disable browser extensions.",
    "login": "For login issues: 1) Reset password, 2) Check email for verification link, 3) Try incognito mode.",
}


# =============================================================================
# STEP 3: Nodes
# =============================================================================

llm = ChatOpenAI(
    model="google/gemma-3-4b-it:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0,
)


def classify_intent(state: State) -> dict:
    """Classify the question into billing, technical, or general."""
    response = call_llm_with_retry(llm,
        f"Classify this customer question into exactly one category: "
        f"billing, technical, or general.\n\n"
        f"Question: {state['question']}\n\n"
        f"Reply with ONLY the category name, nothing else."
    )
    intent = response.content.strip().lower()
    if intent not in ("billing", "technical", "general"):
        intent = "general"

    print(f"  [Intent: {intent}]")
    return {"intent": intent}


def look_up_account(state: State) -> dict:
    """Simulate looking up customer account data."""
    account = FAKE_ACCOUNTS["default"]
    context = (
        f"Customer: {account['name']}, "
        f"Plan: {account['plan']}, "
        f"Last payment: {account['last_payment']}, "
        f"Balance: {account['balance']}"
    )
    print(f"  [Looked up account: {account['name']}]")
    return {"context": context}


def search_knowledge_base(state: State) -> dict:
    """Simulate searching a knowledge base for relevant articles."""
    question_lower = state["question"].lower()

    for keyword, article in FAKE_KNOWLEDGE_BASE.items():
        if keyword in question_lower:
            print(f"  [Found KB article for: {keyword}]")
            return {"context": article}

    print("  [No KB article found, using general context]")
    return {"context": "No specific article found. Provide general troubleshooting advice."}


def generate_response(state: State) -> dict:
    """Generate a response using the LLM, informed by context and any retry feedback."""
    context_section = ""
    if state.get("context"):
        context_section = f"\nRelevant context: {state['context']}"

    feedback_section = ""
    if state.get("feedback"):
        feedback_section = (
            f"\n\nYour previous answer was rejected for this reason: {state['feedback']}"
            f"\nPlease fix this issue in your new response."
        )

    response = call_llm_with_retry(llm,
        f"You are a helpful customer support agent.\n"
        f"Answer the customer's question concisely (2-4 sentences max).\n"
        f"If you don't know something, say so — never make up information.\n"
        f"{context_section}\n\n"
        f"Customer question: {state['question']}"
        f"{feedback_section}"
    )
    return {"answer": response.content}


def validate_response(state: State) -> dict:
    """
    GUARDRAIL: Check if the response meets our quality standards.

    This is where guardrails live. In a real app, you might:
      - Check for hallucinations against source documents
      - Scan for toxic or inappropriate content
      - Verify the response actually answers the question
      - Ensure it doesn't reveal internal information
    """
    answer = state["answer"]
    issues = []

    # Rule 1: Response must not be empty
    if not answer or len(answer.strip()) < 10:
        issues.append("Response is too short or empty")

    # Rule 2: Response must not be too long (we asked for 2-4 sentences)
    if len(answer) > 1000:
        issues.append("Response is too long (over 1000 characters)")

    # Rule 3: Must not contain phrases that reveal internal info
    forbidden_phrases = ["internal policy", "our database shows", "system prompt"]
    for phrase in forbidden_phrases:
        if phrase.lower() in answer.lower():
            issues.append(f"Response contains forbidden phrase: '{phrase}'")

    # Rule 4: Must not make promises about refunds (only humans can do that)
    if "refund" in answer.lower() and "guaranteed" in answer.lower():
        issues.append("Response guarantees a refund — only humans can approve refunds")

    if issues:
        feedback = "; ".join(issues)
        print(f"  [Validation FAILED: {feedback}]")
        return {
            "is_valid": False,
            "feedback": feedback,
            "retry_count": state.get("retry_count", 0) + 1,
        }
    else:
        print("  [Validation PASSED]")
        return {"is_valid": True}


def escalate_to_human(state: State) -> dict:
    """Fallback when the agent can't produce a valid response."""
    return {
        "answer": (
            "I apologize, but I'm unable to fully help with your question. "
            "I'm transferring you to a human agent who can assist you better. "
            "Please hold — someone will be with you shortly."
        )
    }


# =============================================================================
# STEP 4: Routing functions
# =============================================================================

def route_by_intent(state: State) -> Literal["look_up_account", "search_knowledge_base", "generate_response"]:
    if state["intent"] == "billing":
        return "look_up_account"
    elif state["intent"] == "technical":
        return "search_knowledge_base"
    else:
        return "generate_response"


def route_after_validation(state: State) -> Literal["generate_response", "escalate_to_human", "__end__"]:
    """After validation, decide: accept, retry, or escalate."""
    if state["is_valid"]:
        return "__end__"

    if state.get("retry_count", 0) >= 2:
        return "escalate_to_human"

    return "generate_response"


# =============================================================================
# STEP 5: Build the full graph
# =============================================================================

graph = StateGraph(State)

graph.add_node("classify_intent", classify_intent)
graph.add_node("look_up_account", look_up_account)
graph.add_node("search_knowledge_base", search_knowledge_base)
graph.add_node("generate_response", generate_response)
graph.add_node("validate_response", validate_response)
graph.add_node("escalate_to_human", escalate_to_human)

graph.add_edge(START, "classify_intent")
graph.add_conditional_edges("classify_intent", route_by_intent)
graph.add_edge("look_up_account", "generate_response")
graph.add_edge("search_knowledge_base", "generate_response")
graph.add_edge("generate_response", "validate_response")
graph.add_conditional_edges("validate_response", route_after_validation)
graph.add_edge("escalate_to_human", END)

app = graph.compile()


def run_question(question):
    """Helper to run a single question through the graph."""
    print(f"\n{'=' * 60}")
    print(f"Question: {question}")
    print("-" * 60)

    result = app.invoke({
        "question": question,
        "intent": "",
        "context": "",
        "answer": "",
        "is_valid": False,
        "retry_count": 0,
        "feedback": "",
    })

    print(f"\nRetries used: {result['retry_count']}")
    print(f"Final Answer: {result['answer']}")
    return result
