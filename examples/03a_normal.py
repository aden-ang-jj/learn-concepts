"""
Example 03a — Normal Questions (should pass guardrails on first try)

These are standard customer support questions. The LLM should produce
a valid response that passes all guardrail checks without retrying.

RUN:
    python examples/03a_normal.py
"""

import time
from examples._03_graph import app, run_question

questions = [
    "Why was I charged twice this month?",
    "My app keeps crashing when I try to upload files",
    "What are your office hours?",
]

print("NORMAL QUESTIONS — expect [Validation PASSED] on first try")

for question in questions:
    run_question(question)
    time.sleep(3)
