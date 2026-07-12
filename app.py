"""LLM-powered multi-agent harness using the OpenAI Responses API."""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass
class TraceEvent:
    timestamp: float
    actor: str
    event: str
    detail: str


@dataclass
class TaskState:
    request: str
    facts: list[str] = field(default_factory=list)
    draft: str = ""
    final_answer: str = ""
    escalation_created: bool = False
    review_feedback: str = ""
    trace: list[TraceEvent] = field(default_factory=list)

    def log(self, actor: str, event: str, detail: str) -> None:
        self.trace.append(TraceEvent(time.time(), actor, event, detail))


class LLMClient(Protocol):
    def complete(self, *, instructions: str, input_text: str) -> str: ...


class OpenAIResponsesClient:
    """Provider adapter. This isolates API details from the agent code."""
    def __init__(self, model: str | None = None) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError('OPENAI_API_KEY is not set. In PowerShell run: $env:OPENAI_API_KEY = "your_api_key"')
        self.model = model or os.getenv("AGENT_MODEL", "gpt-5.6-luna")

    def complete(self, *, instructions: str, input_text: str) -> str:
        payload = json.dumps({"model": self.model, "instructions": instructions, "input": input_text}).encode()
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses", data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:300]
            raise RuntimeError(f"OpenAI API returned HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Could not reach OpenAI API: {error.reason}") from error
        text = [item["text"] for output in data.get("output", []) for item in output.get("content", []) if item.get("type") == "output_text"]
        if not text:
            raise RuntimeError("The model returned no text output")
        return "\n".join(text).strip()


class SafetyPolicy:
    SENSITIVE_PATTERNS = [r"\b(?:\d[ -]*?){13,16}\b", r"\bpassword\s*[:=]\s*\S+"]
    @classmethod
    def sanitize(cls, text: str) -> str:
        for pattern in cls.SENSITIVE_PATTERNS:
            text = re.sub(pattern, "[REDACTED]", text, flags=re.I)
        return text
    @staticmethod
    def safe_to_send(answer: str) -> tuple[bool, str]:
        for phrase in ("guaranteed refund", "send your password", "full card number"):
            if phrase in answer.lower():
                return False, f"Unsafe phrase found: {phrase!r}"
        return True, "passed"


class KnowledgeBaseTool:
    """Read-only allow-listed tool; replace with RAG/vector search in production."""
    ARTICLES = {
        "billing": "Billing policy: duplicate charges are reviewed within 3 business days; eligible duplicates are refunded to the original payment method.",
        "access": "Account-access policy: reset links expire after 30 minutes. Verify the account email before escalating an access lock.",
        "shipping": "Shipping policy: tracking updates can take 24 hours. Orders delayed more than 7 days may be escalated.",
    }
    def search(self, request: str) -> str:
        text = request.lower()
        if any(word in text for word in ("charged", "charge", "refund", "billing")):
            return self.ARTICLES["billing"]
        if any(word in text for word in ("login", "access", "password", "reset")):
            return self.ARTICLES["access"]
        return self.ARTICLES["shipping"]


class TicketTool:
    """Only permitted write operation. The harness, not an LLM, invokes it."""
    def escalate(self, reason: str) -> str:
        if len(reason) < 10:
            raise ValueError("Escalation reason is too short")
        return "ESC-1042"


def with_retry(action: Callable[[], None], state: TaskState, actor: str) -> None:
    for attempt in range(1, 3):
        try:
            action()
            return
        except Exception as error:
            state.log(actor, "error", f"attempt={attempt}; {error}")
            if attempt == 2:
                raise


class ResearchAgent:
    name = "researcher"
    def __init__(self, llm: LLMClient, kb: KnowledgeBaseTool) -> None:
        self.llm, self.kb = llm, kb
    def run(self, state: TaskState) -> None:
        article = self.kb.search(state.request)
        state.log(self.name, "tool_call", "KnowledgeBaseTool.search")
        state.facts = [self.llm.complete(
            instructions="You are a support-policy researcher. Extract one concise factual policy statement only. Do not invent details or give advice.",
            input_text=f"Customer request: {SafetyPolicy.sanitize(state.request)}\nApproved KB article: {article}")]
        state.log(self.name, "llm_call", "extracted policy fact from approved KB context")
        state.log(self.name, "handoff", "facts -> response_planner")


class ResponsePlannerAgent:
    name = "response_planner"
    def __init__(self, llm: LLMClient, tickets: TicketTool) -> None:
        self.llm, self.tickets = llm, tickets
    def run(self, state: TaskState, revision: bool = False) -> None:
        fact, request = state.facts[0], SafetyPolicy.sanitize(state.request)
        needs_escalation = "duplicate charges" in fact.lower() or "access lock" in fact.lower()
        ticket_context = "No escalation was created."
        if needs_escalation:
            ticket_id = self.tickets.escalate(f"Customer request: {request[:100]}")
            state.escalation_created = True
            state.log(self.name, "tool_call", f"TicketTool.escalate -> {ticket_id}")
            ticket_context = f"A case was created: {ticket_id}. Mention it."
        feedback = f"Previous review feedback: {state.review_feedback}" if revision else ""
        state.draft = self.llm.complete(
            instructions="You are a customer-support response writer. Write a warm concise reply. Use only the supplied policy fact. Do not promise outcomes or request secrets. Add [KB] after the policy claim.",
            input_text=f"Customer request: {request}\nPolicy fact: {fact}\n{ticket_context}\n{feedback}")
        state.log(self.name, "llm_call", "generated customer response")
        state.log(self.name, "draft_created", "revision" if revision else "initial")
        state.log(self.name, "handoff", "draft -> reviewer")


class ReviewerAgent:
    name = "reviewer"
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
    def run(self, state: TaskState) -> bool:
        decision = self.llm.complete(
            instructions="You are a strict support-response reviewer. Reply exactly APPROVE or REVISE. Approve only if helpful, contains [KB], does not promise a refund, and does not request passwords or card details.",
            input_text=f"Response to review:\n{state.draft}").strip().upper()
        safe, reason = SafetyPolicy.safe_to_send(state.draft)
        approved = decision == "APPROVE" and safe and "[KB]" in state.draft
        if not approved:
            state.review_feedback = f"model={decision}; safety={reason}; citation={'[KB]' in state.draft}"
            state.log(self.name, "rejected", state.review_feedback)
            return False
        state.log(self.name, "llm_call", "reviewer approved response")
        state.log(self.name, "approved", "LLM and deterministic quality checks passed")
        return True


class Coordinator:
    """The harness owns routing, state, retries, policy, tracing, and outcomes."""
    def __init__(self, llm: LLMClient | None = None) -> None:
        llm = llm or OpenAIResponsesClient()
        self.researcher = ResearchAgent(llm, KnowledgeBaseTool())
        self.planner, self.reviewer = ResponsePlannerAgent(llm, TicketTool()), ReviewerAgent(llm)
    def run(self, request: str) -> TaskState:
        if not request.strip():
            raise ValueError("A customer request is required")
        state = TaskState(request=request)
        state.log("coordinator", "task_started", "validated customer request")
        with_retry(lambda: self.researcher.run(state), state, "researcher")
        with_retry(lambda: self.planner.run(state), state, "response_planner")
        if not self.reviewer.run(state):
            with_retry(lambda: self.planner.run(state, revision=True), state, "response_planner")
            if not self.reviewer.run(state):
                raise RuntimeError("Quality gate failed after one revision")
        state.final_answer = state.draft
        state.log("coordinator", "task_complete", "approved LLM response returned")
        return state


def print_result(state: TaskState) -> None:
    print("\nFINAL RESPONSE\n" + state.final_answer)
    print("\nTRACE (audit log)")
    for index, event in enumerate(state.trace, start=1):
        print(f"{index:02}. [{event.actor}] {event.event}: {event.detail}")


if __name__ == "__main__":
    print_result(Coordinator().run(" ".join(sys.argv[1:]) or "I was charged twice for my subscription yesterday. Can you help?"))
