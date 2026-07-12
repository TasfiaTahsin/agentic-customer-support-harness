"""Offline harness evaluation. Uses a fake LLM, so it needs no API key."""
from app import Coordinator


class FakeLLM:
    def complete(self, *, instructions: str, input_text: str) -> str:
        if "policy researcher" in instructions:
            return input_text.split("Approved KB article: ", 1)[1]
        if "strict support-response reviewer" in instructions:
            return "APPROVE"
        if "customer-support response writer" in instructions:
            fact = input_text.split("Policy fact: ", 1)[1].split("\n", 1)[0]
            case = " I opened case ESC-1042 for review." if "ESC-1042" in input_text else ""
            return f"Thanks for reaching out. {fact} [KB]{case} I will update you when there is progress."
        raise AssertionError("Unexpected agent prompt")


def test_billing_workflow() -> None:
    state = Coordinator(FakeLLM()).run("I was charged twice for my plan")
    assert "Billing policy" in state.final_answer and state.escalation_created


def test_access_workflow() -> None:
    state = Coordinator(FakeLLM()).run("I cannot login and my reset link expired")
    assert "Account-access policy" in state.final_answer and "[KB]" in state.final_answer


def test_sensitive_input_is_not_in_trace() -> None:
    state = Coordinator(FakeLLM()).run("I was charged twice; card is 4242 4242 4242 4242")
    assert "4242 4242 4242 4242" not in " ".join(event.detail for event in state.trace)


if __name__ == "__main__":
    for test in (test_billing_workflow, test_access_workflow, test_sensitive_input_is_not_in_trace):
        test()
        print(f"PASS: {test.__name__}")
