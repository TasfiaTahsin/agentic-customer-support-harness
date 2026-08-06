# LLM-Powered Mini Agentic Harness

An interview-ready, LLM-powered customer-support workflow. It uses three specialist agents: a policy researcher, response planner, and reviewer. A coordinator provides the harness around them: shared state, safe tools, guardrails, retries, audit tracing, and offline tests.

## Run

Requires Python 3.10+ and an OpenAI API key.

```powershell
cd "C:\Users\Lenovo\Documents\New project"
$env:OPENAI_API_KEY = "your_api_key_here"
py -3 app.py
```

Run the offline tests without an API key:

```powershell
py -3 tests.py
```

Never put a real API key in this repository. `.env.example` is only a template.

## Architecture

```text
Customer request -> Coordinator -> Research LLM -> Planner LLM -> Reviewer LLM -> response
                         |              |               |              |
                    TaskState      KB tool       ticket tool      safety gate
```

The LLM produces language, but the Python harness controls routing, access to tools, PII redaction, retries, tracing, and approval. This makes the project a workflow-style multi-agent system rather than a single chatbot prompt .
