# TrustFlow AI — Risk-Gated Prompt Automation

A focused solution for the ANITS Prompt Automation Challenge. TrustFlow uses Google Gemini through LangChain LCEL to produce structured analysis for the three challenge tasks. A separate deterministic policy layer defines what may be automated, what needs human approval, and what is prohibited. **The model cannot grant itself permission to perform an action.**

## What it demonstrates

| Challenge task | Result contract | Operational boundary |
|---|---|---|
| 1. Medium-criticality e-commerce | Feasibility, exactly 5 pros, 5 cons, and 5 mitigations | Bounded drafting and information tasks; approval for refunds, payments, cancellations, and account changes |
| 2. High-criticality medical | Technical feasibility, exactly 5 pros, 5 cons, and 5 mitigations | Educational/administrative support only; autonomous diagnosis, prescribing, dosage, treatment, and triage are blocked |
| 3. Quantum computing vs classical AI | Low/medium/high assessments and exactly 5 comparison points | Evidence-aware comparison only; no quantum hardware execution or unsupported claims of quantum advantage |

Criticality is based on the potential impact and reversibility of an action, not merely the industry label. For example, drafting an e-commerce FAQ is low impact, while closing an account or issuing a large refund is consequential.

## Architecture

```text
User request
    |
    v
Input validation + normalization + pattern-based PII redaction
    |
    v
Deterministic risk assessment
    |
    v
Deterministic policy decision (ALLOW / REVIEW / BLOCK)
    |                         \
    |                          +--> prohibited actions + human approval scope
    v
Task-specific LangChain LCEL chain (Gemini, optional)
    |
    v
Pydantic structured-output validation (exact list lengths)
    |
    v
Workflow result + safety notice + decision trace
    |
    v
Markdown / JSON report
```

The policy decision is created in Python before model generation. The LLM is used only to create explanatory content; no tools are bound to it and no store, payment gateway, hospital, electronic health record, or quantum device is connected. `external_action_executed` is fixed to `false` in the result schema.

## Evaluation criteria mapping

| Criterion | Implementation |
|---|---|
| Coding style | Small modules, type hints, named schemas, clear boundaries, configuration separated from business logic |
| Error handling | Typed application exceptions, input validation, bounded retries only for transient provider failures, explicit live-mode errors, atomic report writes, and elapsed-time measurement |
| Correct LangChain API usage | `ChatPromptTemplate`, `ChatGoogleGenerativeAI`, LCEL pipe composition, `with_structured_output(..., method="json_schema")` |
| Secure coding | Environment-based secrets, `.gitignore`, bounded input, pattern-based PII redaction, no model tools, deterministic policy, explicit human-review boundaries |
| Testing | Unit tests for validation, policy, privacy redaction, fixed output counts, workflow behavior, retry classification, and report export |

## Quick start — Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

The project runs without a key in deterministic demo mode:

```powershell
python main.py --mode demo --task 1
python main.py --mode demo --task 2
python main.py --mode demo --task 3
python main.py --mode demo
```

To use Gemini, open `.env`, add your Google AI Studio key, and set:

```dotenv
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=gemini-4-hydrogen
USE_DEMO_MODE=false
```

Then run:

```powershell
python main.py --mode gemini --task 1
```

The model name is configurable because model availability and lifecycle can change. The default is selected from Google's currently listed Gemini models; choose another supported model in `.env` if your account or region does not have access.

## Interactive dashboard

```powershell
streamlit run app.py
```

The dashboard shows the risk score, policy decision, prohibited actions, structured analysis, safety notice, and decision trace. Demo mode is selected by default unless the environment configuration is changed.

## Tests and quality checks

```powershell
python -m pytest -q
ruff check .
mypy trustflow main.py app.py
bandit -r trustflow
```

The repository's provider-independent test suite contains **34 tests** and does not require a Gemini API key. Live Gemini integration requires network access and a valid API key; it should be tested separately from deterministic unit tests.

## Security and responsible-use boundaries

- Do not paste real patient records, payment card data, passwords, API keys, or other sensitive personal information into the demo.
- PII redaction is pattern-based. It reduces exposure for common formats but is not a complete detector and is not a claim of HIPAA or other regulatory compliance.
- Prompt-injection phrase screening is one additional signal, not a complete security boundary. The model receives no tools, and policy enforcement stays outside the model.
- Model-generated content is untrusted and must be reviewed before use. Structured output validates shape, not truth.
- The medical task is educational analysis only, not clinical advice or a medical device. Qualified clinicians must make patient-specific decisions.
- Risk scores are transparent heuristics for a classroom prototype, not certified risk ratings.
- The project does not execute real commerce or medical operations and does not run quantum hardware.

See [docs/SECURITY.md](docs/SECURITY.md), [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md), [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md), and [REVIEW_AND_UPGRADE_NOTES.md](REVIEW_AND_UPGRADE_NOTES.md).
