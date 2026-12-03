# Repository Review & Upgrade Notes

**Reviewed:** 3 December 2026  
**Original repository:** `https://github.com/ISHAN-SAMBATHULA/prompt-automation-challenge`  
**Reference repository:** `https://github.com/pandrankijnanasricharan-sys/prompt-automation-challenge`

## Executive assessment

The original repository already contains several strong foundations: a modular Python structure, Pydantic models, a LangChain Expression Language (LCEL) chain using `ChatPromptTemplate` and `with_structured_output`, retry handling, and a separate policy/security area. The LangChain approach itself is broadly correct; the largest opportunity is to make the project more focused, consistent, and verifiably safe rather than adding more features.

Your submitted score history is consistently around 8/10. In the latest rows you shared, code completion is high (9–10), security is often 9, while error handling is 7 and performance varies. That pattern suggests the next improvement should be reliability and clear evidence of execution—not simply adding more modules. The evaluator's exact scoring formula is not available, so this is a prioritization, not a claim about the scoring algorithm.

## Findings from the original public repository

1. **The core LCEL pattern is already present.** The LLM factory builds a `ChatPromptTemplate`, calls `with_structured_output`, and composes the runnable with `prompt | structured_llm`. This is a valid modern LangChain design; replacing it with a different framework would not automatically improve the score.
2. **Documentation and runtime configuration are inconsistent.** The README describes Gemini 1.5 in its architecture while the configuration defaults to `gemini-2.5-flash`. That kind of mismatch makes a reviewer question whether the documented path was exercised.
3. **The README scope is broader than the core challenge.** It describes Vision API and DALL·E governance, C2PA/media attribution, telemetry, and profiling. Those ideas are not necessary to answer the three tasks. Every advertised feature should have a working implementation and a test; otherwise it is better to remove the claim.
4. **Policy decisions should be demonstrably independent of model output.** The original project has a policy engine, which is a good start. The improved project makes that boundary the central architecture: Python decides `ALLOW`, `REVIEW`, or `BLOCK` before the model is called, and the model receives no tools or external permissions.
5. **Prompt-injection regexes must not be described as complete protection.** They are useful screening signals, but they cannot guarantee detection. The stronger control is containment: no model tools, no direct side effects, deterministic permission checks, and human approval at action boundaries.
6. **Live failures should not silently become successful-looking results.** The Task 1/2/3 wrappers default `fallback_on_error=True` and return deterministic mock fixtures after a `PromptAutomationError`. That can make a failed live Gemini request look like a completed analysis unless the UI clearly exposes the fallback provider. Demo output is useful, but it should be visibly labelled and separate from live mode. TrustFlow surfaces live-mode failures instead of disguising them as successful Gemini output.
7. **Basic performance evidence should be measurable.** The score table you shared includes performance, but feature claims alone do not demonstrate it. TrustFlow records end-to-end workflow time in milliseconds in the log and exported report. This is a baseline measurement, not a benchmark claim.

## What was changed in TrustFlow

- Replaced the broad, feature-heavy framing with a focused risk-gated workflow for the three stated challenge tasks.
- Added deterministic task policy and risk assessment before generation. Medical autonomous clinical use is fixed to `false`; Task 2 receives a `BLOCK` decision.
- Kept Gemini limited to explanatory text generation. No tools, shop APIs, payment gateway, hospital, EHR, or quantum device are connected.
- Used Pydantic schemas with exact list-size constraints: five pros, five cons, five mitigations for Tasks 1 and 2; five comparison points and a separate low/medium/high assessment for Task 3.
- Used LangChain LCEL with `ChatPromptTemplate`, `ChatGoogleGenerativeAI`, and `with_structured_output(..., method="json_schema")`.
- Added deterministic offline demo fixtures that do not require an API key. Live mode reports provider failures instead of masking them as successful demo results.
- Added bounded retry logic only for transient failures; invalid input, configuration errors, and other permanent failures are not automatically retried.
- Added input-length validation, normalization, common PII/secret redaction, explicit security limitations, and a `.gitignore` entry for `.env`.
- Added atomic JSON report export with measured workflow duration, a CLI, Streamlit dashboard, tests, CI workflow, and security/design/demo documentation.
- Updated the default model to `gemini-4-hydrogen` based on Google's currently published Gemini 4 model information. Model access depends on the Google API account, region, and provider availability; the setting remains configurable.

## Verification performed in this environment

| Check | Result |
|---|---|
| `python -m pytest -q` | **34 passed** |
| `python -m compileall -q trustflow main.py app.py` | Passed |
| CLI demo for Task 1 | Passed; produced a `REVIEW` decision and report |
| CLI demo for Task 2 | Passed; produced a `BLOCK` decision and report |
| CLI demo for Task 3 | Passed; produced an `ALLOW` informational decision and report |

**Not verified here:** live Gemini API execution, Streamlit browser interaction, and the Ruff/mypy/Bandit commands. The execution environment did not have the LangChain provider, Tenacity, Streamlit, Ruff, mypy, or Bandit packages installed and could not perform an external live model call. The GitHub version of your original repository and the reference README were inspected through their public pages; the original repository was not cloned or executed in this environment. Run the documented checks locally before merging.

## Before submitting

1. Create a backup branch of your current `main` branch.
2. Copy the TrustFlow project files into a fresh working clone of your repository.
3. Create and activate a Python 3.11 virtual environment, install `requirements.txt`, and run all tests.
4. Configure your own Google AI Studio key in `.env` and run a small live Gemini test. Never commit `.env` or paste the key into source code.
5. Run Ruff, mypy, and Bandit locally; fix any findings before pushing.
6. Add a short demo recording showing the three task outputs, policy decisions, and test run.
7. Push a branch and open a pull request, or merge after checking the diff.

A higher score or internship cannot be guaranteed by any code rewrite. A focused, honest, tested submission with clear evidence is stronger than an oversized README full of features a reviewer cannot verify.
