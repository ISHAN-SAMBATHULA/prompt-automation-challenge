# Design decisions

## Why the policy engine is separate from Gemini

A language model is probabilistic and can produce incorrect or manipulated content. It may explain a task, but it must not decide its own permission to perform that task. TrustFlow calculates risk and permitted scope deterministically in Python. The generated response is attached to that decision and cannot promote `BLOCK` or `REVIEW` to `ALLOW`.

## Why there are no model tools

The challenge asks whether automation is possible and safe; it does not require connecting a real shop or hospital. No external side effects are needed to demonstrate the answer. Keeping the model tool-free reduces the impact of incorrect output and direct or indirect prompt injection.

## Why structured output is used

Task-specific Pydantic schemas make the expected result machine-checkable. Tasks 1 and 2 require exactly five pros, five cons, and five mitigations. Task 3 requires exactly five AI-versus-quantum comparisons and a separate assessment for each criticality tier. The medical schema also rejects a claim that autonomous clinical use is safe.

## Why demo mode is deterministic

A reviewer can run and test the project without an API key, quota, or network access. Demo output is clearly labelled `DETERMINISTIC_DEMO`; it is not presented as evidence of Gemini accuracy. Live mode fails visibly when configuration or provider calls fail.

## Why quantum claims are conservative

Classical AI is the deployable option for most current automation. Quantum computing is treated as a possible tool for selected research workloads, not as a general accelerator for LLMs or a safety mechanism. A claimed advantage must be shown with an end-to-end benchmark against a suitable classical baseline.
