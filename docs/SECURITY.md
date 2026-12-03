# Security notes and threat model

## Assets and trust boundaries

The main assets are the Gemini API credential, user-supplied request text, generated analysis, and report files. User text is untrusted. Model output is also untrusted. Gemini is an external service when live mode is enabled.

## Controls in this prototype

1. **Secret handling:** credentials are read from environment variables / `.env`; `.env` is ignored by Git. The UI never displays the key.
2. **Input limits:** requests are length-bounded and normalized before use. Invalid or high-confidence instruction-override patterns are rejected.
3. **Privacy:** common email, Indian phone, Aadhaar-like, US SSN, and Luhn-valid payment-card patterns are redacted before a request is sent to Gemini.
4. **Least privilege:** no tools are bound to the model. It cannot access a database, payment provider, EHR, cloud account, or local shell.
5. **Independent policy:** the Python policy engine defines ALLOW / REVIEW / BLOCK and prohibited actions before model invocation. Model text cannot change the decision.
6. **Output contracts:** Pydantic validates the generated structure and enforces exactly five requested list items. The medical schema fixes autonomous clinical use to `false`.
7. **Failure behavior:** only transient transport, quota, and server failures are retried. Authentication, validation, and other permanent failures are not deliberately retried. Live-mode errors are visible rather than silently replaced with demo output.
8. **Report writes:** JSON reports use generated filenames and an atomic file replacement.

## Important limitations

- Regex-based PII redaction is incomplete. Do not submit real patient data, payment data, secrets, or unnecessary identifiers.
- A phrase deny-list cannot reliably prevent prompt injection. It is only a screening layer. The important containment control here is that model output has no authority or tool access.
- Pydantic validates data shape, not factual correctness, clinical validity, or fairness.
- The policy engine uses transparent rules suitable for a classroom prototype. Production authorization would need identity-aware roles, server-side checks at every action boundary, approval authentication, audit retention, and domain expert validation.
- The app is not HIPAA-certified, a medical device, a clinical service, or a production commerce automation platform.

## Safe extension rule

Before connecting a real external action, implement authorization in ordinary application code at the tool/API boundary. Validate the user, resource ownership, action, limits, idempotency, and approval record there. Never rely on a prompt, model output, or UI state as authorization.
