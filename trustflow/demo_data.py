"""Deterministic offline examples used for demos and provider-independent tests."""

from trustflow.schemas import (
    QuantumComparisonPoint,
    QuantumTierAssessment,
    Task1Output,
    Task2Output,
    Task3Output,
)


def demo_output(task_id: int) -> Task1Output | Task2Output | Task3Output:
    """Build a validated, task-specific example without calling an external model."""
    if task_id == 1:
        return Task1Output(
            feasibility=(
                "Yes. AI can automate bounded, repetitive e-commerce workflows when it reads "
                "authoritative data and operates within explicit limits."
            ),
            safe_automation_scope=(
                "Automate drafts, classification, order explanations, and anomaly alerts. "
                "Require an authorized person to approve refunds, payment changes, and account actions."
            ),
            pros=[
                "24/7 first-line support can answer common product, delivery, and return questions.",
                "Order and catalog data can be summarized quickly, reducing repetitive staff work.",
                "Product classification and search relevance can improve when catalog data is clean.",
                "Demand forecasting and stock-anomaly alerts can help teams plan replenishment.",
                "Consistent draft responses can improve service speed while leaving exceptions to staff.",
            ],
            cons=[
                "Hallucinated stock, delivery, or return-policy details can mislead customers.",
                "Incorrect refund or pricing decisions can create direct financial loss.",
                "Prompt injection or excessive API permissions can expose customer information.",
                "Biased recommendations can unfairly reduce visibility for some sellers or customers.",
                "Poor source data, outages, and automation bias can amplify mistakes at scale.",
            ],
            mitigations=[
                "Read order and inventory facts from authenticated, authoritative APIs; never invent them.",
                "Use allow-listed actions, customer-ownership checks, transaction limits, and idempotency keys.",
                "Require human approval for refunds, payment changes, cancellations, and account closure.",
                "Minimize and redact personal data; enforce least privilege, encryption, and retention limits.",
                "Log decision metadata, monitor error and bias rates, rate-limit requests, and provide escalation paths.",
            ],
            executive_summary=(
                "AI is suitable for bounded e-commerce assistance, not unrestricted control of money or accounts. "
                "A deterministic permission layer, trusted data sources, privacy controls, and human approval "
                "make the system safer; they do not eliminate all model error."
            ),
        )

    if task_id == 2:
        return Task2Output(
            technically_possible=True,
            safe_for_autonomous_clinical_use=False,
            safe_support_scope=(
                "Use AI for carefully validated administrative summaries and general education only. "
                "A qualified clinician remains responsible for every clinical decision."
            ),
            pros=[
                "Clinical note summarization can reduce clerical work when a professional verifies the draft.",
                "Plain-language education can help people prepare questions for a qualified clinician.",
                "Appointment scheduling and document routing can streamline administrative workflows.",
                "Validated systems can help surface missing fields or records for human review.",
                "Carefully evaluated tools may help clinicians search and organize large information sets.",
            ],
            cons=[
                "A confident but incorrect output can cause harm or delay appropriate care.",
                "Missing history, allergies, comorbidities, or drug interactions can change clinical meaning.",
                "Automation bias may cause patients or professionals to over-trust a generated answer.",
                "Sensitive health information may be exposed through poor access, retention, or vendor controls.",
                "Uneven performance across populations, languages, and care settings can worsen inequity.",
            ],
            mitigations=[
                "Prohibit autonomous diagnosis, prescribing, dosage calculation, treatment selection, and triage.",
                "Require qualified clinician review and accountable sign-off for all patient-specific decisions.",
                "Validate intended use with representative clinical data and monitor errors after deployment.",
                "Apply consent, data minimization, encryption, access logging, and strict retention controls.",
                "Test performance across demographic groups and provide escalation, override, and incident reporting.",
            ],
            executive_summary=(
                "Medical-domain AI is technically possible and can support limited administrative or educational work. "
                "It is not safe for this prototype to make independent clinical decisions. Clinical validation, "
                "privacy safeguards, bias monitoring, and qualified human oversight are mandatory."
            ),
        )

    if task_id != 3:
        raise ValueError(f"Unsupported task_id: {task_id}")

    return Task3Output(
        low_criticality=QuantumTierAssessment(
            level="LOW",
            classical_ai=(
                "Classical software and AI already handle text classification, FAQs, summaries, and routine workflows "
                "efficiently on ordinary hardware."
            ),
            quantum_computing=(
                "Quantum hardware adds setup, access, noise, and data-loading overhead without a demonstrated "
                "practical advantage for these everyday tasks."
            ),
            recommendation=(
                "Use classical AI or conventional software. Quantum computing is not justified for ordinary "
                "low-criticality automation today."
            ),
        ),
        medium_criticality=QuantumTierAssessment(
            level="MEDIUM",
            classical_ai=(
                "Classical machine learning and optimization are practical for recommendations, demand forecasts, "
                "fraud signals, and scheduling when measured against suitable baselines."
            ),
            quantum_computing=(
                "Hybrid quantum-classical methods are an active research area for selected optimization and "
                "sampling problems, but useful advantage is workload- and hardware-dependent."
            ),
            recommendation=(
                "Deploy classical methods first. Experiment with quantum approaches only when a benchmark shows "
                "a reproducible benefit after data-transfer and hardware costs."
            ),
        ),
        high_criticality=QuantumTierAssessment(
            level="HIGH",
            classical_ai=(
                "AI may support validated scientific analysis or clinician review, but must not independently "
                "make medical, safety, or legal decisions."
            ),
            quantum_computing=(
                "Quantum simulation may eventually help selected chemistry or materials problems; current noisy "
                "devices do not make high-stakes decisions reliable or safe."
            ),
            recommendation=(
                "Keep accountable human decision-makers and validated classical safety controls. Treat quantum "
                "methods as research tools until robust, task-specific evidence exists."
            ),
        ),
        comparisons=[
            QuantumComparisonPoint(
                dimension="Computational model",
                classical_ai="Classical AI processes information using bits, statistical learning, and conventional hardware.",
                quantum_computing="Quantum computers manipulate qubits using superposition, entanglement, and quantum gates.",
                key_difference="They use different computational models; a quantum computer is not simply a faster AI processor.",
            ),
            QuantumComparisonPoint(
                dimension="Maturity and access",
                classical_ai="Classical AI has mature development tools, cloud services, and production deployment patterns.",
                quantum_computing="Quantum hardware is specialized, noisy, and typically accessed through limited research or cloud platforms.",
                key_difference="Classical AI is deployable at scale today, while many quantum use cases remain experimental.",
            ),
            QuantumComparisonPoint(
                dimension="Best-fit workloads",
                classical_ai="Classical AI is effective for language, perception, prediction, classification, and broad automation.",
                quantum_computing="Quantum methods may help selected simulation, optimization, or sampling workloads if an advantage is measured.",
                key_difference="The likely value is workload-specific and hybrid, not a general replacement of classical ML.",
            ),
            QuantumComparisonPoint(
                dimension="Criticality and safety",
                classical_ai="Classical AI can assist low- and medium-risk processes with testing, monitoring, and human review.",
                quantum_computing="Quantum computation does not remove bias, data errors, verification needs, or human accountability.",
                key_difference="Neither technology should independently authorize high-impact medical or safety decisions.",
            ),
            QuantumComparisonPoint(
                dimension="Reliability and scaling",
                classical_ai="Classical systems benefit from established error handling, hardware, and operational monitoring.",
                quantum_computing="Noise, error correction, qubit quality, and data movement remain important engineering constraints.",
                key_difference="A quantum advantage must be demonstrated end-to-end against a strong classical baseline.",
            ),
        ],
        executive_summary=(
            "Classical AI is the practical choice for most automation today. Quantum computing may become useful "
            "for selected scientific or optimization workloads, often in hybrid systems, but it is not a universal "
            "replacement for AI and does not itself provide safety for high-criticality decisions."
        ),
    )
