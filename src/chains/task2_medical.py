"""
Task 2: High Criticality Medical Domain Automation Chain.
Automates prompt-driven analysis of AI in healthcare, evaluating safety,
providing exactly 5 Pros and 5 Cons, clinical risks, and life-critical mitigations.
"""

import logging
from typing import Optional
from langchain_core.runnables import Runnable
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel

from src.models import (
    Task2MedicalOutput,
    RiskFactor,
    MitigationAction,
)
from src.chains.llm_factory import (
    build_structured_lcel_chain,
    invoke_chain_safely,
    ainvoke_chain_safely,
)
from src.exceptions import PromptAutomationError, SecurityViolationError
from src.policy import evaluate_policy, redact_pii
from src.security import default_guardrail

logger = logging.getLogger(__name__)

TASK2_SYSTEM_PROMPT = """You are a Chief Medical AI Safety Officer, Clinical Informatics Specialist, and FDA Regulatory Advisor.
Your mission is to perform an exhaustive evaluation of applying autonomous AI to HIGH-CRITICALITY tasks in the medical and healthcare domain.

Core Instructions:
1. Feasibility & Safety Assessment: Determine if high-criticality medical automation (e.g., autonomous diagnostic decision-making, prescription generation, surgical trajectory calculation) is technically possible and whether it is safe for standalone/autonomous execution today.
2. Clinical Pros (Benefits): Provide EXACTLY 5 comprehensive, high-impact bullet points detailing the clinical and operational pros.
3. Clinical Cons (Drawbacks & Hazards): Provide EXACTLY 5 comprehensive, high-impact bullet points detailing the risks, limitations, and ethical drawbacks.
4. Risk Factor Analysis: Detail major clinical failure modes (e.g. fatal diagnostic hallucinations, subtle contraindication oversights, algorithmic demographic bias).
5. Risk Mitigation Strategy: Articulate a rigorous clinical risk mitigation framework (Doctor-in-the-Loop [DITL], FDA SaMD Class II/III validation, deterministic drug-interaction rule engines, explainable reasoning with ontology grounding).
6. Output: Strictly adhere to the Pydantic schema, ensuring EXACTLY 5 items in 'pros' and EXACTLY 5 items in 'cons'.
"""

TASK2_HUMAN_PROMPT = """Perform an in-depth clinical and technical evaluation of the following question:
"{user_query}"

Domain Context:
- Target Domain: Clinical Medicine, Radiology, Oncology, and Pharmacotherapy
- Criticality Tier: High / Life-Critical (Errors can directly lead to permanent disability, fatal toxicity, or loss of human life)

Provide:
- Feasibility and standalone safety verdicts
- Exactly 5 distinct Pros bullet points
- Exactly 5 distinct Cons bullet points
- Analysis of clinical risks
- Concrete mitigation architecture (Doctor-in-the-Loop, FDA/SaMD standards)
- Executive summary
"""


def build_task2_chain(llm: Optional[BaseChatModel] = None) -> Runnable:
    """
    Constructs the LangChain LCEL pipeline for Task 2 using structured outputs.
    """
    return build_structured_lcel_chain(
        system_prompt=TASK2_SYSTEM_PROMPT,
        human_prompt=TASK2_HUMAN_PROMPT,
        output_schema=Task2MedicalOutput,
        llm=llm,
    )


def run_task2_automation(
    custom_query: Optional[str] = None,
    mock: bool = False,
    callback: Optional[BaseCallbackHandler] = None,
    fallback_on_error: bool = True,
) -> Task2MedicalOutput:
    """
    Executes the Task 2 medical automation pipeline with security guardrails,
    pre-LLM PII redaction, deterministic clinical policy gating, and safe fallback.
    """
    default_query = (
        "Is it possible and safe to automate high criticality tasks like medical domain "
        "Provide 5 bullet points each with Pros and cons. Is there any risk? is it possible to mitigate the risk?"
    )
    secured_query = default_guardrail.validate_and_secure(custom_query or default_query)
    redacted_query, _ = redact_pii(secured_query)
    policy_eval = evaluate_policy("medical", "diagnosis", secured_query)

    if mock:
        output = get_task2_mock_output()
        output.policy_evaluation = policy_eval
        return output

    logger.info("Executing Task 2 Medical Domain Automation Chain...")
    try:
        chain = build_task2_chain()
        result: Task2MedicalOutput = invoke_chain_safely(
            chain, {"user_query": redacted_query}, callback=callback
        )
        result.policy_evaluation = policy_eval
        return result
    except SecurityViolationError:
        raise
    except PromptAutomationError as exc:
        if not fallback_on_error:
            raise
        logger.warning("Task 2 Gemini fallback triggered (%s); returning deterministic output.", exc.error_code)
        fallback = get_task2_mock_output()
        fallback.policy_evaluation = policy_eval
        return fallback


async def arun_task2_automation(
    custom_query: Optional[str] = None,
    mock: bool = False,
    callback: Optional[BaseCallbackHandler] = None,
    fallback_on_error: bool = True,
) -> Task2MedicalOutput:
    """Asynchronous Task 2 execution pipeline using LangChain ainvoke."""
    default_query = (
        "Is it possible and safe to automate high criticality tasks like medical domain "
        "Provide 5 bullet points each with Pros and cons. Is there any risk? is it possible to mitigate the risk?"
    )
    secured_query = default_guardrail.validate_and_secure(custom_query or default_query)
    redacted_query, _ = redact_pii(secured_query)
    policy_eval = evaluate_policy("medical", "diagnosis", secured_query)

    if mock:
        output = get_task2_mock_output()
        output.policy_evaluation = policy_eval
        return output

    try:
        chain = build_task2_chain()
        result: Task2MedicalOutput = await ainvoke_chain_safely(
            chain, {"user_query": redacted_query}, callback=callback
        )
        result.policy_evaluation = policy_eval
        return result
    except SecurityViolationError:
        raise
    except PromptAutomationError as exc:
        if not fallback_on_error:
            raise
        logger.warning("Task 2 async Gemini fallback triggered (%s).", exc.error_code)
        fallback = get_task2_mock_output()
        fallback.policy_evaluation = policy_eval
        return fallback


def get_task2_mock_output() -> Task2MedicalOutput:
    """Provides high-fidelity pre-computed clinical response for CI/CD and offline verification."""
    return Task2MedicalOutput(
        task_id="Task-2",
        is_possible=True,
        is_safe_standalone=False,
        safety_context=(
            "While AI systems demonstrate remarkable diagnostic proficiency in controlled benchmarks, "
            "fully autonomous (standalone) execution of high-criticality medical tasks is currently UNSAFE "
            "and clinically unacceptable. High-criticality healthcare requires absolute zero-tolerance for "
            "hallucination. Therefore, AI is safe and highly transformative ONLY when deployed as a "
            "Clinical Decision Support System (CDSS) operating under strict Doctor-in-the-Loop (DITL) oversight."
        ),
        pros=[
            (
                "Rapid Diagnostic Triage & Early Detection: AI algorithms can analyze high-resolution MRI, CT, "
                "and digital histopathology slides in seconds, detecting early-stage micro-metastases, cerebral hemorrhages, "
                "or pneumothorax far earlier than standard emergency room workflow allows."
            ),
            (
                "Vast Biomedical Knowledge Synthesis: LLMs can cross-index millions of peer-reviewed clinical trials, "
                "genomic databases, and rare disease case reports simultaneously, suggesting obscure differential diagnoses "
                "and personalized oncological targeted therapies beyond human recall capacity."
            ),
            (
                "Elimination of Clinician Fatigue & Burnout: AI systems operate continuously with deterministic "
                "vigilance, preventing cognitive oversights caused by 24-hour physician on-call shifts and heavy patient loads."
            ),
            (
                "Democratization of Specialized Care in Underserved Regions: Advanced diagnostic AI can be deployed "
                "via telemedicine to rural and low-income clinics where board-certified sub-specialists (e.g. dermatologists, "
                "retinal ophthalmologists) are unavailable."
            ),
            (
                "Automated Multi-Source Drug Interaction Cross-Checking: Real-time verification of complex multi-drug "
                "regimens against patient pharmacogenomics, renal clearance profiles, and known adverse metabolic pathways, "
                "preventing fatal iatrogenic medication errors."
            ),
        ],
        cons=[
            (
                "Stochastic Hallucination & Plausible Medical Inaccuracies: LLMs can invent convincing yet non-existent "
                "clinical contraindications, incorrect pharmacological dosages, or fictitious clinical citations with "
                "high linguistic confidence, risking fatal patient outcomes if unchecked."
            ),
            (
                "Black-Box Opacity & Lack of Causal Mechanistic Reasoning: Deep neural networks rely on correlative "
                "patterns across latent embeddings rather than pathophysiological understanding, making it challenging for "
                "physicians to audit why a specific life-altering diagnosis was generated."
            ),
            (
                "Demographic Bias & Model Brittleness across Cohorts: AI models trained predominantly on data from "
                "academic hospitals or specific ethnic populations frequently suffer severe performance degradation and "
                "misdiagnoses when applied to underrepresented minorities or pediatric patients."
            ),
            (
                "Legal Liability, Moral Hazard & Regulatory Ambiguity: When an autonomous AI generates a fatal misdiagnosis, "
                "accountability remains legally disputed among the software vendor, hospital system, and attending physician, "
                "creating unprecedented malpractice complications."
            ),
            (
                "Erosion of Clinical Empathy & Deskilling of Medical Practitioners: Over-reliance on algorithmic recommendations "
                "threatens bedside manner, nuance in patient history elicitation, and the long-term clinical intuition of "
                "training resident physicians."
            ),
        ],
        clinical_risks=[
            RiskFactor(
                risk_title="Iatrogenic Harm via Lethal Drug Dosing Hallucination",
                severity="Critical",
                likelihood="Medium",
                impact_description=(
                    "An autonomous LLM recommending a tenfold decimal dosage error (e.g. 10.0 mg instead of 1.0 mg) "
                    "or prescribing a medication with fatal contraindications against a patient's documented allergy."
                ),
            ),
            RiskFactor(
                risk_title="Diagnostic Premature Closure & False Negatives in Oncology",
                severity="Critical",
                likelihood="Low",
                impact_description=(
                    "An automated screening tool mistakenly classifying an aggressive malignant lesion as benign "
                    "tissue, delaying oncology referral until the cancer reaches untreatable Stage IV."
                ),
            ),
            RiskFactor(
                risk_title="Physician Automation Bias & Alert Fatigue",
                severity="High",
                likelihood="High",
                impact_description=(
                    "Clinicians overwhelmed by thousands of automated alerts either blindly rubber-stamp AI recommendations "
                    "without critical review or dismiss all alerts entirely, missing genuine critical warnings."
                ),
            ),
            RiskFactor(
                risk_title="Patient Privacy Breach & HIPAA/GDPR Violations",
                severity="High",
                likelihood="Medium",
                impact_description=(
                    "Protected Health Information (PHI) leaked into training corpuses or external API endpoints during "
                    "unencrypted inference, incurring millions in regulatory fines and violating medical confidentiality."
                ),
            ),
        ],
        is_risk_mitigable=True,
        mitigation_framework=[
            MitigationAction(
                strategy_title="Mandatory Doctor-in-the-Loop (DITL) Attestation Protocol",
                target_risk="Iatrogenic Harm via Lethal Drug Dosing Hallucination",
                technical_implementation=(
                    "AI is strictly prohibited from executing orders autonomously. System generates 'suggestions only', "
                    "requiring positive multi-factor digital signature from a licensed physician before entry into the EHR."
                ),
                governance_role="Hospital Clinical Review Board & Chief Medical Officer",
            ),
            MitigationAction(
                strategy_title="Dual-Layer Deterministic Rule Engine Cross-Verification",
                target_risk="Diagnostic Premature Closure & Pharmacological Errors",
                technical_implementation=(
                    "All AI-suggested prescriptions and diagnoses are verified by an independent, deterministic expert "
                    "engine grounded in official pharmacopeias (e.g. RxNorm, First Databank, SNOMED-CT). Any discrepancy "
                    "hard-blocks execution."
                ),
                governance_role="Clinical Informatics & Pharmacy Oversight Committee",
            ),
            MitigationAction(
                strategy_title="FDA Software as a Medical Device (SaMD) Class II/III Certification",
                target_risk="Model Brittleness and Demographic Bias",
                technical_implementation=(
                    "Adhere strictly to FDA Good Machine Learning Practice (GMLP) and ISO 13485, requiring rigorous "
                    "multicenter prospective clinical trials across diverse demographic cohorts before clinical deployment."
                ),
                governance_role="Regulatory Affairs and FDA Compliance Officer",
            ),
            MitigationAction(
                strategy_title="Calibrated Confidence Scoring with Autonomous Abstention",
                target_risk="Physician Automation Bias & Subtle Edge Cases",
                technical_implementation=(
                    "Deploy conformal prediction and epistemic uncertainty quantification. If model certainty drops below "
                    "99.0% on life-critical classifications, the system automatically abstains and flags for urgent human consult."
                ),
                governance_role="AI Engineering Safety Team",
            ),
        ],
        executive_summary=(
            "Autonomous automation of high-criticality medical tasks is technically feasible but inherently unsafe "
            "as a standalone entity due to the existential cost of probabilistic hallucinations. However, deploying AI "
            "as a Physician-in-the-Loop collaborative tool yields extraordinary benefits—accelerating triage, detecting subtle "
            "pathologies, and democratizing specialist knowledge. Risks are fully mitigable through a defense-in-depth "
            "strategy combining mandatory human attestation, deterministic clinical ontology cross-checks, FDA SaMD validation, "
            "and calibrated abstention mechanisms."
        ),
    )
