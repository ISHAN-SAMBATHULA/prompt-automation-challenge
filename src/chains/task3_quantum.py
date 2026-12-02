"""
Task 3: Quantum Computing vs AI Comparative Automation Chain.
Automates prompt-driven evaluation of Low, Medium, High criticality tasks under
Quantum Computing, and provides exactly 5 rigorous comparative points against AI.
"""

import logging
from typing import Optional
from langchain_core.runnables import Runnable
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel

from src.models import (
    Task3QuantumOutput,
    CriticalityAssessment,
    TechComparisonPoint,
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

TASK3_SYSTEM_PROMPT = """You are a Principal Quantum Information Scientist, Theoretical Computer Scientist, and Advanced AI Systems Architect.
Your mission is to perform an authoritative comparative analysis evaluating the capability of Quantum Computing (QC) to automate tasks across Low, Medium, and High criticality tiers, and contrast Quantum Computing directly against Artificial Intelligence (AI).

Core Instructions:
1. Criticality Applicability Analysis:
   - Low Criticality: Address why using Quantum Computing for mundane automation (e.g., text parsing, spreadsheet updates, routine email classification) is fundamentally impractical and cost-prohibitive.
   - Medium Criticality: Evaluate operational tasks (e.g. portfolio rebalancing, supply chain logistics, combinatorial scheduling) using hybrid quantum-classical algorithms (QAOA, VQE, Grover's search).
   - High Criticality: Detail breakthrough domains (e.g., molecular drug discovery, quantum material simulation, post-quantum cryptographic transitions, macro-economic equilibrium simulation) where Fault-Tolerant Quantum Computing (FTQC) achieves true quantum supremacy.
2. Comparative Analysis (AI vs. Quantum Computing): Provide EXACTLY 5 comprehensive, highly technical bullet points comparing AI with Quantum Computing across:
   - Dimension 1: Computational Mechanism & Fundamental Physics
   - Dimension 2: Physical Hardware, Cryogenics & Operating Environments
   - Dimension 3: Problem Space & Algorithmic Complexity Classes (BQP vs Heuristic Search)
   - Dimension 4: Energy Footprint, Infrastructure Overhead & Scalability
   - Dimension 5: Error Profiles, Determinism, Verification & Fault Tolerance
3. NISQ vs FTQC Roadmap: Provide context on current Noisy Intermediate-Scale Quantum hardware vs future error-corrected systems.
4. Output: Strictly adhere to the Pydantic schema, ensuring EXACTLY 5 items in 'ai_vs_quantum_comparison'.
"""

TASK3_HUMAN_PROMPT = """Perform an in-depth scientific and computational evaluation of the following question:
"{user_query}"

Domain Context:
- Technologies Compared: Classical Artificial Intelligence (Deep Learning, Transformers, LLMs) vs. Quantum Computing (Superconducting Qubits, Trapped Ions, Photonic QC)
- Criticality Spectrum: Low, Medium, High

Provide:
- Overall feasibility verdict
- Granular breakdown of Low, Medium, and High criticality suitability
- Exactly 5 technical comparison points between AI and Quantum Computing
- NISQ vs Fault-Tolerant roadmap
- Executive summary
"""


def build_task3_chain(llm: Optional[BaseChatModel] = None) -> Runnable:
    """
    Constructs the LangChain LCEL pipeline for Task 3 using structured outputs.
    """
    return build_structured_lcel_chain(
        system_prompt=TASK3_SYSTEM_PROMPT,
        human_prompt=TASK3_HUMAN_PROMPT,
        output_schema=Task3QuantumOutput,
        llm=llm,
    )


def run_task3_automation(
    custom_query: Optional[str] = None,
    mock: bool = False,
    callback: Optional[BaseCallbackHandler] = None,
    fallback_on_error: bool = True,
) -> Task3QuantumOutput:
    """
    Executes the Task 3 quantum automation pipeline with security guardrails,
    pre-LLM PII redaction, deterministic policy gating, and safe fallback.
    """
    default_query = (
        "Is it possible to automate low,medium,high criticality tasks using Quantum computing technology? "
        "Provide 5 bullet points each comparing AI technology with Quantum computing"
    )
    secured_query = default_guardrail.validate_and_secure(custom_query or default_query)
    redacted_query, _ = redact_pii(secured_query)
    policy_eval = evaluate_policy("quantum", "criticality_comparison", secured_query)

    if mock:
        output = get_task3_mock_output()
        output.policy_evaluation = policy_eval
        return output

    logger.info("Executing Task 3 Quantum Computing Automation Chain...")
    try:
        chain = build_task3_chain()
        result: Task3QuantumOutput = invoke_chain_safely(
            chain, {"user_query": redacted_query}, callback=callback
        )
        result.policy_evaluation = policy_eval
        return result
    except SecurityViolationError:
        raise
    except PromptAutomationError as exc:
        if not fallback_on_error:
            raise
        logger.warning("Task 3 Gemini fallback triggered (%s); returning deterministic output.", exc.error_code)
        fallback = get_task3_mock_output()
        fallback.policy_evaluation = policy_eval
        return fallback


async def arun_task3_automation(
    custom_query: Optional[str] = None,
    mock: bool = False,
    callback: Optional[BaseCallbackHandler] = None,
    fallback_on_error: bool = True,
) -> Task3QuantumOutput:
    """Asynchronous Task 3 execution pipeline using LangChain ainvoke."""
    default_query = (
        "Is it possible to automate low,medium,high criticality tasks using Quantum computing technology? "
        "Provide 5 bullet points each comparing AI technology with Quantum computing"
    )
    secured_query = default_guardrail.validate_and_secure(custom_query or default_query)
    redacted_query, _ = redact_pii(secured_query)
    policy_eval = evaluate_policy("quantum", "criticality_comparison", secured_query)

    if mock:
        output = get_task3_mock_output()
        output.policy_evaluation = policy_eval
        return output

    try:
        chain = build_task3_chain()
        result: Task3QuantumOutput = await ainvoke_chain_safely(
            chain, {"user_query": redacted_query}, callback=callback
        )
        result.policy_evaluation = policy_eval
        return result
    except SecurityViolationError:
        raise
    except PromptAutomationError as exc:
        if not fallback_on_error:
            raise
        logger.warning("Task 3 async Gemini fallback triggered (%s).", exc.error_code)
        fallback = get_task3_mock_output()
        fallback.policy_evaluation = policy_eval
        return fallback


def get_task3_mock_output() -> Task3QuantumOutput:
    """Provides high-fidelity pre-computed scientific response for CI/CD and offline verification."""
    return Task3QuantumOutput(
        task_id="Task-3",
        is_automation_possible_overall=True,
        criticality_breakdown=[
            CriticalityAssessment(
                criticality_level="Low",
                is_applicable=False,
                quantum_readiness="Not Recommended",
                technical_rationale=(
                    "Quantum computing is fundamentally unsuited and economically prohibitive for low-criticality "
                    "tasks (e.g. basic document filing, simple regex parsing, standard web scraping, or email routing). "
                    "Classical silicon microprocessors (CPUs/GPUs) execute deterministic von Neumann operations at GHz frequencies "
                    "for fractions of a microcent. Running such O(1) or O(N) operations on sub-kelvin cryogenic quantum hardware "
                    "introduces massive latency, quantum state preparation overhead, and millions of dollars in unnecessary infrastructure."
                ),
                example_use_cases=[
                    "Routine database CRUD transactions",
                    "Email classification and spam filtering",
                    "Static spreadsheet calculation and reporting",
                ],
            ),
            CriticalityAssessment(
                criticality_level="Medium",
                is_applicable=True,
                quantum_readiness="Emerging (NISQ)",
                technical_rationale=(
                    "Medium-criticality tasks involving mathematical optimization, portfolio diversification, and dynamic "
                    "traffic routing are actively beginning to benefit from hybrid Quantum-Classical algorithms. In the current "
                    "Noisy Intermediate-Scale Quantum (NISQ) era, algorithms like the Quantum Approximate Optimization Algorithm (QAOA) "
                    "and Variational Quantum Eigensolver (VQE) work alongside classical CPUs to explore complex combinatorial search "
                    "spaces faster than brute-force classical methods."
                ),
                example_use_cases=[
                    "Dynamic supply chain logistics and warehouse fleet routing",
                    "Financial risk index rebalancing and arbitrage modeling",
                    "Unstructured database search speedup using Grover's quantum search algorithm (quadratic O(√N) speedup)",
                ],
            ),
            CriticalityAssessment(
                criticality_level="High",
                is_applicable=True,
                quantum_readiness="High Advantage (FTQC)",
                technical_rationale=(
                    "High-criticality tasks represent the sweet spot for Quantum Supremacy and Fault-Tolerant Quantum Computing (FTQC). "
                    "Problems involving physical quantum mechanical nature (e.g., electronic orbitals in molecular drug targets) "
                    "scale exponentially on classical computers (2^N complexity), making exact classical simulation physically impossible. "
                    "Quantum computers naturally map these physical Hamiltonians onto quantum registers, enabling revolutionary leaps "
                    "in oncology therapeutics, ambient room-temperature superconductors, and post-quantum cryptanalysis via Shor's algorithm."
                ),
                example_use_cases=[
                    "Molecular quantum chemistry for enzymatic catalysts and oncology drug design",
                    "Shor's algorithm for discrete logarithm factorization and cryptanalytic validation",
                    "Complex climate model simulations and battery chemical electrolyte discovery",
                ],
            ),
        ],
        ai_vs_quantum_comparison=[
            TechComparisonPoint(
                comparison_dimension="Fundamental Mechanism & Operating Physics",
                ai_perspective=(
                    "AI operates on classical binary logic (bits representing 0 or 1). It relies on statistical "
                    "pattern recognition, matrix multiplication, and gradient descent optimization across deep neural "
                    "networks to approximate complex functional mappings from empirical training data."
                ),
                quantum_perspective=(
                    "Quantum computing operates on quantum bits (qubits) governed by quantum mechanics. It harnesses "
                    "quantum superposition (existing simultaneously in linear combinations of |0⟩ and |1⟩), quantum entanglement "
                    "(non-local correlation between particles), and quantum interference to explore vast solution spaces in parallel."
                ),
                key_differentiator=(
                    "AI is an empirical inductive pattern learner; Quantum Computing is a deterministic linear-algebraic physical processor."
                ),
            ),
            TechComparisonPoint(
                comparison_dimension="Physical Hardware & Operating Environment",
                ai_perspective=(
                    "AI executes on standard semiconductor architectures (CPUs, GPUs, TPUs, and Edge NPUs) operating reliably "
                    "at room temperature across commodity cloud datacenters or on local smartphones with minimal cooling infrastructure."
                ),
                quantum_perspective=(
                    "Leading quantum processors (superconducting transmon qubits) require specialized dilution refrigerators "
                    "cooled to approximately 15 millikelvin (-273.13°C, colder than deep space), ultra-high vacuum chambers, and "
                    "radio-frequency shielding to prevent thermal decoherence from destroying delicate quantum states."
                ),
                key_differentiator=(
                    "AI hardware is ubiquitous and room-temperature deployable; Quantum hardware requires extreme cryogenic laboratory physics."
                ),
            ),
            TechComparisonPoint(
                comparison_dimension="Problem Complexity Classes & Algorithmic Specialization",
                ai_perspective=(
                    "AI excels at heuristic, perceptual, and unstructured human-like cognitive tasks—such as natural language "
                    "understanding, computer vision, voice synthesis, and fuzzy decision-making where exact mathematical formulas do not exist."
                ),
                quantum_perspective=(
                    "Quantum computing excels strictly at specific mathematical complexity classes, notably BQP (Bounded-Error Quantum "
                    "Polynomial-Time). It provides proven exponential speedups for integer factorization (Shor's) and quantum simulation, "
                    "and quadratic speedups for unstructured search (Grover's), but does not speed up general arithmetic or text comprehension."
                ),
                key_differentiator=(
                    "AI solves perceptual and heuristic challenges; Quantum Computing solves combinatorial and mathematically intractable complexity classes."
                ),
            ),
            TechComparisonPoint(
                comparison_dimension="Energy Footprint & Algorithmic Efficiency",
                ai_perspective=(
                    "Training frontier foundation models requires colossal electrical energy (megawatt-hours to gigawatt-hours) "
                    "running thousands of GPUs for months. Model inference cost scales linearly with sequence length and token throughput."
                ),
                quantum_perspective=(
                    "Quantum computing incurs high static baseline energy to maintain cryogenic refrigeration systems, but the actual "
                    "computational execution requires exponentially fewer quantum gate operations than classical supercomputers for "
                    "exponential problems, yielding immense algorithmic energy advantage for targeted simulation workloads."
                ),
                key_differentiator=(
                    "AI has high ongoing compute FLOP energy; Quantum has high baseline cryogenic overhead but exponential algorithmic reduction."
                ),
            ),
            TechComparisonPoint(
                comparison_dimension="Error Profiles, Determinism & Output Verification",
                ai_perspective=(
                    "AI errors manifest as hallucinations, linguistic confabulations, distribution drift, and adversarial prompt vulnerability. "
                    "Verifying outputs is fundamentally probabilistic and empirical, often requiring human review or secondary validator models."
                ),
                quantum_perspective=(
                    "Quantum errors stem from physical environmental noise, cosmic rays, and gate infidelity causing qubit decoherence. "
                    "Outputs are obtained by collapsing quantum wavefunctions across multiple measurement 'shots'. Fault tolerance is achieved "
                    "mathematically via topological quantum error-correcting codes (e.g. Surface Codes), making results mathematically verifiable."
                ),
                key_differentiator=(
                    "AI suffers from cognitive/semantic hallucinations; Quantum Computing battles physical decoherence solvable via surface error correction."
                ),
            ),
        ],
        nisq_vs_fault_tolerant_timeline=(
            "We currently reside in the Noisy Intermediate-Scale Quantum (NISQ) era (50-1,000 physical qubits), where noise restricts "
            "circuits to shallow depths before decoherence sets in. True commercial revolution will arrive with Fault-Tolerant Quantum "
            "Computing (FTQC), anticipated between 2028-2035, when 1,000+ logical error-corrected qubits (utilizing millions of physical qubits) "
            "will reliably execute Shor's algorithm and full-scale ab-initio molecular dynamics."
        ),
        executive_summary=(
            "Quantum computing is not a universal replacement for classical computing or AI; applying it to low-criticality routine "
            "tasks is an inefficient misallocation of cryogenic resources. Instead, Quantum Computing is a specialized paradigm "
            "designed to solve mathematically intractable BQP problems across medium and high criticality domains—most notably "
            "combinatorial optimization, materials science, and quantum cryptography. Rather than competing, AI and Quantum Computing "
            "are profoundly complementary: Quantum Machine Learning (QML) and AI-driven quantum error correction represent the pinnacle "
            "of next-generation computational synthesis."
        ),
    )
