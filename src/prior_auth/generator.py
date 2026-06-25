"""
src/prior_auth/generator.py
===========================
Prior-authorization decision logic for anti-VEGF retinal injections.

Why this exists:
    Given a ClinicalPatient parsed from FHIR (see src/scraper/fhir_parser.py), the
    demo needs to produce three things a reviewer expects: a payer-specific criteria
    checklist (red/amber/green), an overall approval-likelihood call, and a formal
    prior-authorization letter. This module owns that logic.

    The criteria are encoded per payer because each payer publishes its own anti-VEGF
    coverage policy; CRITERIA_BY_PAYER is the single source of truth for which
    boxes get checked. The letter is LLM-written when an Ollama server is reachable,
    but falls back to a deterministic template so the demo still works fully offline.

    Retrieval (faiss_store) only supplies *reference* policy text for the letter
    prompt — it never changes the deterministic checklist logic, so the decision a
    reviewer sees is reproducible regardless of what the index returns.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.generation.llm_client import OllamaClient
    from src.indexing.faiss_store import FaissStore
    from src.scraper.fhir_parser import ClinicalPatient

# Payer-specific anti-VEGF coverage criteria. Keys are the normalized payer names
# produced by _normalize_payer; the lists are the exact checklist labels shown in
# the UI/PDF and must not be reworded without updating downstream snapshots.
CRITERIA_BY_PAYER: dict[str, list[str]] = {
    "Aetna": [
        "Diagnosis of AMD or DME confirmed by OCT imaging",
        "Active fluid (IRF or SRF) documented on recent OCT",
        "Requested medication is on Aetna formulary for this indication",
        "Treatment administered by or under supervision of retinal specialist",
    ],
    "UnitedHealthcare": [
        "Diagnosis confirmed by board-certified ophthalmologist",
        "Patient is treatment naive OR prior treatment failure documented",
        "OCT documentation of retinal pathology within 90 days",
        "Requested drug is FDA-approved for the documented indication",
    ],
    "Medicare": [
        "Diagnosis confirmed meeting LCD criteria",
        "Step therapy: bevacizumab trial documented OR medical exception stated",
        "OCT imaging within 90 days showing active disease",
        "Best corrected visual acuity documented",
        "Treatment by retinal specialist with documented clinical necessity",
    ],
    "Cigna": [
        "Clinical diagnosis confirmed by ophthalmologist",
        "Requested medication on Cigna formulary",
        "OCT documentation of active retinal disease",
        "Prior treatment history documented if applicable",
    ],
    "BlueCross": [
        "Diagnosis of AMD or DME confirmed",
        "Active disease documented on imaging",
        "Prescribed medication appropriate for documented indication",
        "Specialist oversight documented",
    ],
}

# Maps a tri-state met flag to the badge color the UI/PDF renders.
_COLOR_BY_MET: dict[object, str] = {True: "green", False: "red", None: "amber"}


@dataclass
class PriorAuthResult:
    """A complete prior-authorization decision: letter, checklist, and likelihood."""

    patient_id: str
    fhir_reference: str
    letter: str
    criteria_checklist: list[dict]
    approval_likelihood: str
    approval_color: str
    approval_message: str


def _normalize_payer(payer: str) -> str:
    """Map a Coverage display string to a CRITERIA_BY_PAYER key, defaulting to Aetna."""
    # Match on substrings because payer display text varies ("BlueCross BlueShield",
    # "UnitedHealthcare", "Medicare Part B", etc.). Order is unambiguous since the
    # tokens don't overlap.
    text = (payer or "").lower()
    if "blue" in text:
        return "BlueCross"
    if "united" in text:
        return "UnitedHealthcare"
    if "medicare" in text:
        return "Medicare"
    if "cigna" in text:
        return "Cigna"
    if "aetna" in text:
        return "Aetna"
    return "Aetna"


def check_criteria(patient: "ClinicalPatient", payer: str) -> list[dict]:
    """Evaluate each of the normalized payer's criteria against the patient record."""
    payer_key = _normalize_payer(payer)
    checklist: list[dict] = []

    for criterion in CRITERIA_BY_PAYER[payer_key]:
        lowered = criterion.lower()

        # Step therapy is the strictest rule and the only one that can produce a
        # hard denial, so it is checked first (and its wording is distinctive).
        if "step therapy" in lowered:
            if not patient.step_therapy_documented and not patient.treatment_naive:
                met: bool | None = False
                note = "Step therapy (bevacizumab trial) required or medical exception needed"
            elif patient.step_therapy_documented:
                # A bevacizumab trial is on file, but Medicare LCD step therapy turns
                # on trial *adequacy* (duration + documented inadequate response), not
                # mere presence. Flag it amber so the reviewer confirms it satisfies the
                # policy before submission rather than auto-passing.
                met = None
                note = (
                    "Bevacizumab (Avastin) trial documented - confirm it meets LCD "
                    "step-therapy duration and that inadequate response is recorded"
                )
            else:
                met = True
                note = "Treatment naive - first line, step therapy not applicable"

        # Diagnosis: present iff we extracted an ICD code from the record.
        elif "diagnosis" in lowered:
            if patient.icd_code:
                met = True
                note = f"ICD code {patient.icd_code} documented"
            else:
                met = None
                note = "Diagnosis code not found in record"

        # Fluid / OCT / active-disease: keyed off explicit IRF/SRF in the OCT text.
        elif "oct" in lowered or "fluid" in lowered or "active disease" in lowered:
            if "IRF" in patient.oct_finding or "SRF" in patient.oct_finding:
                met = True
                note = f"OCT documents active fluid: {patient.oct_finding}"
            else:
                met = None
                note = "OCT does not explicitly document IRF/SRF"

        # Formulary / FDA-approval: assumed satisfied for this demo.
        elif "formulary" in lowered or "fda-approved" in lowered or "appropriate" in lowered:
            met = True
            note = "Assumed on formulary for this indication"

        # Prior-treatment history.
        elif "prior treatment" in lowered or "treatment history" in lowered:
            met = True
            note = (
                "Treatment naive - first line"
                if patient.treatment_naive
                else f"{patient.prior_injections_count} prior injections documented"
            )

        # Visual acuity, specialist oversight, supervision: documented per practice.
        else:
            met = True
            note = "Documented per submitting practice"

        checklist.append(
            {
                "criterion": criterion,
                "met": met,
                "note": note,
                "color": _COLOR_BY_MET[met],
            }
        )

    return checklist


def determine_approval_likelihood(criteria_checklist: list[dict]) -> tuple[str, str, str]:
    """Reduce a checklist to (likelihood, color, message) using worst-criterion logic."""
    # A single hard failure denies; otherwise any unknown drops us to manual review;
    # only an all-met checklist is likely approved.
    failed = [item["criterion"] for item in criteria_checklist if item["met"] is False]
    unknown = [item["criterion"] for item in criteria_checklist if item["met"] is None]

    if failed:
        message = f"Likely denied: unmet requirement(s) - {'; '.join(failed)}"
        return "likely_denied", "red", message
    if unknown:
        message = f"Manual review required: unconfirmed criteria - {'; '.join(unknown)}"
        return "review_required", "amber", message
    return (
        "likely_approved",
        "green",
        "Likely approved: all payer criteria appear satisfied",
    )


def generate_prior_auth_letter(
    patient: "ClinicalPatient",
    injection_date: str,
    context_chunks: list[str],
    llm_client: "OllamaClient",
) -> str:
    """Write a formal prior-authorization letter, LLM-generated with an offline fallback."""
    treatment_history = (
        "Treatment naive - this is the first anti-VEGF injection."
        if patient.treatment_naive
        else (
            f"{patient.prior_injections_count} prior anti-VEGF injections; "
            f"most recent on {patient.last_injection_date}."
        )
    )

    reference = "\n".join(f"- {chunk}" for chunk in context_chunks) if context_chunks else "None"

    prompt = (
        "Write a prior authorization letter for the following anti-VEGF injection request.\n\n"
        f"Patient: {patient.name} (DOB {patient.date_of_birth}, age {patient.age})\n"
        f"Diagnosis: {patient.primary_diagnosis} (ICD-10 {patient.icd_code})\n"
        f"Requested {patient.requested_drug} {patient.drug_dose} CPT {patient.cpt_code}\n"
        f"Payer: {patient.payer}\n"
        f"Requested date: {injection_date}\n"
        f"OCT findings: {patient.oct_finding}\n"
        f"Treatment history summary: {treatment_history}\n\n"
        "Use the following payer criteria as reference:\n"
        f"{reference}\n\n"
        "Requirements: formal tone; address each payer criterion; reference the OCT "
        "findings as justification; clearly state medical necessity; 3-4 paragraphs; "
        "no salutation and no signature block."
    )

    letter, _, _ = llm_client.generate(
        prompt,
        system_prompt="You are a retinal specialist writing a formal prior authorization letter.",
    )

    # The OllamaClient returns "<error: ...>" strings on any failure. Detect that and
    # fall back to a deterministic template so the demo never shows an error string.
    if letter.startswith("<error"):
        return _fallback_letter(patient, injection_date, treatment_history)

    return letter


def _fallback_letter(
    patient: "ClinicalPatient",
    injection_date: str,
    treatment_history: str,
) -> str:
    """Build a deterministic letter from patient fields when the LLM is unreachable."""
    return (
        f"This letter requests prior authorization for {patient.requested_drug} "
        f"{patient.drug_dose} (CPT {patient.cpt_code}) for {patient.name}, "
        f"date of birth {patient.date_of_birth} (age {patient.age}), with a diagnosis of "
        f"{patient.primary_diagnosis} (ICD-10 {patient.icd_code}). The requested treatment "
        f"date is {injection_date}.\n\n"
        f"Recent OCT imaging documents {patient.oct_finding}, confirming active retinal "
        "disease that requires anti-VEGF therapy. Without treatment, the patient is at "
        "significant risk of progressive vision loss.\n\n"
        f"Treatment history: {treatment_history} The requested medication is appropriate "
        "and medically necessary for the documented indication, and treatment is provided "
        "under the supervision of a retinal specialist.\n\n"
        f"We respectfully request that {patient.payer} approve this authorization based on "
        "the clinical documentation and imaging provided."
    )


def generate_prior_auth(
    patient: "ClinicalPatient",
    injection_date: str,
    faiss_store: "FaissStore",
    llm_client: "OllamaClient",
) -> PriorAuthResult:
    """Produce a full PriorAuthResult: retrieved reference text, letter, checklist, likelihood."""
    # Pull payer-policy reference text from two angles (payer rules + drug/indication)
    # to give the letter prompt useful grounding. Retrieval is best-effort only — a
    # missing or empty index simply yields no reference chunks.
    context_chunks: list[str] = []
    if faiss_store is not None and getattr(faiss_store, "chunks", None):
        queries = [
            f"{patient.payer} prior authorization anti-VEGF criteria",
            f"{patient.primary_diagnosis} treatment criteria {patient.requested_drug}",
        ]
        seen: set[str] = set()
        for query in queries:
            for chunk, _score in faiss_store.search(query, k=4):
                if chunk.text not in seen:
                    seen.add(chunk.text)
                    context_chunks.append(chunk.text)

    letter = generate_prior_auth_letter(patient, injection_date, context_chunks, llm_client)
    criteria_checklist = check_criteria(patient, patient.payer)
    likelihood, color, message = determine_approval_likelihood(criteria_checklist)

    return PriorAuthResult(
        patient_id=patient.patient_id,
        fhir_reference=patient.fhir_reference,
        letter=letter,
        criteria_checklist=criteria_checklist,
        approval_likelihood=likelihood,
        approval_color=color,
        approval_message=message,
    )
