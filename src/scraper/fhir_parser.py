"""
src/scraper/fhir_parser.py
==========================
Turn FHIR R4 Bundles into flat ClinicalPatient records.

Why this exists:
    The prior-authorization side of the project reasons over patients, not over
    raw FHIR. A Bundle scatters the facts we need (demographics, diagnosis,
    requested drug, coverage, injection history) across a handful of resource
    types, each with its own nesting. This module collapses one Bundle into a
    single, flat ClinicalPatient dataclass so the rest of the system — prompt
    builders, the UI, the PDF letter generator — can read one object with stable
    field names instead of walking FHIR JSON everywhere. Every lookup defaults
    gracefully so a partial Bundle yields a partial-but-valid patient rather
    than a crash.
"""

import datetime
import glob
import os
import re
from dataclasses import dataclass

# Injection cadence and dosing live inside free-text FHIR fields, so we match
# the dose ("2 mg", "0.5 mg") with one shared pattern rather than re-deriving it.
_DOSE_PATTERN = re.compile(r"(\d+(?:\.\d+)?\s*mg)")

# Step-therapy in this domain means a documented bevacizumab/Avastin trial; payers
# accept either the generic or the brand, so we look for both, case-insensitively.
_STEP_THERAPY_DRUGS = ("bevacizumab", "avastin")


@dataclass
class ClinicalPatient:
    """One patient flattened from a FHIR R4 Bundle for prior-auth reasoning."""

    patient_id: str
    fhir_reference: str
    name: str
    date_of_birth: str
    age: int
    gender: str
    primary_diagnosis: str
    icd_code: str
    requested_drug: str
    drug_dose: str
    cpt_code: str
    oct_finding: str
    payer: str
    subscriber_id: str
    prior_injections_count: int
    last_injection_date: str
    treatment_naive: bool
    step_therapy_documented: bool


def _resources_by_type(bundle_dict: dict) -> dict[str, list[dict]]:
    """Group a Bundle's entry resources into lists keyed by resourceType."""
    grouped: dict[str, list[dict]] = {}
    for entry in bundle_dict.get("entry", []):
        resource = entry.get("resource", {})
        resource_type = resource.get("resourceType", "")
        if resource_type:
            grouped.setdefault(resource_type, []).append(resource)
    return grouped


def _compute_age(date_of_birth: str) -> int:
    """Return whole years from a YYYY-MM-DD birthdate, or 0 if unparseable."""
    if not date_of_birth:
        return 0
    try:
        birth = datetime.date.fromisoformat(date_of_birth)
    except ValueError:
        return 0
    # Spec mandates this exact day-count formula (not calendar-anniversary math)
    # so parser output matches whatever the data files were generated against.
    return (datetime.date.today() - birth).days // 365


def _patient_fields(patients: list[dict]) -> tuple[str, str, str, str]:
    """Pull (patient_id, name, date_of_birth, gender) from the first Patient."""
    if not patients:
        return "", "", "", ""
    patient = patients[0]
    patient_id = patient.get("id", "")
    date_of_birth = patient.get("birthDate", "")
    gender = patient.get("gender", "")

    names = patient.get("name", [])
    if names:
        given = " ".join(names[0].get("given", []))
        family = names[0].get("family", "")
        name = f"{given} {family}".strip()
    else:
        name = ""
    return patient_id, name, date_of_birth, gender


def _condition_fields(conditions: list[dict]) -> tuple[str, str]:
    """Pull (primary_diagnosis, icd_code) from the first Condition."""
    if not conditions:
        return "", ""
    code = conditions[0].get("code", {})
    diagnosis = code.get("text", "")
    coding = code.get("coding", [])
    icd_code = coding[0].get("code", "") if coding else ""
    return diagnosis, icd_code


def _medication_fields(requests: list[dict]) -> tuple[str, str]:
    """Pull (requested_drug brand, drug_dose) from the first MedicationRequest."""
    if not requests:
        return "", ""
    request = requests[0]
    concept = request.get("medicationCodeableConcept", {})
    med_text = concept.get("text", "")

    # The brand is everything before the "(generic)" parenthetical, e.g.
    # "Eylea (aflibercept) 2 mg" -> "Eylea".
    requested_drug = med_text.split("(")[0].strip()

    # Dose may sit in the medication text or fall back to dosageInstruction.
    dose_source = med_text
    instructions = request.get("dosageInstruction", [])
    if not _DOSE_PATTERN.search(dose_source) and instructions:
        dose_source = instructions[0].get("text", "")
    match = _DOSE_PATTERN.search(dose_source)
    drug_dose = match.group(1).strip() if match else ""
    return requested_drug, drug_dose


def _oct_finding(observations: list[dict]) -> str:
    """Return the valueString of the first Observation that carries one."""
    for observation in observations:
        value = observation.get("valueString", "")
        if value:
            return value
    return ""


def _coverage_fields(coverages: list[dict]) -> tuple[str, str]:
    """Pull (payer display, subscriber_id) from the first Coverage."""
    if not coverages:
        return "", ""
    coverage = coverages[0]
    payors = coverage.get("payor", [])
    payer = payors[0].get("display", "") if payors else ""
    subscriber_id = coverage.get("subscriberId", "")
    return payer, subscriber_id


def _last_injection_date(procedures: list[dict]) -> str:
    """Return the latest Procedure.performedDateTime date portion, else ''."""
    dates = []
    for procedure in procedures:
        performed = procedure.get("performedDateTime", "")
        if performed:
            # Keep only the date portion; FHIR datetimes carry an optional time.
            dates.append(performed.split("T")[0])
    return max(dates) if dates else ""


def _step_therapy_documented(procedures: list[dict]) -> bool:
    """Report whether any Procedure note mentions bevacizumab/avastin."""
    for procedure in procedures:
        for note in procedure.get("note", []):
            text = note.get("text", "").lower()
            if any(drug in text for drug in _STEP_THERAPY_DRUGS):
                return True
    return False


def parse_fhir_bundle(bundle_dict: dict) -> ClinicalPatient:
    """Flatten one FHIR R4 Bundle into a ClinicalPatient, defaulting missing data."""
    grouped = _resources_by_type(bundle_dict)
    patients = grouped.get("Patient", [])
    conditions = grouped.get("Condition", [])
    med_requests = grouped.get("MedicationRequest", [])
    observations = grouped.get("Observation", [])
    coverages = grouped.get("Coverage", [])
    procedures = grouped.get("Procedure", [])

    patient_id, name, date_of_birth, gender = _patient_fields(patients)
    primary_diagnosis, icd_code = _condition_fields(conditions)
    requested_drug, drug_dose = _medication_fields(med_requests)
    payer, subscriber_id = _coverage_fields(coverages)

    # Each injection is one Procedure resource, so the count is the history depth.
    prior_injections_count = len(procedures)

    return ClinicalPatient(
        patient_id=patient_id,
        # fhir_reference is intentionally the same string as the id — it is what
        # the UI and generated PDF cite, so we keep them in lockstep.
        fhir_reference=patient_id,
        name=name,
        date_of_birth=date_of_birth,
        age=_compute_age(date_of_birth),
        gender=gender,
        primary_diagnosis=primary_diagnosis,
        icd_code=icd_code,
        requested_drug=requested_drug,
        drug_dose=drug_dose,
        cpt_code="67028",
        oct_finding=_oct_finding(observations),
        payer=payer,
        subscriber_id=subscriber_id,
        prior_injections_count=prior_injections_count,
        last_injection_date=_last_injection_date(procedures),
        treatment_naive=prior_injections_count == 0,
        step_therapy_documented=_step_therapy_documented(procedures),
    )


def load_all_patients(fhir_dir: str) -> list[ClinicalPatient]:
    """Parse every *.json Bundle in a directory, skip failures, sort by last name."""
    import json

    patients: list[ClinicalPatient] = []
    for path in sorted(glob.glob(os.path.join(fhir_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as handle:
                bundle = json.load(handle)
            patients.append(parse_fhir_bundle(bundle))
        except (OSError, ValueError, KeyError, TypeError) as error:
            # One malformed Bundle should not sink the whole batch; warn and move on.
            print(f"[fhir] Skipping {path}: {error}")

    # Sort by family name so the cohort reads alphabetically in the UI/reports.
    patients.sort(key=lambda patient: patient.name.split()[-1] if patient.name else "")
    return patients
