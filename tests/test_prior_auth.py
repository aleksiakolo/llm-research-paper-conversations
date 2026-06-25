"""
tests/test_prior_auth.py
========================
Hermetic unit tests for the FHIR -> ClinicalPatient parser and the prior-auth
decision logic (criteria checklist, approval likelihood, PDF rendering).

All offline: the FHIR bundles in data/fhir_patients/ are committed fixtures, the
criteria logic is pure, and reportlab renders the PDF locally. No Ollama, no FAISS.
"""

import dataclasses

import pytest

from src.prior_auth.generator import (
    CRITERIA_BY_PAYER,
    PriorAuthResult,
    _normalize_payer,
    check_criteria,
    determine_approval_likelihood,
)
from src.prior_auth.pdf_generator import generate_prior_auth_pdf
from src.scraper.fhir_parser import ClinicalPatient, load_all_patients

FHIR_DIR = "data/fhir_patients"


# --------------------------------------------------------------------------- #
# FHIR parser
# --------------------------------------------------------------------------- #
def test_load_all_patients_count_and_sort():
    patients = load_all_patients(FHIR_DIR)
    assert len(patients) == 5
    # Sorted by last name.
    last_names = [p.name.split()[-1] for p in patients]
    assert last_names == sorted(last_names)


def test_clinical_patient_fields_complete():
    expected = {
        "patient_id",
        "fhir_reference",
        "name",
        "date_of_birth",
        "age",
        "gender",
        "primary_diagnosis",
        "icd_code",
        "requested_drug",
        "drug_dose",
        "cpt_code",
        "oct_finding",
        "payer",
        "subscriber_id",
        "prior_injections_count",
        "last_injection_date",
        "treatment_naive",
        "step_therapy_documented",
    }
    assert {f.name for f in dataclasses.fields(ClinicalPatient)} == expected


def _by_last(name_fragment):
    return next(p for p in load_all_patients(FHIR_DIR) if name_fragment in p.name)


def test_parser_extracts_key_fields():
    chen = _by_last("Chen")  # treatment naive, UnitedHealthcare
    assert chen.treatment_naive is True
    assert chen.prior_injections_count == 0
    assert chen.requested_drug == "Lucentis"
    assert chen.drug_dose == "0.3 mg"
    assert chen.payer == "UnitedHealthcare"

    davis = _by_last("Davis")  # Medicare, bevacizumab/avastin trials documented
    assert davis.step_therapy_documented is True
    assert davis.prior_injections_count == 2
    assert davis.icd_code == "H35.32"

    rodriguez = _by_last("Rodriguez")  # Aetna, 3 prior injections, no step therapy
    assert rodriguez.requested_drug == "Eylea"
    assert rodriguez.drug_dose == "2 mg"
    assert rodriguez.prior_injections_count == 3
    assert rodriguez.step_therapy_documented is False
    assert "IRF" in rodriguez.oct_finding or "SRF" in rodriguez.oct_finding


# --------------------------------------------------------------------------- #
# Payer normalization
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("BlueCross BlueShield", "BlueCross"),
        ("UnitedHealthcare", "UnitedHealthcare"),
        ("Medicare Part B", "Medicare"),
        ("Cigna", "Cigna"),
        ("Aetna", "Aetna"),
        ("Some Unknown Plan", "Aetna"),  # default
    ],
)
def test_normalize_payer(raw, expected):
    assert _normalize_payer(raw) == expected
    assert expected in CRITERIA_BY_PAYER


# --------------------------------------------------------------------------- #
# Criteria + likelihood
# --------------------------------------------------------------------------- #
def test_davis_step_therapy_is_amber_review():
    davis = _by_last("Davis")
    checklist = check_criteria(davis, davis.payer)
    step = [c for c in checklist if "step therapy" in c["criterion"].lower()][0]
    assert step["met"] is None and step["color"] == "amber"
    assert determine_approval_likelihood(checklist)[0] == "review_required"


def test_rodriguez_all_green_likely_approved():
    rodriguez = _by_last("Rodriguez")
    checklist = check_criteria(rodriguez, rodriguez.payer)
    assert all(c["met"] is True for c in checklist)
    assert determine_approval_likelihood(checklist)[0] == "likely_approved"


def test_medicare_no_step_no_naive_is_denied():
    """A Medicare patient with no bevacizumab trial and prior treatment -> hard denial."""
    davis = _by_last("Davis")
    synthetic = dataclasses.replace(davis, step_therapy_documented=False, treatment_naive=False)
    checklist = check_criteria(synthetic, "Medicare")
    step = [c for c in checklist if "step therapy" in c["criterion"].lower()][0]
    assert step["met"] is False and step["color"] == "red"
    assert determine_approval_likelihood(checklist)[0] == "likely_denied"


def test_determine_likelihood_precedence():
    def row(met):
        return {"criterion": f"c-{met}", "met": met, "note": "", "color": "x"}

    denied = [row(True), row(None), row(False)]
    review = [row(True), row(None)]
    approved = [row(True), row(True)]
    assert determine_approval_likelihood(denied)[0] == "likely_denied"
    assert determine_approval_likelihood(review)[0] == "review_required"
    assert determine_approval_likelihood(approved)[0] == "likely_approved"


# --------------------------------------------------------------------------- #
# PDF rendering
# --------------------------------------------------------------------------- #
def test_generate_pdf_bytes():
    patient = _by_last("Davis")
    checklist = check_criteria(patient, patient.payer)
    likelihood, color, message = determine_approval_likelihood(checklist)
    result = PriorAuthResult(
        patient_id=patient.patient_id,
        fhir_reference=patient.fhir_reference,
        letter="First justification paragraph.\n\nSecond paragraph with detail.",
        criteria_checklist=checklist,
        approval_likelihood=likelihood,
        approval_color=color,
        approval_message=message,
    )
    pdf = generate_prior_auth_pdf(patient, result, "2026-07-20")
    assert isinstance(pdf, bytes)
    assert pdf[:5] == b"%PDF-"
    assert len(pdf) > 1500
