"""Typed tool results, evidence, and final answer schemas."""

import json
import re
from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator


AssetId = Annotated[str, StringConstraints(pattern=r"^P-[0-9]{3}$", min_length=5, max_length=5)]
QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
AnswerText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class AssetArguments(StrictModel):
    asset_id: Annotated[AssetId, Field(description="Pump ID, for example P-102.")]


class SearchArguments(StrictModel):
    query: Annotated[QueryText, Field(description="Technical question to search in the simulated manuals.")]


class Evidence(StrictModel):
    source_id: AnswerText
    fact: AnswerText


class ReferenceCheck(StrictModel):
    observed_source: AnswerText
    reference_source: AnswerText
    metric: Literal["temperature", "vibration"]
    unit: Literal["°C", "mm/s RMS"]
    value: float
    lower: float
    upper: float
    relation: Literal["below", "within", "above"]
    applicability: Literal["Simulated steady-duty range; comparable operating conditions are unverified."]


class MaintenanceAssessment(StrictModel):
    asset_id: AssetId | None
    issue_summary: AnswerText
    severity: Literal["unknown", "low", "medium", "high"]
    supporting_evidence: list[Evidence]
    interpretation: AnswerText
    recommended_checks: list[AnswerText]
    source_references: list[AnswerText]
    limitations: list[AnswerText]
    confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    requires_human_review: Literal[True]
    reference_checks: list[ReferenceCheck] = Field(default_factory=list)

    @field_validator("requires_human_review", mode="before")
    @classmethod
    def require_json_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("Human review is mandatory")
        return value


class AssessmentError(ValueError):
    """A validation failure safe to display without raw model output."""


def parse_assessment(
    raw: str, evidence: Mapping[str, str], *, attach_evidence: bool = False,
) -> MaintenanceAssessment:
    """Validate JSON and require cited excerpts from this run's evidence."""
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", raw.strip(), flags=re.S | re.I)
    if fenced:
        raw = fenced.group(1)
    if attach_evidence:
        try:
            data = json.loads(raw)
        except ValueError:
            raise AssessmentError("Assessment does not match the required JSON schema") from None
        if isinstance(data, dict) and "supporting_evidence" not in data:
            ids = data.get("source_references")
            if not isinstance(ids, list) or not all(isinstance(item, str) and item in evidence for item in ids):
                raise AssessmentError("Assessment references must match evidence IDs returned in this run")
            data["supporting_evidence"] = [
                {"source_id": item, "fact": evidence[item]} for item in dict.fromkeys(ids)
            ]
            raw = json.dumps(data)
    try:
        assessment = MaintenanceAssessment.model_validate_json(raw)
    except ValidationError:
        raise AssessmentError("Assessment does not match the required JSON schema") from None
    cited = {item.source_id for item in assessment.supporting_evidence}
    references = set(assessment.source_references)
    if cited != references or not references.issubset(evidence):
        raise AssessmentError("Assessment references must match evidence IDs returned in this run")
    if any(item.fact not in evidence[item.source_id] for item in assessment.supporting_evidence):
        raise AssessmentError("Supporting facts must be exact excerpts from the cited evidence")
    if assessment.reference_checks:
        raise AssessmentError("Reference checks are computed by the application")
    if not cited and (
        assessment.severity != "unknown" or assessment.confidence != 0
        or not assessment.limitations
    ):
        raise AssessmentError("Assessment without evidence requires unknown severity, zero confidence and limitations")
    return assessment


def evidence_only_assessment(evidence: Mapping[str, str]) -> MaintenanceAssessment:
    """Keep the original observations reviewable when model validation fails."""
    return parse_assessment(json.dumps({
        "asset_id": None,
        "issue_summary": "Model assessment could not be validated. Collected evidence is shown for review.",
        "severity": "unknown",
        "interpretation": "No validated diagnosis is available.",
        "recommended_checks": [],
        "source_references": list(evidence),
        "limitations": ["The model draft failed validation. Review the original simulated evidence."],
        "confidence": 0.0,
        "requires_human_review": True,
    }), evidence, attach_evidence=True)
