"""Typed tool results, evidence, and final answer schemas."""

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

    @field_validator("requires_human_review", mode="before")
    @classmethod
    def require_json_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("Human review is mandatory")
        return value


class AssessmentError(ValueError):
    """A validation failure safe to display without raw model output."""


def parse_assessment(raw: str, evidence: Mapping[str, str]) -> MaintenanceAssessment:
    """Validate JSON and require cited excerpts from this run's evidence."""
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", raw.strip(), flags=re.S | re.I)
    if fenced:
        raw = fenced.group(1)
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
    if not cited and (
        assessment.severity != "unknown" or assessment.confidence != 0
        or not assessment.limitations
    ):
        raise AssessmentError("Assessment without evidence requires unknown severity, zero confidence and limitations")
    return assessment
