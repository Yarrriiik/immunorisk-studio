"""Wire inputs: canonical feature names, finite numbers, no implicit aliases."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

CohortName = Literal["sepsis", "peritonitis", "ihd", "il2_postcovid"]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Reference(WireModel):
    sofa: float | None = Field(default=None, ge=0, le=24)


class Input(WireModel):
    shared_only: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    model_mode: Literal["original", "experimental", "both"] = Field(
        default="original", exclude_if=lambda mode: mode == "original")
    cohort: CohortName
    case_id: str = Field(min_length=1, max_length=100)
    contract_hash: str = Field(min_length=64, max_length=64)
    revision: int = Field(default=0, ge=0)
    values: dict[str, str | float | None] = Field(max_length=1500)
    reference: Reference = Field(default_factory=Reference)

    @field_validator("values", mode="before")
    @classmethod
    def reject_booleans(cls, value):
        if isinstance(value, dict) and any(isinstance(v, bool) for v in value.values()):
            raise ValueError("Boolean feature values are not supported")
        return value

    @field_validator("case_id")
    @classmethod
    def trim_identifier(cls, value):
        if not value.strip():
            raise ValueError("A case identifier is required")
        return value.strip()


class Login(WireModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=1024)


class ScenarioInput(WireModel):
    input: Input


class ScenarioSave(WireModel):
    preview_id: str


class DraftWrite(WireModel):
    input: Input
    expected_version: int = Field(ge=0)


class ImportText(WireModel):
    source: Literal["text", "json"]
    cohort: CohortName
    contract_hash: str
    content: str = Field(max_length=2_000_000)
    row_index: int = Field(default=0, ge=0)
    mapping: dict[str, str] = Field(default_factory=dict, max_length=1500)


class ImportSelection(WireModel):
    upload_id: str
    cohort: CohortName
    contract_hash: str
    sheet: str | None = None
    row_index: int = Field(ge=0)
    mapping: dict[str, str] = Field(default_factory=dict, max_length=1500)


class ProfileUpdate(WireModel):
    display_name: str = Field(min_length=1, max_length=100)
    specialization: str | None = Field(default=None, max_length=100)


class Issue(WireModel):
    code: str
    field: str | None
    message: str
    severity: Literal["error", "warning"]


class PublicError(WireModel):
    code: str
    message: str
    request_id: str
    issues: list[Issue]


class InputReport(WireModel):
    name: str
    method: Literal["catboost", "coefficient", "trees"]
    used: int
    total: int
    excluded: int
    priority: list[str]
    missing: list[str]
    withheld: list[str]
    reference_rows: int | None
    approximate: bool = Field(default=False, exclude_if=lambda value: not value)
    unchecked: list[str]
    below: list[str]
    above: list[str]


class Validation(WireModel):
    reports: list[InputReport] = Field(default_factory=list, exclude_if=lambda items: not items)
    units: dict[str, str] = Field(default_factory=dict)
    valid: bool
    normalized_input: Input
    filled_count: int
    total_count: int
    filled_feature_names: list[str]
    profile_filled_count: int
    profile_total_count: int
    issues: list[Issue]


class ModelIdentity(WireModel):
    id: str
    schema_version: int
    contract_hash: str
    task: Literal["regression", "classification", "multiclass"]
    target_col: str


class Regression(WireModel):
    task: Literal["regression"]
    value: float
    unit: Literal["баллы"]


class Binary(WireModel):
    task: Literal["classification"]
    predicted_label: Literal[0, 1]
    positive_probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    source_class_labels: list[str | int]


class Probability(WireModel):
    label: str | int
    probability: float = Field(ge=0, le=1)


class Multiclass(WireModel):
    task: Literal["multiclass"]
    predicted_label: str | int
    probabilities: list[Probability]
    top3: list[Probability]


Prediction = Regression | Binary | Multiclass


class StabilityExample(WireModel):
    fields: list[str]
    value: float | None
    shift: float = Field(ge=0)
    flipped: bool
    prediction: Prediction = Field(discriminator="task")


class Stability(WireModel):
    source: Literal["original", "experimental"]
    status: Literal["ready", "insufficient", "unavailable"]
    omissions: int = Field(default=0, ge=0)
    variations: int = Field(default=0, ge=0)
    flips: int = Field(default=0, ge=0)
    max_shift: float | None = Field(default=None, ge=0)
    examples: list[StabilityExample] = Field(default_factory=list, max_length=3)


class Explanation(WireModel):
    method: Literal["shap", "linear", "path"]
    base: float
    score: float
    label: str | None
    contributions: dict[str, float]


class Experiment(WireModel):
    explanation: Explanation | None = Field(default=None, exclude_if=lambda value: value is None)
    id: str
    name: str
    used: list[str]
    total: int
    prediction: Prediction = Field(discriminator="task")


class Snapshot(WireModel):
    stability: list[Stability] = Field(default_factory=list, exclude_if=lambda items: not items)
    explanation: Explanation | None = Field(default=None, exclude_if=lambda value: value is None)
    other_scope: Prediction | None = Field(default=None, discriminator="task", exclude_if=lambda value: value is None)
    experiment: Experiment | None = Field(default=None, exclude_if=lambda value: value is None)
    input: Input
    prediction: Prediction = Field(discriminator="task")
    model: ModelIdentity
    quality: Validation
    created_at: str


class Analysis(WireModel):
    id: str
    kind: Literal["baseline", "scenario"]
    parent_id: str | None
    snapshot: Snapshot


class SavedCalculation(WireModel):
    persistence: Literal["saved"]
    calculation_id: str
    analysis: Analysis


class UnsavedCalculation(WireModel):
    persistence: Literal["pending_retry"]
    calculation_id: str
    snapshot: Snapshot
    retry_until: str
    message: str


Calculation = SavedCalculation | UnsavedCalculation


class OperationStatus(WireModel):
    status: Literal["not_found", "saved", "pending_retry"]
    calculation: Calculation | None


class DraftMigration(WireModel):
    source: Input
    input: Input
    expected_version: int = Field(ge=0)


class DraftArchive(WireModel):
    id: str
    input: Input
    version: int
    created_at: str


class ScenarioPreview(WireModel):
    preview_id: str
    parent_id: str
    snapshot: Snapshot
    changed_features: list[str]
    expires_at: str


class Draft(WireModel):
    input: Input
    version: int
    updated_at: str
    id: str | None = None


class CaseCreate(DraftWrite):
    id: str = Field(pattern=r"^[a-f0-9]{32}$")


class CaseSelect(WireModel):
    expected_version: int = Field(ge=0)


class CaseDraft(WireModel):
    id: str
    input: Input
    updated_at: str


class CaseSummary(WireModel):
    id: str
    case_id: str
    cohort: CohortName
    updated_at: str
    contract_hash: str
    filled_count: int
    field_count: int


class CasePage(WireModel):
    items: list[CaseSummary]
    active_id: str | None
    next_cursor: str | None


class User(WireModel):
    username: str
    display_name: str
    specialization: str | None


class Session(WireModel):
    user: User
    csrf_token: str


class FieldInfo(WireModel):
    name: str
    label: str
    type: Literal["numeric", "categorical"]
    required: bool
    unit: str | None
    hint: str | None = None
    unit_status: Literal["reviewed", "needs_review"]
    section: str
    options: list[str] | None


class ModelVersions(WireModel):
    id: str
    name: str
    features: list[str]
    unavailable: str | None
    historical: str | None
    evaluation: str
    note: str


class Cohort(WireModel):
    versions: ModelVersions | None = None
    cohort: CohortName
    display_name: str
    task: Literal["regression", "classification", "multiclass"]
    target_col: str
    feature_count: int
    available: bool
    model_id: str | None
    contract_hash: str


class CohortSchema(WireModel):
    cohort: CohortName
    schema_version: int
    contract_hash: str
    features: list[FieldInfo]
    min_present_features: int


class Example(WireModel):
    id: str
    synthetic: Literal[True]
    title: str
    variant: Literal["minimal", "extended"]
    input: Input


class AnalysisPage(WireModel):
    items: list[Analysis]
    next_cursor: str | None


class ImportPreview(WireModel):
    values: dict[str, str | float | None]
    record_count: int
    selected_row: int
    recognized_columns: list[str]
    unrecognized_columns: list[str]
    issues: list[Issue]


class Sheet(WireModel):
    name: str
    row_count: int


class Upload(WireModel):
    upload_id: str
    sheets: list[Sheet]
    expires_at: str


class SweepRequest(WireModel):
    feature: str | None = Field(default=None, max_length=500)
    low: float | None = Field(default=None, strict=True)
    high: float | None = Field(default=None, strict=True)


class SweepPoint(WireModel):
    x: float
    primary: Prediction
    secondary: Prediction | None


class Sweep(WireModel):
    minimum: int | None
    maximum: int | None
    integer: bool
    features: list[str]
    feature: str
    linked: list[str]
    baseline: float
    points: list[SweepPoint]
