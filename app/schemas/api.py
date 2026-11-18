from datetime import date, time
from math import isfinite
import re
from typing import Annotated, Any, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator
from app.services.citation_verifier import AdvisorCitation


class Result(BaseModel):
    status: str = "OK"
    data: Any = None
    assumptions: list[str] = []
    missing_data: list[str] = []
    warnings: list[str] = []
    provenance: list[str] = []


class ProfileCreate(BaseModel):
    student_id: str = Field(min_length=1, max_length=80)
    full_name: str | None = None
    email: str | None = None
    curriculum_id: int


class ProfileOut(ProfileCreate):
    id: int
    model_config = ConfigDict(from_attributes=True)


class AttemptIn(BaseModel):
    course_code: str = Field(min_length=1, max_length=32)
    course_name: str | None = None
    credits: float | None = Field(default=None, gt=0, le=30)
    semester: str = Field(min_length=1)
    attempt_number: int = Field(default=1, ge=1)
    enrollment_status: Literal["IN_PROGRESS", "AWAITING_GRADE", "GRADED", "WITHDRAWN", "UNKNOWN"] = "GRADED"
    score_10: float | None = Field(default=None, ge=0, le=10)
    grade_point: float | None = Field(default=None, ge=0, le=4)
    letter_grade: str | None = None

    @model_validator(mode="after")
    def graded_has_a_grade(self):
        if self.enrollment_status == "GRADED" and self.score_10 is None and self.grade_point is None and not self.letter_grade:
            raise ValueError("Bản ghi GRADED phải có ít nhất một loại điểm")
        return self


class GPAPlanIn(BaseModel):
    target_gpa: float = Field(ge=0, le=4)
    remaining_gpa_credits: float = Field(ge=0)
    current_gpa: float | None = Field(default=None, ge=0, le=4)
    current_gpa_credits: float | None = Field(default=None, ge=0)
    current_quality_points: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_current(self):
        if self.current_gpa_credits is None:
            raise ValueError("Cần số tín GPA hiện tại, kể cả khi dùng quality points")
        if self.current_quality_points is None and self.current_gpa is None:
            raise ValueError("Cần quality points hoặc cả GPA hiện tại và số tín GPA")
        if self.current_gpa_credits == 0:
            if (self.current_quality_points or 0) != 0:
                raise ValueError("Quality points phải bằng 0 khi số tín GPA bằng 0")
            if self.current_gpa not in (None, 0):
                raise ValueError("GPA hiện tại phải trống hoặc bằng 0 khi chưa có tín GPA")
        if self.current_quality_points is not None and self.current_quality_points > 4 * self.current_gpa_credits + 1e-9:
            raise ValueError("Quality points vượt miền GPA hệ 4 đối với số tín đã nhập")
        if self.current_quality_points is not None and self.current_gpa is not None and self.current_gpa_credits > 0:
            derived = self.current_quality_points / self.current_gpa_credits
            if abs(derived - self.current_gpa) > 0.005:
                raise ValueError("current_gpa không nhất quán với quality points và số tín GPA")
        return self


class RetakeCandidate(BaseModel):
    course_code: str
    credits: float = Field(gt=0)
    old_grade_point: float = Field(ge=0, le=4)
    expected_grade_point: float = Field(ge=0, le=4)
    mandatory: bool = False


class RetakePlanIn(BaseModel):
    candidates: list[RetakeCandidate] = Field(max_length=20)
    strategy: Literal["MIN_RETAKE_COURSES", "MIN_RETAKE_CREDITS", "MAX_GPA_GAIN_WITHIN_LIMIT", "BALANCED"] = "BALANCED"
    max_retake_credits: float | None = Field(default=None, gt=0)
    required_quality_point_gain: float | None = Field(default=None, gt=0)


class ScenarioIn(BaseModel):
    student_id: int
    name: str = Field(min_length=1)
    target_gpa: float | None = Field(default=None, ge=0, le=4)
    career_goal: str | None = None
    max_credits_per_semester: float = Field(gt=0, le=40)
    remaining_semesters: int | None = Field(default=None, ge=1, le=20)
    retake_strategy: str = "BALANCED"
    planning_mode: Literal["FASTEST_GRADUATION", "GPA_FOCUSED", "CAREER_FOCUSED", "BALANCED"] = "BALANCED"
    assumptions: dict[str, Any] = {}

    @model_validator(mode="after")
    def validate_expected_grades(self):
        values = list((self.assumptions.get("expected_grade_points") or {}).values())
        if self.assumptions.get("default_expected_grade_point") is not None:
            values.append(self.assumptions["default_expected_grade_point"])
        if any(not isinstance(value, (int, float)) or not 0 <= value <= 4 for value in values):
            raise ValueError("Expected grade points phải là số trong [0, 4]")
        return self


class ChatIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")
    edit_from_sequence: int | None = Field(default=None, ge=1)
    expected_last_request_id: str | None = Field(default=None, min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")


    @model_validator(mode="after")
    def edit_cursor(self):
        if (self.edit_from_sequence is None) != (self.expected_last_request_id is None):
            raise ValueError("Sửa tin nhắn cần vị trí và phiên bản câu trả lời cuối")
        return self


class CancelChatIn(BaseModel):
    turn_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")


class AdvisorSessionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")


class AdvisorSessionRenameIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=120)


class ProfileConsentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    use_account_profile: StrictBool


class ScheduleTextPreviewIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")
    text: str = Field(min_length=1, max_length=500_000)


class ScheduleEntryIn(BaseModel):
    course_name: str = Field(min_length=1, max_length=240)
    course_code: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9._-]+$")
    class_code: str | None = Field(default=None, max_length=120)
    room: str | None = Field(default=None, max_length=120)
    instructor: str | None = Field(default=None, max_length=180)
    instructor_email: str | None = Field(default=None, max_length=180)
    date: date
    start_time: time
    end_time: time
    period_start: int | None = Field(default=None, ge=1, le=30)
    period_end: int | None = Field(default=None, ge=1, le=30)
    source: Literal["PASTE", "IMAGE", "MANUAL"] = "MANUAL"

    @field_validator("course_code", mode="before")
    @classmethod
    def normalize_course_code(cls, value):
        return str(value).strip().upper()

    @field_validator("class_code", "room", "instructor", "instructor_email", mode="before")
    @classmethod
    def normalize_optional(cls, value):
        if value is None:
            return None
        compact = " ".join(str(value).strip().split())
        return compact or None

    @model_validator(mode="after")
    def valid_time_and_email(self):
        if self.end_time <= self.start_time:
            raise ValueError("Giờ kết thúc phải sau giờ bắt đầu")
        if self.period_start is not None and self.period_end is not None and self.period_end < self.period_start:
            raise ValueError("Tiết kết thúc phải từ tiết bắt đầu trở đi")
        if self.instructor_email and not re.fullmatch(
            r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
            self.instructor_email,
        ):
            raise ValueError("Email giảng viên không đúng định dạng")
        return self


class ScheduleReplaceIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")
    entries: list[ScheduleEntryIn] = Field(min_length=1, max_length=500)


class ToolResult(BaseModel):
    status: str
    data: Any = None
    assumptions: list[str] = []
    missing_data: list[str] = []
    warnings: list[str] = []
    provenance: list[str] = []


class AdvisorResultBlock(BaseModel):
    tool_call_id: str
    tool_name: str
    status: str
    data: Any = None
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    provenance: list[str] = Field(default_factory=list)


class AdvisorSection(BaseModel):
    title: str
    content: str
    items: list[str] = Field(default_factory=list)
    evidence_tool_call_ids: list[str] = Field(default_factory=list)


PresentationStatus = Literal["VERIFIED", "PARTIAL", "UNKNOWN", "NEEDS_INPUT", "FAILED"]


class AdvisorMetricItem(BaseModel):
    label: str
    value: str
    detail: str | None = None
    emphasis: bool = False


class AdvisorKeyValueItem(BaseModel):
    label: str
    value: str
    status: str | None = None


class AdvisorTableColumn(BaseModel):
    key: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    label: str
    align: Literal["left", "center", "right"] = "left"


class AdvisorTableRow(BaseModel):
    values: dict[str, str]
    status: str | None = None
    emphasis: bool = False


class AdvisorChecklistItem(BaseModel):
    label: str
    detail: str | None = None
    state: Literal["DONE", "PENDING", "WARNING", "UNKNOWN", "INFO"] = "INFO"


class AdvisorTimelineItem(BaseModel):
    title: str
    date: str | None = None
    time: str | None = None
    detail: str | None = None
    meta: list[str] = Field(default_factory=list)


class AdvisorPresentationBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    block_id: str = Field(min_length=1, max_length=180)
    title: str
    description: str | None = None
    status: PresentationStatus
    evidence_tool_call_ids: list[str] = Field(min_length=1)


class AdvisorMetricsBlock(AdvisorPresentationBase):
    type: Literal["metrics"] = "metrics"
    metrics: list[AdvisorMetricItem] = Field(min_length=1)


class AdvisorTableBlock(AdvisorPresentationBase):
    type: Literal["table"] = "table"
    columns: list[AdvisorTableColumn] = Field(min_length=1)
    rows: list[AdvisorTableRow] = Field(min_length=1)


class AdvisorKeyValueBlock(AdvisorPresentationBase):
    type: Literal["key_value"] = "key_value"
    items: list[AdvisorKeyValueItem] = Field(min_length=1)


class AdvisorChecklistBlock(AdvisorPresentationBase):
    type: Literal["checklist"] = "checklist"
    items: list[AdvisorChecklistItem] = Field(min_length=1)


class AdvisorTimelineBlock(AdvisorPresentationBase):
    type: Literal["timeline"] = "timeline"
    events: list[AdvisorTimelineItem] = Field(min_length=1)


class AdvisorNoticeBlock(AdvisorPresentationBase):
    type: Literal["notice"] = "notice"
    tone: Literal["info", "warning", "error"] = "info"
    content: str
    items: list[str] = Field(default_factory=list)


from app.services.knowledge_catalog import CatalogPage


class AdvisorCatalogBlock(AdvisorPresentationBase):
    type: Literal["catalog"] = "catalog"
    catalog: CatalogPage


class AdvisorSourceImage(BaseModel):
    url: str = Field(pattern=r"^/api/knowledge/assets/[a-f0-9]{64}\.png$")
    pdf_page: int = Field(gt=0)
    role: Literal["TABLE_AND_CAPTION", "LINKED_CONTEXT", "LINKED_NOTES"]


class AdvisorSourceTableBlock(AdvisorPresentationBase):
    type: Literal["source_table"] = "source_table"
    table_id: str
    source_url: str
    images: list[AdvisorSourceImage] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def discard_removed_editor(cls, data):
        # Completed conversations may contain the retired editor capability.
        if isinstance(data, dict) and "form_template_id" in data:
            return {key: value for key, value in data.items() if key != "form_template_id"}
        return data


AdvisorPresentationBlock = Annotated[
    Union[
        AdvisorMetricsBlock,
        AdvisorTableBlock,
        AdvisorKeyValueBlock,
        AdvisorChecklistBlock,
        AdvisorTimelineBlock,
        AdvisorNoticeBlock,
        AdvisorSourceTableBlock,
        AdvisorCatalogBlock,
    ],
    Field(discriminator="type"),
]


class AdvisorAction(BaseModel):
    label: str
    instruction: str
    confirmation_token: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None


class AdvisorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["OK", "NEEDS_INPUT", "NEEDS_CONFIRMATION", "UNKNOWN", "ERROR", "AI_UNAVAILABLE", "CANCELLED"]
    intent: str
    summary: str
    request_id: str
    session_id: str
    sections: list[AdvisorSection] = Field(default_factory=list)
    presentation_blocks: list[AdvisorPresentationBlock] = Field(default_factory=list)
    # Python copies only citations which its verifier accepted. The LLM's
    # final-output schema deliberately has no citation field.
    citations: list[AdvisorCitation] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    actions: list[AdvisorAction] = Field(default_factory=list)
    evidence_tool_call_ids: list[str] = Field(default_factory=list)
    result_blocks: list[AdvisorResultBlock] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    execution_plan: list[dict[str, Any]] = Field(default_factory=list)
    working_memory: dict[str, dict[str, Any]] = Field(default_factory=dict)
    execution_rounds: list[list[str]] = Field(default_factory=list)
    verification: dict[str, Any] | None = None

    @model_validator(mode="after")
    def evidence_must_exist(self):
        known = {block.tool_call_id for block in self.result_blocks}
        cited = [*self.evidence_tool_call_ids,
                 *(call_id for section in self.sections for call_id in section.evidence_tool_call_ids),
                 *(call_id for block in self.presentation_blocks
                   for call_id in block.evidence_tool_call_ids)]
        if any(call_id not in known for call_id in cited):
            raise ValueError("evidence_tool_call_ids phải tham chiếu result_blocks thật")
        return self


def ensure_finite_numbers(value: Any) -> Any:
    """Reject NaN/Infinity recursively before values reach academic formulas or storage."""
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("Giá trị số phải hữu hạn")
    if isinstance(value, dict):
        return {key: ensure_finite_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [ensure_finite_numbers(item) for item in value]
    return value
