"""Optional account profile information, validated and scoped to its owner."""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.entities import AppUser


ProfileKey = Literal[
    "full_name", "email", "student_id", "date_of_birth", "place_of_birth",
    "phone_number", "permanent_address", "class_name", "cohort", "faculty", "major",
    "nationality", "gender", "enrollment_date", "expected_graduation_date",
    "student_card_number", "training_mode", "course_duration_years",
    "national_id_number", "national_id_issue_date", "national_id_issue_place",
]


class FormProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    date_of_birth: str | None = Field(default=None, max_length=10, title="Ngày sinh",
        description="Ngày sinh của chính sinh viên; không phải ngày làm đơn hoặc ngày sinh người thân.",
        json_schema_extra={"input_type": "date"})
    place_of_birth: str | None = Field(default=None, max_length=160, title="Nơi sinh",
        description="Nơi sinh của chính sinh viên; không dùng cho nơi cấp giấy tờ hoặc địa chỉ thường trú.")
    phone_number: str | None = Field(default=None, max_length=40, title="Số điện thoại",
        description="Điện thoại liên hệ của sinh viên; không phải điện thoại cơ sở giáo dục hoặc người thân.",
        json_schema_extra={"input_type": "tel"})
    permanent_address: str | None = Field(default=None, max_length=500, title="Địa chỉ thường trú",
        description="Địa chỉ thường trú/hộ khẩu của sinh viên; không phải nơi thực tập hoặc địa chỉ trường.")
    class_name: str | None = Field(default=None, max_length=80, title="Lớp sinh hoạt",
        description="Lớp sinh hoạt của sinh viên; không phải lớp học phần.")
    cohort: str | None = Field(default=None, max_length=80, title="Khóa học",
        description="Khóa tuyển sinh/khóa học do sinh viên khai; không suy ra năm thứ, học kỳ hoặc năm học.")
    faculty: str | None = Field(default=None, max_length=160, title="Khoa chủ quản",
        description="Khoa chủ quản của sinh viên; không phải đơn vị nhận đơn, khoa giảng viên hoặc khoa của chương trình khác.")
    major: str | None = Field(default=None, max_length=160, title="Ngành học",
        description="Ngành học hiện tại do sinh viên khai; không tự coi là ngành chương trình thứ hai, thạc sĩ hoặc chuyên ngành.")
    nationality: str | None = Field(default=None, max_length=80, title="Quốc tịch",
        description="Quốc tịch do sinh viên tự khai; không suy từ tên hoặc email.")
    gender: str | None = Field(default=None, max_length=40, title="Giới tính",
        description="Giới tính do sinh viên tự khai; không suy từ tên hoặc email, không dùng cho ô chọn.")
    enrollment_date: str | None = Field(default=None, max_length=10, title="Ngày nhập học",
        description="Ngày nhập học do sinh viên tự khai; không phải ngày làm đơn.",
        json_schema_extra={"input_type": "date"})
    expected_graduation_date: str | None = Field(default=None, max_length=10, title="Ngày ra trường dự kiến",
        description="Ngày ra trường dự kiến do sinh viên tự khai; không xác nhận đã tốt nghiệp hoặc thay xác nhận của nhà trường.",
        json_schema_extra={"input_type": "date"})
    student_card_number: str | None = Field(default=None, max_length=80, title="Số thẻ HSSV",
        description="Số thẻ học sinh/sinh viên do người dùng khai; không tự thay bằng mã sinh viên.")
    training_mode: str | None = Field(default=None, max_length=120, title="Hình thức đào tạo",
        description="Hình thức/hệ đào tạo do sinh viên khai; không ghi đè chữ cố định trong mẫu.")
    course_duration_years: str | None = Field(default=None, max_length=32, title="Thời gian khóa học (năm)",
        description="Thời lượng khóa học tính bằng năm do sinh viên khai; không phải năm thứ đang học hoặc ngày bắt đầu/kết thúc.")
    national_id_number: str | None = Field(default=None, max_length=40, title="Số CCCD/CMND",
        description="Số CCCD/CMND của chính sinh viên, chỉ lưu khi tự nguyện; không phải giấy tờ người thân.",
        json_schema_extra={"sensitive": True})
    national_id_issue_date: str | None = Field(default=None, max_length=10, title="Ngày cấp CCCD/CMND",
        description="Ngày cấp CCCD/CMND của chính sinh viên; không phải ngày cấp giấy xác nhận hoặc văn bằng.",
        json_schema_extra={"input_type": "date", "sensitive": True})
    national_id_issue_place: str | None = Field(default=None, max_length=160, title="Nơi cấp CCCD/CMND",
        description="Nơi cấp CCCD/CMND của chính sinh viên; không phải nơi sinh hoặc địa chỉ thường trú.",
        json_schema_extra={"sensitive": True})

    @field_validator("*", mode="before")
    @classmethod
    def trim_empty(cls, value):
        if isinstance(value, str):
            trimmed = value.strip()
            if any(ord(char) < 32 and char != "\n" for char in trimmed):
                raise ValueError("Thông tin hồ sơ chứa ký tự điều khiển không hợp lệ")
            return trimmed or None
        return value

    @field_validator("date_of_birth", "enrollment_date", "expected_graduation_date", "national_id_issue_date")
    @classmethod
    def valid_date(cls, value):
        if value is not None:
            try:
                parsed = date.fromisoformat(value)
            except ValueError:
                raise ValueError("Ngày phải hợp lệ và có dạng YYYY-MM-DD") from None
            if parsed.isoformat() != value:
                raise ValueError("Ngày phải hợp lệ và có dạng YYYY-MM-DD")
        return value


PROFILE_FIELDS = [
    {
        "key": key,
        "label": field.title,
        "type": (field.json_schema_extra or {}).get("input_type", "text"),
        "max_length": next(item.max_length for item in field.metadata if hasattr(item, "max_length")),
        "sensitive": (field.json_schema_extra or {}).get("sensitive", False),
        "description": field.description,
    }
    for key, field in FormProfile.model_fields.items()
]

PROFILE_KEY_FIELDS = [
    {"key": "full_name", "label": "Họ và tên", "type": "text", "max_length": 160,
        "sensitive": False, "description": "Họ tên của chính sinh viên/người làm đơn; không dùng cho chữ ký, người thân hoặc nhà trường."},
    {"key": "email", "label": "Email", "type": "text", "max_length": 160,
        "sensitive": False, "description": "Email tài khoản sinh viên; không phải email người thân hoặc cơ sở giáo dục."},
    {"key": "student_id", "label": "Mã sinh viên", "type": "text", "max_length": 32,
        "sensitive": False, "description": "Mã sinh viên của tài khoản; không phải số thẻ HSSV hoặc mã học phần."},
    *PROFILE_FIELDS,
]
PROFILE_FIELD_MAP = {field["key"]: field for field in PROFILE_KEY_FIELDS}


def profile_values(user: AppUser) -> dict[str, str]:
    """Read permitted values from the authenticated account only; never call an LLM."""
    optional = user.form_profile or {}
    return {
        key: value.strip()
        for key in PROFILE_FIELD_MAP
        if isinstance(value := (getattr(user, key) if key in {"full_name", "email", "student_id"} else optional.get(key)), str)
        and value.strip()
    }
