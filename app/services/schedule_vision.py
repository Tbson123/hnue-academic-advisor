from __future__ import annotations

import asyncio
import base64
from datetime import date, time

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings
from app.schemas.api import ScheduleEntryIn
from app.services.schedule import _estimated_end


class VisionClass(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_name: str
    course_code: str
    class_code: str | None = None
    room: str | None = None
    instructor: str | None = None
    instructor_email: str | None = None
    date: str = Field(description="Ngày học ISO YYYY-MM-DD, lấy từ tiêu đề cột")
    start_time: str = Field(description="Giờ bắt đầu HH:MM")
    end_time: str | None = Field(default=None, description="Giờ kết thúc HH:MM nếu ảnh ghi rõ")
    period_start: int | None = None
    period_end: int | None = None
    number_of_periods: int | None = None


class VisionSchedule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classes: list[VisionClass] = Field(default_factory=list, max_length=100)
    warnings: list[str] = Field(default_factory=list, max_length=30)


async def extract_schedule_image(
    content: bytes,
    mime_type: str,
    settings: Settings,
) -> tuple[list[ScheduleEntryIn], list[str]]:
    from app.services.gemini_auth import gemini_auth_kwargs, gemini_configured
    if not gemini_configured(settings) or not settings.gemini_model:
        raise RuntimeError("Chưa cấu hình GOOGLE_API_KEY hoặc Vertex AI để đọc ảnh lịch học")
    try:
        from langchain_core.messages import HumanMessage
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise RuntimeError("Thiếu dependency Gemini để đọc ảnh lịch học") from exc

    model = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        **gemini_auth_kwargs(settings),
        max_retries=0,
        temperature=None,
        thinking_level=getattr(settings, "gemini_thinking_level", None),
    ).with_structured_output(VisionSchedule, method="function_calling")
    encoded = base64.b64encode(content).decode("ascii")
    prompt = (
        "Đọc thời khóa biểu HNUE trong ảnh. Chỉ lấy ô thực sự có môn, bỏ qua ô trống. "
        "Ngày phải lấy từ đúng tiêu đề cột; tên/mã môn, mã lớp, phòng, tiết, giờ bắt đầu, "
        "giảng viên và email phải chép đúng ảnh. Không suy đoán dữ liệu bị che hoặc không đọc được; "
        "để null và thêm warning. Mỗi ca học chỉ xuất hiện một lần."
    )
    try:
        raw = await asyncio.wait_for(model.ainvoke([HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:{mime_type};base64,{encoded}"},
        ])]), timeout=settings.gemini_tool_timeout_seconds)
    except TimeoutError as exc:
        raise RuntimeError("Gemini đọc ảnh quá thời gian cho phép; hãy thử ảnh nhỏ hoặc rõ hơn") from exc
    except Exception as exc:
        raise RuntimeError("Gemini chưa thể đọc ảnh lịch học; hãy thử lại hoặc dùng nội dung copy") from exc
    extracted = raw if isinstance(raw, VisionSchedule) else VisionSchedule.model_validate(raw)

    entries: list[ScheduleEntryIn] = []
    warnings = list(extracted.warnings)
    for index, row in enumerate(extracted.classes, start=1):
        try:
            class_date = date.fromisoformat(row.date)
            start_time = time.fromisoformat(row.start_time)
            periods = row.number_of_periods or (
                row.period_end - row.period_start + 1
                if row.period_start is not None and row.period_end is not None else 1
            )
            end_time = time.fromisoformat(row.end_time) if row.end_time else _estimated_end(start_time, periods)
            entries.append(ScheduleEntryIn(
                course_name=row.course_name,
                course_code=row.course_code,
                class_code=row.class_code,
                room=row.room,
                instructor=row.instructor,
                instructor_email=row.instructor_email,
                date=class_date,
                start_time=start_time,
                end_time=end_time,
                period_start=row.period_start,
                period_end=row.period_end,
                source="IMAGE",
            ))
            if not row.end_time:
                warnings.append(f"{row.course_code}: giờ kết thúc được ước tính từ số tiết")
        except (TypeError, ValueError) as exc:
            warnings.append(f"Ô môn thứ {index} không hợp lệ và đã bị bỏ qua: {exc}")
    if not entries:
        raise ValueError("Không nhận diện được ca học hợp lệ nào trong ảnh")
    entries.sort(key=lambda item: (item.date, item.start_time, item.course_code))
    return entries, list(dict.fromkeys(warnings))
