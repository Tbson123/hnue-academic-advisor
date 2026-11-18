from datetime import UTC, datetime
from typing import Any
from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint, false
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.database import Base


class ChatConversation(Base):
    __tablename__ = "chat_conversations"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    owner_user_id: Mapped[int] = mapped_column(ForeignKey("app_users.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(120), default="Cuộc trò chuyện mới")
    title_custom: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    selected_student_id: Mapped[int | None] = mapped_column(Integer)
    schedule_key: Mapped[str | None] = mapped_column(String(100))
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    history_revision: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    summary_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    summary_covered_sequence: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    summary_payload: Mapped[dict[str, Any] | None] = mapped_column(JSON().with_variant(JSONB(), "postgresql"))
    summary_model_consent: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # None = not asked yet; True/False = the owner's explicit choice for this chat.
    profile_consent: Mapped[bool | None] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        Index("ix_chat_conversations_owner_updated", "owner_user_id", "deleted_at", "updated_at"),
        CheckConstraint("message_count >= 0", name="ck_chat_message_count"),
    )


class ChatUsageEvent(Base):
    """One row per chat turn a user sends. Counted toward the quota at request time, so cancelling or
    failing a turn still spends it; token totals are filled in when the turn finishes."""
    __tablename__ = "chat_usage_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("app_users.id"), nullable=False)
    session_id: Mapped[str] = mapped_column(String(100), nullable=False)
    turn_id: Mapped[str] = mapped_column(String(100), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(32), default="RUNNING", server_default="RUNNING")
    llm_calls: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    models: Mapped[dict[str, Any] | None] = mapped_column(JSON().with_variant(JSONB(), "postgresql"))
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        Index("ix_chat_usage_events_user_created", "user_id", "created_at"),
        Index("ix_chat_usage_events_created", "created_at"),
    )


class AnswerFeedback(Base):
    """A rating the person chose to send; the answer text stays in chat_messages and leaves with the chat."""
    __tablename__ = "answer_feedback"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("app_users.id", ondelete="CASCADE"), nullable=False)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("chat_conversations.id", ondelete="CASCADE"), nullable=False)
    request_id: Mapped[str] = mapped_column(String(100), nullable=False)
    rating: Mapped[str] = mapped_column(String(8), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    __table_args__ = (
        UniqueConstraint("conversation_id", "request_id", name="uq_answer_feedback_request"),
        CheckConstraint("rating IN ('UP', 'DOWN')", name="ck_answer_feedback_rating"),
        Index("ix_answer_feedback_created", "created_at"),
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("chat_conversations.id", ondelete="CASCADE"))
    sequence: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(20))
    content_text: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSON().with_variant(JSONB(), "postgresql"))
    request_id: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence", name="uq_chat_message_sequence"),
        UniqueConstraint("conversation_id", "request_id", name="uq_chat_message_request"),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_chat_message_role"),
    )


class UserTranscript(Base):
    __tablename__ = "user_transcripts"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_user_id: Mapped[int] = mapped_column(ForeignKey("app_users.id"), unique=True)
    version: Mapped[int] = mapped_column(Integer, default=0)


class UserTranscriptRow(Base):
    __tablename__ = "user_transcript_rows"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    transcript_id: Mapped[int] = mapped_column(ForeignKey("user_transcripts.id"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class UserTranscriptRevision(Base):
    __tablename__ = "user_transcript_revisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    transcript_id: Mapped[int] = mapped_column(ForeignKey("user_transcripts.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    operation: Mapped[str] = mapped_column(String(40))
    rows: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("transcript_id", "version", name="uq_transcript_revision"),)


class CurriculumVersion(Base):
    __tablename__ = "curriculum_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    program: Mapped[str] = mapped_column(String(160))
    cohort: Mapped[str | None] = mapped_column(String(80))
    version: Mapped[str] = mapped_column(String(40), unique=True)
    total_required_credits: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str | None] = mapped_column(Text)
    verification_status: Mapped[str] = mapped_column(String(32), default="USER_PROVIDED")
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class AcademicPolicy(Base):
    __tablename__ = "academic_policies"
    id: Mapped[int] = mapped_column(primary_key=True)
    curriculum_id: Mapped[int] = mapped_column(ForeignKey("curriculum_versions.id"), unique=True)
    repeat_rule: Mapped[str] = mapped_column(String(32), default="UNKNOWN")
    f_counts_in_gpa: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    passing_grade_points: Mapped[float] = mapped_column(Float, default=1.0)
    grade_scale: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    verification_status: Mapped[str] = mapped_column(String(32), default="USER_PROVIDED")


class StudentProfile(Base):
    __tablename__ = "student_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[str] = mapped_column(String(80), unique=True)
    username: Mapped[str | None] = mapped_column(String(80))
    full_name: Mapped[str | None] = mapped_column(String(160))
    email: Mapped[str | None] = mapped_column(String(160))
    curriculum_id: Mapped[int] = mapped_column(ForeignKey("curriculum_versions.id"))
    curriculum: Mapped[CurriculumVersion] = relationship()


class Course(Base):
    __tablename__ = "courses"
    id: Mapped[int] = mapped_column(primary_key=True)
    curriculum_id: Mapped[int] = mapped_column(ForeignKey("curriculum_versions.id"))
    code: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(200))
    credits: Mapped[float | None] = mapped_column(Float)
    counts_toward_gpa: Mapped[bool] = mapped_column(Boolean, default=True)
    counts_toward_graduation: Mapped[bool] = mapped_column(Boolean, default=True)
    is_condition_course: Mapped[bool] = mapped_column(Boolean, default=False)
    prerequisites: Mapped[list[str]] = mapped_column(JSON, default=list)
    source: Mapped[str | None] = mapped_column(Text)
    verification_status: Mapped[str] = mapped_column(String(32), default="USER_PROVIDED")
    __table_args__ = (UniqueConstraint("curriculum_id", "code", name="uq_curriculum_course"),)


class CourseAttempt(Base):
    __tablename__ = "course_attempts"
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("student_profiles.id"))
    course_code: Mapped[str] = mapped_column(String(32))
    course_name: Mapped[str | None] = mapped_column(String(200))
    credits: Mapped[float | None] = mapped_column(Float)
    semester: Mapped[str] = mapped_column(String(40))
    attempt_number: Mapped[int] = mapped_column(Integer, default=1)
    enrollment_status: Mapped[str] = mapped_column(String(32), default="GRADED")
    score_10: Mapped[float | None] = mapped_column(Float)
    grade_point: Mapped[float | None] = mapped_column(Float)
    letter_grade: Mapped[str | None] = mapped_column(String(8))
    raw_data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    source: Mapped[str] = mapped_column(String(40), default="MANUAL")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("student_id", "course_code", "semester", "attempt_number", name="uq_attempt"),)


class RequirementGroup(Base):
    __tablename__ = "requirement_groups"
    id: Mapped[int] = mapped_column(primary_key=True)
    curriculum_id: Mapped[int] = mapped_column(ForeignKey("curriculum_versions.id"))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("requirement_groups.id"))
    name: Mapped[str] = mapped_column(String(180))
    rule_type: Mapped[str] = mapped_column(String(32))
    required_credits: Mapped[float | None] = mapped_column(Float)
    required_count: Mapped[int | None] = mapped_column(Integer)
    course_codes: Mapped[list[str]] = mapped_column(JSON, default=list)
    description: Mapped[str | None] = mapped_column(Text)
    verification_status: Mapped[str] = mapped_column(String(32), default="USER_PROVIDED")


class CareerMapping(Base):
    __tablename__ = "career_mappings"
    id: Mapped[int] = mapped_column(primary_key=True)
    career: Mapped[str] = mapped_column(String(120), unique=True)
    skills: Mapped[list[str]] = mapped_column(JSON)
    direction: Mapped[str] = mapped_column(String(160))
    course_weights: Mapped[dict[str, float]] = mapped_column(JSON)
    source: Mapped[str] = mapped_column(Text)
    verification_status: Mapped[str] = mapped_column(String(32), default="DEMO_REVIEWED")


class StudyScenario(Base):
    __tablename__ = "study_scenarios"
    id: Mapped[int] = mapped_column(primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("student_profiles.id"))
    name: Mapped[str] = mapped_column(String(160))
    target_gpa: Mapped[float | None] = mapped_column(Float)
    career_goal: Mapped[str | None] = mapped_column(String(120))
    max_credits_per_semester: Mapped[float] = mapped_column(Float)
    remaining_semesters: Mapped[int | None] = mapped_column(Integer)
    retake_strategy: Mapped[str] = mapped_column(String(40), default="BALANCED")
    planning_mode: Mapped[str] = mapped_column(String(40), default="BALANCED")
    assumptions: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    curriculum_version: Mapped[str] = mapped_column(String(40))
    stale: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class AppUser(Base):
    __tablename__ = "app_users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    full_name: Mapped[str | None] = mapped_column(String(160))
    email: Mapped[str | None] = mapped_column(String(160), unique=True, index=True)
    student_id: Mapped[str | None] = mapped_column(String(32), unique=True, index=True)
    program: Mapped[str] = mapped_column(String(160), default="Công nghệ thông tin")
    form_profile: Mapped[dict[str, str] | None] = mapped_column(JSON)
    google_subject: Mapped[str | None] = mapped_column(String(255), unique=True, index=True)
    role: Mapped[str] = mapped_column(String(16), default="USER", index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class AppSession(Base):
    __tablename__ = "app_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("app_users.id"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    user: Mapped[AppUser] = relationship()


class NotificationRecipient(Base):
    __tablename__ = "notification_recipients"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_user_id: Mapped[int] = mapped_column(ForeignKey("app_users.id"), index=True)
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    student_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    owner: Mapped[AppUser] = relationship()


class PortalNotice(Base):
    __tablename__ = "portal_notices"
    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(32), default="DTDH_PUBLIC")
    external_id: Mapped[str] = mapped_column(String(80))
    category: Mapped[str | None] = mapped_column(String(160))
    title: Mapped[str] = mapped_column(String(500))
    summary: Mapped[str] = mapped_column(Text, default="")
    body_text: Mapped[str] = mapped_column(Text, default="")
    source_url: Mapped[str] = mapped_column(Text)
    links: Mapped[list[str]] = mapped_column(JSON, default=list)
    published_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    discovered_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    payload_hash: Mapped[str] = mapped_column(String(64))
    category_id: Mapped[int | None] = mapped_column(Integer, index=True)
    label: Mapped[str | None] = mapped_column(String(60))
    duplicate_of_id: Mapped[int | None] = mapped_column(ForeignKey("portal_notices.id"), index=True)
    highlights: Mapped[list[str] | None] = mapped_column(JSON)
    highlight_mode: Mapped[str] = mapped_column(String(16), default="PENDING", server_default="PENDING")
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_portal_notice_source_external"),
    )


class CrawlRun(Base):
    __tablename__ = "crawl_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    status: Mapped[str] = mapped_column(String(24), default="RUNNING", index=True)
    fetched_count: Mapped[int] = mapped_column(Integer, default=0)
    inserted_count: Mapped[int] = mapped_column(Integer, default=0)
    queued_email_count: Mapped[int] = mapped_column(Integer, default=0)
    sent_email_count: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)


class KnowledgeIngestJob(Base):
    """Retired flow1 storage: preserve existing drafts/manifests, with no runtime entrypoint."""
    __tablename__ = "knowledge_ingest_jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    notice_id: Mapped[int | None] = mapped_column(Integer, index=True)
    external_id: Mapped[str] = mapped_column(String(80), index=True)
    payload_hash: Mapped[str] = mapped_column(String(64))
    category_id: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(500))
    source_url: Mapped[str] = mapped_column(Text)
    published_at: Mapped[datetime | None] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(32), default="NEW", index=True)
    model: Mapped[str] = mapped_column(String(80))
    effort: Mapped[str] = mapped_column(String(16))
    codex_session_id: Mapped[str | None] = mapped_column(String(80))
    source_text: Mapped[str] = mapped_column(Text, default="")
    warnings: Mapped[list[str]] = mapped_column(JSON, default=list)
    links: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    page_images: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # 1: the old OCR-and-compare path, kept for drafts made before flow 1. 2: flow 1.
    flow_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    source_files: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    chunk_result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    approved_revision: Mapped[int | None] = mapped_column(Integer)
    approved_by: Mapped[str | None] = mapped_column(String(160))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime)
    published_manifest: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    last_error: Mapped[str | None] = mapped_column(Text)
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    __table_args__ = (UniqueConstraint("external_id", "payload_hash", name="uq_ingest_job_source_version"),)


class KnowledgeIngestDraft(Base):
    __tablename__ = "knowledge_ingest_drafts"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("knowledge_ingest_jobs.id", ondelete="CASCADE"), index=True)
    revision: Mapped[int] = mapped_column(Integer)
    author: Mapped[str] = mapped_column(String(16))
    groups: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    note: Mapped[str] = mapped_column(Text, default="")
    # Flow 1: what the Admin approves is this exact text, table grouping and image set.
    source_text: Mapped[str | None] = mapped_column(Text)
    assembly: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("job_id", "revision", name="uq_ingest_draft_revision"),)


class KnowledgeIngestPage(Base):
    """One source page in flow 1: its reading is saved at once, so a quota stop resumes where it left off."""
    __tablename__ = "knowledge_ingest_pages"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("knowledge_ingest_jobs.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(16))
    page: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16))  # SCAN or TEXT_LAYER
    status: Mapped[str] = mapped_column(String(16), default="PENDING")  # PENDING, OK or ERROR
    pending: Mapped[str | None] = mapped_column(String(16))  # READ or TABLES while a Codex call is due
    text: Mapped[str] = mapped_column(Text, default="")
    page_type: Mapped[str | None] = mapped_column(String(16))
    tables: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    continuation: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    furniture: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    issues: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    error: Mapped[str | None] = mapped_column(Text)
    edited: Mapped[bool] = mapped_column(Boolean, default=False)
    model: Mapped[str | None] = mapped_column(String(80))
    effort: Mapped[str | None] = mapped_column(String(16))
    prompt_version: Mapped[str | None] = mapped_column(String(32))
    image_sha256: Mapped[str | None] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    __table_args__ = (UniqueConstraint("job_id", "source", "page", name="uq_ingest_page"),)


class KnowledgeIngestMessage(Base):
    __tablename__ = "knowledge_ingest_messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("knowledge_ingest_jobs.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(16))
    author: Mapped[str | None] = mapped_column(String(160))
    content: Mapped[str] = mapped_column(Text)
    handled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class KnowledgeIngestSettings(Base):
    __tablename__ = "knowledge_ingest_settings"
    id: Mapped[int] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column(String(80))
    effort: Mapped[str] = mapped_column(String(16))
    available: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    runner_seen_at: Mapped[datetime | None] = mapped_column(DateTime)
    # Set when Codex runs out of quota; no Codex call happens until an Admin clears it.
    codex_paused_at: Mapped[datetime | None] = mapped_column(DateTime)
    codex_paused_reason: Mapped[str | None] = mapped_column(Text)


class NoticeDelivery(Base):
    __tablename__ = "notice_deliveries"
    id: Mapped[int] = mapped_column(primary_key=True)
    notice_id: Mapped[int] = mapped_column(ForeignKey("portal_notices.id"), index=True)
    recipient_id: Mapped[int] = mapped_column(ForeignKey("notification_recipients.id"), index=True)
    status: Mapped[str] = mapped_column(String(24), default="PENDING", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    notice: Mapped[PortalNotice] = relationship()
    recipient: Mapped[NotificationRecipient] = relationship()
    __table_args__ = (
        UniqueConstraint("notice_id", "recipient_id", name="uq_notice_delivery"),
    )


class ClassScheduleEntry(Base):
    __tablename__ = "class_schedule_entries"
    id: Mapped[int] = mapped_column(primary_key=True)
    owner_key: Mapped[str] = mapped_column(String(100), index=True)
    course_name: Mapped[str] = mapped_column(String(240))
    course_code: Mapped[str] = mapped_column(String(40), index=True)
    class_code: Mapped[str | None] = mapped_column(String(120))
    room: Mapped[str | None] = mapped_column(String(120))
    instructor: Mapped[str | None] = mapped_column(String(180))
    instructor_email: Mapped[str | None] = mapped_column(String(180))
    starts_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    ends_at: Mapped[datetime] = mapped_column(DateTime)
    period_start: Mapped[int | None] = mapped_column(Integer)
    period_end: Mapped[int | None] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(24), default="PASTE")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    __table_args__ = (
        UniqueConstraint(
            "owner_key", "course_code", "class_code", "starts_at",
            name="uq_class_schedule_owner_class_start",
        ),
    )
