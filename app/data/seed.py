from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.data.curriculum_reference import (
    CONDITION_COURSES,
    CORE_ELECTIVE_CODES,
    DATA_SCIENCE_ORIENTATION_CODES,
    HNUE_IT_REFERENCE_URL,
    HNUE_IT_REFERENCE_VERSION,
    OFFICIAL_ACADEMIC_COURSES,
    PORTAL_VARIANT_COURSES,
    SOFTWARE_ORIENTATION_CODES,
)
from app.models.entities import (
    AcademicPolicy,
    CareerMapping,
    Course,
    CourseAttempt,
    CurriculumVersion,
    RequirementGroup,
    StudentProfile,
)
from app.services.academic import (
    DEFAULT_GRADE_SCALE,
    USER_PROVIDED_F_COUNTS_IN_GPA,
    USER_PROVIDED_POLICY_STATUS,
    USER_PROVIDED_REPEAT_RULE,
)


LEGACY_REFERENCE_VERSION = "HNUE-IT-PARTIAL-USER-2026"
COURSES = {
    code: (name, credits)
    for code, (name, credits, _) in {
        **OFFICIAL_ACADEMIC_COURSES,
        **PORTAL_VARIANT_COURSES,
        **CONDITION_COURSES,
    }.items()
}


def apply_confirmed_academic_policy(db: Session) -> int:
    """Upgrade placeholder policies to the repeat rule confirmed by the owner."""
    policies = list(db.scalars(select(AcademicPolicy).where(
        AcademicPolicy.verification_status == "UNVERIFIED_CONFIG"
    )))
    for policy in policies:
        policy.repeat_rule = USER_PROVIDED_REPEAT_RULE
        policy.f_counts_in_gpa = USER_PROVIDED_F_COUNTS_IN_GPA
        policy.verification_status = USER_PROVIDED_POLICY_STATUS
    if policies:
        db.commit()
    return len(policies)


def _course_source(code: str) -> tuple[str, str]:
    if code in OFFICIAL_ACADEMIC_COURSES or code in {"PHYE150", "PHYE151", "PHYE250", "PHYE251", "DEFE105", "DEFE106", "DEFE205", "DEFE206"}:
        return HNUE_IT_REFERENCE_URL, "VERIFIED"
    return "Mã/lựa chọn xuất hiện trong bảng điểm portal do người dùng cung cấp", "USER_PROVIDED"


def _replace_requirement_groups(db: Session, curriculum_id: int) -> None:
    # Delete the whole tree in one statement so self-FKs are checked after all rows are gone.
    db.execute(delete(RequirementGroup).where(RequirementGroup.curriculum_id == curriculum_id))
    db.flush()

    def add_group(*, name: str, rule_type: str, codes=None, credits=None,
                  parent=None, description=None, verification="VERIFIED"):
        group = RequirementGroup(
            curriculum_id=curriculum_id,
            parent_id=parent.id if parent else None,
            name=name,
            rule_type=rule_type,
            required_credits=credits,
            required_count=None,
            course_codes=list(codes or []),
            description=description,
            verification_status=verification,
        )
        db.add(group)
        db.flush()
        return group

    general = add_group(
        name="Khối học vấn chung toàn trường (25 tín)",
        rule_type="ALL_REQUIRED",
        codes=["PSYC101", "MATH137", "PHIS105", "POLI104", "POLI106", "POLI204", "POLI202"],
        credits=25,
        description="17 tín bắt buộc, 6 tín ngoại ngữ và 2 tín trong nhóm tự chọn chung.",
    )
    english = add_group(
        name="Ngoại ngữ (6 tín)", rule_type="ALTERNATIVE_PATH", credits=6,
        parent=general,
        description="Trang chính thức ghi ENGL104 + ENGL106; portal còn hiển thị lộ trình A1.",
        verification="USER_PROVIDED",
    )
    add_group(name="Tiếng Anh A2", rule_type="ALL_REQUIRED",
              codes=["ENGL104", "ENGL106"], credits=6, parent=english)
    add_group(name="Tiếng Anh A1 trên portal", rule_type="ALL_REQUIRED",
              codes=["ENGL103", "ENGL105"], credits=6, parent=english,
              verification="USER_PROVIDED")
    add_group(
        name="Tự chọn chung (2 tín)", rule_type="CHOOSE_ONE",
        codes=["COMM106", "COMP103", "COMM107"], credits=2, parent=general,
        description="Chọn một học phần 2 tín.", verification="USER_PROVIDED",
    )

    add_group(
        name="Khối Khoa học tự nhiên (10 tín)", rule_type="ALL_REQUIRED",
        codes=["COMM104", "COMP106", "MATH160", "MATH159"], credits=10,
    )
    add_group(
        name="Cơ sở ngành bắt buộc (46 tín)", rule_type="ALL_REQUIRED", credits=46,
        codes=[
            "COMP267", "COMP272", "COMP211", "COMP271", "COMP122",
            "COMP262", "COMP300", "COMP273", "COMP301", "COMP275",
            "COMP261", "COMP302", "COMP270", "COMP303", "COMP304",
        ],
    )
    add_group(
        name="Cơ sở ngành tự chọn (ít nhất 13 tín)", rule_type="MIN_CREDITS",
        codes=CORE_ELECTIVE_CODES, credits=13,
    )
    orientation = add_group(
        name="Định hướng nghề nghiệp (15 tín)", rule_type="ALL_REQUIRED",
        codes=["COMP360"], credits=15,
        description="COMP360 bắt buộc và chọn 12 tín học phần định hướng.",
        verification="USER_PROVIDED",
    )
    add_group(
        name="Tự chọn định hướng (ít nhất 12 tín)", rule_type="MIN_CREDITS",
        codes=SOFTWARE_ORIENTATION_CODES + DATA_SCIENCE_ORIENTATION_CODES,
        credits=12,
        parent=orientation,
        description=(
            "Theo xác nhận của chủ ứng dụng, có thể trộn học phần từ định hướng "
            "Công nghệ phần mềm và Khoa học dữ liệu miễn tổng cộng đủ 12 tín."
        ),
        verification="USER_PROVIDED",
    )
    add_group(
        name="Thực tập công nghệ (6 tín)", rule_type="ALL_REQUIRED",
        codes=["COMP380", "COMP381"], credits=6,
    )
    graduation = add_group(
        name="Tốt nghiệp (10 tín)", rule_type="ALTERNATIVE_PATH", credits=10,
        description="Chọn một tổ hợp chuyên đề/dự án chính thức hoặc khoá luận hiển thị trên portal.",
        verification="USER_PROVIDED",
    )
    add_group(name="Chuyên đề Công nghệ phần mềm và dự án", rule_type="ALL_REQUIRED",
              codes=["COMP382", "COMP383"], credits=10, parent=graduation)
    add_group(name="Chuyên đề Khoa học dữ liệu và dự án", rule_type="ALL_REQUIRED",
              codes=["COMP384", "COMP383"], credits=10, parent=graduation)
    add_group(name="Khoá luận tốt nghiệp trên portal", rule_type="ALL_REQUIRED",
              codes=["COMP385"], credits=10, parent=graduation,
              verification="USER_PROVIDED")

    physical = add_group(
        name="Điều kiện Giáo dục thể chất", rule_type="NON_GPA_CONDITION",
        codes=["PHYE150", "PHYE151"],
        description="Không nằm trong tổng 125 tín chỉ.",
    )
    add_group(
        name="Giáo dục thể chất 3", rule_type="CHOOSE_ONE", parent=physical,
        codes=["PHYE250"] + sorted(code for code in CONDITION_COURSES if code.startswith("PHYE250") and code != "PHYE250"),
        credits=1, verification="USER_PROVIDED",
    )
    add_group(
        name="Giáo dục thể chất 4", rule_type="CHOOSE_ONE", parent=physical,
        codes=["PHYE251"] + sorted(code for code in CONDITION_COURSES if code.startswith("PHYE251") and code != "PHYE251"),
        credits=1, verification="USER_PROVIDED",
    )
    defense = add_group(
        name="Điều kiện Giáo dục quốc phòng", rule_type="NON_GPA_CONDITION",
        codes=["DEFE105", "DEFE106"],
        description="Không nằm trong tổng 125 tín chỉ.",
    )
    add_group(name="Giáo dục quốc phòng học phần 3", rule_type="CHOOSE_ONE",
              codes=["DEFE205", "DEFE2051"], parent=defense,
              verification="USER_PROVIDED")
    add_group(name="Giáo dục quốc phòng học phần 4", rule_type="CHOOSE_ONE",
              codes=["DEFE206", "DEFE2062"], parent=defense,
              verification="USER_PROVIDED")


def ensure_reference_curriculum(db: Session) -> CurriculumVersion:
    """Create or refresh the default curriculum used by pasted transcripts."""
    curriculum = db.scalar(select(CurriculumVersion).where(
        CurriculumVersion.version == HNUE_IT_REFERENCE_VERSION
    ))
    if curriculum is None:
        curriculum = db.scalar(select(CurriculumVersion).where(
            CurriculumVersion.version == LEGACY_REFERENCE_VERSION
        ))
    if curriculum is None:
        curriculum = CurriculumVersion(
            program="Cử nhân Công nghệ thông tin HNUE",
            cohort=None,
            version=HNUE_IT_REFERENCE_VERSION,
            total_required_credits=125,
            source=HNUE_IT_REFERENCE_URL,
            verification_status="VERIFIED",
            is_demo=False,
        )
        db.add(curriculum)
        db.flush()
    else:
        curriculum.program = "Cử nhân Công nghệ thông tin HNUE"
        curriculum.version = HNUE_IT_REFERENCE_VERSION
        curriculum.total_required_credits = 125
        curriculum.source = HNUE_IT_REFERENCE_URL
        curriculum.verification_status = "VERIFIED"
        curriculum.is_demo = False
        db.flush()

    desired_courses = {
        **OFFICIAL_ACADEMIC_COURSES,
        **PORTAL_VARIANT_COURSES,
        **CONDITION_COURSES,
    }
    # COMP387/COMP2463 are aliases of official codes for computation. Keeping
    # both as independent curriculum courses would let one subject satisfy a
    # credit group twice.
    desired_courses.pop("COMP387", None)
    desired_courses.pop("COMP2463", None)
    current = {row.code: row for row in db.scalars(select(Course).where(
        Course.curriculum_id == curriculum.id
    ))}
    for code, (name, credits, prerequisites) in desired_courses.items():
        course = current.pop(code, None)
        if course is None:
            course = Course(curriculum_id=curriculum.id, code=code)
            db.add(course)
        source, verification = _course_source(code)
        is_condition = code in CONDITION_COURSES
        course.name = name
        course.credits = credits
        course.counts_toward_gpa = not is_condition
        course.counts_toward_graduation = not is_condition
        course.is_condition_course = is_condition
        course.prerequisites = prerequisites
        course.source = source
        course.verification_status = verification
    for stale in current.values():
        db.delete(stale)
    db.flush()

    policy = db.scalar(select(AcademicPolicy).where(
        AcademicPolicy.curriculum_id == curriculum.id
    ))
    if policy is None:
        policy = AcademicPolicy(curriculum_id=curriculum.id)
        db.add(policy)
    policy.repeat_rule = USER_PROVIDED_REPEAT_RULE
    policy.f_counts_in_gpa = USER_PROVIDED_F_COUNTS_IN_GPA
    policy.passing_grade_points = 1.0
    policy.grade_scale = DEFAULT_GRADE_SCALE
    policy.verification_status = USER_PROVIDED_POLICY_STATUS

    _replace_requirement_groups(db, curriculum.id)
    db.commit()
    db.refresh(curriculum)
    return curriculum


def seed(db: Session) -> dict:
    curriculum = ensure_reference_curriculum(db)
    demo = db.scalar(select(StudentProfile).where(StudentProfile.student_id == "DEMO-001"))
    if demo is not None:
        if demo.curriculum_id != curriculum.id:
            demo.curriculum_id = curriculum.id
            db.commit()
        return {"status": "EXISTS", "curriculum_id": curriculum.id, "student_id": demo.id}

    for career, skills, direction, weights in [
        ("AI Engineer", ["Python", "Machine Learning", "Statistics", "NLP"],
         "Hướng học gợi ý: AI và dữ liệu",
         {"COMP261": 1, "COMP370": .9, "COMP373": 1, "COMP378": .9, "COMP2463": .8, "COMP371": .8}),
        ("Software Engineer", ["Programming", "Testing", "Requirements", "Project management"],
         "Hướng học gợi ý: công nghệ phần mềm",
         {"COMP362": 1, "COMP363": .9, "COMP365": .8, "COMP367": .9, "COMP309": .6}),
        ("Data Engineer", ["Databases", "Big data", "Python", "Distributed systems"],
         "Hướng học gợi ý: dữ liệu",
         {"COMP358": 1, "COMP357": .9, "COMP370": .8, "COMP375": .9}),
    ]:
        if db.scalar(select(CareerMapping).where(CareerMapping.career == career)) is None:
            db.add(CareerMapping(
                career=career, skills=skills, direction=direction, course_weights=weights,
                source="Mapping nghề nghiệp nội bộ đã review", verification_status="DEMO_REVIEWED",
            ))
    db.flush()

    demo = StudentProfile(
        student_id="DEMO-001", full_name="Sinh viên demo", curriculum_id=curriculum.id
    )
    db.add(demo)
    db.flush()
    rows = [
        ("COMP261", 6.9, "C+"), ("COMP370", 7.4, "B"),
        ("COMP378", 6.7, "C+"), ("COMP2463", 7.3, "B"),
        ("COMP274", 7.8, "B+"), ("COMP276", 6.4, "C+"),
        ("COMP273", 2.9, "F"),
    ]
    scale = {"C+": 2.5, "B": 3.0, "B+": 3.5, "F": 0.0}
    for code, score, letter in rows:
        name, credits = COURSES[code]
        db.add(CourseAttempt(
            student_id=demo.id, course_code=code, course_name=name, credits=credits,
            semester="DEMO", attempt_number=1, enrollment_status="GRADED",
            score_10=score, letter_grade=letter, grade_point=scale[letter],
            raw_data={"note": "Dữ liệu minh hoạ"}, source="DEMO",
        ))
    db.commit()
    return {"status": "CREATED", "curriculum_id": curriculum.id, "student_id": demo.id}
