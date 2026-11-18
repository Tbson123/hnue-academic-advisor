"""Versioned HNUE IT curriculum facts used by the academic tools.

The course table and official credit structure were transcribed from the HNUE
FIT page published on 2023-07-29. A few portal code variants and the rule that
the two orientation lists may be mixed are kept as user-provided facts.
"""

HNUE_IT_REFERENCE_VERSION = "HNUE-IT-2023-07-29"
HNUE_IT_REFERENCE_URL = (
    "https://fit.hnue.edu.vn/chuong-trinh-dao-tao/"
    "cu-nhan-cong-nghe-thong-tin.html"
)

HNUE_IT_2023_REFERENCE = {
    "id": "hnue-fit-it-bachelor-2023-07-29",
    "title": "Chương trình đào tạo Cử nhân Công nghệ thông tin",
    "program_code": "7480201",
    "published_date": "2023-07-29",
    "url": HNUE_IT_REFERENCE_URL,
    "reported_required_credits": 125,
    "credit_scope": "Không gồm Giáo dục thể chất và Giáo dục quốc phòng",
    "credit_structure": {
        "general": 25,
        "natural_sciences": 10,
        "it_major": 74,
        "internship": 6,
        "graduation": 10,
    },
    "it_major_structure": {
        "required": 46,
        "elective": 13,
        "professional_orientation": 15,
        "orientation_project": 3,
        "orientation_elective": 12,
    },
    "orientation_selection_rule": {
        "required_credits": 12,
        "allow_mixing_software_and_data_science": True,
        "source": "USER_PROVIDED",
    },
    "cohort_applicability": "APP_DEFAULT",
    "portal_code_aliases": {"COMP387": "COMP240", "COMP2463": "COMP246"},
    "ambiguities": [
        "Trang chính thức dùng COMP240 còn portal mẫu dùng COMP387 cho Nguyên lí hệ điều hành.",
        "Trang chính thức dùng COMP246 còn portal mẫu dùng COMP2463 cho Khai phá dữ liệu.",
        "Trang chính thức chỉ nêu COMP382/COMP384 và COMP383; portal mẫu còn liệt kê COMP385.",
        "Các mã Giáo dục thể chất có hậu tố là lựa chọn thay cho mã chung PHYE250/PHYE251.",
    ],
}


# code: (Vietnamese name, credits, prerequisites)
OFFICIAL_ACADEMIC_COURSES = {
    # Khối học vấn chung: 25 tín chỉ.
    "PSYC101": ("Tâm lí giáo dục học", 4, []),
    "MATH137": ("Thống kê xã hội học", 2, []),
    "PHIS105": ("Triết học Mác - Lênin", 3, []),
    "POLI104": ("Kinh tế chính trị Mác - Lênin", 2, []),
    "POLI106": ("Chủ nghĩa xã hội khoa học", 2, ["PHIS105", "POLI104"]),
    "POLI204": ("Lịch sử Đảng Cộng sản Việt Nam", 2, []),
    "POLI202": ("Tư tưởng Hồ Chí Minh", 2, ["PHIS105", "POLI106"]),
    "ENGL104": ("Tiếng Anh 1", 3, []),
    "ENGL106": ("Tiếng Anh 2", 3, ["ENGL104"]),
    "COMM106": ("Tiếng Việt thực hành", 2, []),
    "COMP103": ("Tin học đại cương", 2, []),
    "COMM107": ("Nghệ thuật đại cương", 2, []),
    # Khối học vấn chung nhóm ngành Khoa học tự nhiên: 10 tín chỉ.
    "COMM104": ("Nhập môn Khoa học tự nhiên và Công nghệ", 3, []),
    "COMP106": ("Nhập môn Khoa học máy tính", 2, []),
    "MATH160": ("Nhập môn Lí thuyết ma trận", 2, []),
    "MATH159": ("Phép tính vi tích phân hàm một biến", 3, []),
    # Kiến thức cơ sở ngành bắt buộc: 46 tín chỉ.
    "COMP267": ("Lập trình hướng đối tượng", 4, ["COMP106"]),
    "COMP272": ("Lập trình ứng dụng với Java", 3, ["COMP267"]),
    "COMP211": ("Cơ sở dữ liệu", 3, []),
    "COMP271": ("Cấu trúc dữ liệu và giải thuật", 4, ["COMP267"]),
    "COMP122": ("Toán rời rạc", 3, []),
    "COMP262": ("Kiến trúc máy tính", 3, []),
    "COMP300": ("Nhập môn Công nghệ phần mềm", 3, []),
    "COMP273": ("Mạng máy tính", 3, []),
    "COMP301": ("Phân tích thiết kế hệ thống", 3, ["COMP211", "COMP370"]),
    "COMP275": ("Nền tảng phát triển web", 3, []),
    "COMP261": ("Trí tuệ nhân tạo", 3, []),
    "COMP302": ("Phân tích và thiết kế thuật toán", 3, ["COMP267", "COMP271"]),
    "COMP270": ("Hệ quản trị Cơ sở dữ liệu", 3, []),
    "COMP303": ("Quản trị mạng", 3, ["COMP273"]),
    "COMP304": ("Nhập môn An toàn thông tin", 2, ["COMP103", "COMP273"]),
    # Kiến thức cơ sở ngành tự chọn: chọn ít nhất 13 tín chỉ.
    "COMP306": ("Phát triển phần mềm cho thiết bị di động", 3, ["COMP267"]),
    "COMP240": ("Nguyên lí hệ điều hành", 3, []),
    "COMP276": ("Nhập môn xử lí ảnh", 3, ["COMP267"]),
    "COMP307": ("Công nghệ web", 3, ["COMP275"]),
    "COMP308": ("Tối ưu hoá công cụ tìm kiếm (SEO)", 2, ["COMP275"]),
    "COMP231": ("Pháp luật và đạo đức nghề nghiệp trong CNTT", 2, []),
    "COMP309": ("Phần mềm mã nguồn mở", 3, ["COMP267"]),
    "COMP355": ("Các vấn đề hiện đại Công nghệ thông tin", 2, []),
    "COMP358": ("Dữ liệu lớn (BigData)", 3, []),
    "COMP274": ("Đồ hoạ máy tính", 3, ["COMP370", "COMP267"]),
    "COMP356": ("Mạng máy tính nâng cao", 2, ["COMP273"]),
    "COMP357": ("Cơ sở dữ liệu tiên tiến", 3, ["COMP211"]),
    # Định hướng nghề nghiệp: COMP360 bắt buộc + chọn 12 tín từ cả hai danh sách.
    "COMP360": (
        "Thực hành dự án", 3,
        ["COMP300", "COMP361", "COMP367", "COMP364", "COMP363", "COMP362", "COMP272"],
    ),
    "COMP361": ("Lập trình trực quan C#", 3, ["COMP267"]),
    "COMP362": ("Kiểm thử và đảm bảo chất lượng phần mềm", 3, ["COMP301"]),
    "COMP363": ("Thu thập và phân tích yêu cầu", 3, ["COMP267"]),
    "COMP364": ("Thiết kế giao diện người dùng", 3, []),
    "COMP365": ("Quản lí dự án công nghệ thông tin", 3, ["COMP267", "COMP301", "COMP300"]),
    "COMP366": ("Truyền thông đa phương tiện", 3, []),
    "COMP367": ("Phát triển phần mềm linh hoạt", 3, ["COMP300"]),
    "COMP368": ("Các hệ thống thương mại điện tử", 3, []),
    "COMP369": ("Hệ thống thông tin doanh nghiệp", 3, ["COMP211"]),
    "COMP370": ("Lập trình nâng cao (Python)", 3, ["COMP106"]),
    "COMP371": ("Xác suất thống kê ứng dụng", 3, ["MATH137"]),
    "COMP246": ("Khai phá dữ liệu", 3, []),
    "COMP373": ("Học máy", 3, []),
    "COMP374": ("Lí thuyết độ phức tạp", 3, ["COMP122", "COMP271"]),
    "COMP375": ("Lập trình song song và phân tán", 3, ["COMP302"]),
    "COMP376": ("Tối ưu hoá", 3, ["MATH159", "COMP371"]),
    "COMP377": ("Tin sinh học", 3, []),
    "COMP378": ("Xử lí ngôn ngữ tự nhiên", 3, []),
    # Thực tập và tốt nghiệp.
    "COMP380": ("Thực tập công nghệ 1", 2, []),
    "COMP381": ("Thực tập công nghệ 2", 4, []),
    "COMP382": ("Chuyên đề tốt nghiệp Công nghệ phần mềm", 5, []),
    "COMP383": ("Dự án công nghệ/Khoa học", 5, []),
    "COMP384": ("Chuyên đề tốt nghiệp Khoa học dữ liệu", 5, []),
}


PORTAL_VARIANT_COURSES = {
    "ENGL103": ("Tiếng Anh 1-A1", 3, []),
    "ENGL105": ("Tiếng Anh 2-A1", 3, ["ENGL103"]),
    "COMP387": ("Nguyên lí hệ điều hành", 3, []),
    "COMP2463": ("Khai phá dữ liệu", 3, []),
    "COMP385": ("Khoá luận tốt nghiệp", 10, []),
}


CONDITION_COURSES = {
    "PHYE150": ("Giáo dục thể chất 1", 1, []),
    "PHYE151": ("Giáo dục thể chất 2", 1, []),
    "PHYE250": ("Giáo dục thể chất 3", 1, []),
    "PHYE251": ("Giáo dục thể chất 4", 1, []),
    "DEFE105": ("Đường lối Quốc phòng và An ninh", 4, []),
    "DEFE106": ("Công tác quốc phòng và an ninh", 2, []),
    "DEFE205": ("Quân sự chung", 2, []),
    "DEFE206": ("Kĩ thuật chiến đấu bộ binh và chiến thuật", 4, []),
    "DEFE2051": ("Quân sự chung", 1, []),
    "DEFE2062": ("Kĩ thuật chiến đấu bộ binh và chiến thuật", 2, []),
}

for _prefix, _label in (("PHYE250", "Giáo dục thể chất 3"), ("PHYE251", "Giáo dục thể chất 4")):
    for _suffix in ("BB", "BC", "BD", "BN", "BR", "CL", "DC", "DK", "KV", "TD", "V", "TD1", "V1"):
        CONDITION_COURSES.setdefault(f"{_prefix}{_suffix}", (_label, 1, []))


SOFTWARE_ORIENTATION_CODES = [
    "COMP361", "COMP362", "COMP363", "COMP364", "COMP365",
    "COMP366", "COMP367", "COMP368", "COMP369",
]
DATA_SCIENCE_ORIENTATION_CODES = [
    "COMP370", "COMP371", "COMP246", "COMP373", "COMP374",
    "COMP375", "COMP376", "COMP377", "COMP378",
]
CORE_ELECTIVE_CODES = [
    "COMP306", "COMP240", "COMP276", "COMP307", "COMP308", "COMP231",
    "COMP309", "COMP355", "COMP358", "COMP274", "COMP356", "COMP357",
]


def canonical_course_code(code: str) -> str:
    """Map only portal aliases explicitly recorded for this curriculum."""
    normalized = str(code or "").strip().upper()
    return HNUE_IT_2023_REFERENCE["portal_code_aliases"].get(normalized, normalized)
