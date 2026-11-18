from app.services.notice_highlights import PENDING, RERANKED, SHOW_AS_IS, TITLE_ONLY, build_highlights, split_sentences

LONG = """Trung tâm thông báo phúc khảo bài kiểm tra năng lực của sinh viên khóa 76.
1. Sinh viên có nhu cầu làm đơn phúc khảo và nộp trực tiếp tại phòng 612.
2. Thời gian nộp đơn: Từ 8h00 - 11h00, Thứ 5 ngày 15/10/2026.
Lưu ý: Khi nộp đơn phúc khảo, sinh viên cần mang theo thẻ sinh viên.
Sinh viên nên đọc kỹ quy định của nhà trường trước khi nộp đơn."""


def _prefer_undated(_query, texts):
    return [-1.0 if "15/10" in text else float(len(texts) - i) for i, text in enumerate(texts)]


def test_empty_and_link_only_bodies_show_title_only_without_model():
    def fail(*_):
        raise AssertionError("model must not be called")
    for body in ("", "[Thông tin chi tiết]", "Phòng Đào tạo thông báo"):
        assert build_highlights("Tiêu đề", body, fail) == (TITLE_ONLY, [])


def test_short_body_is_shown_without_model():
    def fail(*_):
        raise AssertionError("model must not be called")
    body = "Sinh viên xem lịch thi tại trang đào tạo. Sinh viên có mặt trước giờ thi 15 phút để điểm danh."
    mode, lines = build_highlights("Lịch thi", body, fail)
    assert mode == SHOW_AS_IS and len(lines) == 2


def test_long_body_without_scorer_stays_pending():
    assert build_highlights("Phúc khảo", LONG, None) == (PENDING, [])


def test_reranker_result_keeps_source_order_and_a_dated_sentence():
    mode, lines = build_highlights("Phúc khảo", LONG, _prefer_undated)
    assert mode == RERANKED and len(lines) == 3
    assert any("15/10/2026" in line for line in lines)
    positions = [LONG.index(line) for line in lines]
    assert positions == sorted(positions)


def test_legal_citation_numbers_do_not_count_as_dates():
    body = "\n".join(["Nghị định 116/2020 quy định chính sách hỗ trợ sinh viên sư phạm.",
                      "Đối tượng đăng ký là toàn bộ sinh viên khóa 76 của trường.",
                      "Hướng dẫn đăng ký được đăng trên trang đào tạo của trường.",
                      "Sinh viên cần in đơn và nộp cho cán bộ quản lý sinh viên.",
                      "Thời gian bắt đầu từ 8h00 ngày 04/9/2026 đến 17h00 ngày 14/9/2026."])
    def scorer(_query, texts):
        return [0.0 if "04/9" in text else 1.0 for text in texts]
    _, lines = build_highlights("Đăng ký hỗ trợ", body, scorer)
    assert any("04/9/2026" in line for line in lines)


def test_splitter_joins_label_with_its_value_and_drops_boilerplate():
    body = "Thời gian công bố chính thức:\n15h00 Thứ 4 ngày 14/10/2026.\nCăn cứ Quy chế đào tạo của trường Đại học.\nTrân trọng thông báo tới toàn thể sinh viên./."
    assert split_sentences(body) == ["Thời gian công bố chính thức: 15h00 Thứ 4 ngày 14/10/2026."]


def test_sentence_repeating_the_title_is_dropped():
    assert split_sentences("Thông báo lịch thi học kỳ một năm học mới", "Thông báo lịch thi học kỳ một năm học mới") == []
