import pytest

from app.services.knowledge_navigation import (
    is_navigation_query, navigation_link_candidates, normalized_navigation_query,
)


@pytest.mark.parametrize("query", [
    "Em thanh toán học phí online ở đâu?", "link đăng kí học phần",
    "Tra cứu lịch thi ở đâu?", "mẫu đơn xin miễn học", "thanh toán học phí online",
])
def test_navigation_intents(query):
    assert is_navigation_query(query)


@pytest.mark.parametrize("query", ["Học phí bao nhiêu?", "Điều kiện miễn giảm học phí?", "Tính GPA cho em"])
def test_non_navigation_intents(query):
    assert not is_navigation_query(query)


def test_query_normalization_does_not_change_form_submission_to_payment():
    assert normalized_navigation_query("Em đóng tiền học phí ở đâu?") == "em thanh toán học phí ở đâu?"
    assert normalized_navigation_query("Nộp học phí online") == "thanh toán học phí online"
    assert normalized_navigation_query("Link đăng kí học phần") == "link đăng ký học phần"
    assert normalized_navigation_query("Nộp đơn miễn giảm học phí ở đâu?") == "nộp đơn miễn giảm học phí ở đâu?"
    assert normalized_navigation_query("Đóng tài khoản ở đâu?") == "đóng tài khoản ở đâu?"


def assert_source_slices(items, excerpt):
    for item in items:
        assert excerpt[item["start"]:item["end"]] == item["quote"]
        assert excerpt[item["context_start"]:item["context_end"]] == item["context"]
        assert item["url"] in item["quote"]


def test_payment_link_keeps_previous_explanation_and_skips_source_header():
    excerpt = ("# Thay đổi cổng thanh toán học phí\n\n"
               "Nguồn: https://school.example/articles/90\n\n"
               "Cổng thanh toán thu học phí của sinh viên thay đổi là:\n\n"
               "[**https://payments.example/student**](https://payments.example/student)\n")
    items = navigation_link_candidates("Em đóng học phí online ở đâu?", excerpt,
                                      title="Thay đổi cổng thanh toán học phí",
                                      source_url="https://school.example/articles/90")
    assert len(items) == 1
    assert items[0]["url"] == "https://payments.example/student"
    assert items[0]["role"] == "destination"
    assert items[0]["directness"] == "direct"
    assert "Cổng thanh toán thu học phí" in items[0]["context"]
    assert_source_slices(items, excerpt)


@pytest.mark.parametrize("punctuation", [".", ":", "!", "?"])
def test_standalone_url_preserves_explanation_after_sentence_punctuation(punctuation):
    excerpt = "Cổng thanh toán học phí chuyển sang địa chỉ sau" + punctuation + "\n\nhttps://pay.example/new"
    items = navigation_link_candidates("Em đóng học phí online ở đâu?", excerpt)
    assert len(items) == 1
    assert items[0]["directness"] == "direct"
    assert items[0]["context"] == excerpt
    assert_source_slices(items, excerpt)


def test_standalone_url_after_prohibition_period_remains_excluded():
    excerpt = "Không sử dụng cổng thanh toán học phí sau đây.\n\nhttps://old.example/pay"
    assert navigation_link_candidates("Thanh toán học phí online ở đâu?", excerpt) == []


def test_unrelated_scholarship_references_are_not_payment_destinations():
    excerpt = ("# Các chương trình học bổng và hỗ trợ học phí\n\n"
               "Hồ sơ miễn giảm học phí theo [Nghị định 81](https://laws.example/decree81).\n\n"
               "Trợ cấp xã hội: " + "Điều kiện xét hỗ trợ sinh viên. " * 100 +
               "[Văn bản quy định](https://laws.example/benefits).")
    assert navigation_link_candidates("Em thanh toán học phí online ở đâu?", excerpt,
                                      title="Các chương trình học bổng và hỗ trợ học phí") == []


def test_registration_guide_is_only_supporting_evidence():
    excerpt = "[Hướng dẫn đăng ký học phần](https://school.example/registration-guide.pdf)."
    items = navigation_link_candidates("link đăng kí học phần", excerpt)
    assert len(items) == 1
    assert items[0]["role"] == "guide"
    assert items[0]["directness"] == "supporting"
    assert_source_slices(items, excerpt)


def test_registration_under_a_regulation_is_not_a_registration_endpoint():
    excerpt = ("[Hỗ trợ đăng ký theo Nghị định 116 đối với sinh viên K74]"
               "(https://files.example/policy.pdf)")
    items = navigation_link_candidates("link đăng ký chính sách Nghị định 116 K74", excerpt)
    assert len(items) == 1
    assert items[0]["role"] == "reference"
    assert items[0]["directness"] == "supporting"


def test_registration_guide_precedes_rights_reference_with_the_same_topic():
    excerpt = ("[Quyền lợi và nghĩa vụ khi đăng ký học phần](https://files.example/rights.pdf). "
               "[Hướng dẫn đăng ký học phần](https://files.example/guide.pdf).")
    items = navigation_link_candidates("Link đăng ký học phần", excerpt)
    assert [item["role"] for item in items] == ["guide", "reference"]
    assert all(item["directness"] == "supporting" for item in items)


def test_explicit_identifiers_in_source_cannot_contradict_requested_identifiers():
    excerpt = "[Hướng dẫn đăng ký học phần K73](https://files.example/guide.pdf)"
    assert navigation_link_candidates("link đăng ký học phần K74", excerpt) == []
    assert navigation_link_candidates("link đăng ký học phần K73", excerpt)
    # Unknown identifier stays unknown; no cohort is fabricated.
    assert navigation_link_candidates("link đăng ký học phần K74",
                                      "[Hướng dẫn đăng ký học phần](https://files.example/guide.pdf)")


def test_registration_destination_requires_explicit_source_description():
    excerpt = "Sinh viên đăng ký học phần tại [cổng đăng ký học phần](https://school.example/enroll)."
    items = navigation_link_candidates("Em đăng ký học phần ở đâu?", excerpt)
    assert len(items) == 1
    assert items[0]["role"] == "destination"
    assert items[0]["directness"] == "direct"


@pytest.mark.parametrize("explanation", [
    "Không sử dụng cổng thanh toán học phí sau đây:",
    "Cổng thanh toán học phí sau đây ngừng hoạt động:",
    "Đã khóa cổng thanh toán học phí sau đây:",
    "Sinh viên không thanh toán học phí tại:",
])
def test_old_or_negative_portal_is_not_proposed(explanation):
    excerpt = explanation + "\n\nhttps://old.example/pay"
    assert navigation_link_candidates("Thanh toán học phí online ở đâu?", excerpt,
                                      title="Cổng thanh toán học phí") == []


def test_non_prohibiting_negation_does_not_hide_payment_destination():
    excerpt = "Không cần đăng nhập: thanh toán học phí tại [cổng thanh toán](https://pay.example/student)."
    items = navigation_link_candidates("Thanh toán học phí online ở đâu?", excerpt)
    assert len(items) == 1


def test_url_absent_from_source_cannot_appear_from_title_or_query():
    excerpt = "Sinh viên thanh toán học phí tại văn phòng tài vụ."
    assert navigation_link_candidates("Thanh toán học phí tại https://fake.example/pay?", excerpt,
                                      title="Cổng https://fake.example/pay") == []


def test_generic_lookup_navigation_and_irrelevant_neighbor_link():
    excerpt = ("Tra cứu lịch thi tại [cổng lịch thi](https://school.example/exams). "
               "Học bổng: [thông tin hỗ trợ](https://school.example/scholarships).")
    items = navigation_link_candidates("Em tra cứu lịch thi ở đâu?", excerpt)
    assert [item["url"] for item in items] == ["https://school.example/exams"]
    assert items[0]["directness"] == "direct"
    assert_source_slices(items, excerpt)


def test_form_is_not_called_registration_endpoint():
    excerpt = "[Đơn đăng ký thi bổ sung môn chung](https://files.example/exam-form.docx)"
    items = navigation_link_candidates("mẫu đơn đăng ký thi bổ sung môn chung", excerpt)
    assert len(items) == 1
    assert items[0]["role"] == "form"


def test_procedure_form_query_can_ignore_question_scaffolding():
    excerpt = ('Xác nhận vay vốn ngân hàng '
               '([Mẫu vay vốn](https://files.example/vay-von.docx)).')
    items = navigation_link_candidates(
        'Đơn xác nhận vay vốn ngân hàng nộp ở đâu, cần giấy tờ gì và bao lâu được nhận?',
        excerpt,
    )
    assert [item['url'] for item in items] == ['https://files.example/vay-von.docx']


def test_exam_postponement_does_not_return_next_exam_registration_form():
    excerpt = (
        'Sinh viên làm đơn hoãn thi môn chung '
        '([Mẫu 1a](https://files.example/M1a-Hoan-thi.docx)) trước thời gian thi. '
        'Sinh viên đã được hoãn thi làm đơn xin tham gia dự thi '
        '([Mẫu 1b](https://files.example/M1b-Thi-bo-sung.docx)) ở kỳ tiếp theo.'
    )
    items = navigation_link_candidates(
        'Cho em hướng dẫn hoãn thi khi bị ốm và mẫu đơn cần nộp. Hạn nộp khi nào?',
        excerpt,
    )
    assert [item['url'] for item in items] == ['https://files.example/M1a-Hoan-thi.docx']
    assert items[0]["directness"] == "supporting"


def test_natural_specialized_exam_postponement_keeps_form_and_deadline_context():
    excerpt = (
        'Trong trường hợp bất khả kháng, sinh viên làm đơn hoãn thi môn chuyên ngành '
        '([theo Mẫu 2a](http://daotao.hnue.edu.vn/Uploads/files/'
        'M2a-Hoan-thi-mon-chuyen-nganh.docx)) và gửi kèm minh chứng về Văn phòng khoa '
        'trước thời gian thi của môn thi.'
    )
    items = navigation_link_candidates(
        'Em bị tai nạn nên phải hoãn thi môn chuyên ngành. Cho em đúng mẫu, hạn nộp khi nào?',
        excerpt,
        title='Hoãn thi học phần và đăng kí dự thi ở kì thi tiếp theo',
    )
    assert [item['url'] for item in items] == [
        'http://daotao.hnue.edu.vn/Uploads/files/M2a-Hoan-thi-mon-chuyen-nganh.docx'
    ]
    assert 'trước thời gian thi' in items[0]['context']


def test_bare_url_without_explanation_does_not_inherit_purpose_from_title():
    assert navigation_link_candidates("Thanh toán học phí online ở đâu?", "https://some.example/path",
                                      title="Cổng thanh toán học phí") == []


def test_source_headers_are_excluded_without_source_url_argument():
    excerpt = "Nguồn: https://school.example/article\n\nNgày cập nhật nguồn: 2026-10-01"
    assert navigation_link_candidates("Link học phí ở đâu?", excerpt, title="Học phí") == []


def test_unsafe_or_image_destinations_are_not_navigation_evidence():
    excerpt = ("Đăng ký học phần tại [link](javascript:alert(1)). "
               "![Đăng ký học phần](https://images.example/code.png)")
    assert navigation_link_candidates("Link đăng ký học phần", excerpt) == []


def test_old_and_new_destinations_in_separate_clauses_keep_only_new_one():
    excerpt = ("Không sử dụng cổng thanh toán học phí [cũ](https://old.example/pay); "
               "chuyển sang cổng thanh toán học phí [mới](https://new.example/pay).")
    items = navigation_link_candidates("Thanh toán học phí ở đâu?", excerpt)
    assert [item["url"] for item in items] == ["https://new.example/pay"]


def test_query_without_topic_has_no_navigation_claim():
    assert navigation_link_candidates("Link ở đâu?", "Đăng ký tại https://school.example/enroll") == []


def test_document_list_score_requires_repeated_structural_entries():
    from app.services.knowledge_navigation import document_list_score
    assert document_list_score(
        '- Nhóm 1: Sinh viên thuộc diện A\n- Nhóm 2: Sinh viên thuộc diện B\n'
    ) == 2
    assert document_list_score('Chương trình gồm 4 học phần bắt buộc.') == 0
