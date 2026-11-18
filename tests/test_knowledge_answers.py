from copy import deepcopy

from app.services.knowledge_answers import compact_reference_sections
from app.services.knowledge_navigation import navigation_link_candidates


def reference(text, query="Em thanh toán học phí online ở đâu?", title="Thay đổi cổng thanh toán"):
    result = {
        "title": title, "excerpt": text, "source_url": "https://dtdh.hnue.edu.vn/1014/456",
        "published_at": "2024-04-05T08:57:00", "verification_status": "NEEDS_REVIEW",
    }
    result["navigation_links"] = navigation_link_candidates(
        query, text, title=title, source_url=result["source_url"],
    )
    return result


def visible(sections):
    return " ".join(part for section in sections
                    for part in (section["title"], section["content"], *section["items"]))


def test_navigation_is_short_plain_text_with_source_update_date():
    text = (
        "# Thay đổi cổng thanh toán\n\nNguồn: https://dtdh.hnue.edu.vn/1014/456\n\n"
        "Ngày cập nhật nguồn: 2024-04-05T08:57:00\n\n"
        "Cổng thanh toán thu học phí của sinh viên thay đổi là:\n\n"
        "[**https://payment.school.edu.vn/pay**](https://payment.school.edu.vn/pay)\n\n"
        "## Tệp và ảnh đi kèm\n"
    )
    source = reference(text)
    before = deepcopy(source)
    sections = compact_reference_sections(source, "Em thanh toán học phí online ở đâu?")
    assert len(sections) == 2
    assert sections[0]["items"] == ["https://payment.school.edu.vn/pay"]
    assert "Cổng thanh toán thu học phí của sinh viên thay đổi là:" in sections[0]["content"]
    assert "Cập nhật: 05/04/2024" in sections[1]["content"]
    assert "chưa xác minh" not in sections[1]["content"]
    assert sections[1]["items"] == [source["source_url"]]
    assert len(visible(sections)) < 700
    assert not any(marker in visible(sections) for marker in ("# ", "**", "](http", "##"))
    assert text not in visible(sections)
    assert source == before and source["verification_status"] == "NEEDS_REVIEW"


def test_guide_link_is_not_described_as_actual_registration_destination():
    text = (
        "Hướng dẫn đăng ký học phần xem tại "
        "[**Hướng dẫn đăng ký**](https://drive.google.com/file/d/sample/view)."
    )
    query = "Link đăng ký học phần ở đâu?"
    sections = compact_reference_sections(reference(text, query, "Hướng dẫn đăng ký học phần"), query)
    assert sections[0]["items"] == ["https://drive.google.com/file/d/sample/view"]
    assert sections[0]["content"].startswith("Liên kết trong nguồn đã lưu:")
    assert "đăng ký tại" not in sections[0]["content"].casefold()
    assert "**" not in visible(sections)


def test_long_form_list_uses_link_label_and_includes_stored_procedure_steps():
    text = (
        '* Xác nhận mục khác theo quy định.\n' * 30
        + '* [Xác nhận vay vốn ngân hàng](https://files.example/vay-von.docx).\n\n'
        + 'Quy trình tiếp nhận và giải quyết:\n\n'
        + 'Bước 1. Sinh viên điền mẫu và nộp cho cán bộ quản lý sinh viên.\n\n'
        + 'Bước 2. Cán bộ ký đơn và nộp tại Bộ phận tiếp nhận.\n\n'
        + 'Bước 3. Bộ phận tiếp nhận chuyển đến phòng Đào tạo.'
    )
    query = 'Đơn xác nhận vay vốn nộp ở đâu, cần giấy tờ gì và bao lâu được nhận?'
    sections = compact_reference_sections(reference(text, query, 'Quy trình sinh viên'), query)
    assert sections[0]['items'] == ['https://files.example/vay-von.docx']
    assert 'Xác nhận vay vốn ngân hàng' in sections[0]['content']
    assert 'Bước 1.' in sections[0]['content']
    assert 'Xác nhận mục khác' not in sections[0]['content']


def test_negative_destination_is_not_exposed_as_navigation():
    text = (
        "Không sử dụng cổng thanh toán cũ "
        "[tại đây](https://old.school.edu.vn/pay). Cổng này đã ngừng hoạt động."
    )
    query = "Em thanh toán học phí online ở đâu?"
    source = reference(text, query)
    # A forged upstream list must not bypass fresh negation/purpose selection.
    from app.services.knowledge_chunking import source_links
    source["navigation_links"] = source_links(text)
    sections = compact_reference_sections(source, query)
    assert sections[0]["items"] == []
    assert "Chưa tìm thấy liên kết" in sections[0]["content"]
    assert source["excerpt"] == text


def test_navigation_without_matching_link_does_not_dump_unrelated_instructions():
    text = 'Học bổng: nộp hồ sơ trước ngày 12/6. [Quy định](https://legal.example/policy.pdf).'
    source = reference(text, title='Học bổng')
    sections = compact_reference_sections(source, 'Em thanh toán học phí online ở đâu?')
    assert sections[0]['items'] == []
    assert 'Chưa tìm thấy liên kết' in sections[0]['content']
    assert 'nộp hồ sơ' not in sections[0]['content']


def test_forged_url_and_context_are_rejected_even_when_other_link_exists():
    text = "Cổng thanh toán học phí: [Mở cổng thanh toán](https://payment.school.edu.vn/pay)."
    query = "Cổng thanh toán học phí ở đâu?"
    original = reference(text, query)
    assert original["navigation_links"]
    for field, replacement in (
        ("url", "https://fake.example/pay"),
        ("context", "Sinh viên được phép thanh toán ngay không cần kiểm tra."),
        ("quote", "Mở cổng thanh toán"),
        ("context_start", -1),
        ("start", 0),
    ):
        source = deepcopy(original)
        source["navigation_links"][0][field] = replacement
        sections = compact_reference_sections(source, query)
        assert sections[0]["items"] == [], field
        assert "fake.example" not in visible(sections)
        assert "không cần kiểm tra" not in visible(sections)


def test_forged_label_and_role_do_not_change_rendered_source_fact():
    text = "Hướng dẫn thanh toán học phí: [**Tài liệu hướng dẫn**](https://drive.google.com/file/d/a/view)."
    query = "Thanh toán học phí online ở đâu?"
    source = reference(text, query)
    assert source["navigation_links"]
    source["navigation_links"][0].update(label="Đăng ký ngay", role="destination", directness="direct")
    sections = compact_reference_sections(source, query)
    assert "Tài liệu hướng dẫn" in sections[0]["content"]
    assert "Đăng ký ngay" not in visible(sections)


def test_non_navigation_excerpt_retains_whole_short_negative_paragraph():
    text = "# Điều kiện\n\n**Sinh viên không được nộp hồ sơ khi chưa đủ điều kiện.**"
    source = reference(text, query="Điều kiện nộp hồ sơ?", title="Điều kiện")
    sections = compact_reference_sections(source, "Điều kiện nộp hồ sơ?")
    assert sections[0]["content"] == (
        "Trích đoạn từ nguồn đã lưu: Sinh viên không được nộp hồ sơ khi chưa đủ điều kiện."
    )
    assert sections[0]["items"] == []
    assert source["excerpt"] == text


def test_long_qualified_paragraph_is_not_cut_to_fit():
    text = "Sinh viên được xem xét hỗ trợ " + "theo các điều kiện đã thông báo " * 40 + ". Không áp dụng tự động."
    source = reference(text, query="Hỗ trợ học phí?", title="Điều kiện hỗ trợ")
    sections = compact_reference_sections(source, "Hỗ trợ học phí?")
    assert "hãy nêu rõ mục cần tìm" in sections[0]["content"]
    assert "Sinh viên được xem xét hỗ trợ" not in sections[0]["content"]
    assert len(visible(sections)) < 700
    assert source["excerpt"] == text


def test_neighboring_exception_is_kept_with_short_selected_paragraph():
    first = "Sinh viên được xem xét hỗ trợ học phí."
    exception = "Chỉ áp dụng khi đã có hồ sơ được duyệt; không tự động giải ngân."
    other = "Tài liệu tham khảo " * 100
    text = first + "\n\n" + exception + "\n\n" + other
    sections = compact_reference_sections(reference(text, "Hỗ trợ học phí?"), "Hỗ trợ học phí?")
    assert first in sections[0]["content"]
    assert exception in sections[0]["content"]
    assert other not in sections[0]["content"]


def test_mixed_plain_fallback_does_not_make_unsafe_urls_clickable():
    text = (
        "Tra cứu kết quả trước khi nộp. [Không an toàn](https://user:pass@example.com/pay) "
        "và [script](javascript:alert(1))."
    )
    source = reference(text, "Kết quả học tập?")
    source["source_url"] = "javascript:alert(1)"
    sections = compact_reference_sections(source, "Kết quả học tập?")
    assert sections[0]["items"] == [] and sections[1]["items"] == []
    assert "còn hiệu lực" not in sections[1]["content"]
    assert "](javascript:" not in visible(sections)
    assert "user:pass" not in visible(sections)


def test_table_and_code_are_not_cut_into_misleading_plain_fragments():
    text = "# Bảng\n\n| Loại | Mức |\n|---|---|\n| Không áp dụng | 0 |\n\n```\nGiá trị ví dụ\n```"
    sections = compact_reference_sections(reference(text, "Mức hỗ trợ?"), "Mức hỗ trợ?")
    assert "chưa có đoạn nội dung phù hợp" in sections[0]["content"]
    assert "|" not in sections[0]["content"]
