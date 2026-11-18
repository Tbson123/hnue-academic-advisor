import pytest
from app.services.knowledge_navigation import (attachment_form_score, form_query_count,
                                               form_title_identity, is_form_query, is_navigation_query,
                                               is_procedure_query,
                                               normalized_form_search_query)

@pytest.mark.parametrize('query', ['đơn giá học phí là bao nhiêu', 'hóa đơn học phí', 'đơn vị nào ban hành quy định'])
def test_non_form_words_do_not_enable_attachment_navigation(query):
    assert not is_form_query(query)
    assert not is_navigation_query(query)

@pytest.mark.parametrize('query', ['Đơn xác nhận SV là con thương binh, bệnh binh', 'xin đơn nghỉ học', 'bieu mau vay von', 'co mau mien thi tin hoc khong', 'form xác nhận sinh viên'])
def test_form_intent(query):
    assert is_form_query(query)
    assert is_navigation_query(query)

@pytest.mark.parametrize('title', ['Thông báo xác nhận sinh viên là con thương binh, bệnh binh.pdf', 'Đơn xin miễn học ngoại ngữ.docx'])
def test_no_wrong_form_link(title):
    query = 'mẫu đơn xác nhận sinh viên là con thương binh bệnh binh' if title.startswith('Thông') else 'mẫu đơn miễn thi ngoại ngữ'
    assert not attachment_form_score(query, title)


@pytest.mark.parametrize('query,title,expected', [
    ('mẫu đơn xin thôi học', 'Mẫu đơn xin nghỉ học tạm thời.docx', False),
    ('mẫu đơn xin nghỉ học tạm thời', 'Mẫu đơn xin thôi học.docx', False),
    ('mẫu đơn xin thôi học', 'Mẫu đơn xin Nghỉ học tạm thời - Thôi học.docx', True),
    ('mẫu đơn xin nghỉ học tạm thời', 'Mẫu đơn xin Nghỉ học tạm thời - Thôi học.docx', True),
])
def test_leave_and_withdrawal_purpose(query,title,expected):
    assert bool(attachment_form_score(query,title)) is expected


@pytest.mark.parametrize('query,title', [
    ('Em bị mất thẻ SV rồi, xin cấp lại thì tải đơn nào ạ?',
     'Mẫu đơn xin Cấp lại thẻ sinh viên.docx'),
    ('Thẻ sinh viên của em bị hỏng, em xin mẫu làm lại thẻ với ạ.',
     'Mẫu đơn xin Cấp lại thẻ sinh viên.docx'),
    ('Em đã đóng học phí nhưng hệ thống chưa ghi nhận, có mẫu đơn kiểm tra lỗi chuyển khoản không?',
     'Mẫu đơn đề nghị kiểm tra lỗi chuyển khoản.docx'),
    ('Em muốn xin miễn học ngoại ngữ thì dùng mẫu đơn nào?',
     'Mẫu đơn xin Miễn học - Miễn Thi môn Ngoại Ngữ.docx'),
    ('mau don xin mien thi tin hoc dai cuong',
     'Mẫu đơn xin Miễn học - Miễn Thi môn Tin học đại cương.docx'),
    ('Em hết thời gian bảo lưu rồi, mẫu xin trở lại học tiếp tải chỗ nào?',
     'Mẫu đơn xin Trở lại học tiếp.docx'),
    ('Bố em là bệnh binh, em lấy đơn xác nhận sinh viên thuộc diện này ở đâu?',
     'Đơn xác nhận SV là con thương binh, bệnh binh.docx'),
    ('Tiền học phí em chuyển rồi mà chưa lên hệ thống, cần điền đơn nào để kiểm tra?',
     'Mẫu đơn đề nghị kiểm tra lỗi chuyển khoản.docx'),
    ('Môn tự chọn này không đạt nhưng em đã đạt môn tương đương, gửi mẫu hủy giúp em.',
     'Mẫu đơn xin hủy học phần tự chọn không đạt.docx'),
    ('Em chỉ muốn nghỉ tạm một kỳ, không phải nghỉ học hẳn. Gửi đúng đơn giúp em.',
     'Mẫu đơn xin Nghỉ học tạm thời - Thôi học.docx'),
])
def test_natural_form_requests_keep_the_requested_purpose(query, title):
    assert attachment_form_score(query, title) > 0


def test_contrast_keeps_requested_form_and_rejects_excluded_form():
    query = ('Em cần giấy xác nhận kết quả học tập, không phải xác nhận hoàn thành '
             'chương trình. Gửi đúng mẫu giúp em.')
    assert attachment_form_score(query, 'Mẫu đơn xin xác nhận kết quả học tập.docx') > 0
    assert not attachment_form_score(
        query, 'Mẫu đơn xin xác nhận hoàn thành chương trình học tập.docx')


def test_two_form_request_can_match_each_requested_attachment():
    query = 'Gửi em cả mẫu miễn thi Tin học và mẫu miễn học Ngoại ngữ.'
    assert attachment_form_score(
        query, 'Mẫu đơn xin Miễn học - Miễn Thi môn Tin học đại cương.docx') > 0
    assert attachment_form_score(
        query, 'Mẫu đơn xin Miễn học - Miễn Thi môn Ngoại Ngữ.docx') > 0
    assert form_query_count(query) == 2


@pytest.mark.parametrize('query', [
    'Gửi em hai mẫu: làm lại thẻ sinh viên và xác nhận vay vốn ngân hàng.',
    'Em cần cả đơn nghỉ học tạm thời lẫn đơn trở lại học tiếp để tham khảo.',
])
def test_two_natural_form_requests_are_split(query):
    assert form_query_count(query) == 2


def test_equivalent_form_titles_have_one_identity():
    assert form_title_identity('Mẫu Đăng ký sử dụng phòng học.docx') == form_title_identity(
        'Mẫu đơn đăng kí sử dụng phòng học.docx'
    )


def test_negative_family_request_still_rejects_family_form():
    assert not attachment_form_score(
        'mẫu đơn xác nhận sinh viên không phải con thương binh',
        'Đơn xác nhận SV là con thương binh, bệnh binh.docx',
    )
    assert not attachment_form_score(
        'Tôi không cần mẫu đơn vay vốn',
        'Mẫu đơn xin Xác nhận vay vốn ngân hàng.docx',
    )


def test_procedure_intent_is_distinct_from_a_plain_download_request():
    assert is_procedure_query('Đơn vay vốn nộp ở đâu, cần giấy tờ gì và bao lâu được nhận?')
    assert is_procedure_query('Mẫu đăng ký phòng học nộp trực tiếp ở đâu?')
    assert not is_procedure_query('Cho em mẫu đơn vay vốn')
    assert normalized_form_search_query(
        'Cho em văn bản hướng dẫn hoãn thi khi bị ốm và mẫu đơn cần nộp. Hạn nộp là khi nào?'
    ) == 'hoan thi'
