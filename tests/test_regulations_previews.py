from app.services.knowledge_navigation import is_preview_query

def test_source_photo_request_has_preview_intent():
    assert is_preview_query('Cho tôi xem ảnh nội quy sử dụng giảng đường, phòng học HNUE')
    assert is_preview_query('Gửi hình ảnh quy trình tiếp nhận nguyện vọng')

def test_english_language_question_does_not_request_an_image():
    assert not is_preview_query('Sinh viên CLC có bắt buộc học tiếng Anh không?')
    assert not is_preview_query('Cho tôi biết môn Anh văn gồm mấy học phần')
    assert not is_preview_query('Cho tôi biết ảnh hưởng của việc nghỉ thi')
