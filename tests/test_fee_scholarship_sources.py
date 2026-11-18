import pytest
from app.services.knowledge_navigation import trusted_source_reference

@pytest.mark.parametrize('url',[
 'https://datafiles.chinhphu.vn/cpp/files/vbpq/2021/08/81.signed.pdf',
 'https://congbao.chinhphu.vn/van-ban/van-ban-hop-nhat-so-05-vbhn-bgddt-34260/36713.htm',
])
def test_government_attachment_linked_by_hnue_can_be_shown(url):
 reference={'title':'Nguồn pháp lý','source_url':url,'metadata':{
  'kind':'ATTACHMENT','title':'Nguồn pháp lý','source_url':url,'conversion_status':'EXTRACTED',
  'verification_status':'NEEDS_REVIEW','origin_article_urls':['https://dtdh.hnue.edu.vn/1014/3234']}}
 assert trusted_source_reference(reference)

@pytest.mark.parametrize('url',[
 'https://datafiles.chinhphu.vn.evil.example/81.pdf',
 'https://evil.example/81.pdf',
 'https://datafiles.chinhphu.vn@evil.example/81.pdf',
])
def test_non_government_host_and_userinfo_stay_rejected(url):
 reference={'title':'Nguồn pháp lý','source_url':url,'metadata':{
  'kind':'ATTACHMENT','title':'Nguồn pháp lý','source_url':url,'conversion_status':'EXTRACTED',
  'verification_status':'NEEDS_REVIEW','origin_article_urls':['https://dtdh.hnue.edu.vn/1014/3234']}}
 assert not trusted_source_reference(reference)


def test_request_particles_and_scoped_source_matching():
 from app.services.knowledge_navigation import attachment_form_score,source_scope_matches_query
 assert attachment_form_score('Cho em mẫu đơn hỗ trợ học tập theo NĐ57 dành cho sinh viên','Mẫu đơn hỗ trợ học tập NĐ57 sinh viên')>0
 reference={'metadata':{'reviewed_source':{'source_scope':{'cohort':'K73'}}}}
 assert source_scope_matches_query('Xem bảng quy trình K73',reference)
 assert not source_scope_matches_query('Xem bảng quy trình K74',reference)
 assert source_scope_matches_query('Xem quy trình NĐ116',reference)
 assert source_scope_matches_query('Xem quy trình K74',{'metadata':{'reviewed_source':{'source_scope':{}}}})


def test_missing_source_warning_is_visible_in_answer():
 from app.services.knowledge_answers import compact_reference_sections
 reference={'title':'Thông báo K73 Bắc Kạn','source_url':'https://dtdh.hnue.edu.vn/1014/3192',
  'excerpt':'Thông tin được dẫn trong bài gốc.','metadata':{'kind':'ARTICLE',
   'reviewed_source':{'warnings':['Tệp thông báo chi tiết chưa tải được: HTTP 523.']}}}
 sections=compact_reference_sections(reference,'Em K73 Bắc Kạn có đủ nguồn chưa?')
 assert any('523' in s['content'] for s in sections)


def test_own_caption_ranks_specific_table_without_a_question_registry():
 from app.services.knowledge_navigation import preview_reference_score
 query='Cho xem bảng định mức học phí các bậc đào tạo gồm tiến sĩ'
 good={'metadata':{'reviewed_source':{'search_labels':['Định mức học phí các bậc đào tạo: đại học, thạc sĩ, tiến sĩ'],
       'table_preview':{'title':'Định mức học phí các bậc đào tạo'}}}}
 other={'metadata':{'reviewed_source':{'search_labels':['Đơn giá tín chỉ thạc sĩ'],
       'table_preview':{'title':'Đơn giá tín chỉ thạc sĩ'}}}}
 assert preview_reference_score(query,good)>preview_reference_score(query,other)


def test_policy_question_is_not_a_request_for_a_guide_picture():
 from app.services.knowledge_navigation import is_preview_query
 assert is_preview_query('Cho em hướng dẫn thanh toán học phí')
 assert not is_preview_query('Điều kiện học bổng được bài HNUE hướng dẫn như thế nào?')
 assert not is_preview_query('Bảng điểm của em thế nào?')


def test_table_metadata_description_is_not_presented_as_a_verbatim_excerpt():
 from app.services.knowledge_answers import compact_reference_sections
 reference={'title':'Mức học phí','source_url':'https://dtdh.hnue.edu.vn/1014/3177',
  'excerpt':'Mô tả phục vụ tìm kiếm, không phải bản chép các ô bảng.',
  'metadata':{'kind':'ARTICLE','reviewed_source':{'table_preview':{'title':'Bảng học phí','table_id':'fixture'}}}}
 sections=compact_reference_sections(reference,'Cho xem bảng học phí')
 assert 'Trích đoạn' not in sections[0]['content']
 assert 'ảnh nguồn' in sections[0]['content']


def test_one_named_appendix_is_a_single_preview_request():
 from app.services.knowledge_navigation import is_preview_query
 assert is_preview_query('Cho xem toàn bộ Phụ lục 3 danh sách đơn vị liên kết thi ngoại ngữ')
