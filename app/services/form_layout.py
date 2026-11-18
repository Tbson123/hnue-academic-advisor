"""Read checksum-verified source Word text for document retrieval."""
from __future__ import annotations

import io
import hashlib
from pathlib import Path
import re
import zipfile

from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'


def with_native_word(metadata: dict, artifact_root: Path) -> dict:
    reviewed = metadata.get('reviewed_source') or {}
    digest = reviewed.get('source_sha256') or ''
    if (reviewed.get('visual_review_status') != 'PASS'
            or reviewed.get('preview_kind') not in ('FORM', 'FORM_WITH_INSTRUCTIONS')
            or not re.fullmatch(r'[a-f0-9]{64}', digest)):
        return metadata
    path = artifact_root / f'{digest}.docx'
    if not path.is_file():
        return metadata
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        return metadata
    try:
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            root = etree.fromstring(archive.read('word/document.xml'),
                etree.XMLParser(resolve_entities=False, no_network=True))
        nodes = root.findall(f'.//{{{W}}}p')
        paragraphs = [{'id': index, 'text': ''.join(node.text or '' for node in p.findall(f'.//{{{W}}}t'))}
                      for index, p in enumerate(nodes)]
        table_ids = {i for i, node in enumerate(nodes)
                     if any(parent.tag == f'{{{W}}}tc' for parent in node.iterancestors())}
    except (zipfile.BadZipFile, KeyError, etree.XMLSyntaxError, ValueError):
        return metadata
    structure = _word_structure(paragraphs, table_ids)
    return {**metadata, 'reviewed_source': {**reviewed, 'native_word': {
        'source_sha256': digest, 'method': 'OOXML',
        'paragraphs': [p for p in paragraphs if p['text'].strip()],
        **({'structure': structure} if structure['procedures'] or structure['note_blocks'] else {})}}}


def _word_structure(paragraphs: list[dict], table_ids: set[int]) -> dict:
    """Read explicit labels/order, never infer shared scope or required actions.

    Runs can be incomplete in the source: numbering diagnostics do not certify
    the whole procedure. Notice blocks are document-local, not automatically
    attached to every procedure or every question.
    """
    procedures, notes = [], []
    active = None
    for position, paragraph in enumerate(paragraphs):
        text = paragraph['text'].strip()
        if not text:
            continue
        marker = re.match(r'(?i)^Bước\s+(\d+)([a-z]?)\s*[.:)]', text)
        if marker and paragraph['id'] not in table_ids:
            number = int(marker.group(1))
            if active is None or (number == 1 and not marker.group(2)):
                heading = next((p['id'] for p in reversed(paragraphs[:position])
                                if p['text'].strip()), None)
                active = {'heading_id': heading, 'step_ids': [], 'numbers': [], 'step_labels': [], 'intervening_ids': []}
                procedures.append(active)
            active['step_ids'].append(paragraph['id'])
            active['numbers'].append(number)
            active['step_labels'].append(marker.group(1) + marker.group(2).lower())
        else:
            # Preserve unlabeled paragraphs between consecutive step labels as
            # source context, without asserting which action they qualify.
            following_marker = None
            if active and paragraph['id'] not in table_ids:
                for later in paragraphs[position + 1:]:
                    later_text = later['text'].strip()
                    if not later_text or later['id'] in table_ids:
                        break
                    following_marker = re.match(r'(?i)^Bước\s+(\d+)([a-z]?)\s*[.:)]', later_text)
                    if following_marker:
                        break
            if following_marker and (int(following_marker.group(1)) == active['numbers'][-1] + 1
                    or (int(following_marker.group(1)) == active['numbers'][-1] and following_marker.group(2))):
                active['intervening_ids'].append(paragraph['id'])
            else:
                active = None
        label = re.match(r'(?i)^(Lưu ý|Ghi chú)\s*:', text)
        if not label:
            continue
        ids = [paragraph['id']]
        inline = bool(text[label.end():].strip())
        for following in paragraphs[position + 1:]:
            content = following['text'].strip()
            if (not content or following['id'] in table_ids
                    or re.match(r'(?i)^(Bước\s+\d+|Lưu ý\s*:|Ghi chú\s*:)', content)
                    or (inline and not re.match(r'^[+•–—-]\s*', content))):
                break
            ids.append(following['id'])
        if len(ids) > 1 or inline:
            notes.append({'paragraph_ids': ids})
    for group in procedures:
        nums = group['numbers']
        group['starts_at_one'] = nums[0] == 1
        unique_nums = list(dict.fromkeys(nums))
        group['consecutive'] = unique_nums == list(range(nums[0], nums[-1] + 1))
    return {'basis': 'Explicit native Word labels and order; no semantic scope or policy approval',
            'procedures': procedures, 'note_blocks': notes}


NATIVE_STRUCTURE_PROMPT = """
source_structure chỉ mô tả thứ tự và nhãn có trong Word gốc.
procedures giữ các bước cùng vị trí tiêu đề; note_blocks giữ vị trí lưu ý trong
file, kể cả sau thân đơn. Đây không phải quy định mới, không chứng minh các lưu
ý áp dụng cho mọi bước hoặc mọi đối tượng. Đọc chữ trong paragraph_ids được cấp.
Khi câu hỏi yêu cầu thủ tục, tóm tắt đủ việc sinh viên làm, giấy tờ/điều kiện/hạn
nộp và đường xử lý phía đơn vị theo phần nguồn liên quan; đọc cả lưu ý cuối mẫu.
Phân biệt việc sinh viên làm với bước cán bộ làm. Không chép nguyên toàn bộ file.
Nếu chỉ hỏi quyền lợi hoặc lấy mẫu, không tự thêm toàn bộ quy trình. Giữ giới hạn,
ngoại lệ và số theo nguồn. Không suy điều chưa ghi, không sửa lỗi biên tập nguồn
thành quy định mới. Thiếu bước trong chữ được cấp thì nêu phần chưa xác định.
"""
