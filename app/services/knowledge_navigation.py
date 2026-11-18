"""Conservative navigation evidence selected from unchanged source excerpts.

This is a ranking aid, not a policy or endpoint verifier. Every destination,
label and explanation comes from the supplied excerpt; titles only support
matching and never become a quotation or a claim about the link's purpose.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Literal
from urllib.parse import urlsplit

from app.services.knowledge_chunking import source_links

SearchIntent = Literal['CONTENT', 'FORM', 'LINK', 'PREVIEW']


def normalized_navigation_query(query: str) -> str:
    """Normalize spelling and adjacent payment synonyms without changing intent."""
    value = unicodedata.normalize("NFC", query).casefold()
    value = re.sub(r"\bđăng\s+kí\b", "đăng ký", value)
    value = re.sub(r"\b(?:đóng|nộp)\s+(?:tiền\s+)?(?=học\s+phí\b)", "thanh toán ", value)
    return re.sub(r"\s+", " ", value).strip()


def _fold(value: str) -> str:
    value = normalized_navigation_query(value).replace("đ", "d")
    value = "".join(char for char in unicodedata.normalize("NFD", value)
                    if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", value)


def is_navigation_query(query: str) -> bool:
    value = _fold(query)
    if re.search(r"\b(?:link|url|website|duong dan|o dau|trang nao|dia chi|bieu mau|mau don)\b", value) or is_form_query(query):
        return True
    return bool(re.search(r"\b(?:online|truc tuyen)\b", value)
                and re.search(r"\b(?:thanh toan|dang ky|tra cuu|dang nhap)\b", value))


_ACTIONS = ("thanh toan", "dang ky", "tra cuu", "dang nhap")
_QUERY_NOISE = set("em toi minh ban cho xin hay giup muon can lam the nao o dau co la va cua de "
                   "voi duoc link url website trang dia chi duong dan online truc tuyen mau don "
                   "bieu tai tim lay xem thanh toan dang ky tra cuu nhap".split())
_GUIDE = re.compile(r"\b(?:huong dan|quy trinh|cach thuc)\b")
_FORM = re.compile(r"\b(?:mau don|bieu mau|lam don|don (?:de nghi|dang ky|xin|hoan)|phieu dang ky)\b")
_DESTINATION = re.compile(r"\b(?:cong (?:thanh toan|dang ky|tra cuu|dich vu|thong tin)|"
                          r"website|truy cap|tai day|tai dia chi|chuyen sang|"
                          r"(?:thanh toan|dang ky|tra cuu|dang nhap) (?:tai|qua)|"
                          r"(?:thanh toan|dang ky|tra cuu|dang nhap) theo (?:link|duong dan))\b")
_NEGATIVE = re.compile(r"\b(?:khong (?:con |duoc |nen )?(?:su dung|truy cap|thanh toan|dang ky)|"
                       r"ngung (?:su dung|hoat dong|thanh toan|dang ky)|"
                       r"dung (?:su dung|hoat dong|thanh toan)|"
                       r"(?:dong|khoa) cong|da (?:dong|khoa)|het han)\b")
_HEADER = re.compile(r"^(?:nguon|source|ngay cap nhat(?: nguon)?|tep va anh di kem)\s*[:：]?")


def _without_links(text: str) -> str:
    for link in reversed(source_links(text)):
        label = link["label"] or ""
        # A URL used as its own anchor supplies no semantic evidence.
        if re.search(r"https?://", label, re.I):
            label = ""
        text = text[:link["start"]] + label + text[link["end"]:]
    return text


def _paragraphs(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in
            re.finditer(r"\S.*?(?=\n[ \t]*\n|\Z)", text, re.DOTALL)]


def _context(text: str, link: dict, paragraphs: list[tuple[int, int]]) -> tuple[int, int]:
    index = next((i for i, (left, right) in enumerate(paragraphs)
                  if left <= link["start"] < right), None)
    if index is None:
        return link["context_start"], link["context_end"]
    left, right = paragraphs[index]
    standalone = not _without_links(text[left:right]).strip(" \t\r\n*_<>`-+")
    if standalone and index:
        previous_left, previous_right = paragraphs[index - 1]
        previous = text[previous_left:previous_right]
        if not source_links(previous) and not _HEADER.match(_fold(previous).lstrip("#* ")):
            left = previous_left
    return left, right


def _clause(context: str, link_start: int, link_end: int) -> str:
    """Match a link's nearby sentence while retaining its full quote separately."""
    cuts = [0, *(match.end() for match in re.finditer(r"[.!?;]\s+|\n(?=\s*[-+*] )", context)), len(context)]
    left = max(cut for cut in cuts if cut <= link_start)
    right = min(cut for cut in cuts if cut >= link_end)
    return context[left:right]


def _identifier_groups(text: str) -> dict[str, set[str]]:
    """Literal identifiers such as K74 must not match a contradicting K73.

    Prefix groups are generic (not a registry of cohorts or document numbers),
    and this only constrains navigation matching, never policy eligibility.
    """
    groups: dict[str, set[str]] = {}
    for prefix, number in re.findall(r"\b([a-z]+)(\d+)\b", text):
        groups.setdefault(prefix, set()).add(number)
    return groups


def navigation_link_candidates(query: str, excerpt: str, title: str = "",
                               source_url: str = "") -> list[dict]:
    """Return supported link candidates with offsets local to ``excerpt``.

    A guide or form remains supporting evidence. Only an explicit destination
    description supports ``directness='direct'``; hosts and file types never
    establish whether a link is a payment portal or a registration endpoint.
    """
    if not is_navigation_query(query) or (is_form_query(query) and _excluded_form_query(query)):
        return []
    question = _fold(" ".join(_form_query_clauses(query))) if is_form_query(query) else _fold(query)
    actions = [action for action in _ACTIONS if re.search(r"\b" + action + r"\b", question)]
    topics = (
        set().union(*(_form_tokens(clause) for clause in _form_query_clauses(query)))
        if is_form_query(query)
        else set(re.findall(r"[a-z0-9]+", question)) - _QUERY_NOISE
    )
    if not topics:
        return []
    folded_title = _fold(_without_links(title))
    title_tokens = set(re.findall(r"[a-z0-9]+", folded_title))
    question_ids = _identifier_groups(question)
    paragraphs = _paragraphs(excerpt)
    images = [(match.start(), match.end()) for match in
              re.finditer(r"!\[[^\]\n]*\]\([^\n]*?\)", excerpt)]
    results = []
    for link in source_links(excerpt):
        if any(start <= link["start"] < end for start, end in images):
            continue
        if source_url and link["url"].rstrip("/") == source_url.rstrip("/"):
            continue
        left, right = _context(excerpt, link, paragraphs)
        context = excerpt[left:right]
        if _HEADER.match(_fold(context).lstrip("#* ")):
            continue
        standalone = not _without_links(link["context"]).strip(" \t\r\n*_<>`-+")
        # A standalone URL belongs to the preceding explanation even when
        # that paragraph ends with a full stop. Sentence splitting would
        # otherwise discard the exact explanation we deliberately retained.
        clause = context if standalone else _clause(
            context, link["start"] - left, link["end"] - left)
        semantic_clause = _without_links(clause)
        local = _fold(semantic_clause)
        if _NEGATIVE.search(local):
            continue
        if ("hoan thi" in question
                and re.search(r"\b(?:tham gia|dang ki) du thi\b", local)
                and "lam don hoan thi" not in local):
            continue
        local_tokens = set(re.findall(r"[a-z0-9]+", local))
        source_ids = _identifier_groups(local + " " + folded_title)
        if any(prefix in source_ids and not (numbers & source_ids[prefix])
               for prefix, numbers in question_ids.items()):
            continue
        if is_form_query(query) and not _form_matches(query, semantic_clause + " " + title):
            continue
        local_coverage = len(topics & local_tokens) / len(topics)
        combined_coverage = len(topics & (local_tokens | title_tokens)) / len(topics)
        guide, form = bool(_GUIDE.search(local)), bool(_FORM.search(local))
        # Preserve the accented distinction between a portal (cổng) and an
        # unrelated word such as công. Plain-folded generic "cong" is unsafe.
        destination = bool(_DESTINATION.search(local) or re.search(
            r"\bcổng\b", normalized_navigation_query(semantic_clause)))
        local_action = bool(actions and any(action in local for action in actions))
        title_action = bool(actions and any(action in folded_title for action in actions))
        # A title can clarify an explicitly described guide/form/destination,
        # but cannot make an unrelated embedded reference answer an action.
        if actions and not (local_action or (title_action and (guide or form or destination))):
            continue
        if combined_coverage < 0.5 or (local_coverage == 0 and not (guide or form or destination)):
            continue
        # Require at least some purpose in source text; a bare URL plus an
        # attractive title is insufficient navigation evidence.
        if not (local_action or guide or form or destination or local_coverage >= 0.5):
            continue
        role = "guide" if guide else "form" if form else "destination" if destination else "reference"
        direct = role == "destination"
        score = (2 * local_coverage + combined_coverage + int(local_action)
                 + (2 if direct else 1 if role in {"guide", "form"} else 0))
        results.append({**link, "context": context, "context_start": left, "context_end": right,
                        "relevance_score": round(score, 6), "role": role,
                        "directness": "direct" if direct else "supporting"})
    # Stable source order resolves ties; duplicate occurrences stay distinct so
    # the caller can retain the explanation belonging to its chosen quotation.
    return sorted(results, key=lambda item: (-item["relevance_score"], item["start"]))


def is_form_query(query: str) -> bool:
    if re.search(r"\b(?:mẫu|biểu mẫu)\b", normalized_navigation_query(query)):
        return True
    value = re.sub(r"\b(?:hoa don|don gia|don vi)\b", "", _fold(query))
    return bool(re.search(r"\b(?:bieu mau|mau(?: don)?|don|giay xac nhan|form)\b", value))


_FORM_NOISE = {
    "a", "bi", "mat", "roi", "da", "nhung", "he", "thong", "chua", "ghi",
    "co", "dung", "ca", "giay", "phieu", "phai", "vi", "doi", "thuoc", "dien",
    "van", "ban", "huong", "dan", "om", "nop", "han", "khi", "bao", "lau", "to", "gi",
    "mot", "tuong", "tham", "khao", "tai", "nan", "nen",
}


def _form_tokens(value: str) -> set[str]:
    value = re.sub(r"\b(?:thì|viết|theo|dành)\b", "", unicodedata.normalize("NFC", value).casefold())
    value = re.sub(r"\bsv\b", "sinh vien", _fold(value))
    value = re.sub(r"\blam lai the\b", "cap lai the", value)
    value = re.sub(r"\bbo\b(?=.*\bbenh binh\b)", "con", value)
    value = re.sub(r"\bmon tu chon\b", "hoc phan tu chon", value)
    value = re.sub(r"\bnghi tam\b", "nghi hoc tam thoi", value)
    if re.search(r"\bhoc phi\b.*\bchuyen\b.*\bchua len\b", value):
        value += " loi chuyen khoan"
    value = re.sub(r"\bde nghi\b", "", value)
    value = re.sub(r"\.(?:docx?|pdf)$", "", value)
    tokens = (set(re.findall(r"[a-z0-9]+", value)) - _QUERY_NOISE
              - _FORM_NOISE - {"form", "gui", "ho", "hoac"})
    if "su dung" in value:
        tokens.add("dung")
    return tokens


def _form_query_clauses(query: str) -> list[str]:
    """Keep requested form clauses and drop an explicitly excluded alternative."""
    value = unicodedata.normalize("NFC", query).casefold()
    value = re.sub(
        r"\b(?:(?:đừng|dung)\s+(?:gửi|gui|lấy|lay|dùng|dung)|"
        r"(?:không|khong|chưa|chua)\s+(?:cần|can|muốn|muon|lấy|lay|dùng|dung|gửi|gui))\b[^.!?;]*",
        "", value)
    value = re.sub(r",\s*(?:chưa|chua)\b[^.!?;]*", "", value)
    contrast = re.search(r"\b(?:chứ\s+)?(?:không|khong)\s+phải\b", value)
    if contrast:
        before, after = value[:contrast.start()], value[contrast.end():]
        replacement = re.search(r"\b(?:mà|ma)\b", after)
        value = after[replacement.end():] if replacement else before
        generic = {"xac", "nhan", "sinh", "vien", "hoc", "tap"}
        if not (_form_tokens(value) - generic):
            return []
    return [
        part.strip(" ,.;:!?")
        for part in re.split(
            r"\b(?:và|va|lẫn|lan)\s+(?=(?:mẫu|mau|đơn|don|giấy|giay|form|xác nhận|xac nhan)\b)", value,
        )
        if len(_form_tokens(part)) >= 2
    ]


def form_query_count(query: str) -> int:
    return len(_form_query_clauses(query)) if is_form_query(query) else 0


def form_title_identity(title: str) -> frozenset[str]:
    """Return the purpose-bearing title tokens used to suppress duplicate forms."""
    return frozenset(_form_tokens(title))


def normalized_form_search_query(query: str) -> str:
    tokens = set().union(*(_form_tokens(clause) for clause in _form_query_clauses(query)))
    return " ".join(sorted(tokens)) or normalized_navigation_query(query)


def is_procedure_query(query: str) -> bool:
    value = _fold(query)
    return bool(re.search(
        r"\b(?:quy trinh|thu tuc|nop(?:\s+\w+){0,3}\s+o dau|can giay to|bao lau|han nop|khi nao)\b",
        value,
    ))


def is_document_list_query(query: str) -> bool:
    """Recognize a non-personal request to enumerate items from a document."""
    value = _fold(query)
    if re.search(
        r"\b(?:cua toi|cua em|toi da|em da|toi con|em con|bang diem|gpa|ke hoach hoc)\b",
        value,
    ):
        return False
    return bool(
        re.search(r"\b(?:ke ten|danh sach|gom|la nhung)\b", value)
        and (re.search(r"\b(?:nhung|cac)(?:\s+\w+){0,4}\s+nao\b", value)
             or re.search(r"\bgom\b.*\bnao\b", value)
             or re.search(r"\b(?:ke ten|danh sach)\b", value))
    )


def document_list_score(excerpt: str) -> int:
    """Count repeated numbered/list entries without assuming a particular subject."""
    plain = re.sub(r"[*_`]", "", excerpt)
    entries = 0
    for line in plain.splitlines():
        if re.match(
            r"^\s*(?:[-+]\s*)?(?:\d+[.)]\s+|[^:\n]{1,60}\s+\d+\s*:)",
            line,
        ):
            entries += 1
    return entries if entries >= 2 else 0


def _form_matches(query: str, description: str) -> bool:
    name = _form_tokens(description)
    for clause in _form_query_clauses(query):
        # Folding conflates thôi/thời and chuyển/chuyên; purpose phrases must survive.
        strict_purposes = ["thoi hoc", "nghi hoc tam thoi"]
        if "tro lai hoc tiep" not in _fold(clause):
            strict_purposes.append("bao luu")
        if any(purpose in _fold(clause) and purpose not in _fold(description)
               for purpose in strict_purposes):
            continue
        if ("chuyển ngành" in normalized_navigation_query(clause)
                and "chuyển ngành" not in normalized_navigation_query(description)):
            continue
        question = _form_tokens(clause)
        overlap = question & name
        question_numbers = set(re.findall(r"\b\d+\b", _fold(clause)))
        name_numbers = set(re.findall(r"\b\d+\b", _fold(description)))
        if question_numbers and not question_numbers <= name_numbers:
            continue
        if len(overlap) >= 2 and (question <= name or len(overlap) / len(name) >= 0.8):
            return True
    return False


def _excluded_form_query(query: str) -> bool:
    # A contrast can retain a specific positive clause; a bare exclusion cannot.
    return not _form_query_clauses(query)


def attachment_form_score(query: str, title: str) -> float:
    """Match an archived filename, not a claim that the form is applicable."""
    if not is_form_query(query) or not is_form_query(title) or _excluded_form_query(query):
        return 0.0
    if not _form_matches(query, title):
        return 0.0
    ids = _identifier_groups(_fold(" ".join(_form_query_clauses(query))))
    title_ids = _identifier_groups(_fold(title))
    if any(prefix in title_ids and not (values & title_ids[prefix]) for prefix, values in ids.items()):
        return 0.0
    return 7.0


def attachment_identifiers_match(query: str, reference: dict) -> bool:
    labels = ((reference.get('metadata') or {}).get('reviewed_source') or {}).get('search_labels') or []
    title = reference.get('title') or ''
    requested_ids = _identifier_groups(_fold(' '.join(_form_query_clauses(query))))
    source_ids = _identifier_groups(_fold(' '.join([title, *labels])))
    if any(prefix in source_ids and not (values & source_ids[prefix]) for prefix, values in requested_ids.items()):
        return False
    return True


def attachment_reference_score(query: str, reference: dict) -> float:
    if not attachment_identifiers_match(query, reference):
        return 0.0
    labels = ((reference.get('metadata') or {}).get('reviewed_source') or {}).get('search_labels') or []
    title = reference.get('title') or ''
    score = attachment_form_score(query, title)
    for label in labels:
        value = title + ' ' + label
        if attachment_form_score(query, value):
            coverage = max((len(_form_tokens(clause) & _form_tokens(value)) / max(1,len(_form_tokens(clause)))
                            for clause in _form_query_clauses(query)), default=0)
            score = max(score, 7.0 + coverage)
    return score


def official_article_url(value: str) -> bool:
    try:
        url = urlsplit(value)
        return (url.scheme in {"http", "https"} and url.hostname == "dtdh.hnue.edu.vn"
                and not url.username and not url.password and url.port in {None, 80, 443}
                and not any(c.isspace() for c in value))
    except (ValueError, TypeError):
        return False


def trusted_source_reference(reference: dict) -> bool:
    """Validate server archive provenance; this does not verify policy validity."""
    metadata = reference.get("metadata") or {}
    source = reference.get("source_url") or ""
    if metadata.get("kind") != "ATTACHMENT":
        return official_article_url(source)
    try:
        url = urlsplit(source)
        host = url.hostname or ""
        safe = (url.scheme in {"http", "https"} and not url.username and not url.password
                and url.port in {None, 80, 443} and not any(c.isspace() for c in source)
                and (host in {"drive.google.com", "docs.google.com", "hnue.edu.vn",
                             "datafiles.chinhphu.vn", "congbao.chinhphu.vn"}
                     or host.endswith(".hnue.edu.vn")))
    except (ValueError, TypeError):
        return False
    return bool(safe and metadata.get("source_url") == source
                and metadata.get("title") == reference.get("title")
                and metadata.get("conversion_status") == "EXTRACTED"
                and metadata.get("verification_status") == "NEEDS_REVIEW"
                and not metadata.get("revoked_at") and not metadata.get("superseded_by_version_id")
                and any(official_article_url(item) for item in metadata.get("origin_article_urls", [])))



def source_scope_identifiers(reference: dict) -> dict[str, set[str]]:
    source = ((reference.get('metadata') or {}).get('reviewed_source') or {}).get('source_scope') or {}
    return _identifier_groups(_fold(' '.join(str(value) for value in source.values())))


def source_scope_matches_query(query: str, reference: dict) -> bool:
    """Exclude literal scope contradictions when displaying a stored source."""
    requested = _identifier_groups(_fold(' '.join(_form_query_clauses(query))))
    known = source_scope_identifiers(reference)
    return not any(prefix in known and not (values & known[prefix]) for prefix, values in requested.items())


def is_preview_query(query: str) -> bool:
    value = _fold(query)
    return "bang diem" not in value and bool(
        re.search(r"\b(?:bang|bieu mau|mau|phu luc)\b", value)
        or (re.search(r"\b(?:xem|gui|lay|mo|cho|in)\b", value)
            and (re.search(r"\bảnh\b(?!\s+hưởng\b)", normalized_navigation_query(query))
                 or re.search(r"\b(?:hinh anh|anh chup|ban chup)\b", value)))
        or re.search(r"\b(?:cho|xin|xem|gui|lay)\b.*\bhuong dan\b", value)
        or re.search(r"\bhuong dan\b.*\b(?:o dau|link|tep|file)\b", value))


def preview_reference_score(query: str, reference: dict) -> float:
    source = ((reference.get('metadata') or {}).get('reviewed_source') or {})
    preview = source.get('table_preview') or {}
    if not preview:
        return 0.0
    caption = ' '.join(source.get('search_labels') or [preview.get('title') or ''])
    question, label = _form_tokens(query), _form_tokens(caption)
    return 2 * len(question & label) / max(1, len(question) + len(label))
