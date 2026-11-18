"""Compact presentation of stored sources, without certifying current policy.

The full source stays in tool evidence. Navigation is selected from exact source
spans; shortened presentation must never turn a withdrawn link into advice.
"""
from __future__ import annotations

from datetime import date
import html
import re
import unicodedata
from urllib.parse import urlsplit

from app.services.knowledge_chunking import source_links
from app.services.knowledge_navigation import (is_navigation_query, navigation_link_candidates,
    attachment_reference_score, is_procedure_query, trusted_source_reference)

_CONTENT_BUDGET = 670
_LONG_SOURCE = (
    "Nội dung nguồn quá dài để trích gọn mà giữ đủ ngữ cảnh; "
    "hãy nêu rõ mục cần tìm hoặc mở bài gốc."
)


def _safe_url(value: object) -> bool:
    if not isinstance(value, str) or len(value) > 2000:
        return False
    try:
        parsed = urlsplit(value)
        return (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                and not parsed.username and not parsed.password
                and parsed.port in {None, 80, 443}
                and not any(character.isspace() for character in value))
    except ValueError:
        return False


def _plain(value: str, *, omit_urls: set[str] | None = None) -> str:
    """Remove source formatting, retaining complete words and qualifiers."""
    omit_urls = omit_urls or set()
    for link in reversed(source_links(value)):
        label = link.get("label") or link["url"]
        if link["url"] in omit_urls and label.strip("*` ") == link["url"]:
            label = ""
        value = value[:link["start"]] + label + value[link["end"]:]
    # Keep labels of unsafe destinations as text rather than exposing raw link
    # syntax or accidentally turning those destinations into recommendations.
    value = re.sub(r"!?\[([^\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)", r"\1", value)
    value = re.sub(r"(?m)^\s*(?:#{1,6}\s+|>\s*|[-+*]\s+)", "", value)
    value = re.sub(r"(?m)^\s*(?:`{3,}|~{3,}).*$", "", value)
    value = re.sub(r"<https?://[^>]+>", lambda match: match.group()[1:-1], value)
    value = re.sub(r"</?[A-Za-z][^>]*>", "", value)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = re.sub(r"(?<!\w)([*_])([^\n]+?)\1(?!\w)", r"\2", value)
    return " ".join(html.unescape(value).split())


def _normalized(value: str) -> str:
    return "".join(character for character in unicodedata.normalize("NFD", value.casefold())
                   if unicodedata.category(character) != "Mn").replace("đ", "d")


def _validated_links(reference: dict, query: str, excerpt: str) -> list[dict]:
    # Recompute purpose/negation as well as spans: caller labels and relevance
    # are not evidence, even if the URL itself appears somewhere in the source.
    candidates = navigation_link_candidates(
        query, excerpt, title=str(reference.get("title") or ""),
        source_url=str(reference.get("source_url") or ""),
    )
    supplied = reference.get("navigation_links", candidates)
    if not isinstance(supplied, list):
        return []
    result, seen = [], set()
    fields = ("url", "quote", "start", "end", "context", "context_start", "context_end")
    parsed = source_links(excerpt)
    for candidate in candidates:
        if not any(isinstance(item, dict) and all(item.get(key) == candidate.get(key) for key in fields)
                   for item in supplied):
            continue
        url = candidate.get("url")
        if url in seen or not _safe_url(url):
            continue
        if not any(all(link.get(key) == candidate.get(key) for key in ("url", "quote", "start", "end"))
                   for link in parsed):
            continue
        start, end = candidate.get("context_start"), candidate.get("context_end")
        if (not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start <= candidate["start"] < candidate["end"] <= end <= len(excerpt)
                or excerpt[start:end] != candidate.get("context")):
            continue
        seen.add(url)
        result.append(candidate)
    return result


def _safe_snippet(excerpt: str, query: str, *, preserve_context: bool = False) -> str:
    paragraphs = []
    excerpt = re.sub(r"(?m)^\s*(?:#{1,6}\s+.*|Nguồn:.*|Ngày cập nhật nguồn:.*)$", "", excerpt)
    for paragraph in re.split(r"\n\s*\n", excerpt):
        stripped = paragraph.strip()
        if (not stripped or stripped.startswith(("|", "```", "~~~"))
                or " — originals/" in stripped):
            continue
        rendered = _plain(stripped)
        if rendered:
            paragraphs.append(rendered)
    if not paragraphs:
        return "Nguồn đã lưu chưa có đoạn nội dung phù hợp để trình bày gọn."
    complete = " ".join(paragraphs)
    if preserve_context:
        # Match the existing document-context limit; do not choose a sibling
        # paragraph and silently drop the retrieved point or its conditions.
        return complete if len(complete) <= 6000 else _LONG_SOURCE
    if len(complete) <= _CONTENT_BUDGET:
        return complete
    # Include adjacent condition paragraphs rather than isolating a permissive
    # sentence from an exception. An oversized paragraph is never character-cut.
    terms = {term for term in re.findall(r"\w+", _normalized(query)) if len(term) > 2}
    index = max(range(len(paragraphs)),
                key=lambda i: len(terms & set(re.findall(r"\w+", _normalized(paragraphs[i])))))
    left, right = index, index + 1
    qualifier = r"^(?:chi\b|tru\b|ngoai\b|khong\b|dieu kien\b|luu y\b|neu\b|tuy\b|rieng\b|ap dung\b)"
    if re.match(qualifier, _normalized(paragraphs[index])) and index:
        left -= 1
    while right < len(paragraphs) and re.match(qualifier, _normalized(paragraphs[right])):
        right += 1
    snippet = " ".join(paragraphs[left:right])
    return snippet if len(snippet) <= _CONTENT_BUDGET else _LONG_SOURCE


def _procedure_snippet(excerpt: str) -> str:
    paragraphs = [_plain(item.strip()) for item in re.split(r"\n\s*\n", excerpt) if item.strip()]
    start = next((index for index, item in enumerate(paragraphs)
                  if re.match(r"^quy trình tiếp nhận", item.casefold())), None)
    if start is None:
        return ""
    selected = []
    for item in paragraphs[start + 1:]:
        if not re.match(r"^bước\s+\d+", item.casefold()):
            if selected:
                break
            continue
        candidate = " ".join([*selected, item])
        if len(candidate) > 430:
            break
        selected.append(item)
    return " ".join(selected)


def source_sections(references: list[dict]) -> list[dict]:
    """List source dates and concrete warnings once, without inferring validity."""
    sources, urls = {}, []
    for reference in references:
        metadata = reference.get("metadata") or {}
        url = reference.get("source_url")
        title = _plain(str(reference.get("title") or "Nguồn đã lưu"))[:300]
        entry = sources.setdefault(url or title, {"title": title, "dates": [], "warnings": []})
        for label, value in (
            ("Ban hành", metadata.get("issued_on")),
            ("Hiệu lực từ", metadata.get("effective_from")),
            ("Hiệu lực đến", metadata.get("effective_to")),
            ("Cập nhật", reference.get("published_at") or metadata.get("published_at")),
        ):
            try:
                text = f"{label}: {date.fromisoformat(str(value)[:10]).strftime('%d/%m/%Y')}"
            except ValueError:
                continue
            if text not in entry["dates"]:
                entry["dates"].append(text)
        for warning in (metadata.get("reviewed_source") or {}).get("warnings") or []:
            text = _plain(str(warning))
            if text and text not in entry["warnings"]:
                entry["warnings"].append(text)
        for target in [url, *metadata.get("origin_article_urls", [])]:
            if _safe_url(target) and target not in urls:
                urls.append(target)
    if not sources:
        return []
    lines = []
    for entry in sources.values():
        lines.append(" · ".join([entry["title"], *entry["dates"]]))
        lines.extend(entry["warnings"])
    return [{"title": "Nguồn tài liệu", "content": "\n".join(lines), "items": urls}]


def compact_reference_sections(reference: dict, query: str = "") -> list[dict]:
    """Return at most two plain-text sections backed by one stored reference."""
    excerpt = reference.get("excerpt")
    if not isinstance(excerpt, str) or not excerpt.strip():
        return []
    title = _plain(str(reference.get("title") or "Nguồn đã lưu"))
    if len(title) > 300:
        title = "Nguồn đã lưu"
    selection = (reference.get('metadata') or {}).get('retrieval_selection') or {}
    if (selection.get('strategy') == 'ranked-form-candidate'
            and selection.get('image_review_status') != 'SUPPORTED'):
        return []
    intent = selection.get('search_intent')
    if intent == 'CONTENT':
        if not trusted_source_reference(reference):
            return []
        return [{"title": title, "content": "Trích đoạn từ nguồn đã lưu: " + _safe_snippet(excerpt, query, preserve_context=True),
                 "items": []}] + source_sections([reference])
    preview = ((reference.get("metadata") or {}).get("reviewed_source") or {}).get("table_preview")
    if preview and trusted_source_reference(reference):
        return [
            {"title": _plain(preview["title"]), "content": "Tài liệu được lưu kèm ảnh nguồn. Mở liên kết bên dưới để xem đầy đủ nội dung và bố cục.",
             "items": [reference["source_url"]]},
        ] + source_sections([reference])
    if (reference.get('metadata', {}).get('kind') == 'ATTACHMENT'
            and trusted_source_reference(reference)
            and attachment_reference_score(query, reference)):
        return [
            {"title": title, "content": "Mở tệp biểu mẫu gốc theo liên kết bên dưới để xem bố cục và tải về điền thông tin.",
             "items": [reference['source_url']]},
        ] + source_sections([reference])
    links = _validated_links(reference, query, excerpt)
    contexts, urls = [], []
    selected_urls = {link["url"] for link in links}
    for link in links:
        context = _plain(link["context"], omit_urls=selected_urls)
        if len(context) > _CONTENT_BUDGET - 60:
            context = _plain(str(link.get("label") or ""), omit_urls=selected_urls)
        candidate_contexts = contexts if context in contexts else [*contexts, context]
        if context and len(" ".join(candidate_contexts)) <= _CONTENT_BUDGET - 60:
            contexts = candidate_contexts
            urls.append(link["url"])
        if len(urls) == 2:
            break
    if urls:
        content = "Liên kết trong nguồn đã lưu: " + " ".join(contexts)
        if is_procedure_query(query):
            procedure = _procedure_snippet(excerpt)
            if procedure:
                content += " Quy trình trong nguồn: " + procedure
    elif is_navigation_query(query):
        content = "Chưa tìm thấy liên kết có chỉ dẫn phù hợp trong trích đoạn này. Bạn có thể mở bài gốc bên dưới để đối chiếu."
    else:
        content = "Trích đoạn từ nguồn đã lưu: " + _safe_snippet(excerpt, query)
    return [
        {"title": title, "content": content, "items": urls},
    ] + source_sections([reference])
