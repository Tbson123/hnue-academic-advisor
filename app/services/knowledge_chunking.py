"""Source-preserving Markdown chunks with explicit retrieval context.

Character offsets always address the immutable version Markdown. Budgets are
soft: a link, table row, sentence, or fenced block is never cut to fit them.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import urlsplit

CHUNKER_VERSION = "markdown-semantic-v1"


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str = "paragraph"


@dataclass(frozen=True)
class Section:
    start: int
    end: int
    headings: tuple[str, ...]
    page: int | None


def source_links(text: str, *, offset: int = 0) -> list[dict]:
    """Extract HTTP destinations and labels without inventing a link's purpose."""
    links, covered = [], []
    # Scan balanced destinations, including URLs containing parentheses.
    for match in re.finditer(r"(?<!!)\[([^\]\n]+)\]\(", text):
        start = match.end()
        cursor, depth = start, 1
        while cursor < len(text) and depth:
            if text[cursor] == "(" and (cursor == 0 or text[cursor - 1] != "\\"):
                depth += 1
            elif text[cursor] == ")" and (cursor == 0 or text[cursor - 1] != "\\"):
                depth -= 1
            cursor += 1
        if depth:
            continue
        destination = text[start:cursor - 1].strip()
        if destination.startswith("<") and ">" in destination:
            url = destination[1:destination.index(">")]
        else:
            url = destination.split(None, 1)[0] if destination else ""
        if not _http_url(url):
            continue
        covered.append((match.start(), cursor))
        links.append(_link_record(text, match.start(), cursor, url, match.group(1), offset))
    for match in re.finditer(r"https?://[^\s<>\[\]*]+", text):
        if any(start <= match.start() < end for start, end in covered):
            continue
        url = match.group(0).rstrip(".,;:!?\"'")
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1]
        if _http_url(url):
            links.append(_link_record(text, match.start(), match.start() + len(url), url, None, offset))
    return sorted(links, key=lambda link: link["start"])


def _http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                and not parsed.username and not parsed.password and parsed.port in {None, 80, 443})
    except ValueError:
        return False


def _link_record(text: str, start: int, end: int, url: str, label: str | None, offset: int) -> dict:
    context_start = text.rfind("\n\n", 0, start) + 2 if "\n\n" in text[:start] else 0
    context_end = text.find("\n\n", end)
    if context_end < 0:
        context_end = len(text)
    return {"url": url, "label": label, "start": start + offset, "end": end + offset,
            "quote": text[start:end], "context": text[context_start:context_end],
            "context_start": context_start + offset, "context_end": context_end + offset}


def sections(markdown: str) -> list[Section]:
    """Track real headings and PDF page markers, ignoring headings inside fences."""
    result, stack = [], []
    position, start, page, fence = 0, 0, None, None
    for line in markdown.splitlines(keepends=True):
        stripped = line.strip()
        marker = re.match(r"^(`{3,}|~{3,})", stripped)
        if marker:
            if fence is None:
                fence = marker.group(1)
            elif marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                fence = None
            position += len(line)
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped) if fence is None else None
        legal = re.match(r"^(Chương\s+[IVXLCDM\d]+\b.*|Điều\s+\d+\s*[.:].*|Mục\s+[IVXLCDM\d]+\s*[.:].*)$", stripped, re.I) if fence is None else None
        bold = re.match(r"^\*{2,3}((?:[IVXLCDM]+|\d+)\s*[.)].{1,140}?)\*{2,3}$", stripped) if fence is None else None
        if heading or legal or bold:
            if position > start:
                result.append(Section(start, position, tuple(value for _, value in stack), page))
            if heading:
                level, title = len(heading.group(1)), heading.group(2)
            elif legal:
                title = legal.group(1)
                level = 2 if title.lower().startswith("chương") else 3 if title.lower().startswith("mục") else 4
            else:
                level, title = 3, bold.group(1)
            page_match = re.fullmatch(r"Trang\s+(\d+)", title, re.I)
            if page_match:
                page = int(page_match.group(1))
            stack = [(old_level, value) for old_level, value in stack if old_level < level]
            stack.append((level, title))
            start = position
        position += len(line)
    if position > start:
        result.append(Section(start, position, tuple(value for _, value in stack), page))
    return result


def blocks(markdown: str, start: int, end: int) -> list[Span]:
    """Paragraphs, whole table rows, and whole code blocks, with exact offsets."""
    result, position, pending, fence = [], start, start, None
    for line in markdown[start:end].splitlines(keepends=True):
        stripped = line.strip()
        marker = re.match(r"^(`{3,}|~{3,})", stripped)
        if marker:
            if fence is None:
                if position > pending and markdown[pending:position].strip():
                    result.append(Span(pending, position))
                pending, fence = position, marker.group(1)
            elif marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                result.append(Span(pending, position + len(line), "code"))
                pending, fence = position + len(line), None
        elif fence is None:
            # Blank lines belong to the next block, preserving source coverage.
            if not stripped and position > pending and markdown[pending:position].strip():
                result.append(Span(pending, position))
                pending = position
            elif stripped.startswith("|") or re.match(r"^(?:[-+*]\s+|\d+[.)]\s+)", stripped):
                if position > pending and markdown[pending:position].strip():
                    result.append(Span(pending, position))
                    pending = position
                if stripped.startswith("|"):
                    result.append(Span(pending, position + len(line), "table_row"))
                    pending = position + len(line)
        position += len(line)
    if pending < end:
        result.append(Span(pending, end, "code" if fence else "paragraph"))
    return [span for span in result if markdown[span.start:span.end].strip()]


def atoms(markdown: str, block: Span, target: int) -> list[Span]:
    """Split long paragraphs at complete sentences; never inside a link."""
    if block.kind != "paragraph" or block.end - block.start <= target:
        return [block]
    text = markdown[block.start:block.end]
    protected = [(link["start"], link["end"]) for link in source_links(text, offset=block.start)]
    cuts = [block.start]
    for match in re.finditer(r"[.!?](?:[\"'’”*]+)?\s+(?=\S)", text):
        cut = block.start + match.end()
        if not any(left < cut < right for left, right in protected):
            cuts.append(cut)
    cuts.append(block.end)
    return [Span(left, right, block.kind) for left, right in zip(cuts, cuts[1:]) if right > left]


def pack(spans: list[Span], target: int, overlap: int = 0) -> list[Span]:
    """Budgets select complete atoms. Oversized atoms remain intact."""
    result, index = [], 0
    while index < len(spans):
        stop = index + 1
        while stop < len(spans) and spans[stop].end - spans[index].start <= target:
            stop += 1
        kinds = {span.kind for span in spans[index:stop]}
        result.append(Span(spans[index].start, spans[stop - 1].end,
                           next(iter(kinds)) if len(kinds) == 1 else "mixed"))
        next_index = stop
        if overlap and stop < len(spans):
            while next_index > index + 1 and spans[stop - 1].end - spans[next_index - 1].start <= overlap:
                next_index -= 1
        index = next_index
    return result


def semantic_chunks(markdown: str, title: str, *, child_chars: int = 800,
                    overlap: int = 100, parent_chars: int = 2400) -> list[dict]:
    if child_chars < 200 or not 0 <= overlap < child_chars or parent_chars < child_chars:
        raise ValueError("Kích thước child/overlap/parent không hợp lệ")
    result = []
    for section in sections(markdown):
        units = [atom for block in blocks(markdown, section.start, section.end)
                 for atom in atoms(markdown, block, child_chars)]
        # A standalone URL paragraph follows its explanatory paragraph. Keep
        # this pair together even when it crosses the nominal child budget.
        linked = []
        for unit in units:
            text = markdown[unit.start:unit.end].strip()
            links = source_links(text)
            link_only = bool(links) and all(not text[:link["start"]].strip() and not text[link["end"]:].strip() for link in links)
            if link_only and linked and linked[-1].kind == "paragraph":
                previous = linked.pop()
                linked.append(Span(previous.start, unit.end, "paragraph"))
            else:
                linked.append(unit)
        headers = []
        for i, unit in enumerate(units[:-1]):
            if unit.kind == "table_row" and re.match(r"^\s*\|[\s:|\-]+\|\s*$", markdown[units[i + 1].start:units[i + 1].end]):
                table_stop = i + 2
                while table_stop < len(units) and units[table_stop].kind == "table_row":
                    table_stop += 1
                headers.append((unit.start, units[i + 1].end, units[table_stop - 1].end))
        for parent in pack(linked, parent_chars):
            # Include leading/trailing whitespace at section edges for lossless
            # coverage; excerpt is still an exact source slice.
            parent_start = section.start if parent.start == linked[0].start else parent.start
            parent_end = section.end if parent.end == linked[-1].end else parent.end
            parent_span = Span(parent_start, parent_end, parent.kind)
            parent_units = [unit for unit in linked if parent.start <= unit.start and unit.end <= parent.end]
            children = pack(parent_units, child_chars, overlap)
            def record(span):
                body = markdown[span.start:span.end]
                context = list(dict.fromkeys((title, *section.headings)))
                table_headers = [markdown[left:right] for left, right, table_end in headers
                                 if right <= span.start < table_end]
                retrieval_text = "\n".join(context) + "\n\n" + "\n".join(table_headers) + body
                return {"start": span.start, "end": span.end, "text": body,
                        "heading_path": list(section.headings), "section": section.headings[-1] if section.headings else None,
                        "page_start": section.page, "page_end": section.page, "content_kind": span.kind,
                        "links": source_links(body, offset=span.start), "retrieval_text": retrieval_text,
                        "table_headers": table_headers}
            result.append({"parent": record(parent_span), "children": [record(child) for child in children]})
    return result
