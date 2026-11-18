"""Conservative small-to-big context over checksum-bound HTML list lead-ins."""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
import re


class _ArticleMarkdown(HTMLParser):
    # Preserve the archived importer's block/anchor boundaries for line refs.
    def __init__(self):
        super().__init__()
        self.parts = []
        self.anchor = None

    def handle_starttag(self, tag, attrs):
        if tag in {'p', 'li', 'br', 'h1', 'h2', 'h3'}:
            self.parts.append('\n\n')
        if tag == 'a':
            self.anchor = (len(self.parts), dict(attrs).get('href', ''))

    def handle_endtag(self, tag):
        if tag == 'a' and self.anchor:
            index, url = self.anchor
            label = ''.join(self.parts[index:])
            self.parts[index:] = ['[' + label + '](' + url + ')' if url.startswith(('https://', 'http://')) else label]
            self.anchor = None

    def handle_data(self, text):
        self.parts.append(text)


def source_list_children(parent: dict, nodes: list[dict], archive: bytes) -> list[dict]:
    """Return all direct children, or none if any provenance/structure is unclear.

    This validates source structure, never policy validity or review approval.
    ``nodes`` must be re-read active PARENTs of the selected document version.
    PDF/OCR, tables, footnotes and general section bodies are left unchanged.
    """
    meta = parent.get('reviewed_source') or {}
    try:
        source_sha = meta['source_sha256']
        if source_sha != parent['source_checksum'] or hashlib.sha256(archive).hexdigest() != source_sha:
            return []
        article = json.loads(archive)
        parser = _ArticleMarkdown(); parser.feed(article['NoiDung'])
        text = re.sub(r'\n\s*\n+', '\n\n', ''.join(parser.parts).replace('\xa0', ' ')).strip()
        unit = meta['source_unit_id']
        lines = {f'{unit}:html-{i}':s.strip() for i,s in enumerate(text.splitlines()) if s.strip()}
        order = {ref:i for i,ref in enumerate(lines)}
        if meta['heading_path'][0] != article['TieuDe']:
            return []
        own = meta['own_line_refs']
        if len(own) != 1 or not re.match(r'^\d+\.\s+.+:\s*$', lines[own[0]]):
            return []
        if meta['heading_path'][-1] != 'Khoản ' + lines[own[0]].split('.', 1)[0]:
            return []
        by_node = {n['reviewed_source']['node_id']:n for n in nodes}
        if len(by_node) != len(nodes) or by_node.get(meta['node_id'], {}).get('chunk_id') != parent['chunk_id']:
            return []
        ancestors = []
        current = meta
        seen = {meta['node_id']}
        while current.get('parent_node_id'):
            current = by_node[current['parent_node_id']]['reviewed_source']
            if (current['source_sha256'] != source_sha or current['source_unit_id'] != unit
                    or current['node_id'] in seen):
                return []
            seen.add(current['node_id'])
            ancestors = current['own_line_refs'] + ancestors
        context = meta['context_line_refs']
        if any(ref not in ancestors or order[ref] >= order[own[0]] for ref in context):
            return []
        children = [n for n in nodes if n['reviewed_source'].get('parent_node_id') == meta['node_id']]
        if not children:
            return []
        children.sort(key=lambda n:order[n['reviewed_source']['own_line_refs'][0]])
        for node in [parent, *children]:
            m = node['reviewed_source']
            if (node['version_id'] != parent['version_id'] or m['source_sha256'] != source_sha
                    or m['source_unit_id'] != unit or m.get('footnotes') or m.get('table_preview')):
                return []
            if node is not parent and (m['context_line_refs'] != context + own
                    or m['heading_path'][:-1] != meta['heading_path']
                    or not re.match(r'^[a-zđ][.)]\s+\S', lines[m['own_line_refs'][0]])
                    or m['heading_path'][-1] != 'Điểm ' + lines[m['own_line_refs'][0]][0]):
                return []
            refs = m['context_line_refs'] + m['own_line_refs']
            expected = ' > '.join(m['heading_path']) + '\n' + '\n'.join(lines[r] for r in refs)
            if m.get('warnings'):
                expected += '\nGiới hạn nguồn: ' + '\n'.join(m['warnings'])
            if ' '.join(node['excerpt'].split()) != ' '.join(expected.split()):
                return []
        child_refs = [ref for child in children for ref in child['reviewed_source']['own_line_refs']]
        end = order[child_refs[-1]] + 1
        if child_refs != list(lines)[order[own[0]]+1:end]:
            return []
        # A following continuation/point means the claimed family is incomplete.
        # Only a new numbered peer or end-of-source closes this small list.
        if end < len(lines) and not re.match(r'^\d+\.\s+\S', list(lines.values())[end]):
            return []
        return children
    except (KeyError, TypeError, ValueError, IndexError):
        return []


def source_paragraph_roles(reference: dict, paragraphs: list[dict], archive: bytes) -> dict:
    """Label existing HTML paragraphs after checking literal source structure.

    This adds no text and does not certify applicability/current policy validity.
    Other document formats and unclear ancestry retain the original flat payload.
    """
    def norm(value):
        return ' '.join(value.split())

    try:
        meta = reference['metadata']
        source = meta['reviewed_source']
        if (meta['kind'] != 'ARTICLE' or source.get('table_preview')
                or source.get('footnotes') or source.get('warnings')
                or source['source_sha256'] != meta['source_checksum']
                or hashlib.sha256(archive).hexdigest() != meta['source_checksum']):
            return {}
        article = json.loads(archive)
        path = source['heading_path']
        if (len(path) < 3 or path[0] != article['TieuDe']
                or reference['section'] != ' > '.join(path)
                or paragraphs[0]['text'] != reference['section']):
            return {}
        parser = _ArticleMarkdown()
        parser.feed(article['NoiDung'])
        text = re.sub(r'\n\s*\n+', '\n\n', ''.join(parser.parts).replace('\xa0', ' ')).strip()
        lines = {f"{source['source_unit_id']}:html-{i}": line.strip()
                 for i, line in enumerate(text.splitlines()) if line.strip()}
        order = {key: i for i, key in enumerate(lines)}
        context, own = source['context_line_refs'], source['own_line_refs']
        refs = context + own
        if (not context or not own or len(set(refs)) != len(refs)
                or any([order[key] for key in group] != sorted(order[key] for key in group)
                       for group in (context, own))):
            return {}
        # Check the selected point and its immediately preceding numbered heading.
        point = re.match(r'^([a-zđ])[.)]\s+\S', lines[own[0]])
        if not point or path[-1] != 'Điểm ' + point[1]:
            return {}
        lead = [(key, re.match(r'^(\d+)\.\s+\S', line)) for key, line in lines.items()
                if order[key] < order[own[0]]]
        lead = [(key, match) for key, match in lead if match]
        if (not lead or path[-2] != 'Khoản ' + lead[-1][1][1]
                or context[0] != lead[-1][0]
                or any(order[key] < order[lead[-1][0]] for key in context)):
            return {}
        next_sections = [order[key] for key, line in lines.items()
                         if order[key] > order[own[0]] and re.match(r'^\d+\.\s+\S', line)]
        if next_sections and any(order[key] >= min(next_sections) for key in context):
            return {}
        if own != list(lines)[order[own[0]]:order[own[-1]]+1]:
            return {}
        end = order[own[-1]] + 1
        if end < len(lines) and not re.match(r'^(?:[a-zđ][.)]|\d+\.)\s+\S', list(lines.values())[end]):
            return {}
        roles = {'context_paragraph_ids': [], 'content_paragraph_ids': [], 'mixed_paragraph_ids': []}
        cursor = 0
        for paragraph in paragraphs[1:]:
            target, selected, value = norm(paragraph['text']), [], ''
            while len(value) < len(target) and cursor < len(refs):
                key = refs[cursor]
                selected.append(key)
                value = norm(value + ' ' + lines[key])
                cursor += 1
            if value != target:
                return {}
            group = ('context_paragraph_ids' if all(key in context for key in selected)
                     else 'content_paragraph_ids' if all(key in own for key in selected)
                     else 'mixed_paragraph_ids')
            roles[group].append(paragraph['id'])
        return dict(roles, parent_heading=lines[lead[-1][0]], parent_line_ref=lead[-1][0]) if cursor == len(refs) else {}
    except (KeyError, TypeError, ValueError, IndexError):
        return {}
