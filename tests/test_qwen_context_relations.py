"""Synthetic relation/binding contracts; these do not grade real Qwen semantics."""
from copy import deepcopy
import json

import pytest

from app.services import context_selection, local_router, qwen_context
from app.services.conversation_routing import BudgetedHistory, _text_urls
from app.services.router_plan import PROMPT, wire_schema
from tests.test_local_router import task, wire
from tests.test_qwen_context import (
    CURRENT, envelope, install_transport, many_pairs, pair, select, selection,
    token_file,
)
from tests.test_qwen_context_integration import install, native


RELATIONS = ("CONTINUE", "UPDATE_CONDITION", "ADD_REQUIREMENT", "REFER_RESULT", "RETRY_REQUEST")
CURRENT_URL = "https://example.org/current"
USER_URL = "https://example.org/old-user-url"


def relation_selection(*references, need_older_history=False):
    return {"references": [{"reference_id": reference_id, "relation": relation}
                           for reference_id, relation in references],
            "need_older_history": need_older_history}


def request_for(history=None, message=CURRENT):
    if history is None:
        history, _ = qwen_context.query_title_history(pair())
    return qwen_context.local_selection_input(message, history)


def bind(result, request=None, **kwargs):
    return qwen_context.bind_local_selection(result, request_for() if request is None else request,
                                             budget=kwargs.pop("budget", 16000),
                                             use_relations=True, **kwargs)


def rich_history():
    """A safe projection whose fields would lose order/items if compacted again."""
    titles = [{"title": f"Mẫu hiển thị {index}", "url": f"https://example.org/form-{index}"}
              for index in range(1, 13)]
    catalog = {"group": "FORMS", "query": "", "page": 2, "pages": 4,
               "items": [{"title": row["title"], "source_url": row["url"]} for row in titles]}
    return BudgetedHistory([
        {"role": "user", "sequence": 21,
         "content": f"Yêu cầu gốc: không lấy K73. Đã xem {USER_URL}"},
        {"role": "assistant", "sequence": 22, "content": {
            "section_titles": [row["title"] for row in titles], "catalog": catalog,
            "source_titles": titles, "source_urls": [row["url"] for row in titles]}},
        {"role": "user", "sequence": 23, "content": "Không chọn câu hỏi cũ này"},
    ])


def dereference(schema, node):
    while "$ref" in node:
        node = schema["$defs"][node["$ref"].rsplit("/", 1)[1]]
    return node


async def route_selected(monkeypatch, token_file, chosen, *, plan=None, message=CURRENT):
    seen = []
    expected_plan = wire(reply="Bạn đang nhắc tới yêu cầu trước.") if plan is None else plan

    def handler(request, data):
        assert request.url.host == "router.invalid"
        assert data["lora"] == [{"id": 0, "scale": 1.0}]
        seen.append({"completion": data, "messages": json.loads(data["prompt"])})
        return native(expected_plan)

    install(monkeypatch, handler)
    route, metrics = await local_router.route_local_conversation(
        "http://router.invalid", "synthetic-qwen-ft", message, chosen, 1,
        token_file, input_token_limit=8192, adapter_id=0, python_dispatch=True)
    assert len(seen) == 1
    return route, metrics, json.loads(seen[0]["messages"][1]["content"]), seen[0]


@pytest.mark.parametrize("relation", RELATIONS)
def test_each_relation_binds_existing_field_without_rewriting_its_value(relation):
    request = request_for()
    original = deepcopy(request)
    chosen, metrics = bind(relation_selection(("m1.text", relation)), request)
    field = next(row for row in request["history_fields"] if row["field_id"] == "m1.text")
    assert isinstance(chosen, qwen_context.SelectedHistory)
    assert isinstance(chosen, BudgetedHistory)
    assert chosen == [{"role": "user", "sequence": 1, "content": field["value"],
                      "original_text": next(f["value"] for f in request["history_fields"]
                                            if f["field_id"] == "m1.original_text")}]
    assert chosen.context_relations == [{"reference_id": "m1.text", "record_id": "m1",
        "sequence": 1, "field": "text", "relation": relation}]
    assert chosen.selected_sources == [] and chosen.unresolved_context is False
    assert metrics["field_references"][0]["sequence"] == 1
    assert request == original


@pytest.mark.parametrize("use_relations", [False, True])
def test_both_wires_bind_exact_sources_and_ordinary_rows_without_synthetic_memory(use_relations):
    request = request_for(rich_history())
    result = (relation_selection(("m21.text", "CONTINUE"), ("m22.s9", "REFER_RESULT"))
              if use_relations else selection(fields=["m21.text"], sources=["m22.s9"]))
    before = deepcopy(request)
    chosen, _ = qwen_context.bind_local_selection(result, request, budget=16000,
                                                 use_relations=use_relations)
    source = next(row for row in request["sources"] if row["source_id"] == "m22.s9")
    assert isinstance(chosen, qwen_context.SelectedHistory)
    assert [row["sequence"] for row in chosen] == [21, 22]
    assert chosen[0] == {"role": "user", "sequence": 21,
                         "content": before["history_fields"][0]["value"]}
    assert chosen[1]["content"]["source_urls"] == [source["url"]]
    assert chosen.selected_sources == [source]
    assert source["title"] == "Mẫu hiển thị 9" and source["display_index"] == 9
    assert source["role"] == "assistant" and source["sequence"] == 22
    assert "memory_kind" not in json.dumps(chosen)
    assert "CURRENT_TURN_SELECTED_CONTEXT" not in json.dumps(chosen)
    assert request == before
    chosen.selected_sources[0]["title"] = "Không được sửa snapshot"
    chosen[1]["content"]["source_urls"].append("https://example.org/local-mutation")
    assert request == before


def test_selected_catalog_and_titles_are_deep_copied_without_extra_fields_or_rows():
    history = rich_history()
    request = request_for(history)
    before = deepcopy(request)
    chosen, _ = bind(relation_selection(("m22.catalog", "REFER_RESULT"),
                                        ("m22.section_titles", "REFER_RESULT")), request)
    assert chosen == [{"role": "assistant", "sequence": 22, "content": {
        "catalog": history[1]["content"]["catalog"],
        "section_titles": history[1]["content"]["section_titles"]}}]
    assert len(chosen[0]["content"]["catalog"]["items"]) == 12
    assert chosen.selected_sources == []
    chosen[0]["content"]["catalog"]["items"][0]["title"] = "Sửa cục bộ"
    assert request == before
    assert history[1]["content"]["catalog"]["items"][0]["title"] == "Mẫu hiển thị 1"


@pytest.mark.parametrize("use_relations", [False, True])
@pytest.mark.parametrize("source_ids", [["m41.s2"], ["m41.s1", "m41.s3"]])
def test_source_only_old_user_record_retains_role_sequence_and_only_chosen_urls(use_relations, source_ids):
    urls = [f"https://example.org/user-{index}" for index in range(1, 4)]
    request = request_for(BudgetedHistory([{"role": "user", "sequence": 41,
        "content": "UNSELECTED_PRIVATE_PROSE " + " ".join(urls)}]))
    result = (relation_selection(*[(key, "REFER_RESULT") for key in source_ids])
              if use_relations else selection(fields=[], sources=source_ids))
    chosen, _ = qwen_context.bind_local_selection(result, request, budget=16000,
                                                 use_relations=use_relations)
    expected = [source["url"] for source in request["sources"] if source["source_id"] in source_ids]
    assert len(chosen) == 1 and chosen[0]["role"] == "user" and chosen[0]["sequence"] == 41
    assert _text_urls(chosen[0]["content"]) == expected
    assert [row["url"] for row in chosen.selected_sources] == expected
    assert all(row["role"] == "user" and row["sequence"] == 41 for row in chosen.selected_sources)
    assert "UNSELECTED_PRIVATE_PROSE" not in json.dumps(chosen)


@pytest.mark.parametrize("bad", [
    relation_selection(("m999.text", "CONTINUE")),
    relation_selection(("m2.s999", "REFER_RESULT")),
    relation_selection(("m1.text", "CONTINUE"), ("m1.text", "CONTINUE")),
    relation_selection(("m1.text", "CONTINUE"), ("m1.text", "UPDATE_CONDITION")),
    relation_selection(("m2.s1", "REFER_RESULT"), ("m2.s1", "REFER_RESULT")),
    relation_selection(("m1.text", "ANSWER")),
    relation_selection(("m1.text", "continue")),
    relation_selection((1, "CONTINUE")),
    relation_selection(("m1.text", None)),
    {"references": "m1.text", "need_older_history": False},
    {"references": ["m1.text"], "need_older_history": False},
    {"references": [{"reference_id": "m1.text"}], "need_older_history": False},
    {"references": [{"reference_id": "m1.text", "relation": "CONTINUE", "query": "invented"}],
     "need_older_history": False},
    {"references": [], "need_older_history": False, "current_quote": CURRENT},
    {"references": [], "need_older_history": False, "query": "Câu hỏi model viết lại"},
    {"references": [], "need_older_history": False, "explanation": "Lý do tự viết"},
    {"references": [], "need_older_history": False, "source_ids": []},
    {"references": []},
    selection(),
])
def test_relation_binding_rejects_unknown_duplicate_wrong_enum_or_generated_text(bad):
    with pytest.raises(ValueError):
        bind(bad)


@pytest.mark.parametrize("flag", [0, 1, "true", "false", None, [], {}])
def test_relation_older_history_flag_is_a_strict_boolean(flag):
    with pytest.raises(ValueError):
        bind(relation_selection(need_older_history=flag))


@pytest.mark.parametrize("relation", ["CONTINUE", "UPDATE_CONDITION", "ADD_REQUIREMENT", "RETRY_REQUEST"])
def test_source_references_require_result_relation(relation):
    with pytest.raises(ValueError):
        bind(relation_selection(("m2.s1", relation)))


def test_relation_wire_allows_exactly_24_existing_unique_references():
    history = BudgetedHistory([{"role": "user", "sequence": index,
                                "content": f"Câu cũ số {index}"} for index in range(1, 18)])
    history.append({"role": "assistant", "sequence": 18, "content": {
        "source_urls": [f"https://example.org/source-{index}" for index in range(1, 9)]}})
    request = request_for(history)
    references = [(f"m{index}.text", "CONTINUE") for index in range(1, 17)]
    references.extend((f"m18.s{index}", "REFER_RESULT") for index in range(1, 9))
    chosen, _ = bind(relation_selection(*references), request, budget=20000)
    assert len(chosen) == 17 and len(chosen.context_relations) == 24
    assert len(chosen.selected_sources) == 8
    with pytest.raises(ValueError):
        bind(relation_selection(*references, ("m17.text", "CONTINUE")), request, budget=20000)


def test_relation_metadata_counts_toward_selected_context_budget():
    with pytest.raises(ValueError, match="SELECTED_CONTEXT_TOO_LARGE"):
        bind(relation_selection(("m1.text", "UPDATE_CONDITION")), budget=1)


def test_relation_diagnostics_contain_bound_ids_and_hashes_without_private_text_or_urls():
    secret = "PRIVATE_SYNTHETIC_QUESTION"
    private_url = "https://example.org/private-reference"
    records = pair(original=secret, queries=None, url=private_url)
    records[1]["content"]["profile"] = {"secret": "PROFILE_SECRET"}
    before = deepcopy(records)
    history, _ = qwen_context.query_title_history(records)
    request = request_for(history)
    chosen, metrics = bind(relation_selection(("m1.text", "RETRY_REQUEST"),
                                              ("m2.s1", "REFER_RESULT")), request)
    diagnostics = json.dumps(metrics, ensure_ascii=False)
    for hidden in (secret, private_url, "PROFILE_SECRET", "NARRATIVE_MUST_NOT_REACH_SELECTOR",
                   "CITATION_EXCERPT_SECRET", "TOOL_SECRET", "CREDENTIAL_SECRET"):
        assert hidden not in diagnostics
    assert "PROFILE_SECRET" not in json.dumps(request)
    assert "m1.text" in diagnostics and "m2.s1" in diagnostics
    assert chosen[0]["content"] == secret and records == before


@pytest.mark.asyncio
async def test_relation_selector_schema_is_bounded_to_supplied_ids_and_no_foreign_model(monkeypatch, token_file):
    def forbidden(*args, **kwargs):
        pytest.fail("Relation selection must not construct a foreign-model fallback")
    monkeypatch.setattr(context_selection, "context_selector", forbidden)
    calls, requests = install_transport(monkeypatch, responses=[envelope(
        relation_selection(("m1.text", "UPDATE_CONDITION")))])
    literal = "  Còn khóa K74, thêm hạn nộp?\nGiữ nguyên câu này.  "
    result = await select(token_file, message=literal, use_relations=True)
    assert requests[0]["current_message"] == literal
    completion = calls[-1][1]
    schema = completion["json_schema"]
    assert set(schema["properties"]) == {"references", "need_older_history"}
    assert set(schema["required"]) == {"references", "need_older_history"}
    assert schema["additionalProperties"] is False
    references = schema["properties"]["references"]
    assert references["maxItems"] == 24
    reference = dereference(schema, references["items"])
    variants = reference.get('anyOf', [reference])
    for variant in variants:
        assert set(variant["properties"]) == {"reference_id", "relation"}
        assert set(variant["required"]) == {"reference_id", "relation"}
        assert variant["additionalProperties"] is False
    available_ids = {row["field_id"] for row in requests[0]["history_fields"]}
    available_ids.update(row["source_id"] for row in requests[0]["sources"])
    assert {key for variant in variants for key in variant['properties']['reference_id']['enum']} == available_ids
    assert set(variants[0]['properties']['relation']['enum']) == set(RELATIONS)
    assert variants[1]['properties']['relation']['enum'] == ['REFER_RESULT']
    assert completion["lora"] == [{"id": 0, "scale": 0.0}]
    assert completion["cache_prompt"] is False
    assert [path for path, _ in calls] == ["/apply-template", "/tokenize", "/completion"]
    assert result.history.context_relations[0]["relation"] == "UPDATE_CONDITION"


@pytest.mark.asyncio
async def test_ids_only_selector_remains_default_and_returns_selected_history(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch, responses=[envelope(selection())])
    result = await select(token_file)
    assert isinstance(result.history, qwen_context.SelectedHistory)
    assert result.history.context_relations is None
    assert set(calls[-1][1]["json_schema"]["properties"]) == {
        "field_ids", "source_ids", "need_older_history"}


@pytest.mark.asyncio
async def test_unresolved_relation_retries_once_then_keeps_unresolved_flag(monkeypatch, token_file):
    unresolved = envelope(relation_selection(need_older_history=True))
    calls, requests = install_transport(monkeypatch, responses=[unresolved, unresolved])
    result = await select(token_file, messages=many_pairs(20), use_relations=True)
    assert [attempt["window"] for attempt in result.metrics["attempts"]] == [8, 16]
    assert [path for path, _ in calls].count("/completion") == 2
    assert {row["sequence"] for row in requests[0]["history_fields"]} == set(range(25, 41))
    assert {row["sequence"] for row in requests[1]["history_fields"]} == set(range(9, 41))
    assert result.history == [] and result.history.context_relations == []
    assert result.history.unresolved_context is True


@pytest.mark.asyncio
@pytest.mark.parametrize("use_relations", [False, True])
async def test_ft_preserves_exact_rows_and_only_explicit_source_selection(monkeypatch, token_file, use_relations):
    current = f"Tóm tắt mẫu thứ chín, tìm thêm thủ tục học bổng. Nguồn mới: {CURRENT_URL}"
    request = request_for(rich_history(), current)
    result = (relation_selection(("m21.text", "CONTINUE"), ("m22.catalog", "REFER_RESULT"),
                                ("m22.section_titles", "REFER_RESULT"), ("m22.s9", "REFER_RESULT"))
              if use_relations else selection(fields=["m21.text", "m22.catalog", "m22.section_titles"],
                                             sources=["m22.s9"]))
    chosen, _ = qwen_context.bind_local_selection(result, request, budget=16000,
                                                 use_relations=use_relations)
    original_rows = deepcopy(list(chosen))
    original_sources = deepcopy(chosen.selected_sources)
    original_relations = deepcopy(chosen.context_relations)
    schema_before = deepcopy(wire_schema())
    prompt_before = local_router.system_prompt()

    def no_compaction(*args, **kwargs):
        pytest.fail("A SelectedHistory must reach the FT router without lossy compaction")
    monkeypatch.setattr(local_router, "compact_context", no_compaction)
    plan = wire([task("CONTENT", "Tóm tắt toàn bộ mẫu thứ chín", "selected",
                      selected_source_indexes=[2], scope="WHOLE_DOCUMENT"),
                 task("CONTENT", "Tìm thủ tục học bổng", "independent")])
    _, metrics, payload, seen = await route_selected(monkeypatch, token_file, chosen,
                                                    plan=plan, message=current)
    assert payload["message"] == current and payload["history"] == original_rows
    assert len(payload["history"][1]["content"]["catalog"]["items"]) == 12
    assert len(payload["history"][1]["content"]["section_titles"]) == 12
    assert payload["available_sources"] == [{"index": 1, "url": CURRENT_URL},
        {"index": 2, "url": "https://example.org/form-9"}]
    if use_relations:
        expected = deepcopy(original_relations)
        expected[-1]["source_index"] = 2
        assert payload["context_relations"] == expected
        assert expected[-1]["display_index"] == 9
        assert payload["unresolved_context"] is False
    else:
        assert "context_relations" not in payload
    assert seen["messages"][0] == {"role": "system", "content": prompt_before}
    assert prompt_before == PROMPT + "\n\nOutput JSON schema:\n" + json.dumps(schema_before, ensure_ascii=False)
    assert seen["completion"]["json_schema"] == schema_before
    assert wire_schema() == schema_before
    assert list(chosen) == original_rows and chosen.selected_sources == original_sources
    assert chosen.context_relations == original_relations
    steps = metrics["_execution_plan"]["steps"]
    assert steps[0]["arguments"]["source_urls"] == ["https://example.org/form-9"]
    assert steps[1]["arguments"]["source_urls"] == []


@pytest.mark.asyncio
async def test_selected_text_or_catalog_urls_do_not_imply_selected_document_scope(monkeypatch, token_file):
    request = request_for(rich_history())
    chosen, _ = bind(relation_selection(("m21.text", "CONTINUE"),
                                        ("m22.catalog", "REFER_RESULT")), request)
    _, _, payload, _ = await route_selected(monkeypatch, token_file, chosen,
        plan=wire([task("CONTENT", "Tìm điều kiện học bổng trong kho")]))
    assert USER_URL in json.dumps(payload["history"])
    assert "https://example.org/form-1" in json.dumps(payload["history"])
    assert payload["available_sources"] == []
    assert all("source_index" not in reference for reference in payload["context_relations"])


@pytest.mark.asyncio
async def test_empty_unresolved_relations_reach_ft_as_data_without_synthetic_history(monkeypatch, token_file):
    chosen, _ = bind(relation_selection(need_older_history=True))
    assert not chosen
    plan = wire(clarifications=[{"question": "Bạn đang nhắc tới văn bản nào?", "blocked_task_ids": []}])
    route, _, payload, _ = await route_selected(monkeypatch, token_file, chosen, plan=plan)
    assert payload == {"message": CURRENT, "history": [], "available_sources": [],
                       "context_relations": [], "unresolved_context": True}
    assert route.intent == "CONVERSATION" and route.reply == "Bạn đang nhắc tới văn bản nào?"


@pytest.mark.asyncio
@pytest.mark.parametrize('use_relations', [False, True])
async def test_selected_original_user_url_survives_route_validation_when_old_query_omits_it(monkeypatch, token_file, use_relations):
    history = BudgetedHistory([{'role': 'user', 'sequence': 1,
        'content': 'LINK: Bài hướng dẫn người dùng đã chọn',
        'source_urls': ['https://example.org/selected-original']}])
    request = request_for(history, 'Cho địa chỉ bài đã chọn.')
    result = (relation_selection(('m1.text', 'CONTINUE'), ('m1.s1', 'REFER_RESULT'))
              if use_relations else selection(fields=['m1.text'], sources=['m1.s1']))
    chosen, _ = qwen_context.bind_local_selection(result, request, budget=16000, use_relations=use_relations)
    assert 'https://' not in chosen[0]['content']
    plan = wire([task('LINK', 'Lấy địa chỉ bài đã chọn', selected_source_indexes=[1])])
    route, metrics, payload, _ = await route_selected(monkeypatch, token_file, chosen,
        plan=plan, message='Cho địa chỉ bài đã chọn.')
    assert payload['available_sources'] == [{'index': 1, 'url': 'https://example.org/selected-original'}]
    assert route.source_urls == ['https://example.org/selected-original']
    assert metrics['_execution_plan']['steps'][0]['arguments']['source_urls'] == route.source_urls
