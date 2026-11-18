"""Offline bundle/provenance contracts; all model responses are synthetic."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from app.services import context_selection, qwen_context
from app.services.conversation_routing import BudgetedHistory
from tests.test_qwen_context import (
    UNSET, envelope, install_transport, many_pairs, pair, selection, token_file,
)


USER_URL = "https://example.org/original-user-selection"
ANSWER_URL = "https://example.org/displayed-result"
CURRENT = "  Còn điều kiện mới đó?\nKhông đổi câu hiện tại.  "
QUERY = "CONTENT: Điều kiện học tập khóa K75, loại trừ khóa K73"
ORIGINAL = f"  Câu hỏi gốc khóa K74, không hỏi K73. Nguồn chọn: {USER_URL}\n"
HIDDEN = ("NARRATIVE_MUST_NOT_REACH_SELECTOR", "ANSWER_BODY_SECRET", "ANSWER_ITEM_SECRET",
          "CITATION_EXCERPT_SECRET", "TOOL_SECRET", "CREDENTIAL_SECRET", "PROFILE_SECRET",
          "CATALOG_DEBUG_SECRET", "CATALOG_EXCERPT_SECRET", "narrative-only-private")


def records(*, feedback=UNSET, queries=UNSET):
    if queries is UNSET:
        queries = [{"query": QUERY.removeprefix("CONTENT: "), "search_intent": "CONTENT"}]
    result = pair(11, original=ORIGINAL, feedback=feedback, queries=queries,
                  title="Kết quả được hiển thị", url=ANSWER_URL)
    answer = result[1]["content"]
    answer["profile"] = {"secret": "PROFILE_SECRET"}
    answer["summary"] += " https://example.org/narrative-only-private"
    answer["presentation_blocks"] = [{"type": "catalog", "catalog": {
        "group": "FORMS", "query": "thi", "page": 2, "pages": 3,
        "debug": "CATALOG_DEBUG_SECRET", "items": [
            {"title": "Mẫu thứ nhất", "source_url": "https://example.org/form-first",
             "excerpt": "CATALOG_EXCERPT_SECRET"},
            {"title": "Mẫu thứ hai", "source_url": "https://example.org/form-second"}]}}]
    # pair() is already a message_record projection. Keep its explicit title
    # projection consistent with the catalog added by this synthetic fixture.
    answer['source_titles'] = [
        {'title': 'Mẫu thứ nhất', 'url': 'https://example.org/form-first'},
        {'title': 'Mẫu thứ hai', 'url': 'https://example.org/form-second'},
        *answer['source_titles']]
    return result


def registry(messages=None):
    history, packing = qwen_context.query_title_history(records() if messages is None else messages)
    request = qwen_context.local_selection_input(CURRENT, history)
    request["omitted_turns"] = packing["omitted_turns"]
    return history, request


def linked(*ids):
    return {"references": [{"reference_id": key,
                             "relation": "REFER_RESULT" if ".s" in key else "CONTINUE"}
                            for key in ids], "need_older_history": False}


def assert_exact_registry(bundle, request):
    for group, registry_key, id_key in (("fields", "history_fields", "field_id"),
                                         ("sources", "sources", "source_id")):
        flattened = [value for turn in bundle["history_turns"] for value in turn[group]]
        original = request[registry_key]
        assert Counter(value[id_key] for value in flattened) == Counter(value[id_key] for value in original)
        assert {value[id_key]: value for value in flattened} == {value[id_key]: value for value in original}


def resolve(schema, node):
    while "$ref" in node:
        node = schema["$defs"][node["$ref"].rsplit("/", 1)[1]]
    return node


def test_bundles_preserve_exact_registered_ids_values_and_visible_source_order():
    original_records = records()
    records_before = deepcopy(original_records)
    history, request = registry(original_records)
    history_before, request_before = deepcopy(history), deepcopy(request)
    bundle = qwen_context.selector_model_input(request)
    assert set(bundle) == {"current_message", "history_turns", "omitted_turns"}
    assert bundle["current_message"] == CURRENT and bundle["omitted_turns"] == 0
    assert [turn["turn_id"] for turn in bundle["history_turns"]] == ["m11"]
    turn = bundle["history_turns"][0]
    assert set(turn) == {"turn_id", "fields", "sources"}
    assert turn["fields"] == request["history_fields"]
    assert turn["sources"] == request["sources"]
    assert [row.get("display_index") for row in turn["sources"] if row["role"] == "assistant"] == [1, 2, 3]
    assert_exact_registry(bundle, request)
    for hidden in HIDDEN:
        assert hidden not in json.dumps(bundle, ensure_ascii=False)
    assert original_records == records_before and history == history_before and request == request_before


def test_bundles_sort_turns_numerically_and_pair_assistant_with_original_user_sequence():
    history = BudgetedHistory([
        {"role": "assistant", "sequence": 11, "content": {
            "section_titles": ["Mẫu sau"], "source_urls": ["https://example.org/later"]}},
        {"role": "user", "sequence": 2, "content": "Câu hỏi trước", "basis": "ORIGINAL_USER"},
        {"role": "assistant", "sequence": 3, "content": {
            "section_titles": ["Mẫu trước"], "source_urls": ["https://example.org/earlier"]}},
        {"role": "user", "sequence": 10, "content": "CONTENT: Câu hỏi sau", "basis": "QUERY"},
    ])
    request = qwen_context.local_selection_input(CURRENT, history)
    request["omitted_turns"] = 7
    bundle = qwen_context.selector_model_input(request)
    assert [turn["turn_id"] for turn in bundle["history_turns"]] == ["m2", "m10"]
    assert bundle["omitted_turns"] == 7
    assert {row["record_id"] for row in bundle["history_turns"][0]["fields"]} == {"m2", "m3"}
    assert {row["record_id"] for row in bundle["history_turns"][1]["fields"]} == {"m10", "m11"}
    assert bundle["history_turns"][0]["sources"][0]["source_id"] == "m3.s1"
    assert bundle["history_turns"][1]["sources"][0]["source_id"] == "m11.s1"
    assert_exact_registry(bundle, request)


def test_bundled_values_and_sources_are_independent_deep_copies():
    _, request = registry()
    before = deepcopy(request)
    bundle = qwen_context.selector_model_input(request)
    turn = bundle["history_turns"][0]
    catalog = next(value for value in turn["fields"] if value["field"] == "catalog")
    catalog["value"]["items"][0]["title"] = "Chỉ sửa bản sao"
    turn["fields"][0]["value"] = "Thay query cục bộ"
    turn["sources"][0]["url"] = "https://example.org/local-only"
    assert request == before
    request["history_fields"][0]["value"] = "Thay registry sau khi đã đóng gói"
    assert turn["fields"][0]["value"] == "Thay query cục bộ"


def test_source_only_records_keep_turn_origin_without_inventing_text_fields():
    history = BudgetedHistory([
        {"role": "assistant", "sequence": 42, "content": {"source_urls": [ANSWER_URL]}},
        {"role": "user", "sequence": 41, "content": "", "source_urls": [USER_URL]},
    ])
    request = qwen_context.local_selection_input(CURRENT, history)
    # A registered empty original field is data too; bundling must not fabricate assistant prose.
    bundle = qwen_context.selector_model_input(request)
    assert [turn["turn_id"] for turn in bundle["history_turns"]] == ["m41"]
    turn = bundle["history_turns"][0]
    assert turn["fields"] == request["history_fields"]
    assert [(row["role"], row["sequence"], row["url"]) for row in turn["sources"]] == [
        ("assistant", 42, ANSWER_URL), ("user", 41, USER_URL)]
    assert_exact_registry(bundle, request)


def test_empty_registry_has_no_synthetic_turn_and_defaults_omitted_count_to_zero():
    request = {"current_message": CURRENT, "history_fields": [], "sources": []}
    assert qwen_context.selector_model_input(request) == {
        "current_message": CURRENT, "history_turns": [], "omitted_turns": 0}


def test_same_url_in_user_and_answer_keeps_two_distinct_reference_origins():
    messages = records()
    messages[1]["content"]["source_titles"][-1]["url"] = USER_URL
    _, request = registry(messages)
    same_url = [row for row in request["sources"] if row["url"] == USER_URL]
    assert [(row["role"], row["record_id"], row["sequence"]) for row in same_url] == [
        ("user", "m11", 11), ("assistant", "m12", 12)]
    assert len({row["source_id"] for row in same_url}) == 2
    bundle = qwen_context.selector_model_input(request)
    assert_exact_registry(bundle, request)
    assert [row for row in bundle["history_turns"][0]["sources"] if row["url"] == USER_URL] == same_url


@pytest.mark.parametrize("feedback,queries,expected_basis,expected_text", [
    (UNSET, UNSET, "QUERY", QUERY), ("like", UNSET, "QUERY", QUERY),
    (None, UNSET, "QUERY", QUERY), ("dislike", UNSET, "ORIGINAL_USER", ORIGINAL),
    ("like", None, "ORIGINAL_USER", ORIGINAL),
])
def test_representation_basis_and_original_user_url_origin_are_preserved(feedback, queries, expected_basis, expected_text):
    messages = records(feedback=feedback, queries=queries)
    before = deepcopy(messages)
    history, request = registry(messages)
    assert history[0]["content"] == expected_text and history[0]["basis"] == expected_basis
    assert history[0]["source_urls"] == [USER_URL]
    field = next(row for row in request["history_fields"] if row["field_id"] == "m11.text")
    assert field["value"] == expected_text and field["basis"] == expected_basis
    source = next(row for row in request["sources"] if row["url"] == USER_URL)
    assert source == {"source_id": "m11.s1", "record_id": "m11", "url": USER_URL,
                      "role": "user", "sequence": 11}
    assert USER_URL not in history[1]["content"]["source_urls"]
    assert all(row["record_id"] == "m12" for row in request["sources"] if row["role"] == "assistant")
    assert_exact_registry(qwen_context.selector_model_input(request), request)
    assert messages == before


@pytest.mark.parametrize("use_relations", [False, True])
def test_selected_query_plus_original_user_source_keeps_query_literal_and_url_as_metadata(use_relations):
    _, request = registry()
    before = deepcopy(request)
    result = linked("m11.text", "m11.s1") if use_relations else selection(fields=["m11.text"], sources=["m11.s1"])
    chosen, metrics = qwen_context.bind_local_selection(result, request, budget=12000,
                                                       use_relations=use_relations)
    assert chosen == [{"role": "user", "sequence": 11, "content": QUERY, "original_text": ORIGINAL, "source_urls": [USER_URL]}]
    assert chosen.selected_sources == [next(row for row in request["sources"] if row["source_id"] == "m11.s1")]
    assert metrics["parts"][0]["dependency"] == "HISTORY" and chosen.unresolved_context is False
    if use_relations:
        assert chosen.context_relations[-1] == {"reference_id": "m11.s1", "record_id": "m11",
            "sequence": 11, "relation": "REFER_RESULT", "url": USER_URL}
    text_only = linked("m11.text") if use_relations else selection(fields=["m11.text"])
    no_source, _ = qwen_context.bind_local_selection(text_only, request, budget=12000,
                                                    use_relations=use_relations)
    assert no_source == [{"role": "user", "sequence": 11, "content": QUERY, "original_text": ORIGINAL}]
    assert no_source.selected_sources == [] and request == before


@pytest.mark.parametrize("use_relations", [False, True])
def test_source_only_binding_is_resolved_history_with_original_user_origin(use_relations):
    _, request = registry()
    result = linked("m11.s1") if use_relations else selection(fields=[], sources=["m11.s1"])
    chosen, metrics = qwen_context.bind_local_selection(result, request, budget=12000,
                                                       use_relations=use_relations)
    assert chosen == [{"role": "user", "sequence": 11, "content": USER_URL}]
    assert chosen.selected_sources[0]["role"] == "user" and chosen.selected_sources[0]["sequence"] == 11
    assert chosen.unresolved_context is False and metrics["parts"][0]["dependency"] == "HISTORY"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_relations", [False, True])
async def test_default_native_selector_uses_bundles_but_binds_original_registry(monkeypatch, token_file, use_relations):
    messages = records()
    messages_before = deepcopy(messages)
    _, request = registry(messages)
    before = deepcopy(request)
    model_result = linked("m11.text", "m11.s1") if use_relations else selection(fields=["m11.text"], sources=["m11.s1"])
    calls, model_inputs = install_transport(monkeypatch, responses=[envelope(model_result)])
    original_bind, bound_requests = qwen_context.bind_local_selection, []

    def checked_bind(result, original_request, **kwargs):
        bound_requests.append(deepcopy(original_request))
        assert original_request == before and "history_turns" not in original_request
        return original_bind(result, original_request, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Bundled local selection must not invoke a foreign model")

    monkeypatch.setattr(qwen_context, "bind_local_selection", checked_bind)
    monkeypatch.setattr(context_selection, "context_selector", forbidden)
    result = await qwen_context.select_local_context(CURRENT, messages,
        base_url="http://router.invalid", model="synthetic-qwen-base", token_file=token_file,
        use_relations=use_relations)
    assert len(bound_requests) == 1 and len(model_inputs) == 1
    assert model_inputs[0] == qwen_context.selector_model_input(before)
    assert_exact_registry(model_inputs[0], before)
    completion = calls[-1][1]
    schema = completion["json_schema"]
    if use_relations:
        item = resolve(schema, schema["properties"]["references"]["items"])
        variants = item.get('anyOf', [item])
        assert {key for variant in variants for key in variant['properties']['reference_id']['enum']} == {
            *[row["field_id"] for row in before["history_fields"]],
            *[row["source_id"] for row in before["sources"]]}
    else:
        assert set(schema["properties"]["field_ids"]["items"]["enum"]) == {
            row["field_id"] for row in before["history_fields"]}
        assert set(schema["properties"]["source_ids"]["items"]["enum"]) == {
            row["source_id"] for row in before["sources"]}
    system = calls[0][1]["messages"][0]["content"]
    expected_prompt = qwen_context.RELATION_PROMPT if use_relations else qwen_context.SELECTOR_PROMPT
    assert system == expected_prompt + qwen_context.BUNDLED_SELECTION_GUIDANCE
    assert calls[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert completion["lora"] == [{"id": 0, "scale": 0.0}] and completion["cache_prompt"] is False
    assert [path for path, _ in calls] == ["/apply-template", "/tokenize", "/completion"]
    assert result.history == [{"role": "user", "sequence": 11, "content": QUERY, "original_text": ORIGINAL, "source_urls": [USER_URL]}]
    assert result.metrics["bundled_history"] is True and result.metrics["use_relations"] is use_relations
    for hidden in HIDDEN:
        assert hidden not in json.dumps(model_inputs, ensure_ascii=False)
    assert messages == messages_before and request == before


@pytest.mark.asyncio
async def test_expanded_bundles_keep_stable_original_ids_and_chronological_turns(monkeypatch, token_file):
    unresolved = envelope({"references": [], "need_older_history": True})
    _, model_inputs = install_transport(monkeypatch, responses=[unresolved, unresolved])
    result = await qwen_context.select_local_context(CURRENT, many_pairs(20),
        base_url="http://router.invalid", model="synthetic-qwen-base", token_file=token_file,
        use_relations=True)
    assert [[turn["turn_id"] for turn in model_input["history_turns"]] for model_input in model_inputs] == [
        [f"m{sequence}" for sequence in range(25, 41, 2)],
        [f"m{sequence}" for sequence in range(9, 41, 2)]]
    assert [model_input["omitted_turns"] for model_input in model_inputs] == [12, 4]
    larger = {turn["turn_id"]: turn for turn in model_inputs[1]["history_turns"]}
    assert all(larger[turn["turn_id"]] == turn for turn in model_inputs[0]["history_turns"])
    assert all(model_input["current_message"] == CURRENT for model_input in model_inputs)
    assert result.history.unresolved_context is True
