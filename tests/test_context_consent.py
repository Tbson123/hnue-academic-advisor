"""Per-chat consent is explicit, owner-scoped, durable and revocable."""
from uuid import uuid4

import pytest

from app.agents.session_store import AdvisorSessionStore, session_store
from app.services.conversations import ConversationRepository
from app.services.model_summary import consented_summarizer
from tests.test_api import api_client, TestSessionLocal


@pytest.mark.asyncio
async def test_consent_defaults_off_and_is_separate_for_each_chat_and_owner(monkeypatch):
    monkeypatch.setattr(session_store, '_sessions', {})
    repo = ConversationRepository(TestSessionLocal)
    monkeypatch.setattr(session_store, 'persistence', repo)
    async with api_client() as client:
        first, second = uuid4().hex, uuid4().hex
        for session_id in (first, second):
            created = await client.post('/api/advisor/sessions', json={'session_id': session_id})
            assert created.status_code == 200
            assert created.json()['summary_model_consent'] is False
        path = f'/api/advisor/sessions/{first}/context-consent'
        changed = await client.post(path, json={'allow_model_summary': True})
        assert changed.json() == {'session_id': first, 'summary_model_consent': True}
        assert (await client.get(f'/api/advisor/sessions/{second}')).json()['summary_model_consent'] is False
        owner = session_store.state(first)['owner_user_id']
        restarted = AdvisorSessionStore(repo)
        assert restarted.create(first, owner_user_id=owner)['summary_model_consent'] is True
        unauthorized = await client.post(path, json={'allow_model_summary': False},
                                          headers={'Authorization': 'Bearer invalid-synthetic-token'})
        assert unauthorized.status_code == 401
        stranger = await client.post('/api/auth/register', json={
            'full_name': 'Synthetic stranger', 'username': 'context_stranger',
            'email': 'stu999999999@hnue.edu.vn', 'password': 'synthetic-password-123'})
        assert stranger.status_code == 201
        denied = await client.post(path, json={'allow_model_summary': False},
            headers={'Authorization': 'Bearer ' + stranger.json()['token']})
        assert denied.status_code == 404
        assert repo.memory_snapshot(first, owner)['allow_model_summary'] is True
        for bad in ({'allow_model_summary': 'true'}, {'allow_model_summary': True, 'owner_user_id': owner}):
            assert (await client.post(path, json=bad)).status_code == 422
        previous = repo.memory_snapshot(first, owner)
        revoked = await client.post(path, json={'allow_model_summary': False})
        assert revoked.json()['summary_model_consent'] is False
        current = repo.memory_snapshot(first, owner)
        assert current['summary_version'] > previous['summary_version']
        assert current['summary'] is None and current['allow_model_summary'] is False


def test_no_model_is_constructed_without_explicit_consent(monkeypatch):
    import langchain_google_genai
    def forbidden(**kwargs):
        raise AssertionError('No model call or construction is authorized')
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', forbidden)
    assert consented_summarizer(None, allow_model_summary=False) is None
    assert consented_summarizer(None, allow_model_summary=None) is None


@pytest.mark.asyncio
async def test_summary_adapter_uses_existing_vertex_auth_without_api_key(monkeypatch):
    from types import SimpleNamespace
    import langchain_google_genai
    seen = []
    class FakeModel:
        def __init__(self, **kwargs):
            seen.append(kwargs)
        def with_structured_output(self, schema, method):
            assert schema['title'] == 'ConversationSummaryDraft' and method == 'json_schema'
            assert '$defs' not in schema and schema['required']
            return self
        async def ainvoke(self, messages):
            assert 'synthetic-conversation' in messages[1].content
            return {'version': 1, 'goals': [], 'constraints': [], 'open_questions': [], 'selected_sources': []}
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', FakeModel)
    settings = SimpleNamespace(google_genai_use_vertexai=True, google_cloud_project='synthetic-project',
        google_cloud_location='global', gemini_model='synthetic-model', gemini_thinking_level='low')
    summarize = consented_summarizer(settings, allow_model_summary=True)
    assert summarize is not None
    await summarize({'messages': [{'sequence': 1, 'content_hash': 'a' * 64,
                                  'content': 'synthetic-conversation'}]})
    assert seen[0]['vertexai'] is True and seen[0]['project'] == 'synthetic-project'
    assert 'api_key' not in seen[0]


def test_provider_schema_keeps_shape_while_python_rejects_out_of_bounds():
    from pydantic import ValidationError
    from app.services.conversation_memory import ConversationSummaryDraft, summary_wire_schema
    import json
    schema = summary_wire_schema()
    assert schema['properties']['version']['enum'] == [1]
    assert set(schema['required']) == {'version', 'goals', 'constraints', 'open_questions', 'selected_sources'}
    encoded = json.dumps(schema)
    for keyword in ('$ref', '$defs', 'maxItems', 'minItems', 'pattern', 'additionalProperties'):
        assert keyword not in encoded
    assert schema['properties']['goals']['items']['properties']['references']['items']['type'] == 'object'
    assert 'content_hash' not in encoded
    valid = dict(version=1, goals=[], constraints=[], open_questions=[], selected_sources=[])
    assert ConversationSummaryDraft.model_validate(valid)
    for bad in ({}, {**valid, 'version': 2}, {**valid, 'unexpected': 'not allowed'},
                {**valid, 'goals': [{'text': 'No provenance', 'references': []}]}):
        with pytest.raises(ValidationError):
            ConversationSummaryDraft.model_validate(bad)


def test_hashes_are_bound_by_server_from_snapshot_and_previous_valid_memory_only():
    from copy import deepcopy
    from app.services.conversation_memory import bind_summary_references, summary_model_input
    request = {'covered_sequence': 4, 'previous_summary': {
        'goals': [{'text': 'Mục tiêu cũ', 'references': [{'sequence': 1, 'content_hash': 'a' * 64}]}],
        'selected_sources': [{'reference': {'sequence': 2, 'content_hash': 'b' * 64}, 'source_index': 1}]},
        'messages': [{'sequence': 3, 'content_hash': 'c' * 64, 'content': 'Yêu cầu mới'},
                     {'sequence': 4, 'content_hash': 'd' * 64, 'content': 'Đã ghi nhận'}]}
    original = deepcopy(request)
    wire = {'version': 1, 'goals': [{'text': 'Mục tiêu', 'references': [{'sequence': 1}, {'sequence': 3}]}],
            'constraints': [], 'open_questions': [],
            'selected_sources': [{'reference': {'sequence': 2}, 'source_index': 1}]}
    import json
    assert 'content_hash' not in json.dumps(summary_model_input(request))
    bound = bind_summary_references(wire, request)
    assert bound['goals'][0]['references'] == [
        {'sequence': 1, 'content_hash': 'a' * 64}, {'sequence': 3, 'content_hash': 'c' * 64}]
    assert bound['selected_sources'][0]['reference']['content_hash'] == 'b' * 64
    assert request == original and 'content_hash' not in json.dumps(wire)
    for reference in ({'sequence': 5}, {'sequence': True}, {'sequence': '3'},
                      {'sequence': 3, 'content_hash': 'e' * 64}):
        bad = deepcopy(wire)
        bad['goals'][0]['references'] = [reference]
        with pytest.raises(ValueError):
            bind_summary_references(bad, request)
