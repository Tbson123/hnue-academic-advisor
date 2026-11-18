import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.agents import advisor
from tests.test_dialogue_routing_integration import isolated_router, install_model
from tests.test_document_repair import synthesis_app, point
from tests.test_rag_chat import db_session


@pytest.mark.parametrize('level', ['low', 'medium', 'high'])
def test_thinking_setting_accepts_supported_levels(level):
    assert Settings(_env_file=None, gemini_thinking_level=level).gemini_thinking_level == level


@pytest.mark.parametrize('level', ['minimal', '', 'automatic', None])
def test_invalid_thinking_setting_is_rejected(level):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_thinking_level=level)


@pytest.mark.asyncio
async def test_conversation_uses_configured_medium(monkeypatch, isolated_router):
    isolated_router.gemini_thinking_level = 'medium'
    isolated_router.gemini_routing_model = 'gemini-3.8-flash'
    calls, constructors = install_model(monkeypatch, {'intent': 'CONVERSATION', 'reply': 'Mình đây.'})
    with db_session() as db:
        response = await advisor.answer('ê', None, db, 'medium-conversation')
    assert response.status == 'OK'
    assert len(constructors) == 1
    assert constructors[0]['model'] == 'gemini-3.8-flash'
    assert constructors[0]['thinking_level'] == 'medium'


@pytest.mark.asyncio
async def test_source_pipeline_uses_medium_for_router_base_and_judge(synthesis_app):
    import langchain_google_genai
    run, calls, config = synthesis_app
    config.gemini_thinking_level = 'medium'
    config.gemini_model = config.gemini_routing_model = 'gemini-3.8-flash'
    response = await run({'points': [point()]})
    assert response.sections[0].content == 'Theo nguồn đã lưu: ' + point()['content']
    options = langchain_google_genai.ChatGoogleGenerativeAI.constructor_options
    assert len(options) == 3
    assert all(option['model'] == 'gemini-3.8-flash' for option in options)
    assert all(option['thinking_level'] == 'medium' for option in options)


def test_medium_reaches_google_generation_config_without_sampling():
    from langchain_google_genai import ChatGoogleGenerativeAI
    model = ChatGoogleGenerativeAI(model='gemini-3.8-flash', api_key='synthetic-key',
        max_retries=0, temperature=None, thinking_level='medium')
    params = model._prepare_params(None).model_dump(mode='json', exclude_none=True)
    assert params['thinking_config']['thinking_level'] == 'MEDIUM'
    assert 'temperature' not in params
    assert 'top_p' not in params and 'top_k' not in params
