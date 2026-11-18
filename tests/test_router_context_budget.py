import json

import httpx
import pytest

from app.services import local_router
from tests.test_local_router import response, transport, wire


@pytest.mark.asyncio
@pytest.mark.parametrize('token_count,reason', [(7000, None), (7200, 'INPUT_TOO_LARGE'), (None, 'TOKEN_COUNT_UNAVAILABLE')])
async def test_exact_server_token_budget_includes_output_before_generation(monkeypatch, tmp_path, token_count, reason):
    seen = []
    def handler(request):
        seen.append(request.url.path)
        assert request.headers['authorization'] == 'Bearer synthetic-token'
        if request.url.path == '/apply-template':
            messages = json.loads(request.content)['messages']
            assert messages[1]['content'].find('Không bỏ điều kiện này') >= 0
            return httpx.Response(200, json={'prompt': 'synthetic exact template'})
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'tokens': [1] * token_count} if token_count is not None else {})
        return response(wire(reply='Mình đây.'))
    transport(monkeypatch, handler)
    token = tmp_path / 'synthetic-token'
    token.write_text('synthetic-token')
    call = local_router.route_local_conversation('http://router.invalid', 'synthetic-model',
        'Không bỏ điều kiện này', [], 5, token, input_token_limit=8192)
    if reason:
        with pytest.raises(local_router.LocalRouterFailure) as error:
            await call
        assert error.value.kind == 'CONTEXT' and error.value.reason == reason
        assert '/v1/chat/completions' not in seen
    else:
        result, _ = await call
        assert result.reply == 'Mình đây.'
        assert seen == ['/apply-template', '/tokenize', '/v1/chat/completions']
