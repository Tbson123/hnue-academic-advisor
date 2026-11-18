from types import SimpleNamespace
import pytest
from tests.test_document_repair import synthesis_app
from app.services.gemini_auth import gemini_auth_kwargs,gemini_configured,uses_vertex


def test_legacy_settings_keep_api_key_mode():
 s=SimpleNamespace(google_api_key='fake-test-key')
 assert not uses_vertex(s) and gemini_configured(s)
 assert gemini_auth_kwargs(s)=={'api_key':'fake-test-key'}


def test_missing_key_is_unconfigured_in_api_mode():
 s=SimpleNamespace(google_api_key='',google_genai_use_vertexai=False)
 assert not gemini_configured(s)


def test_vertex_does_not_forward_configured_api_key():
 s=SimpleNamespace(google_genai_use_vertexai=True,google_cloud_project='fake-project',google_cloud_location='global',google_api_key='fake-key-that-must-not-be-forwarded')
 assert uses_vertex(s) and gemini_configured(s)
 assert gemini_auth_kwargs(s)=={'vertexai':True,'project':'fake-project','location':'global'}


def test_vertex_without_project_does_not_fall_back_to_key():
 s=SimpleNamespace(google_genai_use_vertexai=True,google_cloud_project='',google_cloud_location='global',google_api_key='fake-test-key')
 assert not gemini_configured(s)
 assert 'api_key' not in gemini_auth_kwargs(s)


def test_disabled_vertex_ignores_project():
 s=SimpleNamespace(google_genai_use_vertexai=False,google_cloud_project='fake-project',google_cloud_location='global',google_api_key='fake-test-key')
 assert gemini_auth_kwargs(s)=={'api_key':'fake-test-key'}


def test_vertex_sdk_ignores_implicit_environment_keys(monkeypatch):
 from langchain_google_genai import ChatGoogleGenerativeAI
 monkeypatch.setenv('GOOGLE_API_KEY','synthetic-environment-google-key')
 monkeypatch.setenv('GEMINI_API_KEY','synthetic-environment-gemini-key')
 s=SimpleNamespace(google_genai_use_vertexai=True,google_cloud_project='synthetic-project',google_cloud_location='global',google_api_key='synthetic-configured-key')
 model=ChatGoogleGenerativeAI(model='gemini-3.8-flash',**gemini_auth_kwargs(s),max_retries=0)
 client=model.client._api_client
 assert client.vertexai is True and client.project=='synthetic-project'
 assert not client.api_key
 model.client.close()


def test_billing_and_auth_messages_do_not_assume_developer_api():
 from app.agents.advisor import _terminal_model_failure
 category,message=_terminal_model_failure(RuntimeError('402 prepayment credits depleted'))
 assert category=='BILLING' and 'số dư' in message
 assert 'AI Studio' not in message
 category,message=_terminal_model_failure(RuntimeError('403 PERMISSION_DENIED'))
 assert category=='AUTH' and 'quyền truy cập' in message
 assert 'API key' not in message


@pytest.mark.asyncio
async def test_chat_router_planner_and_judge_all_use_vertex(synthesis_app):
 import langchain_google_genai
 from tests.test_document_repair import point
 run,calls,config=synthesis_app
 config.google_genai_use_vertexai=True
 config.google_cloud_project='synthetic-project'
 config.google_cloud_location='global'
 response=await run({'points':[point()]})
 assert response.sections
 options=langchain_google_genai.ChatGoogleGenerativeAI.constructor_options
 assert len(options)==3
 assert all(o.get('vertexai')is True and o.get('project')=='synthetic-project' and 'api_key'not in o for o in options)


@pytest.mark.asyncio
async def test_schedule_vision_uses_vertex_auth(monkeypatch):
 import langchain_google_genai
 from app.services.schedule_vision import extract_schedule_image
 captured=[]
 class Model:
  def __init__(self,**kwargs):captured.append(kwargs)
  def with_structured_output(self,*args,**kwargs):return self
  async def ainvoke(self,messages):
   return {'classes':[{'course_name':'Môn kiểm thử','course_code':'QA101','date':'2026-10-19','start_time':'08:00','end_time':'09:00'}]}
 monkeypatch.setattr(langchain_google_genai,'ChatGoogleGenerativeAI',Model)
 s=SimpleNamespace(google_genai_use_vertexai=True,google_cloud_project='synthetic-project',google_cloud_location='global',google_api_key='synthetic-key-must-not-be-forwarded',gemini_model='synthetic-model',gemini_tool_timeout_seconds=5)
 rows,warnings=await extract_schedule_image(b'synthetic-image','image/png',s)
 assert len(rows)==1 and len(captured)==1
 assert captured[0]['vertexai']is True and captured[0]['project']=='synthetic-project' and 'api_key'not in captured[0]


@pytest.mark.asyncio
async def test_adc_failure_never_retries_using_api_key(monkeypatch,tmp_path):
 import langchain_google_genai
 from uuid import uuid4
 from app.agents import advisor
 from app.agents.session_store import session_store
 from tests.test_rag_chat import settings,db_session
 s=settings(tmp_path/'rag.sqlite3');s.google_genai_use_vertexai=True;s.google_cloud_project='synthetic-project';s.google_cloud_location='global'
 captured=[]
 class Model:
  def __init__(self,**kwargs):
   captured.append(kwargs)
   raise RuntimeError('401 ADC authentication failed')
 monkeypatch.setattr(langchain_google_genai,'ChatGoogleGenerativeAI',Model)
 monkeypatch.setattr(advisor,'get_settings',lambda:s)
 sid=uuid4().hex
 try:
  with db_session()as db:response=await advisor.answer('Xin chào',None,db,sid)
  assert response.status=='AI_UNAVAILABLE' and len(captured)==1
  assert captured[0]['vertexai']is True and 'api_key'not in captured[0]
 finally:session_store.delete(sid)
