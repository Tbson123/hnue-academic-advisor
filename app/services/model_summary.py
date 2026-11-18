"""A model summarizer, callable only after explicit per-conversation consent."""
import json

from app.services.conversation_memory import (
    ConversationSummaryDraft, bind_summary_references, summary_model_input, summary_wire_schema,
)
from app.services.dialogue_context import SUMMARY_PROMPT


def consented_summarizer(settings, *, allow_model_summary: bool):
    if allow_model_summary is not True:
        return None

    async def summarize(request):
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI
        from app.services.gemini_auth import gemini_auth_kwargs

        model = ChatGoogleGenerativeAI(model=settings.gemini_model,
            **gemini_auth_kwargs(settings), temperature=None,
            thinking_level=getattr(settings, "gemini_thinking_level", "low"),
            max_retries=0, max_output_tokens=4096)
        result = await model.with_structured_output(summary_wire_schema(), method="json_schema").ainvoke([
            SystemMessage(content=SUMMARY_PROMPT + "\nCấu trúc bắt buộc:\n" +
                          json.dumps(summary_wire_schema(), ensure_ascii=False)),
            HumanMessage(content=json.dumps(summary_model_input(request), ensure_ascii=False)),
        ])
        return ConversationSummaryDraft.model_validate(bind_summary_references(result, request))

    return summarize
