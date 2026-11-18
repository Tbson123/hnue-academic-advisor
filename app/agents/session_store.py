from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from threading import RLock
from uuid import uuid4


_turn_context = ContextVar("advisor_turn", default=None)


class AdvisorSessionStore:
    """Durable chat history with process-local drafts and confirmation authority."""

    def __init__(self, persistence=None) -> None:
        self._lock = RLock()
        self._sessions: dict[str, dict] = {}
        self.persistence = persistence

    def _restore(self, saved: dict) -> dict:
        state = self._new_state()
        for key in ('owner_user_id', 'selected_student_id', 'schedule_key', 'created_at', 'updated_at'):
            state[key] = saved[key]
        state['summary_model_consent'] = bool(saved.get('summary_model_consent', False))
        state['profile_consent'] = saved.get('profile_consent')
        if saved.get('title'):
            state['title'] = saved['title']
        state['messages'] = deepcopy(saved['history'])
        for message in state['messages']:
            answer = message.get('content')
            if message['role'] != 'assistant' or not isinstance(answer, dict):
                continue
            if answer.get('status') == 'NEEDS_CONFIRMATION' and answer.get('actions'):
                answer.setdefault('sections', []).append(dict(title='Xác nhận đã hết hạn',
                    content='Yêu cầu xác nhận cũ đã hết hạn sau khi khởi động lại. Hãy gửi lại yêu cầu để xem và xác nhận bản mới.', items=[]))
            state['traces'].extend(answer.get('tool_calls', []))
        state['traces'] = state['traces'][-100:]
        return state

    @staticmethod
    def _new_state() -> dict:
        now = datetime.now(UTC).isoformat()
        return {
            "transcript": [], "transcript_version": 0, "messages": [],
            "transcript_initialized": False, "saved_transcript_version": 0, "transcript_dirty": False,
            "traces": [], "pending_actions": {}, "scenarios": [], "turn_generation": uuid4().hex,
            "selected_student_id": None, "owner_user_id": None,
            "created_at": now, "updated_at": now,
            "history_revision": 0, "summary_version": 0,
            "summary": None, "covered_sequence": 0,
            "summary_model_consent": False,
            "profile_consent": None,
            "title": None,
        }

    def _get(self, session_id: str) -> dict:
        if session_id not in self._sessions:
            self._sessions[session_id] = self._new_state()
        return self._sessions[session_id]

    @contextmanager
    def transcript_lock(self):
        """Keep draft checks and writes atomic within this single-process app."""
        with self._lock:
            yield

    def create(self, session_id: str, student_id: int | None = None,
               copy_transcript_from: str | None = None,
               schedule_key: str | None = None,
               owner_user_id: int | None = None) -> dict:
        with self._lock:
            if self.persistence and owner_user_id is not None and session_id not in self._sessions:
                saved = self.persistence.load(session_id, owner_user_id)
                if saved is not None:
                    self._sessions[session_id] = self._restore(saved)
            state = self._sessions.get(session_id)
            if state is None and copy_transcript_from in self._sessions:
                source = self._sessions[copy_transcript_from]
                source_owner = source.get("owner_user_id")
                if owner_user_id is not None and source_owner not in {None, owner_user_id}:
                    raise PermissionError("Không tìm thấy cuộc trò chuyện nguồn")
                state = self._new_state()
                state["transcript"] = deepcopy(source["transcript"])
                state["transcript_version"] = source["transcript_version"]
                for key in ("transcript_initialized", "saved_transcript_version", "transcript_dirty"):
                    state[key] = source[key]
                state["selected_student_id"] = source["selected_student_id"]
                state["schedule_key"] = source.get("schedule_key", copy_transcript_from)
                state["owner_user_id"] = owner_user_id
            if state is None:
                state = self._new_state()
            current_owner = state.get("owner_user_id")
            if owner_user_id is not None:
                if current_owner not in {None, owner_user_id}:
                    raise PermissionError("Không tìm thấy cuộc trò chuyện")
            if schedule_key is not None:
                state["schedule_key"] = schedule_key
            if self.persistence and owner_user_id is not None:
                self.persistence.ensure(session_id, owner_user_id,
                    selected_student_id=state['selected_student_id'], schedule_key=state.get('schedule_key'))
            if owner_user_id is not None:
                state['owner_user_id'] = owner_user_id
            if student_id is not None and state["selected_student_id"] != student_id:
                self._persist_selection(session_id, state, student_id)
                self._select(state, student_id)
            self._sessions[session_id] = state
            return self._state(session_id, state)

    def list(self, student_id: int | None = None,
             owner_user_id: int | None = None) -> list[dict]:
        with self._lock:
            if self.persistence and owner_user_id is not None:
                rows = self.persistence.list_owned(owner_user_id, student_id)
                for row in rows:
                    for key in ('selected_student_id', 'transcript_version', 'transcript_rows'):
                        row.pop(key, None)
                return rows
            rows = []
            for session_id, state in self._sessions.items():
                if owner_user_id is not None and state.get("owner_user_id") != owner_user_id:
                    continue
                if student_id is not None and state["selected_student_id"] != student_id:
                    continue
                rows.append({
                    "session_id": session_id,
                    "title": self._title(state),
                    "message_count": len(state["messages"]),
                    "summary_model_consent": state.get("summary_model_consent", False),
                    "profile_consent": state.get("profile_consent"),
                    "created_at": state["created_at"],
                    "updated_at": state["updated_at"],
                })
            return sorted(rows, key=lambda row: row["updated_at"], reverse=True)

    def authorize(self, session_id: str, owner_user_id: int, *, create: bool = False) -> bool:
        """Bind a legacy/new session once, then reject access from another account."""
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None and self.persistence:
                try:
                    saved = self.persistence.load(session_id, owner_user_id)
                    if saved is not None:
                        state = self._restore(saved)
                        self._sessions[session_id] = state
                    elif create:
                        self.create(session_id, owner_user_id=owner_user_id)
                        return True
                except PermissionError:
                    return False
            if state is None:
                if not create:
                    return False
                state = self._new_state()
                state["owner_user_id"] = owner_user_id
                self._sessions[session_id] = state
                return True
            current_owner = state.get("owner_user_id")
            if current_owner is None:
                if self.persistence:
                    try:
                        self.persistence.ensure(session_id, owner_user_id)
                    except PermissionError:
                        return False
                state["owner_user_id"] = owner_user_id
                return True
            return current_owner == owner_user_id

    @staticmethod
    def _title(state: dict) -> str:
        if state.get("title"):
            return state["title"]
        first = next((row.get("content", "") for row in state["messages"]
                      if row.get("role") == "user" and isinstance(row.get("content"), str)), "")
        compact = " ".join(first.split())
        return compact[:48] + ("…" if len(compact) > 48 else "") if compact else "Cuộc trò chuyện mới"

    def search(self, owner_user_id: int, query: str, limit: int = 20) -> list[dict]:
        """Search saved history only; RAM-only sessions (tests, no persistence) fall back to a title scan."""
        if self.persistence:
            return self.persistence.search_owned(owner_user_id, query, limit=limit)
        terms = [t.casefold() for t in ' '.join(str(query or '').split()).split(' ') if t]
        if not terms:
            return []
        with self._lock:
            rows = []
            for session_id, state in self._sessions.items():
                if state.get('owner_user_id') != owner_user_id:
                    continue
                title = self._title(state)
                if all(t in title.casefold() for t in terms):
                    rows.append({"session_id": session_id, "title": title, "updated_at": state["updated_at"],
                                 "message_count": len(state["messages"]), "title_match": True,
                                 "match_count": 0, "matches": []})
            return sorted(rows, key=lambda r: r["updated_at"], reverse=True)[:limit]

    def rename(self, session_id: str, title: str) -> dict:
        """Persist the user-chosen title first; the RAM copy only mirrors what the database accepted."""
        with self._lock:
            state = self._get(session_id)
            if self.persistence and state.get('owner_user_id') is not None:
                saved = self.persistence.rename(session_id, state['owner_user_id'], title)
                state['title'] = saved['title']
            else:
                compact = ' '.join(str(title or '').split())
                if not compact or len(compact) > 120:
                    raise ValueError('Tên cuộc trò chuyện phải có 1–120 ký tự.')
                state['title'] = compact
            state['updated_at'] = datetime.now(UTC).isoformat()
            return self._state(session_id, state)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            state = self._sessions.get(session_id)
            if state and self.persistence and state.get('owner_user_id') is not None:
                self.persistence.delete(session_id, state['owner_user_id'])
            return self._sessions.pop(session_id, None) is not None

    def state(self, session_id: str) -> dict:
        with self._lock:
            return self._state(session_id, self._get(session_id))

    @staticmethod
    def _state(session_id: str, state: dict) -> dict:
        return {
            "session_id": session_id,
            "owner_user_id": state.get("owner_user_id"),
            "schedule_key": state.get("schedule_key", session_id),
            "summary_model_consent": state.get("summary_model_consent", False),
            "profile_consent": state.get("profile_consent"),
            "history": deepcopy(state["messages"]),
            "created_at": state["created_at"],
            "updated_at": state["updated_at"],
            "title": AdvisorSessionStore._title(state),
        }

    def select_student(self, session_id: str, student_id: int | None) -> None:
        with self._lock:
            state = self._get(session_id)
            if state["selected_student_id"] != student_id:
                self._persist_selection(session_id, state, student_id)
                self._select(state, student_id)

    def _persist_selection(self, session_id, state, student_id):
        if self.persistence and state.get('owner_user_id') is not None:
            self.persistence.reset_context(session_id, state['owner_user_id'], student_id)

    @staticmethod
    def _select(state: dict, student_id: int | None) -> None:
        """Switch the DB context without carrying reasoning or confirmations across it."""
        state["selected_student_id"] = student_id
        state["messages"] = []
        AdvisorSessionStore._clear_memory(state)
        state["pending_actions"] = {}
        state["traces"] = []
        state["updated_at"] = datetime.now(UTC).isoformat()

    def selected_student(self, session_id: str) -> int | None:
        with self._lock:
            return self._get(session_id)["selected_student_id"]

    def schedule_key(self, session_id: str) -> str:
        with self._lock:
            state = self._get(session_id)
            return state.get("schedule_key", session_id)

    def replace_transcript(self, session_id: str, rows: list[dict]) -> dict:
        with self._lock:
            state = self._get(session_id)
            state["transcript"] = deepcopy(rows)
            for row in state["transcript"]:
                row.setdefault("row_id", uuid4().hex)
            state["transcript_initialized"] = True
            state["transcript_dirty"] = True
            state["transcript_version"] += 1
            self._invalidate_actions(state)
            state["updated_at"] = datetime.now(UTC).isoformat()
            for scenario in state["scenarios"]:
                scenario["stale"] = True
            return {"rows": deepcopy(state["transcript"]), "version": state["transcript_version"]}

    def load_saved_transcript(self, session_id: str, rows: list[dict], saved_version: int) -> None:
        with self._lock:
            state = self._get(session_id)
            if state["transcript"] != rows or state["saved_transcript_version"] != saved_version:
                state["transcript_version"] += 1
                self._invalidate_actions(state)
                for scenario in state["scenarios"]:
                    scenario["stale"] = True
            state["transcript"] = deepcopy(rows)
            state["transcript_initialized"] = True
            state["transcript_dirty"] = False
            state["saved_transcript_version"] = saved_version
            state["updated_at"] = datetime.now(UTC).isoformat()

    @staticmethod
    def _invalidate_actions(state: dict) -> None:
        state["pending_actions"] = {}
        for message in state["messages"]:
            content = message.get("content")
            if isinstance(content, dict):
                for action in content.get("actions", []):
                    action["confirmation_token"] = None

    def transcript(self, session_id: str) -> tuple[list[dict], int]:
        with self._lock:
            state = self._get(session_id)
            return deepcopy(state["transcript"]), state["transcript_version"]

    def history(self, session_id: str, limit: int = 16) -> list[dict]:
        with self._lock:
            return deepcopy(self._get(session_id)["messages"][-limit:])

    def memory_snapshot(self, session_id: str) -> dict:
        from app.services.conversation_memory import message_record
        with self._lock:
            state = self._get(session_id)
            if self.persistence and state.get("owner_user_id") is not None:
                return self.persistence.memory_snapshot(session_id, state["owner_user_id"])
            return {"history_revision": state["history_revision"],
                "allow_model_summary": state.get("summary_model_consent", False),
                "summary_version": state["summary_version"], "summary": deepcopy(state["summary"]),
                "covered_sequence": state["covered_sequence"], "message_count": len(state["messages"]),
                "messages": [message_record(index, item["role"], item["content"])
                             for index, item in enumerate(state["messages"], 1)]}

    def save_summary(self, session_id: str, **arguments) -> bool:
        from app.services.conversation_memory import validate_summary
        with self._lock:
            if session_id not in self._sessions:
                return False
            if not self._current_turn(session_id):
                return False
            state = self._get(session_id)
            if not state.get("summary_model_consent", False):
                return False
            if self.persistence and state.get("owner_user_id") is not None:
                return self.persistence.save_summary(session_id, state["owner_user_id"], **arguments)
            if (arguments["expected_history_revision"] != state["history_revision"]
                    or arguments["expected_summary_version"] != state["summary_version"]):
                return False
            covered = arguments["covered_sequence"]
            if covered <= state["covered_sequence"] or covered > len(state["messages"]) or covered % 2:
                raise ValueError("Invalid summary coverage")
            state["summary"] = validate_summary(arguments["payload"], self.memory_snapshot(session_id)["messages"], covered)
            state["covered_sequence"] = covered
            state["summary_version"] += 1
            return True

    def set_profile_consent(self, session_id: str, allow: bool) -> None:
        with self._lock:
            state = self._get(session_id)
            if self.persistence and state.get("owner_user_id") is not None:
                self.persistence.set_profile_consent(session_id, state["owner_user_id"], allow)
            state["profile_consent"] = allow

    def profile_consent(self, session_id: str) -> bool | None:
        with self._lock:
            return self._get(session_id).get("profile_consent")

    def set_summary_consent(self, session_id: str, allow: bool) -> None:
        with self._lock:
            state = self._get(session_id)
            if self.persistence and state.get("owner_user_id") is not None:
                self.persistence.set_summary_consent(session_id, state["owner_user_id"], allow)
            if state.get("summary_model_consent", False) != allow:
                self._clear_memory(state)
                state["summary_model_consent"] = allow

    @staticmethod
    def _clear_memory(state: dict) -> None:
        state["history_revision"] += 1
        state["summary_version"] += 1
        state["summary"] = None
        state["covered_sequence"] = 0

    def add_exchange(self, session_id: str, user: str, assistant: dict) -> None:
        with self._lock:
            state = self._get(session_id)
            assistant = deepcopy(assistant)
            if self.persistence and state.get('owner_user_id') is not None:
                if not self.persistence.append_exchange(session_id, state['owner_user_id'], user, assistant):
                    return
            state["messages"].extend([
                {"role": "user", "content": user}, {"role": "assistant", "content": assistant},
            ])
            state["history_revision"] += 1
            state["updated_at"] = datetime.now(UTC).isoformat()

    @contextmanager
    def turn_context(self, session_id):
        with self._lock:
            generation = uuid4().hex
            self._get(session_id)['turn_generation'] = generation
        token = _turn_context.set((session_id, generation))
        try:
            yield
        finally:
            _turn_context.reset(token)

    def _current_turn(self, session_id):
        context = _turn_context.get()
        return context is None or context == (session_id, self._get(session_id)['turn_generation'])

    def cancel_turn(self, session_id, *, persist_memory=True):
        with self._lock:
            state = self._get(session_id)
            state['turn_generation'] = uuid4().hex
            self._invalidate_actions(state)
            self._clear_memory(state)
            if persist_memory and self.persistence and state.get("owner_user_id") is not None:
                self.persistence.invalidate_memory(session_id, state["owner_user_id"])

    def rewind(self, session_id, sequence, expected_last_request_id):
        from app.services.conversations import ConversationConflictError
        with self._lock:
            state = self._get(session_id)
            messages = state['messages']
            if (not messages or messages[-1]['content'].get('request_id') != expected_last_request_id
                    or sequence < 1 or sequence > len(messages) or sequence % 2 != 1):
                raise ConversationConflictError('Hội thoại đã thay đổi. Hãy tải lại trước khi sửa tin nhắn.')
            if self.persistence and state.get('owner_user_id') is not None:
                self.persistence.rewind(session_id, state['owner_user_id'], sequence, expected_last_request_id)
            self.cancel_turn(session_id, persist_memory=False)
            state['messages'] = messages[:sequence-1]
            state['traces'] = [t for m in state['messages'] if m['role'] == 'assistant'
                               for t in m['content'].get('tool_calls', [])][-100:]
            state['updated_at'] = datetime.now(UTC).isoformat()

    def add_trace(self, session_id: str, trace: dict) -> None:
        with self._lock:
            if not self._current_turn(session_id):
                return
            traces = self._get(session_id)["traces"]
            traces.append(deepcopy(trace))
            del traces[:-100]

    def traces(self, session_id: str, request_id: str | None = None) -> list[dict]:
        with self._lock:
            rows = self._get(session_id)["traces"]
            if request_id is not None:
                rows = [row for row in rows if row.get("request_id") == request_id]
            return deepcopy(rows)

    def prepare_action(self, session_id: str, action: str, arguments: dict) -> str:
        token = uuid4().hex[:8].upper()
        with self._lock:
            if not self._current_turn(session_id):
                raise ValueError("Lượt trả lời đã dừng; không tạo xác nhận mới")
            state = self._get(session_id)
            state["pending_actions"][token] = {
                "action": action, "arguments": deepcopy(arguments),
                "selected_student_id": state["selected_student_id"],
                "transcript_version": state["transcript_version"],
                "created_at": datetime.now(UTC).isoformat(),
            }
        return token

    def consume_action(self, session_id: str, token: str) -> dict | None:
        with self._lock:
            state = self._get(session_id)
            pending = state["pending_actions"].pop(token, None)
            if pending:
                for message in state["messages"]:
                    content = message.get("content")
                    if not isinstance(content, dict):
                        continue
                    for action in content.get("actions", []):
                        if action.get("confirmation_token") == token:
                            action["confirmation_token"] = None
            if pending and (pending["selected_student_id"] != state["selected_student_id"] or
                            pending["transcript_version"] != state["transcript_version"]):
                return None
            return pending

    def scenarios(self, session_id: str) -> list[dict]:
        with self._lock:
            return deepcopy(self._get(session_id)["scenarios"])

    def save_scenario(self, session_id: str, scenario: dict) -> dict:
        with self._lock:
            state = self._get(session_id)
            item = deepcopy(scenario)
            item["id"] = uuid4().hex[:10]
            item["transcript_version"] = state["transcript_version"]
            state["scenarios"].append(item)
            return deepcopy(item)


session_store = AdvisorSessionStore()
