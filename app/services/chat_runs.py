"""One cancellable task per conversation; independent conversations run concurrently."""
import asyncio
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Awaitable, Any


class ChatBusyError(Exception):
    pass


@dataclass
class ChatRun:
    owner: int
    turn_id: str
    task: asyncio.Task | None = None
    started: bool = False
    cancelled: bool = False
    session_id: str = ''
    progress: dict = field(default_factory=lambda: {'phase': 'STARTING', 'message': 'Đang xử lý yêu cầu.'})


_current_run = ContextVar('current_chat_run', default=None)


def report_progress(session_id: str, *, phase: str, message: str,
                    attempt: int | None = None, max_attempts: int | None = None):
    """Only the current task can update its own ephemeral progress, never chat data."""
    entry = _current_run.get()
    if entry is None or entry.session_id != session_id or entry.cancelled:
        return
    entry.progress = {'phase': phase, 'message': message,
                      'attempt': attempt, 'max_attempts': max_attempts}


class ChatRunRegistry:
    def __init__(self):
        self.active: dict[str, ChatRun] = {}
        # A cancel can arrive before its POST /chat. Bound these short-lived tickets.
        self.cancelled = deque(maxlen=128)

    def ensure_idle(self, session_id):
        if session_id in self.active:
            raise ChatBusyError('Cuộc trò chuyện này đang trả lời. Hãy dừng lượt hiện tại trước.')

    async def run(self, session_id: str, owner: int, turn_id: str,
                  work: Callable[[bool], Awaitable[Any]]):
        self.ensure_idle(session_id)
        ticket = (session_id, owner, turn_id)
        entry = ChatRun(owner, turn_id, cancelled=ticket in self.cancelled, session_id=session_id)
        if entry.cancelled:
            self.cancelled.remove(ticket)

        async def execute():
            entry.started = True
            token = _current_run.set(entry)
            try:
                return await work(entry.cancelled)
            finally:
                _current_run.reset(token)

        entry.task = asyncio.create_task(execute())
        self.active[session_id] = entry

        def completed(task):
            if self.active.get(session_id) is entry:
                self.active.pop(session_id)
            if not task.cancelled():
                task.exception()  # consume failures even if the HTTP client disconnected

        entry.task.add_done_callback(completed)
        return await asyncio.shield(entry.task)

    def progress(self, session_id: str, owner: int, turn_id: str):
        entry = self.active.get(session_id)
        if entry is None or entry.owner != owner or entry.turn_id != turn_id:
            return {'status': 'IDLE', 'turn_id': turn_id}
        return {'status': 'RUNNING', 'turn_id': turn_id, **entry.progress}

    async def cancel(self, session_id: str, owner: int, turn_id: str):
        entry = self.active.get(session_id)
        if entry is None or entry.turn_id != turn_id:
            ticket = (session_id, owner, turn_id)
            if ticket not in self.cancelled:
                self.cancelled.append(ticket)
            return False
        if entry.owner != owner:
            raise PermissionError('Không tìm thấy cuộc trò chuyện')
        if not entry.cancelled:
            entry.cancelled = True
            if entry.started:
                entry.task.cancel()
        await asyncio.shield(entry.task)
        return True


chat_runs = ChatRunRegistry()
