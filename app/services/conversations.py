"""Account-owned conversation history; drafts and confirmation authority stay in RAM."""
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.models.entities import ChatConversation, ChatMessage


class ConversationConflictError(Exception):
    pass


class ConversationStorageError(Exception):
    pass


def _safe_payload(value):
    if isinstance(value, dict):
        return {key: None if key.casefold() in {
            'confirmation_token', 'api_key', 'authorization', 'access_token',
            'refresh_token', 'password', 'password_hash', 'token_hash',
        } else _safe_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_payload(item) for item in value]
    return value


def _timestamp(value):
    return (value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)).isoformat()


DEFAULT_TITLE = 'Cuộc trò chuyện mới'
TITLE_MAX_LENGTH = 120


def _metadata(row):
    return dict(session_id=row.id, owner_user_id=row.owner_user_id, title=row.title,
        title_custom=bool(row.title_custom),
        selected_student_id=row.selected_student_id, schedule_key=row.schedule_key,
        transcript_version=0, transcript_rows=0, message_count=row.message_count,
        summary_model_consent=row.summary_model_consent,
        profile_consent=row.profile_consent,
        created_at=_timestamp(row.created_at),
        updated_at=_timestamp(row.updated_at))


def _escape_like(term):
    return term.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')


def _snippet(text, terms, radius=70):
    """A short window around the first term found, with the match positions for highlighting."""
    compact = ' '.join(str(text or '').split())
    low = compact.casefold()
    positions = [(low.find(t.casefold()), len(t)) for t in terms]
    positions = [(p, n) for p, n in positions if p >= 0]
    if not positions:
        return dict(text=compact[:radius * 2], ranges=[])
    first = min(p for p, _ in positions)
    start = max(0, first - radius)
    end = min(len(compact), first + radius * 2)
    window = compact[start:end]
    ranges = []
    wlow = window.casefold()
    for t in terms:
        needle, at = t.casefold(), 0
        while (hit := wlow.find(needle, at)) >= 0 and len(ranges) < 12:
            ranges.append([hit, hit + len(t)])
            at = hit + len(t)
    ranges.sort()
    return dict(text=('…' if start > 0 else '') + window + ('…' if end < len(compact) else ''),
        ranges=[[a + (1 if start > 0 else 0), b + (1 if start > 0 else 0)] for a, b in ranges])


class ConversationRepository:
    def __init__(self, session_factory):
        self.session_factory = session_factory

    @contextmanager
    def _transaction(self):
        try:
            with self.session_factory() as db, db.begin():
                yield db
        except SQLAlchemyError:
            # Never send SQL parameters or credentials through the advisor/model error path.
            raise ConversationStorageError('Chưa lưu được cuộc trò chuyện. Vui lòng thử lại.') from None

    @staticmethod
    def _owned(db, session_id, owner_user_id, *, lock=False):
        query = select(ChatConversation).where(ChatConversation.id == session_id,
            ChatConversation.owner_user_id == owner_user_id, ChatConversation.deleted_at.is_(None))
        row = db.scalar(query.with_for_update() if lock else query)
        if row is None:
            raise PermissionError('Không tìm thấy cuộc trò chuyện')
        return row

    def ensure(self, session_id, owner_user_id, *, selected_student_id=None, schedule_key=None):
        with self._transaction() as db:
            if db.scalar(select(ChatConversation.id).where(ChatConversation.id == session_id)) is None:
                try:
                    with db.begin_nested():
                        db.add(ChatConversation(id=session_id, owner_user_id=owner_user_id,
                            selected_student_id=selected_student_id, schedule_key=schedule_key))
                        db.flush()
                except IntegrityError:
                    # A second tab may have created the same ID. Ownership still decides access.
                    pass
            return _metadata(self._owned(db, session_id, owner_user_id))

    def load(self, session_id, owner_user_id):
        with self._transaction() as db:
            if db.scalar(select(ChatConversation.id).where(ChatConversation.id == session_id)) is None:
                return None
            row = self._owned(db, session_id, owner_user_id)
            messages = db.scalars(select(ChatMessage).where(ChatMessage.conversation_id == row.id)
                .order_by(ChatMessage.sequence)).all()
            return dict(**_metadata(row), history=[dict(role=m.role,
                content=m.content_text if m.role == 'user' else m.payload) for m in messages])

    def list_owned(self, owner_user_id, student_id=None):
        with self._transaction() as db:
            query = select(ChatConversation).where(ChatConversation.owner_user_id == owner_user_id,
                ChatConversation.deleted_at.is_(None))
            if student_id is not None:
                query = query.where(ChatConversation.selected_student_id == student_id)
            return [_metadata(row) for row in db.scalars(query.order_by(
                ChatConversation.updated_at.desc(), ChatConversation.id))]

    def append_exchange(self, session_id, owner_user_id, user, assistant):
        payload = _safe_payload(assistant)
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            request_id = payload.get('request_id')
            if request_id and db.scalar(select(ChatMessage.id).where(
                ChatMessage.conversation_id == session_id, ChatMessage.request_id == request_id)):
                return False
            content = '\n'.join(filter(None, [payload.get('summary', ''),
                *(s.get('content', '') for s in payload.get('sections', []))]))
            db.add_all([
                ChatMessage(conversation_id=session_id, sequence=row.message_count+1,
                    role='user', content_text=user),
                ChatMessage(conversation_id=session_id, sequence=row.message_count+2,
                    role='assistant', content_text=content, payload=payload, request_id=request_id),
            ])
            if row.message_count == 0 and not row.title_custom:
                compact = ' '.join(user.split())
                row.title = compact[:48] + ('…' if len(compact) > 48 else '')
            row.message_count += 2
            row.history_revision += 1
            row.updated_at = datetime.now(UTC)
        return True

    def delete(self, session_id, owner_user_id):
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            row.deleted_at = datetime.now(UTC)
            self._invalidate_memory_row(row)

    def search_owned(self, owner_user_id, query, *, limit=20, snippets_per_chat=3):
        """Case-insensitive substring search over the owner's chat titles and saved message text.

        Matching is on the stored text (user questions, and the summary + sections of each answer), so
        a hit is always something the person actually saw. Diacritics are not folded: 'hoc phi' does not
        find 'học phí'. Deleted chats are never searched.
        """
        terms = [t for t in ' '.join(str(query or '').split()).split(' ') if t][:8]
        if not terms:
            return []
        # Terms are folded in Python: SQLite's lower() only folds ASCII, PostgreSQL folds Unicode either way.
        pattern = lambda column: [column.ilike(f'%{_escape_like(t.casefold())}%', escape='\\') for t in terms]
        with self._transaction() as db:
            owned = select(ChatConversation).where(ChatConversation.owner_user_id == owner_user_id,
                ChatConversation.deleted_at.is_(None))
            title_hits = {row.id: row for row in db.scalars(owned.where(*pattern(ChatConversation.title)))}
            message_rows = db.execute(
                select(ChatMessage.conversation_id, ChatMessage.sequence, ChatMessage.role, ChatMessage.content_text)
                .join(ChatConversation, ChatConversation.id == ChatMessage.conversation_id)
                .where(ChatConversation.owner_user_id == owner_user_id, ChatConversation.deleted_at.is_(None),
                       *pattern(ChatMessage.content_text))
                .order_by(ChatMessage.conversation_id, ChatMessage.sequence)).all()
            by_chat = {}
            for conversation_id, sequence, role, text in message_rows:
                by_chat.setdefault(conversation_id, []).append(dict(sequence=sequence, role=role,
                    snippet=_snippet(text, terms)))
            ids = set(title_hits) | set(by_chat)
            if not ids:
                return []
            rows = db.scalars(owned.where(ChatConversation.id.in_(ids))
                .order_by(ChatConversation.updated_at.desc(), ChatConversation.id)).all()
            results = []
            for row in rows[:limit]:
                matches = by_chat.get(row.id, [])
                results.append(dict(session_id=row.id, title=row.title, updated_at=_timestamp(row.updated_at),
                    message_count=row.message_count, title_match=row.id in title_hits,
                    match_count=len(matches), matches=matches[:snippets_per_chat]))
            return results

    def reset_context(self, session_id, owner_user_id, student_id):
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            db.execute(delete(ChatMessage).where(ChatMessage.conversation_id == row.id))
            row.message_count = 0
            row.title = 'Cuộc trò chuyện mới'
            row.selected_student_id = student_id
            self._invalidate_memory_row(row)
            row.updated_at = datetime.now(UTC)


    def rewind(self, session_id, owner_user_id, sequence, expected_last_request_id):
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            last = db.scalar(select(ChatMessage).where(ChatMessage.conversation_id == session_id,
                ChatMessage.sequence == row.message_count))
            target = db.scalar(select(ChatMessage.role).where(ChatMessage.conversation_id == session_id,
                ChatMessage.sequence == sequence))
            if (last is None or last.request_id != expected_last_request_id
                    or target != 'user' or sequence % 2 != 1):
                raise ConversationConflictError('Hội thoại đã thay đổi. Hãy tải lại trước khi sửa tin nhắn.')
            db.execute(delete(ChatMessage).where(ChatMessage.conversation_id == session_id,
                ChatMessage.sequence >= sequence))
            row.message_count = sequence - 1
            self._invalidate_memory_row(row)
            if row.message_count == 0 and not row.title_custom:
                row.title = DEFAULT_TITLE
            row.updated_at = datetime.now(UTC)

    def rename(self, session_id, owner_user_id, title):
        compact = ' '.join(str(title or '').split())
        if not compact or len(compact) > TITLE_MAX_LENGTH:
            raise ValueError(f'Tên cuộc trò chuyện phải có 1–{TITLE_MAX_LENGTH} ký tự.')
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            row.title = compact
            row.title_custom = True
            return _metadata(row)

    @staticmethod
    def _invalidate_memory_row(row):
        row.history_revision += 1
        row.summary_version += 1
        row.summary_covered_sequence = 0
        row.summary_payload = None

    def invalidate_memory(self, session_id, owner_user_id):
        """Cancel/reset tombstone: outstanding summary writes can no longer win CAS."""
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            self._invalidate_memory_row(row)

    def set_profile_consent(self, session_id, owner_user_id, allow: bool):
        """Persist the per-chat choice to use the account profile; no memory is invalidated by it."""
        if type(allow) is not bool:
            raise ValueError("Profile consent must be a boolean")
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            row.profile_consent = allow
            return _metadata(row)

    def set_summary_consent(self, session_id, owner_user_id, allow: bool):
        """Persist an explicit per-chat choice and invalidate all prior summary jobs."""
        if type(allow) is not bool:
            raise ValueError("Summary consent must be a boolean")
        with self._transaction() as db:
            row = self._owned(db, session_id, owner_user_id, lock=True)
            if row.summary_model_consent != allow:
                row.summary_model_consent = allow
                self._invalidate_memory_row(row)
            return _metadata(row)

    def memory_snapshot(self, session_id, owner_user_id):
        from app.services.conversation_memory import message_record
        with self._transaction() as db:
            # A row lock keeps revision and messages consistent with append/rewind on PG.
            row = self._owned(db, session_id, owner_user_id, lock=True)
            messages = db.scalars(select(ChatMessage).where(ChatMessage.conversation_id == row.id)
                                 .order_by(ChatMessage.sequence)).all()
            return {"history_revision": row.history_revision, "message_count": row.message_count,
                    "allow_model_summary": row.summary_model_consent,
                    "summary_version": row.summary_version, "covered_sequence": row.summary_covered_sequence,
                    "summary": row.summary_payload,
                    "messages": [message_record(message.sequence, message.role,
                        message.content_text if message.role == "user" else message.payload)
                        for message in messages]}

    def save_summary(self, session_id, owner_user_id, *, expected_history_revision,
                     expected_summary_version, covered_sequence, payload):
        """Validate provenance then atomically reject stale or concurrent model results."""
        from app.services.conversation_memory import message_record, validate_summary
        with self._transaction() as db:
            query = select(ChatConversation).where(ChatConversation.id == session_id,
                ChatConversation.owner_user_id == owner_user_id, ChatConversation.deleted_at.is_(None))
            row = db.scalar(query.with_for_update())
            if (row is None or not row.summary_model_consent or row.history_revision != expected_history_revision
                    or row.summary_version != expected_summary_version):
                return False
            if (type(covered_sequence) is not int or covered_sequence <= row.summary_covered_sequence
                    or covered_sequence > row.message_count or covered_sequence % 2):
                raise ValueError("Summary coverage must advance by complete stored exchanges")
            messages = db.scalars(select(ChatMessage).where(ChatMessage.conversation_id == row.id,
                ChatMessage.sequence <= covered_sequence).order_by(ChatMessage.sequence)).all()
            records = [message_record(message.sequence, message.role,
                message.content_text if message.role == "user" else message.payload) for message in messages]
            normalized = validate_summary(payload, records, covered_sequence)
            changed = db.execute(update(ChatConversation).where(ChatConversation.id == session_id,
                ChatConversation.owner_user_id == owner_user_id, ChatConversation.deleted_at.is_(None),
                ChatConversation.summary_model_consent.is_(True),
                ChatConversation.history_revision == expected_history_revision,
                ChatConversation.summary_version == expected_summary_version).values(
                    summary_payload=normalized, summary_covered_sequence=covered_sequence,
                    summary_version=ChatConversation.summary_version + 1)
                .execution_options(synchronize_session=False))
            return changed.rowcount == 1
