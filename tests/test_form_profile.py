"""Optional profile values stay validated, clearable and owned by the session account."""
from contextlib import asynccontextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import fastapi.dependencies.utils
import fastapi.routing
import httpx
import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.admin_accounts import router as admin_accounts_router
from app.api.notifications import router
from app.core.database import Base, get_db
from app.models.entities import AppUser
from app.services.auth import issue_session
from app.services.form_profile import (
    FormProfile, PROFILE_FIELDS, PROFILE_KEY_FIELDS, ProfileKey, profile_values,
)
from tests.test_postgres_storage import pg_target


ACCOUNT = {"full_name": "Sinh viên giả lập", "username": "profile_owner",
    "email": "stu900000001@hnue.edu.vn", "program": "Công nghệ thông tin"}
OPTIONAL = {
    "date_of_birth": "2005-02-03", "place_of_birth": "Nơi sinh giả lập",
    "phone_number": "+84 900 000 001", "permanent_address": "Địa chỉ giả lập",
    "class_name": "Lớp thử", "cohort": "Khóa thử", "faculty": "Khoa thử", "major": "Ngành thử",
    "nationality": "Quốc tịch thử", "gender": "Tự khai", "enrollment_date": "2023-09-01",
    "expected_graduation_date": "2027-06-30", "student_card_number": "THẺ-THỬ",
    "training_mode": "Hình thức thử", "course_duration_years": "4",
    "national_id_number": "GIẤY-TỜ-GIẢ-LẬP", "national_id_issue_date": "2022-10-01",
    "national_id_issue_place": "Nơi cấp thử",
}


def test_profile_contract_is_optional_bounded_and_does_not_infer_major():
    assert FormProfile().model_dump(exclude_none=True) == {}
    assert set(FormProfile.model_fields) == set(OPTIONAL)
    assert {item["key"] for item in PROFILE_KEY_FIELDS} == set(get_args(ProfileKey))
    assert len(PROFILE_FIELDS) == 18 and len(PROFILE_KEY_FIELDS) == 21
    assert all(item["max_length"] > 0 for item in PROFILE_KEY_FIELDS)
    assert {item["key"] for item in PROFILE_FIELDS if item["sensitive"]} == {
        "national_id_number", "national_id_issue_date", "national_id_issue_place"}
    values = profile_values(SimpleNamespace(full_name="  Sinh viên  ", email=None,
        student_id="900000001", program="Công nghệ thông tin", form_profile={"major": " ", "unknown": "hidden"}))
    assert values == {"full_name": "Sinh viên", "student_id": "900000001"}


@pytest.mark.parametrize("field", list(OPTIONAL))
def test_each_optional_field_trims_clears_and_rejects_excessive_length(field):
    expected = OPTIONAL[field]
    assert FormProfile.model_validate({field: " " + expected + " "}).model_dump(exclude_none=True) == {field: expected}
    assert FormProfile.model_validate({field: " \n\t "}).model_dump(exclude_none=True) == {}
    limit = next(item["max_length"] for item in PROFILE_FIELDS if item["key"] == field)
    with pytest.raises(ValidationError):
        FormProfile.model_validate({field: "x" * (limit + 1)})


@pytest.mark.parametrize("bad_date", ["2025-02-29", "2005-13-01", "2005-00-01", "03/02/2005", "20050203", "private-sentinel"])
def test_dates_are_real_iso_dates_and_custom_error_does_not_embed_values(bad_date):
    with pytest.raises(ValidationError) as error:
        FormProfile(date_of_birth=bad_date)
    assert bad_date not in str(error.value)
    assert FormProfile(date_of_birth="2004-02-29").date_of_birth == "2004-02-29"


@pytest.mark.parametrize("bad", [{"owner_id": 42}, {"phone_number": 123}, {"date_of_birth": True}, {"major": ["nested"]}])
def test_profile_rejects_unknown_keys_and_non_string_values(bad):
    with pytest.raises(ValidationError):
        FormProfile.model_validate(bad)


@pytest.mark.parametrize("control", ["\x00", "\x01", "\t", "\r"])
def test_optional_text_rejects_embedded_control_chars_without_echoing_value(control):
    sentinel = "PRIVATE_PREFIX" + control + "PRIVATE_SUFFIX"
    with pytest.raises(ValidationError) as error:
        FormProfile(permanent_address=sentinel)
    assert "PRIVATE_PREFIX" not in str(error.value)
    assert FormProfile(permanent_address=" Dòng một\nDòng hai ").permanent_address == "Dòng một\nDòng hai"


@asynccontextmanager
async def profile_api(monkeypatch):
    engine = sa.create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    app = FastAPI()
    app.include_router(router)
    app.include_router(admin_accounts_router)

    async def db_override():
        with sessions() as db:
            yield db

    async def run_inline(function, /, *args, **kwargs):
        return function(*args, **kwargs)

    # Match existing ASGI tests' Python 3.14 worker-thread workaround.
    monkeypatch.setattr(fastapi.routing, "run_in_threadpool", run_inline)
    monkeypatch.setattr(fastapi.dependencies.utils, "run_in_threadpool", run_inline)
    app.dependency_overrides[get_db] = db_override
    with sessions() as db:
        first = AppUser(username=ACCOUNT["username"], password_hash="synthetic-only",
            full_name=ACCOUNT["full_name"], email=ACCOUNT["email"], student_id="900000001")
        other = AppUser(username="profile_other", password_hash="synthetic-only",
            full_name="Người khác", email="stu900000002@hnue.edu.vn", student_id="900000002")
        admin = AppUser(username="profile_admin", password_hash="synthetic-only", role="ADMIN")
        db.add_all([first, other, admin])
        db.commit()
        tokens = [issue_session(db, user, 1)[0] for user in (first, other, admin)]
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            client.headers["Authorization"] = f"Bearer {tokens[0]}"
            yield client, sessions, tokens
    finally:
        engine.dispose()


@pytest.mark.asyncio
async def test_profile_save_survives_new_sessions_omission_preserves_and_replacement_clears(monkeypatch):
    async with profile_api(monkeypatch) as (client, sessions, _):
        saved = await client.patch("/api/auth/profile", json={**ACCOUNT, "form_profile": OPTIONAL})
        assert saved.status_code == 200, saved.text
        assert saved.json()["form_profile"] == OPTIONAL
        assert saved.headers["cache-control"] == "no-store"
        with sessions() as db:
            stored = db.scalar(sa.select(AppUser).where(AppUser.username == ACCOUNT["username"]))
            assert stored.form_profile == OPTIONAL
        preserved = await client.patch("/api/auth/profile", json=ACCOUNT)
        assert preserved.json()["form_profile"] == OPTIONAL
        replaced = await client.patch("/api/auth/profile", json={**ACCOUNT, "form_profile": {"major": "  Ngành mới  ", "phone_number": " "}})
        assert replaced.json()["form_profile"] == {"major": "Ngành mới"}
        assert (await client.get("/api/auth/me")).json()["form_profile"] == {"major": "Ngành mới"}
        for cleared in ({}, None):
            await client.patch("/api/auth/profile", json={**ACCOUNT, "form_profile": OPTIONAL})
            response = await client.patch("/api/auth/profile", json={**ACCOUNT, "form_profile": cleared})
            assert response.status_code == 200 and response.json()["form_profile"] == {}


@pytest.mark.asyncio
async def test_metadata_and_profile_require_auth_and_owner_cannot_be_selected(monkeypatch):
    async with profile_api(monkeypatch) as (client, sessions, tokens):
        metadata = await client.get("/api/auth/profile-fields")
        assert metadata.status_code == 200 and metadata.json() == {"fields": PROFILE_FIELDS}
        assert metadata.headers["cache-control"] == "no-store"
        await client.patch("/api/auth/profile", json={**ACCOUNT, "form_profile": OPTIONAL})
        rejected = await client.patch("/api/auth/profile", json={**ACCOUNT, "owner_id": 2, "form_profile": {"major": "wrong owner"}})
        assert rejected.status_code == 422
        client.headers["Authorization"] = f"Bearer {tokens[1]}"
        other = await client.get("/api/auth/me?owner_id=1")
        assert other.status_code == 200 and other.json()["form_profile"] == {}
        assert other.json()["student_id"] == "900000002"
        changed = await client.patch("/api/auth/profile", json={
            **ACCOUNT, "username": "profile_other", "email": "stu900000002@hnue.edu.vn",
            "form_profile": {"major": "Other major"}})
        assert changed.status_code == 200
        client.headers["Authorization"] = f"Bearer {tokens[0]}"
        assert (await client.get("/api/auth/me")).json()["form_profile"] == OPTIONAL
        client.headers["Authorization"] = f"Bearer {tokens[2]}"
        listing = await client.get("/api/admin/accounts")
        assert listing.status_code == 200
        assert all("form_profile" not in row for row in listing.json()["items"])
        client.headers.pop("Authorization")
        for method, path, body in [("GET", "/api/auth/me", None), ("GET", "/api/auth/profile-fields", None),
                ("PATCH", "/api/auth/profile", ACCOUNT)]:
            assert (await client.request(method, path, json=body)).status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"owner_id": 2}, {"date_of_birth": "2025-02-29"}, {"phone_number": "x" * 41}, {"major": 123},
    {"permanent_address": "private\x00address"}])
async def test_invalid_profile_never_mutates_existing_account(monkeypatch, bad):
    async with profile_api(monkeypatch) as (client, _, _):
        await client.patch("/api/auth/profile", json={**ACCOUNT, "form_profile": OPTIONAL})
        response = await client.patch("/api/auth/profile", json={**ACCOUNT, "full_name": "Must not persist", "form_profile": bad})
        assert response.status_code == 422
        current = (await client.get("/api/auth/me")).json()
        assert current["full_name"] == ACCOUNT["full_name"] and current["form_profile"] == OPTIONAL


def run_upgrade(connection):
    path = Path(__file__).resolve().parents[1] / "alembic/versions/0008_form_profile.py"
    spec = spec_from_file_location("form_profile_migration", path)
    migration = module_from_spec(spec)
    spec.loader.exec_module(migration)
    with Operations.context(MigrationContext.configure(connection)):
        migration.upgrade()


def check_migration(engine, *, fresh):
    if fresh:
        Base.metadata.create_all(engine)
    else:
        with engine.begin() as connection:
            connection.execute(sa.text("CREATE TABLE app_users (id INTEGER PRIMARY KEY, username VARCHAR(80), password_hash VARCHAR(255))"))
    with engine.begin() as connection:
        if fresh:
            connection.execute(AppUser.__table__.insert().values(id=42, username="old-owner", password_hash="old-hash"))
        else:
            connection.execute(sa.text("INSERT INTO app_users (id,username,password_hash) VALUES (42,'old-owner','old-hash')"))
        run_upgrade(connection)
        run_upgrade(connection)
        user_table = sa.Table("app_users", sa.MetaData(), autoload_with=connection)
        old = connection.execute(sa.select(user_table).where(user_table.c.id == 42)).mappings().one()
        assert old["username"] == "old-owner" and old["password_hash"] == "old-hash"
        assert old["form_profile"] is None
        connection.execute(user_table.update().where(user_table.c.id == 42).values(form_profile=OPTIONAL))
    with engine.connect() as connection:
        assert connection.scalar(sa.select(user_table.c.form_profile).where(user_table.c.id == 42)) == OPTIONAL


@pytest.mark.parametrize("fresh", [False, True])
def test_additive_sqlite_migration_preserves_old_accounts_and_optional_json(tmp_path, fresh):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'profile-migration.db'}")
    try:
        check_migration(engine, fresh=fresh)
    finally:
        engine.dispose()


@pytest.mark.parametrize("fresh", [False, True])
def test_additive_postgres_migration_preserves_old_accounts_and_optional_json(pg_target, fresh):
    url, schema = pg_target
    admin = sa.create_engine(url, hide_parameters=True)
    with admin.begin() as connection:
        connection.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
    admin.dispose()
    engine = sa.create_engine(url.set(query={"options": f"-csearch_path={schema}"}), hide_parameters=True)
    try:
        check_migration(engine, fresh=fresh)
    finally:
        engine.dispose()
