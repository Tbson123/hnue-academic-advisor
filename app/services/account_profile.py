"""The part of the Settings profile that chat may use, in the shape the router was trained on.

Only three facts are mapped: cohort, program (major, else the account program) and study mode.
`year` stays None on purpose: the profile fields say it must not be inferred. Values are compacted and
lower-cased because the training dialogues carried profile values that way. Nothing else from the
profile (contact details, identity numbers) ever reaches a model through this path.
"""
from __future__ import annotations

from app.models.entities import AppUser

PROFILE_KEYS = ("cohort", "program", "study_mode", "year")
LABELS = {"cohort": "Khóa", "program": "Ngành", "study_mode": "Hệ"}


def _clean(value) -> str | None:
    if not isinstance(value, str):
        return None
    compact = " ".join(value.split())
    return compact.casefold() if compact else None


def chat_profile_from_user(user: AppUser) -> dict:
    """Router/planner profile derived from the account; empty values stay None."""
    form = user.form_profile if isinstance(user.form_profile, dict) else {}
    return {
        "cohort": _clean(form.get("cohort")),
        "program": _clean(form.get("major")) or _clean(user.program),
        "study_mode": _clean(form.get("training_mode")),
        "year": None,
    }


def has_profile(profile: dict | None) -> bool:
    return bool(profile) and any(profile.get(key) for key in PROFILE_KEYS)


def profile_summary(profile: dict | None) -> str:
    """Short human line for the consent prompt, e.g. 'Khóa k73 · Ngành công nghệ thông tin'."""
    if not has_profile(profile):
        return ""
    return " · ".join(f"{LABELS[key]} {profile[key]}" for key in ("cohort", "program", "study_mode") if profile.get(key))


def profile_for_prompt(profile: dict | None) -> dict:
    """What the planner/finalizer see: only the filled keys, so an empty profile adds nothing."""
    return {key: value for key, value in (profile or {}).items() if key in PROFILE_KEYS and value}
