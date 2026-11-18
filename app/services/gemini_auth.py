"""Chọn cách xác thực Gemini: API key hoặc Vertex AI (Application Default Credentials)."""


def uses_vertex(settings) -> bool:
    return bool(getattr(settings, "google_genai_use_vertexai", False))


def gemini_configured(settings) -> bool:
    if uses_vertex(settings):
        return bool(getattr(settings, "google_cloud_project", ""))
    return bool(settings.google_api_key)


def gemini_auth_kwargs(settings) -> dict:
    if uses_vertex(settings):
        return {
            "vertexai": True,
            "project": settings.google_cloud_project,
            "location": settings.google_cloud_location,
        }
    return {"api_key": settings.google_api_key}
