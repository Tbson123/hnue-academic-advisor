"""Compile validated document requests to read-only tools without another LLM.

No interpretation of question text happens here. Labels, queries, source choices
and catalog fields come from the router; each tool's normal input schema checks
the resulting arguments. Unsupported plans retain the existing planner path.
"""
from app.agents.planner_runtime import DocumentTaskContext, ExecutionPlan, PlanStep
from app.services.conversation_routing import DialogueRoute, SourceSearch
from app.services.router_plan import RouterPlanV2

SEARCH_KINDS = frozenset({'CONTENT', 'FORM', 'LINK', 'PREVIEW'})


def compile_document_plan(plan: RouterPlanV2, sources: list[dict]) -> ExecutionPlan | None:
    if (not plan.tasks or plan.clarifications or plan.conversation_reply
            or any(task.kind == 'RECORDS' for task in plan.tasks)):
        return None
    # Keep runtime source-request limits; never silently truncate requested work.
    if sum(t.kind in SEARCH_KINDS for t in plan.tasks) > 4:
        return None
    if sum(t.kind == 'CATALOG' for t in plan.tasks) > 1:
        return None
    from app.agents.academic_tools import OfficialDocumentSearchInput
    from app.services.knowledge_catalog import CatalogRequest
    urls = {item['index']: item['url'] for item in sources}
    steps = []
    for task in plan.tasks:
        binding = None
        if task.kind == 'CATALOG':
            args = CatalogRequest.model_validate(task.catalog_request.model_dump()).model_dump()
            tool = 'list_knowledge_catalog'
        elif task.kind in SEARCH_KINDS:
            mode = 'OVERVIEW' if task.scope == 'WHOLE_DOCUMENT' else 'SEARCH'
            if task.depends_on_task_ids and not task.selected_source_indexes:
                # The wire declares ordering, not an ordinal or a data pointer.
                # A missing whole-document source has an explicit structural
                # requirement; a specific query may be global or referential.
                binding = 'UNIQUE_UPSTREAM_SOURCE' if mode == 'OVERVIEW' else 'UNRESOLVED'
            args = OfficialDocumentSearchInput(query=task.request, search_intent=task.kind,
                source_urls=[urls[i] for i in task.selected_source_indexes],
                source_mode='SEARCH' if binding else mode).model_dump(mode='json')
            args['source_mode'] = mode
            tool = 'search_official_documents'
        else:
            return None
        steps.append(PlanStep(id=task.id, tool=tool, arguments=args,
            depends_on=task.depends_on_task_ids, max_retries=0,
            document_context=DocumentTaskContext(request=task.request, binding=binding)))
    return ExecutionPlan(steps=steps)


def dispatch_route(plan: RouterPlanV2, sources: list[dict]) -> DialogueRoute:
    """Aggregate presentation hints only; execution keeps every task's own scope."""
    urls = {item['index']: item['url'] for item in sources}
    selected = list(dict.fromkeys(urls[i] for t in plan.tasks for i in t.selected_source_indexes))
    # DialogueRoute is only a summary of this plan, not the executable contract.
    # Source scope is owned by the compiled per-task arguments.
    search_tasks = [t for t in plan.tasks if t.kind in SEARCH_KINDS]
    whole = bool(search_tasks) and all(t.scope == 'WHOLE_DOCUMENT' for t in search_tasks)
    return DialogueRoute(intent='BUSINESS',
        search_requests=[SourceSearch(query=t.request, search_intent=t.kind)
                         for t in search_tasks if t.scope != 'WHOLE_DOCUMENT'],
        source_urls=selected if len(selected) <= 4 else [],
        source_mode='OVERVIEW' if whole and len(selected) <= 4 else 'SEARCH',
        catalog_request=next((t.catalog_request for t in plan.tasks if t.kind == 'CATALOG'), None),
        presentation='IMAGES' if any(t.kind in {'FORM', 'PREVIEW'} for t in search_tasks) else 'TEXT')


def compile_route_documents(route: DialogueRoute, message: str) -> ExecutionPlan | None:
    """The Gemini-router fallback has shared scope, already validated upstream."""
    from app.agents.academic_tools import OfficialDocumentSearchInput
    steps = []
    if route.catalog_request:
        steps.append(PlanStep(id='catalog', tool='list_knowledge_catalog',
            arguments=route.catalog_request.model_dump(), max_retries=0))
    if route.source_mode == 'OVERVIEW' and route.source_urls:
        searches = [SourceSearch(query=message, search_intent='CONTENT')]
    else:
        searches = route.search_requests
    for i, request in enumerate(searches, 1):
        args = OfficialDocumentSearchInput(query=request.query, search_intent=request.search_intent,
            source_urls=route.source_urls, source_mode=route.source_mode).model_dump(mode='json')
        steps.append(PlanStep(id=f'source-{i}', tool='search_official_documents', arguments=args, max_retries=0))
    return ExecutionPlan(steps=steps) if steps else None
