"""HTTP inference over the validated HW3 catalog."""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import ClientDisconnect

from scripts.rag_demo import MAX_QUERY_CHARS, PassageIndex, RagDemo

MAX_BODY_BYTES = 8 * 1024
PLATFORM_TERMS = frozenset({"bsd", "darwin", "gnu", "linux", "macos", "unix", "windows"})
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}")
LOGGER = logging.getLogger("uvicorn.error")


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class Tool(BaseModel):
    tool_id: str
    name: str
    source_url: str


class Excerpt(Tool):
    source_id: str
    text: str
    line_start: int
    line_end: int


class Recommendation(Tool):
    description_ru: str
    reason: str
    source_ids: list[str]


class SearchResponse(BaseModel):
    query_text: str
    catalog_version: str
    status: Literal["ok", "no_answer"]
    generation_used: Literal[False]
    generation_state: Literal["not_requested", "no_context"]
    recommendations: list[Recommendation]
    sources: list[Excerpt]


class CatalogCard(Tool):
    category: str
    description_ru: str


class CatalogResponse(BaseModel):
    catalog_size: int
    catalog_version: str
    tools: list[CatalogCard]


class Readiness(BaseModel):
    status: Literal["ready"]
    catalog_size: int
    catalog_version: str


@dataclass(frozen=True)
class Runtime:
    engine: RagDemo
    catalog: CatalogResponse
    descriptions: dict[str, str]
    slots: asyncio.Semaphore


@asynccontextmanager
async def lifespan(application: FastAPI):
    catalog_size = int(os.environ.get("APP_CATALOG_SIZE", "100"))
    max_inflight = int(os.environ.get("APP_MAX_INFLIGHT", "8"))
    if not 1 <= max_inflight <= 64:
        raise ValueError("APP_MAX_INFLIGHT must be between 1 and 64")
    engine = RagDemo(catalog_size=catalog_size)
    # Complete the lazy excerpt indexes at startup. Search threads only read them.
    engine.passages.update(
        (tool_id, PassageIndex(source.content, max_lines=6, ignored_terms=PLATFORM_TERMS))
        for tool_id, source in engine.sources.items()
    )
    catalog = CatalogResponse(
        catalog_size=catalog_size,
        catalog_version=engine.catalog_version,
        tools=[
            CatalogCard(
                tool_id=tool_id,
                name=tool["name"],
                category=tool["category"],
                description_ru=tool["description_ru"],
                source_url=engine.sources[tool_id].source_url,
            )
            for tool_id, tool in engine.tools.sort_index().iterrows()
        ],
    )
    application.state.runtime = Runtime(
        engine,
        catalog,
        {card.tool_id: card.description_ru for card in catalog.tools},
        asyncio.Semaphore(max_inflight),
    )
    try:
        yield
    finally:
        application.state.runtime = None


app = FastAPI(title="Engineering Tools Discovery API", version="1.0", lifespan=lifespan)


def fail(status: int, code: str, message: str, headers: dict | None = None) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message}, headers=headers)


@app.middleware("http")
async def log_request(request: Request, call_next):
    candidate = request.headers.get("x-request-id", "")
    request_id = candidate if REQUEST_ID_PATTERN.fullmatch(candidate) else uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["Cache-Control"] = "no-store"
    route = getattr(request.scope.get("route"), "path", "unmatched")
    LOGGER.info(
        json.dumps(
            {
                "event": "request",
                "route": route,
                "request_id": request_id,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        )
    )
    return response


def runtime_for(request: Request) -> Runtime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise fail(503, "not_ready", "The catalog is not ready")
    return runtime


async def read_search_query(request: Request) -> SearchQuery:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise fail(415, "unsupported_media_type", "Use application/json")
    size = request.headers.get("content-length")
    if size is not None and (not size.isdecimal() or len(size) > 10):
        raise fail(400, "invalid_body", "Invalid Content-Length")
    if size is not None and int(size) > MAX_BODY_BYTES:
        raise fail(413, "payload_too_large", "Request exceeds 8 KiB")
    body = bytearray()
    try:
        async with asyncio.timeout(3):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    raise fail(413, "payload_too_large", "Request exceeds 8 KiB")
                body.extend(chunk)
    except TimeoutError as error:
        raise fail(408, "request_timeout", "Request body deadline exceeded") from error
    except ClientDisconnect as error:
        raise fail(400, "invalid_body", "Request body was interrupted") from error
    try:
        return SearchQuery.model_validate_json(body)
    except ValidationError as error:
        raise fail(
            422, "invalid_query", f"Send a query of 1 to {MAX_QUERY_CHARS} characters"
        ) from error


@app.get("/healthz")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", responses={503: {"description": "Catalog is not ready"}})
async def readiness(request: Request) -> Readiness:
    catalog = runtime_for(request).catalog
    return Readiness(
        status="ready", catalog_size=catalog.catalog_size, catalog_version=catalog.catalog_version
    )


@app.get("/api/v1/catalog", responses={503: {"description": "Catalog is not ready"}})
async def catalog(request: Request) -> CatalogResponse:
    return runtime_for(request).catalog


@app.post(
    "/api/v1/search",
    response_model=SearchResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": SearchQuery.model_json_schema()}},
        },
    },
    responses={
        408: {"description": "Request body deadline exceeded"},
        413: {"description": "Request body exceeds 8 KiB"},
        415: {"description": "Unsupported content type"},
        422: {"description": "Invalid search query"},
        503: {"description": "Catalog is unavailable or search limit reached"},
    },
)
async def search(request: Request) -> dict:
    runtime = runtime_for(request)
    payload = await read_search_query(request)
    if runtime.slots.locked():
        raise fail(503, "overloaded", "Search is busy. Retry shortly.", {"Retry-After": "1"})
    async with runtime.slots:
        result = await run_in_threadpool(runtime.engine.answer, payload.query)
    for recommendation in result["recommendations"]:
        recommendation["description_ru"] = runtime.descriptions[recommendation["tool_id"]]
    return result
