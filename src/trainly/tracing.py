"""Optional Langfuse tracing for Training Design, isolated from training execution."""

import logging
import os
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from functools import wraps
from inspect import iscoroutinefunction, signature
from pathlib import Path
from typing import Literal, ParamSpec, TypeVar, cast
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langfuse import Langfuse, LangfuseEmbedding, LangfuseSpan
from langfuse.langchain import CallbackHandler
from langgraph.config import get_config
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from pydantic import BaseModel

logger = logging.getLogger(__name__)
_callback: ContextVar[BaseCallbackHandler | None] = ContextVar(
    "trainly_trace_callback", default=None
)
_workflow_active: ContextVar[bool] = ContextVar("trainly_workflow_active", default=False)
P = ParamSpec("P")
R = TypeVar("R")
Observation = LangfuseSpan | LangfuseEmbedding


def tracing_configured() -> bool:
    if os.getenv("LANGFUSE_TRACING_ENABLED", "true").lower() in {"false", "0", "no", "off"}:
        return False
    return all(
        os.getenv(name, "").strip()
        for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
    )


def update_training_trace(
    span: Observation | None, *, output: object = None, error: BaseException | None = None
) -> None:
    if span is None:
        return
    try:
        if error is not None:
            span.update(level="ERROR", status_message=type(error).__name__)
        else:
            span.update(output=output)
    except Exception as failure:
        logger.warning("Langfuse update failed (%s); training continues", type(failure).__name__)


def add_trace_callback(
    config: RunnableConfig | None, handler: BaseCallbackHandler | None
) -> RunnableConfig | None:
    if handler is None:
        return config
    callbacks = config.get("callbacks") if config is not None else None
    existing = callbacks if isinstance(callbacks, list) else getattr(callbacks, "handlers", [])
    if any(callback is handler for callback in existing):
        return config
    try:
        return merge_configs(config, {"callbacks": [handler]})
    except Exception as failure:
        logger.warning(
            "Langfuse callback merge failed (%s); training continues", type(failure).__name__
        )
        return config


def current_callback() -> BaseCallbackHandler | None:
    handler = _callback.get()
    if handler is not None:
        return handler
    # Raw graph.invoke/stream calls carry their callback through LangGraph's context.
    try:
        callbacks = get_config().get("callbacks")
    except RuntimeError:
        return None
    handlers = callbacks if isinstance(callbacks, list) else getattr(callbacks, "handlers", [])
    return next((h for h in handlers if isinstance(h, CallbackHandler)), None)


def trace_config(config: RunnableConfig | None = None) -> RunnableConfig | None:
    return add_trace_callback(config, current_callback())


def create_trace_callback(*, client: Langfuse | None = None) -> BaseCallbackHandler | None:
    if not tracing_configured():
        return None
    try:
        if client is None:
            Langfuse()  # Initialize before selecting the project (cold start).
        handler = CallbackHandler(public_key=os.environ["LANGFUSE_PUBLIC_KEY"])
        handler.raise_error = False
        return handler
    except Exception as failure:
        logger.warning(
            "Langfuse callback setup failed (%s); work continues", type(failure).__name__
        )
        return None


@contextmanager
def workflow_trace(
    name: str,
    inputs: object = None,
    *,
    metadata: dict[str, object] | None = None,
    as_type: Literal["span", "embedding"] = "span",
) -> Iterator[tuple[Observation | None, BaseCallbackHandler | None]]:
    if not tracing_configured():
        yield None, None
        return
    manager: AbstractContextManager[Observation] | None = None
    span = None
    handler = current_callback()
    token = None
    boundary = None
    nested = _workflow_active.get() or handler is not None
    active = _workflow_active.set(True)
    try:
        # NiceGUI events can inherit the same long-lived connection span. Only
        # nested Trainly operations (or native graph callbacks) retain a parent.
        if not nested:
            boundary = otel_context.attach(otel_trace.set_span_in_context(otel_trace.INVALID_SPAN))
        client = Langfuse()
        if as_type == "embedding":
            manager = client.start_as_current_observation(
                as_type="embedding", name=name, input=inputs, metadata=metadata
            )
        elif metadata is not None:
            manager = client.start_as_current_observation(
                as_type="span", name=name, input=inputs, metadata=metadata
            )
        else:
            manager = client.start_as_current_observation(as_type="span", name=name, input=inputs)
        span = manager.__enter__()
    except Exception as failure:
        manager = None
        logger.warning("Langfuse setup failed (%s); work continues", type(failure).__name__)
    if span is not None and handler is None:
        handler = create_trace_callback(client=client)
    if handler is not None:
        token = _callback.set(handler)
    try:
        yield span, handler
    except BaseException as error:
        update_training_trace(span, error=error)
        raise
    finally:
        if token is not None:
            _callback.reset(token)
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception as failure:
                logger.warning(
                    "Langfuse cleanup failed (%s); work continues", type(failure).__name__
                )
        if boundary is not None:
            otel_context.detach(boundary)
        _workflow_active.reset(active)


@contextmanager
def training_trace(
    request: dict[str, object],
) -> Iterator[tuple[Observation | None, BaseCallbackHandler | None]]:
    with workflow_trace("training-design", request) as observation:
        yield observation


def trace_value(value: object) -> object:
    """Serialize operation summaries; provider callbacks retain full model I/O."""
    if isinstance(value, BaseModel):
        if type(value).__module__.startswith("docling"):
            return {
                "type": type(value).__name__,
                "pages": len(getattr(value, "pages", {})),
                "texts": len(getattr(value, "texts", [])),
                "tables": len(getattr(value, "tables", [])),
            }
        return value.model_dump(mode="json")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (Path, UUID)):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": len(value)}
    if is_dataclass(value) and not isinstance(value, type):
        return trace_value({field.name: getattr(value, field.name) for field in fields(value)})
    if isinstance(value, Mapping):
        return {
            str(k): trace_value(v)
            for k, v in value.items()
            if k not in {"embedding", "store", "client", "model", "config", "on_progress"}
        }
    if isinstance(value, (list, tuple)):
        return {"count": len(value), "items": [trace_value(v) for v in value[:3]]}
    return {"type": type(value).__name__}


def operation_data(value: object) -> object:
    try:
        return trace_value(value)
    except Exception:
        return {"serialization": "unavailable"}


def trace_metadata(error: BaseException | None = None, **metadata: object) -> None:
    if not tracing_configured():
        return
    try:
        if error is not None:
            Langfuse().update_current_span(
                metadata=metadata, level="ERROR", status_message=type(error).__name__
            )
        else:
            Langfuse().update_current_span(metadata=metadata)
    except Exception as failure:
        logger.warning("Langfuse metadata failed (%s); work continues", type(failure).__name__)


def trace_operation(name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Trace a synchronous operation or async UI action without changing its result."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        parameters = signature(function)

        def inputs(args: tuple[object, ...], kwargs: dict[str, object]) -> object:
            try:
                return operation_data(parameters.bind(*args, **kwargs).arguments)
            except Exception:
                return {"input": "unavailable"}

        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            if not tracing_configured():
                return function(*args, **kwargs)
            data = inputs(args, kwargs)
            with workflow_trace(name, data) as (span, _):
                result = function(*args, **kwargs)
                update_training_trace(span, output=operation_data(result))
                identifiers = {}
                output = operation_data(result)
                for record in (data, output):
                    if isinstance(record, dict):
                        records = [record, *[v for v in record.values() if isinstance(v, dict)]]
                        for item in records:
                            identifiers.update(
                                {
                                    k: v
                                    for k, v in item.items()
                                    if k.endswith("_id") or k == "screen_number"
                                }
                            )
                if identifiers:
                    trace_metadata(**identifiers)
                return result

        if not iscoroutinefunction(function):
            return wrapped

        @wraps(function)
        async def async_wrapped(*args: P.args, **kwargs: P.kwargs) -> object:
            if not tracing_configured():
                return await cast(Awaitable[object], function(*args, **kwargs))
            with workflow_trace(name, inputs(args, kwargs)) as (span, _):
                result = await cast(Awaitable[object], function(*args, **kwargs))
                update_training_trace(span, output=operation_data(result))
                return result

        return cast(Callable[P, R], async_wrapped)

    return decorate


def flush_traces() -> None:
    """Use at CLI exit / app shutdown; the SDK handles background export and shutdown."""
    if not tracing_configured():
        return
    try:
        Langfuse().flush()
    except Exception as failure:
        logger.warning("Langfuse flush failed (%s); work continues", type(failure).__name__)
