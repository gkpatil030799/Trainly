# Knowledge-base Training Design workflow

`training_workflow.py` adds exactly one executable node:

```text
START → training_design → END
```

`TrainlyState` is a `TypedDict` supporting either knowledge-base inputs
(`knowledge_base_id`, `topic`, `target_audience`, `duration_minutes`) or the existing
`training_request: TrainingRequest` input. `training_request` and `training_plan`
hold the existing Pydantic models after execution. Keys are optional at the type
level because the workflow supports two input forms; the existing Pydantic model
validates the required training fields at runtime.

The documented runtime-context mechanism injects an existing vector store and
`ChatOpenAI` model. `TrainingContext` holds those dependencies and an optional
`schema_name`. They do not belong to workflow state. For KB requests, use the same
schema and PostgreSQL environment configuration as the supplied vector store.
If `schema_name` is omitted, the resolver uses `TRAINLY_VECTOR_SCHEMA` as before.
The node creates no model or vector store; the existing KB resolver uses its
existing database connection helper for read-only index checks.

```python
from trainly.training_workflow import TrainingContext, build_training_workflow

# store and model are already initialized by the caller.
workflow = build_training_workflow()
result = workflow.invoke(
    {
        "knowledge_base_id": knowledge_base_id,
        "topic": "Equipment preparation",
        "target_audience": "New technicians",
        "duration_minutes": 10,
    },
    context=TrainingContext(store=store, model=model, schema_name=schema_name),
)
request = result["training_request"]
plan = result["training_plan"]
```

`resolve_training_request()` reuses `resolve_knowledge_base_sources()` and builds
the existing `TrainingRequest`. KB input is authoritative: if the input also
contains a prior `training_request`, its selected sources are not reused. A fresh
request is constructed from the four KB input fields and newly resolved versions.
An empty KB raises a clear error before calling the agent. Resolver failures,
including missing editions and unindexed versions, propagate without fallback.
The resolver's existing index-presence check does not certify full indexing.

Existing direct requests remain supported without a KB lookup:

```python
result = workflow.invoke(
    {"training_request": existing_request},
    context=TrainingContext(store=store, model=model),
)
```

`training_design_node()` delegates once to `design_training()`. Retrieval limits,
evidence collection, grounding verification, the optional single revision pass,
finalization and auditing remain owned by that existing function. Its errors
propagate without a wrapper retry or substitute plan. Its existing default audit
file behavior is unchanged: the latest run replaces the previous default audit.

`build_training_workflow()` only wires and compiles the graph. There is no
checkpointing, persistent graph state, background worker, additional node/agent,
UI integration or learning-experience generation. Required edition and PDF-hash
metadata must already exist; this workflow does not fill missing upload metadata.

The tests execute the real LangGraph runtime with technical fixtures. They cover
both input paths, KB source isolation, empty KBs, metadata failures, validation and
error propagation. Isolated JSON mappings/manifests test the real resolver with
mocked SQL. An additional KB-input test runs the real design/grounding/finalization
flow with mocked agent/model execution and an isolated audit file. No live provider
calls are made.

```bash
uv run pytest tests/test_training_workflow.py tests/test_training_agent.py \
    tests/test_training_revision.py tests/test_training_tools.py \
    tests/test_training_validation.py -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

Official references followed:

- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Graph API: state, nodes, edges and runtime context](https://docs.langchain.com/oss/python/langgraph/graph-api)

LangGraph was already installed through LangChain. It is now an explicit project
dependency (`langgraph>=1,<2`), with the existing locked version retained.
