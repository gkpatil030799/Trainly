# Knowledge-base training and learning-experience workflow

`training_workflow.py` connects the existing design, planning and adaptation functions:

```text
START → training_design → lesson_preparation → content_adaptation → learning_experience → END
```

`TrainlyState` is a `TypedDict` supporting either knowledge-base inputs
(`knowledge_base_id`, `topic`, `target_audience`, `duration_minutes`) or the existing
`training_request: TrainingRequest` input. `training_request`, `training_plan`,
`lesson`, `presentation_plan`, and `adapted_lesson` hold the existing Pydantic models
after execution.
Keys are optional at the type level because the workflow supports two input forms; the existing Pydantic model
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
lesson = result["lesson"]
presentation = result["presentation_plan"]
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

`prepare_lesson_node()` converts the plan with `training_plan_to_lesson()`, using
the resolved request's target audience. This deterministic node makes no model
calls. Conversion preserves ordered teaching content, citations, evidence gaps,
incomplete status and unknown duration.

After adaptation, `learning_experience_node()` calls `plan_presentation()` once
with `adapted_lesson`, the original request and the same injected model. It returns
only `presentation_plan`. Visual references therefore use the final verified
wording that NiceGUI renders; no later adaptation invalidates them. Missing inputs,
conversion failures and planner errors propagate without placeholder results or
rerunning training.

`adapt_learning_screen()` retrieves only the exact cited chunks with
`retrieve_cited_chunks()`, proposes wording with `propose_screen_adaptation()`,
and delegates both checks to the unchanged `verify_adapted_screen()`. Missing,
blank or mismatched cited evidence, invalid proposals and OpenAI errors retain
original wording. These fallbacks are logged; unexpected database/runtime errors
propagate instead of being reported as successful adaptation.

`content_adaptation_node()` processes screens sequentially on a deep lesson copy
and returns only `adapted_lesson`. The original `lesson` and `training_plan` remain
unchanged, as do citations, screen order, objectives, evidence
gaps, status and duration. It uses the same injected store and model, creates no
clients, and performs no similarity search. A successfully adapted screen normally
uses three structured calls: proposal, meaning verification and source grounding.
Rejected meaning skips grounding. This node adds no persistent adaptation cache;
invoking a new workflow run can repeat these calls. All results remain drafts for
human review; automated verification is fallible.

`build_training_workflow()` only wires and compiles the graph. There is no
checkpointing, persistent graph state, rendering or additional agent.
Required edition and PDF-hash metadata must already exist; this workflow does not
fill missing upload metadata. The NiceGUI caller reads `training_plan`, `adapted_lesson` and `presentation_plan`
and retains them in client-local storage. Its Preview Training action renders the adapted draft with
the existing lesson renderer; it writes no shared lesson file. Workflow presentation
formats are associated with screens by `screen_number`. Validated point references
select Explanation cards, comparison columns, a stepper or a timeline. Missing or
incomplete structures fall back to Explanation while preserving every point and
citation. The same single planning call supplies point-index structures after
adaptation; the added lesson-preparation node is deterministic, not another agent.
A planner failure fails the overall workflow and is shown through existing UI error
handling, even if Training Design already completed its audit.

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

## Stage events

Each of the three AI stages emits `{"stage": node_name, "status": "Running"}` immediately
before its work and `"Completed"` only after it returns successfully, using the
public `Runtime.stream_writer`. Callers may consume `stream_mode=["custom",
"updates"]` to receive progress and model updates in one run. Ordinary `invoke()`
callers retain the same results. Errors still propagate; consumers mark only the
last active stage failed. Lesson preparation appears in state updates but adds no
AI progress stage or model calls. There is no checkpointing.

See the official [LangGraph streaming documentation](https://docs.langchain.com/oss/python/langgraph/streaming).
