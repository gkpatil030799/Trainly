# Presentation framework audit — Step 11A.3

The current stack already provides orchestration, structured responses, UI components
and chart rendering. Keep the small application-specific evidence checks. Add only
optional source-linked labels and a bar-comparison block; avoid a parser migration.
This audit builds on the uncommitted Step 11A prototype. No AGENTS.md was present.

## Function-level decisions

| Area / functions | Current custom implementation | Established capability | Necessary custom responsibility / recommendation |
| --- | --- | --- | --- |
| `numeric_options()` | Bounded regex extraction, exact surface text, units, periods, context and uncertainty exclusions. | [quantulum3](https://github.com/nielstron/quantulum3) extracts quantities and units; it is not an existing project dependency. | **Keep.** Broader parsing would still require Trainly's source/context binding and evidence rules. No wholesale replacement. Reject unsupported sign/currency prefixes rather than extracting a positive-looking fragment. |
| `comparison_pairs()` | Permits adjacent explicit comparisons with matching units, currency and context, and distinct stated periods. | Quantity parsers can help identify quantities; a chart library plots supplied data. | **Keep.** Neither is a substitute for the application's rules about which two source values form an allowed comparison. Conservative false negatives remain acceptable. |
| `VisualBlock`, `ScreenPresentation`, `PresentationPlan` | Small renderer-independent models referencing original points and values. | [Pydantic](https://pydantic.dev/docs/validation/latest/concepts/validators/) supplies field typing, JSON schema, serialization and validation hooks. | **Keep existing Pydantic models.** Add default-empty `labels` and `bar_comparison`; no NiceGUI/ECharts options in the shared schema. Older plans remain loadable. |
| `valid_visual_block()`, `resolve_screen_presentation()` | Checks complete ordered point mapping and value/period/unit selections; resolves invalid screens to Explanation. | Pydantic can validate shapes; evidence-dependent rules need current lesson content. | **Keep.** Rejecting these at schema construction would prevent the current screen-level fallback. Revalidate against adapted wording before rendering. Reuse pair validation for charts. |
| `plan_presentation()` | One prompt, one structured response, followed by content-dependent validation. | [LangChain structured outputs](https://docs.langchain.com/oss/python/langchain/models#structured-outputs) already provide typed model responses. [LangGraph](https://docs.langchain.com/oss/python/langgraph/workflows-agents) already connects the three stages. | **Keep.** Extend the existing prompt/schema; no extra agent, LLM call, orchestration layer or repair loop. The planner selects layouts and source-extractive labels. |
| `show_numeric_block()`, `show_takeaway()`, legacy renderers | Python assembles existing cards, expansions, timelines and steppers. | NiceGUI wraps [Quasar cards](https://quasar.dev/vue-components/card/) and other native components. [ui.grid](https://nicegui.io/documentation/grid) already implements grid containers. | **Simplify.** Use `ui.grid` instead of a custom grid wrapper/CSS rule. Retain small Python functions to connect source references to components. |
| `comparison_chart_options()`, `show_value_chart()` | Previously no chart renderer; comparisons used cards only. | [NiceGUI ui.echart](https://nicegui.io/documentation/echart) exposes Apache ECharts, whose [bar charts](https://echarts.apache.org/handbook/en/how-to/chart-types/bar/basic-bar/) handle plotting, axes and scaling. | **Reuse.** One optional two-value bar chart; no manually drawn bars, SVG builder, custom JavaScript, inferred trends or percentage-change calculations. Exact source labels accompany plotted values. |
| Labels / custom CSS | Numeric headings previously displayed entire extracted sentence fragments; grid and unit/period styles were custom. | UI components handle layout; styling utilities cover spacing and typography. No library certifies the meaning of an arbitrary generated label. | **Targeted improvement.** Allow one short exact label per selected value from that value's own context. Keep full context visible and full teaching points expandable. Remove redundant grid and text-style rules; keep existing brand styles. |
| `show_sources()`, lesson conversion and composition detail panels | Preserve existing screen-level citations, metadata and complete original teaching points. | Pydantic serializes metadata; UI expansions expose it. | **Keep.** Libraries do not establish PDF factual support. Preserve exact source IDs, edition (including empty edition), PDF hash, chunk IDs and page metadata. No new provenance model. |

## Targeted implementation

- `presentation.py`: prompt v5 offers `bar_comparison`; optional `labels` are copied
  from each selected measure's own context, at word boundaries, at most 80 characters.
  Chart labels must name the same measure. Unrelated, invented or incomplete label
  mappings fall back to Explanation. No new fact-producing label generator.
- `chart_value()`: use Python's [Decimal](https://docs.python.org/3/library/decimal.html)
  for explicit conversion of already selected amounts, including accounting negatives.
  Reject malformed grouping or magnitudes beyond the browser's safe-integer range.
  Plot in the original scale; retain exact original strings as display labels.
- `learner_ui.py`: render charts using `ui.echart(..., renderer="svg")`. Category order
  follows the source pair, the numeric axis includes zero, and units/currency remain
  explicit. Render short labels as headings and keep source context as secondary text.
  Use ECharts' native axis-label wrapping and overlap handling for narrow screens.
  Full teaching points and citation panels remain available.
- Tests cover labels attached to the wrong measure, invalid values/units/periods,
  negative values, malformed chart amounts, unsupported sign notation, fallback,
  content/citation preservation and backward compatibility. Synthetic latency data
  is used only in unit tests; demonstrations use saved training content.

## Future PowerPoint compatibility

[python-pptx supports native charts](https://python-pptx.readthedocs.io/en/latest/user/charts.html).
It is already present transitively through Docling in this environment, but is not
a declared direct Trainly dependency. If editable export is implemented later, an
adapter can resolve the same block references into native chart categories/series
and text boxes. The shared model contains no ECharts configuration or UI elements.
Do not export screenshots as the editable chart model, or implement an exporter now.
No dependency or lockfile changes are needed for this step.

## Validation and limitations

Offline comparisons use the saved income statement, revenue and cash-flow examples,
the facts/dimensions concept screen, and the saved six-step process validation screen.
Before snapshots and previous presentation plans are preserved; updated layout and
label choices are mocked. There are no paid calls or regenerated upstream plans.

Source-extractive labels are not proof of semantic quality: a label could still be
unhelpful or omit context if read alone. Original context stays visible. The numeric
parser intentionally supports limited English notation and can reject valid source
statements. Period strings are checked as stated, not normalized into a full temporal
ontology. Chart coordinates use browser floating-point numbers; visible labels retain
the original precision. Upstream verified teaching points remain the factual authority;
this step does not independently re-verify PDFs or fix inherited content errors.
Screen citations are not an assertion that every citation supports every numeric value.
Actual live LLM choices and educational usefulness remain pending human review.
Charts also increase screen height: the saved comparison examples remain scrollable,
and keeping the card alternative is intentional. Do not infer that a structural or
browser pass establishes a learning-quality improvement.

Per-run plans, screenshots, before/after results and test outcomes are saved under
the existing ignored `.cache/trainly/evaluation/step-11a3-*` artifact convention.
