# Checking an adapted learning screen

`propose_screen_adaptation(screen, target_audience, model)` proposes wording in one
structured call without changing original content or citations. The viewer combines
this proposal with the verification function below and caches the safe result.

`verify_adapted_screen(original, adapted_points, evidence, model)` accepts proposed
wording for one existing `SlideOutline`. It does not generate content or update the UI.
Pass a configured `ChatOpenAI` instance and the original evidence map used by Trainly
(keyed by source ID, edition, PDF hash and chunk ID).

The function makes at most two structured model calls:

1. `check_meaning_preservation()` compares corresponding original/adapted points in
   one call. It checks missing information, altered meaning and added factual claims.
2. `check_screen_grounding()` sends the candidate and cited source excerpts through
   the existing, unchanged source-grounding verifier.

Both checks must pass. A negative verdict, nonempty issue list, missing evidence,
changed point count, invalid response or provider error returns an unchanged copy of
the whole original screen. There is no repair or retry loop in this workflow. SDK
transport retries follow the caller's model configuration.

Only teaching-point wording can change in an accepted result. The original screen,
title, citations, source metadata and evidence are not modified. Screen positions
remain paired; combining or splitting points is not supported in this step.

The original must already be the verified draft intended for display. Falling back
does not re-certify its correctness or resolve existing evidence gaps. Both model
checks remain fallible, and accepted adaptations still require human review.
