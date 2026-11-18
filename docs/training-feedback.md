# Training design feedback pass

`design_training()` runs the existing research agent and grounding verifier. If
points are rejected and retrieved evidence is available, it makes one structured
revision call, then runs the same verifier again. Revision has no retrieval tool.
There is no second revision attempt. A plan with no rejected points skips revision.

Python applies changes only to rejected point slots. Passing text and existing
citations are preserved; proposed structural changes are rejected. After revision,
all points are checked again, so a second review can still reject a previously passing point.
Remaining unsupported points are removed and their reasons become evidence gaps.

The finalizer aligns objectives with surviving points. Changed wording or removed
points invalidate the original timing estimates, which become `null`. Such plans
use neutral headings and remain explicitly incomplete pending human review.

The default audit file is `.cache/trainly/training-design-run.json` (latest run).
To preserve separate runs, choose a distinct local path:

```python
from pathlib import Path
from trainly.training_agent import design_training

plan = design_training(
    training_request, store, model,
    audit_path=Path(".cache/trainly/example-training/audit.json"),
)
```

The audit contains the original plan, retrieved evidence, initial feedback,
revision proposal, applied revision, final review and final plan. It is saved
before revision, so failures preserve the original inputs and feedback. If no
supported points remain, the existing schema cannot represent an empty plan;
the function raises an error and leaves the audit available for review.

Grounding checks are fallible. These outputs remain drafts for human review.
