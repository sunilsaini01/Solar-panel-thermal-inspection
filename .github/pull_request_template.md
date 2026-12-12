## What changed

<!-- What does this pull request do, and why? Link the issue it fixes, e.g. "Fixes #12". -->

## How it was tested

<!-- Commands you ran and what they showed. -->

- [ ] `python -m pytest -q` passes locally
- [ ] Full suite run with the data built (needed for changes to the pipeline, scorer or app; CI skips the data tests)
- [ ] `python scripts/verify_app.py` passes (if the scorer or the app changed)

## Results

<!-- If any metric changes, give the numbers before and after, and say which split and cohort they come from.
     Write "No change to results" otherwise. -->

## Checklist

- [ ] No test-set scoring: models and thresholds were chosen on validation data only
- [ ] No existing release in `artifacts/release/` was edited; revised outputs go to new versioned paths
- [ ] No dataset images, raw data or processed splits are committed
- [ ] README commands I added or changed were run exactly as written
- [ ] Tests added or updated for changed behaviour
