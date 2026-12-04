# Training Plan v2

A training request is a `PlanV2` (`platform/backend/app/contracts/plan.py`). The same object is resolved for the wizard preview, the submit check, the worker, and prediction. There is no second set of validation rules in the trainer.

## Shape

| Part | Meaning |
| --- | --- |
| `dataset_version_id` + `dataset_scope` | Immutable dataset version and optional class/group/metadata filters. |
| `task.type` | `single` or `multilabel`. Multilabel keeps the per-label binary classifiers and validation-set thresholds. |
| `representation.kind` | `features` or `scalogram`. Scalogram means CWT + CNN and has no feature-selection step. |
| `representation.features` | One family (`manual`, `compound`, `custom`), channels, per-group channel/feature settings, optional custom code. |
| `preprocessing.steps` | Ordered chain: trim, detrend, bandpass, notch, resample, clip, normalize, custom. `trim` is first, `normalize` last. |
| `split` | Strategy, ratios, gap, CV folds, seed. Splits are assigned per source file/group. |
| `model` | Catalog model id, typed parameters, search mode/budget/space. |
| `seed` | Used by the split, estimator, search, and CNN. |

`PlanV2` is version 2. Old `TrainingPlan` records remain readable, but are not retryable and cannot be submitted by the wizard.

## Preview

`GET /api/v1/datasets/{id}/plan-schema` returns the dataset-specific controls, limits, defaults, and disabled reasons.

`POST /api/v1/datasets/{id}/plan-preview` resolves a draft without extracting features. It returns dimension, window, counts, per-class counts, warnings, blockers, and a rough fit estimate. Blockers are returned in the preview; `POST /api/v1/jobs` rejects a blocked plan with a 422 carrying `code` and `field`.

## Custom code

Only preprocessing transforms and custom feature extraction may contain code. The API is:

```python
def transform(x, fs, meta):      # x -> same shape
def extract(x, fs, meta):        # x -> dict[str, float]
```

`np` is the only preloaded module. Imports, `while`, file/network access, dunder attributes, and nested functions are rejected by the AST guard. The snippet runs in a child process with CPU, memory, wall-clock, and file-size limits. The normalized source and sha256 are stored in the plan and artifact; prediction uses the stored source, never a new one.

## Split and leakage

`app/ml/splits.py` assigns every source file/group to exactly one split. A file that contains multiple label combinations cannot leak into another split. `file_temporal` splits inside each file; `file_disjoint` holds out whole files/groups; `random_grouped` shuffles groups with the given seed. Multilabel only allows the first two.

## Prediction

Every route cuts the input into model windows, applies the stored preprocessing chain, extracts features/scalograms, and aggregates window decisions. A single-label request with 40,000 rows is 20 windows of 2,048, not one giant window.

## CWT cost

The scalogram route supports two CWT engines. `pywt` is the compatibility path: it calls `pywt.cwt` per channel/window with the FFT convolution method and a small thread pool (`A6_SCALOGRAM_WORKERS`). `ptwt` is the preferred path for new training: it is a PyTorch port of the same PyWavelets CWT, takes a batch of `window × channel` rows, and can run on CUDA (`A6_SCALOGRAM_DEVICE=auto|cuda|cpu`). The chosen engine is stored in the artifact so prediction is reproducible. Batch size is controlled by `A6_SCALOGRAM_BATCH_ROWS`; the largest remaining win is caching scalograms across hyperparameter searches.

## Limits

Defaults: 20,000 features, 200,000 training windows, 64 channels, 2s trim, 3s/512MB custom code. They are enforced by the resolver, not by the browser.

## Assistant and the draft

The wizard publishes its current `PlanV2`, the active step, and a revision hash
with each assistant message (`step`, `plan_draft`, `draft_rev`, ≤64 KB). The
server attaches that draft to the tool context:

- `propose_plan_patch` accepts only `[{path, value}]` and mutates the request's
  draft, not a copy the model reconstructed. Allowed roots are `name`, `seed`,
  `dataset_scope`, `task`, `representation`, `preprocessing`, `split`, `model`.
  The candidate is resolved before returning; blockers come back with their code
  and the step that owns them. The response includes `changes` computed by
  diffing the draft, and `base_rev`.
- `preview_plan` without a `plan` previews the request's draft.
- `suggest_training_plan` builds a whole plan and reports its diff against the
  draft, so applying it never silently discards edits the user made.
- `validate_custom_code` runs on a real window from the dataset when one is
  available and reports `origin`; `propose_custom_code` returns the validated
  snippet plus a sample of its output.

Applying a proposal rewrites the draft, then the normal preview decides: if a
blocker appears, the wizard jumps to `blocker.step`. The assistant never submits.

The system prompt owns the background a fresh model needs: pipeline order,
split/leakage rules, the custom-code API surface, and known dataset traps
(HUST `fs` is shaft frequency not sampling rate, run-up data must be excluded,
MCC5 `raw`/`normalized` are compound descriptors, A6 DAQ layout).

