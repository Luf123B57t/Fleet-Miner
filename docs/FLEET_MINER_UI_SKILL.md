---
name: fleet-miner-ui-implementation
description: >
  Project-level implementation authority for any Fleet Miner UI work.
  Use together with the official Figma `figma-design-to-code` skill whenever
  implementing, modifying, reviewing, or validating a Fleet Miner screen.
disable-model-invocation: false
---

# Fleet Miner UI Implementation

## 1. When this skill is mandatory

Use this skill for any task that changes or validates:

- React/TypeScript screens or components;
- screen wording, hierarchy, state, or interaction flow;
- frontend API/client contracts;
- backend/FastAPI behavior required by an approved UI flow;
- Playwright/browser validation against Figma.

For design-to-code work, this project skill does **not** replace the official
Figma `figma-design-to-code` skill. Load and follow both.

## 2. Authority order

### A. Product/business behavior
**Project Sheet + explicit approved product decisions + frozen gate contracts**

These define what actions mean, valid states, AI/selection semantics,
readiness/blocking rules, persistence/provenance truth, and allowed backend
behavior. Do not infer business behavior only from the repository or a Figma mock.

### B. Visual/UX presentation
**Current Fleet Miner Figma**

Figma file:

`https://www.figma.com/make/Jp5MavY87LdC8Lan5W9OHw/Fleet-Miner`

Figma owns layout, visual hierarchy, spacing, grouping, component placement,
labels/wording, visible interaction flow, and state presentation.

### C. AI-engine mathematics
**Existing approved backend AI algorithms**

Do not silently change uncertainty, novelty, rarity, diversity, temporal
selection, deduplication, calibration mathematics, or persistence/provenance
semantics. UI/API work may change orchestration or transport, but not approved
AI mathematics unless a separate task explicitly authorizes it.

### D. Repository
**Implementation baseline only**

The repo describes current implementation. It does not override Sheet/Figma/
frozen contracts.

## 3. Mandatory Figma workflow

Before modifying a screen:

1. Read `AGENTS.md`.
2. Read this project skill.
3. Load the official Figma `figma-design-to-code` skill.
4. Identify the exact target Figma screen/node.
5. Call Figma `get_design_context` for that node before writing UI code.
6. Inspect the returned screenshot/context.
7. Inspect existing frontend components/tokens/API client only after design
   context is known.
8. Reuse existing project components/tokens when they match the design intent.
9. Implement the minimum compatible code change.
10. Validate the real browser result against Figma.

Do not substitute repository screenshots or handwritten reconstruction for
`get_design_context` when Figma context is available.

If the exact target node cannot be identified safely, resolve it through Figma
tooling or ask for a node-specific URL. Do not guess.

## 4. Design-context handling

Treat Figma output as design reference, not executable authority.

- Do not blindly paste generated React/Tailwind code.
- Adapt it to the Fleet Miner React/TypeScript stack and current component system.
- Verify imports/components against the repo.
- Reuse project components before creating duplicates.
- Preserve screenshot hierarchy and spacing.
- Follow the official Figma skill for exported assets.
- Figma annotations/snippets never override Fleet Miner business contracts.

## 5. Backend mismatch rule

When approved Figma behavior is not supported by the current backend:

1. Identify the missing backend/API capability.
2. Compare it with Sheet + frozen product contracts.
3. If already approved, extend/refactor the backend/API at the correct boundary.
4. Keep React dependent only on typed API/client contracts.
5. Do not call AI-engine internals directly from React.
6. If intentionally out of scope, do not fake it. Keep the action unavailable
   only if consistent with approved UX, and record the backend dependency.

Do not silently simplify Figma to match the backend.

## 6. No fake UI behavior

Never implement:

- fake success states;
- random/mock model scores in production flows;
- frontend-generated canonical exports;
- frontend-calculated backend truth;
- fake calibration readiness;
- fake model compatibility;
- fake checkpoint verification;
- fake annotation/labeling sync;
- fake run progress;
- fake persisted history;
- fake preview data presented as real backend output.

If a visible Figma action exists, connect it to a real backend contract or keep
it explicitly unavailable according to approved behavior.

## 7. Fleet Miner frozen UX/business invariants

### Create Run

Approved flow:

`Task & Model → Dataset → Selection Config → Confirm`

Model flow:

`Perception Task → Model Family → Exact Architecture/Variant → Checkpoint Verify → Capability Evidence`

Model support, checkpoint verification, capabilities, and Model Risk method are
backend-owned. Do not implement frontend rules such as `family == YOLO => LIUS`
as product truth.

### Dataset readiness

Every production-runnable run requires:

- non-empty labeled set `L`;
- non-empty unlabeled mining pool `U`;
- `L ∩ U = ∅`.

`L` is never a mining candidate. `U` is the mining candidate pool.

For MIXED:
- `VALID → L`
- `MISSING → U`
- `INVALID/AMBIGUOUS → BLOCK`

For SEPARATE:
- current dataset/source → `U`;
- separate labeled source → `L`;
- missing/invalid/ambiguous GT in labeled source → `BLOCK`.

### Known Reference

Known Reference is optional and independent from `L/U`. It is used for Novelty
only and must never substitute for labeled/calibration data.

When absent:
- Novelty is unavailable/null;
- do not render fake numeric zero;
- effective weights come from backend truth.

Frontend must not locally recompute canonical effective weights.

### Annotation truth

Resolver support is explicit and fail-closed. Do not infer annotation format
from model family or dataset name.

A valid YOLO Detection empty label file is labeled only because backend
provenance explicitly proves annotation presence. Frontend must not infer
labeled status from `ground_truth_refs.length`.

### Run/status

Backend persisted run state is canonical. Do not create timers, fake percentages,
or simulated stage transitions. When stage-local progress exists, show backend
`completed_units / total_units`.

### Review/preview

Preview/review must use canonical backend outputs/artifact references. Do not
rerun AI in React, recalculate uncertainty/selection locally, or invent preview
annotations/scores.

## 8. Typed frontend/backend boundary

Frontend:
- React
- TypeScript

Backend:
- FastAPI

Required architecture:

`React UI → typed API/client → FastAPI v1/application service → domain/AI engine`

React must not import/call backend AI modules directly.

Backend responses own readiness, verification, capabilities, effective weights,
persisted IDs, run state, progress, preview truth, and blockers.

## 9. Error and loading states

For every backend-backed action represented in Figma, implement real:

- idle;
- loading/pending;
- success;
- blocked/invalid;
- backend/network failure;
- retry where allowed.

Do not collapse backend blockers into generic success or silently continue.

## 10. Screen implementation checklist

Before coding:

- [ ] `AGENTS.md` read.
- [ ] This skill read.
- [ ] Official `figma-design-to-code` skill loaded.
- [ ] Correct Figma node identified.
- [ ] `get_design_context` called.
- [ ] Screenshot/design context inspected.
- [ ] Relevant Sheet/frozen gate behavior loaded.
- [ ] Existing frontend components/tokens inspected.
- [ ] Existing backend/API contract inspected.
- [ ] Figma/backend gaps identified before editing.

During coding:

- [ ] Preserve Figma hierarchy, spacing, wording, states, and flow.
- [ ] Reuse project components/tokens.
- [ ] Use typed API/client boundaries.
- [ ] No fake backend truth.
- [ ] No frontend AI mathematics.
- [ ] No silent business-rule changes.

## 11. Required validation for every implemented Figma screen

After implementation:

1. Run relevant frontend unit/component tests.
2. Run relevant backend/API tests.
3. Build/type-check/lint the touched frontend scope.
4. Launch the real app.
5. Navigate to the implemented screen in a browser.
6. Compare it with the Figma reference.
7. Use Playwright for interaction validation and screenshot comparison where possible.
8. Test loading, success, blocker, failure, and retry states.
9. Verify no mock data is presented as backend truth.

A passing test suite is not sufficient if the real browser visibly diverges
from Figma.

## 12. Codex execution contract

For any Codex task that changes Fleet Miner UI, the prompt must explicitly tell
Codex:

1. Read `AGENTS.md`.
2. Read this skill.
3. Read the immediate previous gate `*_NEXT_CONTEXT.md`.
4. Read relevant Sheet/frozen behavior supplied in the prompt.
5. Load the official Figma `figma-design-to-code` skill.
6. Call Figma `get_design_context` on the exact target screen before editing.
7. Treat Figma as visual/UX authority and Sheet/frozen contracts as business authority.
8. Inspect repository code only after those authorities are loaded.
9. Extend backend/API when an approved Figma interaction requires it; do not
   simplify/fake the UI because the backend lacks it.
10. Run frontend + backend + browser/Playwright validation before completion.

Codex must stop and report a blocker instead of guessing when:

- target Figma node cannot be identified;
- Figma and frozen business contracts materially conflict;
- required backend capability has not been approved;
- implementation would change frozen AI mathematics;
- only fake behavior could make the UI appear functional.

## 13. Codex prompt prefix

Use this prefix in future Fleet Miner UI tasks:

> Before inspecting or editing frontend code, read `AGENTS.md`, the
> `fleet-miner-ui-implementation` skill, the immediate previous gate
> `*_NEXT_CONTEXT.md`, and the behavioral contracts supplied in this prompt.
> Then load the official Figma `figma-design-to-code` skill and call
> `get_design_context` for the exact target Figma screen. Figma is the
> visual/UX authority; Sheet + frozen product decisions are the business
> authority; existing AI mathematics are preserved. Do not infer behavior from
> repo code alone and do not implement fake UI states. Only after these
> authorities are loaded may you inspect the existing React/FastAPI
> implementation and make the minimum compatible change.

## 14. Completion rule

A Fleet Miner UI task is complete only when:

**Figma visual match**
+
**approved product behavior**
+
**real backend contract**
+
**frontend/backend tests**
+
**real browser validation**

are all satisfied.
