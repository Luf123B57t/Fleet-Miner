## Fleet Miner UI implementation authority

When implementing or changing the Fleet Miner product UI:

### Design authority
The current Fleet Miner Figma design is the visual and UX authority:

https://www.figma.com/make/Jp5MavY87LdC8Lan5W9OHw/Fleet-Miner?t=bpBxb0KA1FHDw74S-1

Before changing a screen:
1. Read that screen from Figma using the Figma MCP/skill.
2. Inspect its design context and visual reference.
3. Preserve its hierarchy, spacing, component states, wording and interaction flow.
4. Do not redesign the screen based only on existing frontend code.

### Product behavior authority

The project Sheet and explicit product decisions define business behavior.

Do not infer product behavior only from the current repository.

When Figma and the current backend differ:
- do not silently simplify Figma to match the backend;
- first determine whether the backend should be extended/refactored;
- preserve established AI/selection contracts;
- adapt backend/API when required to support an approved UX flow.

### Existing backend authority

Existing AI algorithms remain authoritative for:
- uncertainty computation;
- novelty;
- rarity;
- diversity;
- temporal selection;
- deduplication;
- calibration semantics;
- persistence/provenance.

UX may change orchestration and API contracts but must not silently change AI mathematics.

### No fake UI behavior

Never implement:
- fake success states;
- random mock scores;
- frontend-only canonical exports;
- fake calibration readiness;
- fake model compatibility;
- fake labeling sync.

If the UI exposes an action, connect it to a real backend contract or clearly mark it unavailable.

### Implementation stack

Frontend:
React + TypeScript

Backend:
FastAPI

Frontend must communicate with backend through typed API/client boundaries.

Do not call AI-engine internals directly from React.

### Required validation

For every implemented Figma screen:
1. run relevant frontend tests;
2. run relevant backend tests;
3. launch the app;
4. compare the real browser result with Figma;
5. use Playwright for interaction/visual validation where possible.