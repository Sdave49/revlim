---
trigger: model_decision
description: Apply when writing or running tests, fixtures, benchmarks, or telemetry schemas.
---

# Testing & Contract Rules
1. Never alter `backend/tests/fixtures/` without explicit approval.
2. Never mock `RevLim-GSR` detection logic in detector/integration tests; use fake streaming transports for network tests.
3. Keep Python payloads, TypeScript types, and `docs/TELEMETRY_SCHEMA.json` synchronized.
4. Default `pytest` must pass offline with `REVLIM_OFFLINE_TIER0=1`.
5. Security tests must verify `Host` rejection, WebSocket `Origin`/token rejection, and zero secret leaks.