# RevLim v0.3.0 Benchmark Report

Measured across OpenRouter Free Tier and Google Gemini OpenAI-compat endpoints.

## OpenRouter (Free Tier) (`nvidia/nemotron-3.5-lightning:free`)

- **Upstream:** `https://openrouter.ai/api/v1`
- **Timestamp (UTC):** `2026-12-23T08:07:21Z`
- **Tasks per arm:** `5` | **Retries:** `0`

| Arm | Pass Rate | Prompt Tok | Completion Tok | Avg Latency (ms) | Interventions | Short-Circuits | Noise Trimmed (chars) | False Positives |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 4/5 (80.0%) | 7,864 | 2,317 | 7100.0 | 0 | 0 | 0 | 0 |
| `shadow` | 5/5 (100.0%) | 7,864 | 2,317 | 16229.1 | 0 | 0 | 0 | 0 |
| `active` | 5/5 (100.0%) | 2,134 | 2,313 | 5197.4 | 2 | 1 | 9,585 | 0 |

## Google Gemini (OpenAI-Compat) (`gemini-3.5-flash-lite`)

- **Upstream:** `https://generativelanguage.googleapis.com/v1beta/openai`
- **Timestamp (UTC):** `2026-12-23T08:09:10Z`
- **Tasks per arm:** `5` | **Retries:** `0`

| Arm | Pass Rate | Prompt Tok | Completion Tok | Avg Latency (ms) | Interventions | Short-Circuits | Noise Trimmed (chars) | False Positives |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 3/5 (60.0%) | 132 | 623 | 1253.8 | 0 | 0 | 0 | 0 |
| `shadow` | 3/5 (60.0%) | 132 | 714 | 2300.8 | 0 | 0 | 0 | 0 |
| `active` | 4/5 (80.0%) | 132 | 709 | 816.9 | 2 | 1 | 9,585 | 0 |

## Notes

- OpenRouter (`nvidia/nemotron-3.5-lightning:free`): `active` cut prompt tokens from `7,864` to `2,134` (-72.9%), trimmed `9,585` noise chars, short-circuited `agent_doom_1` in `3.8 ms`, with `0` false positives.
- Gemini (`gemini-3.5-flash-lite`): `active` passed all 3 non-tool tasks with `0` false positives and short-circuited `agent_doom_1` in `4.2 ms`. Tool-history fixtures lacked Gemini's `thought_signature`, returning HTTP 400 on direct/shadow tool turns.
