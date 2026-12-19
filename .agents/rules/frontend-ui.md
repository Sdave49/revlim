---
trigger: glob
description: Enforces RevLim dark glassmorphic Control Room UI, demo mode, and schema compliance.
globs: "frontend/**/*"
---

# Frontend Standards
1. Dark glassmorphic UI with clear capability/decision badges and zero watermarked assets.
2. Support both `live` mode and `vite build --mode demo` for Vercel.
3. Zero console errors/warnings; respect `prefers-reduced-motion`.
4. Demo-mode threshold sliders must recompute in <2 ms in-browser with zero backend calls.
5. TypeScript telemetry types must match `docs/TELEMETRY_SCHEMA.json` and pass Vitest.