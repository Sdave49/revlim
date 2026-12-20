import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig(({ mode }) => {
  const isDemo = mode === "demo" || process.env.VITE_DEMO_MODE === "true";
  return {
    base: "/",
    plugins: [react()],
    define: {
      __REVLIM_DEMO_BUILD__: JSON.stringify(isDemo),
    },
    build: {
      outDir: mode === "demo" ? "dist-demo" : "dist",
    },
    test: {
      environment: "jsdom",
    },
  };
});
