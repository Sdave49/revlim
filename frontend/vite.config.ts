import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  build: {
    outDir: mode === "demo" ? "dist-demo" : "dist",
  },
  test: {
    environment: "node",
  },
}));
