import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  server: {
    // While developing, send API calls to the FastAPI server.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
