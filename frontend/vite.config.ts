import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, relative, sep } from "node:path";

// Use content, not modification times: archives can reset file timestamps.
function sourceHashes(root: string) {
  const files = [
    "index.html",
    "package.json",
    "package-lock.json",
    "vite.config.ts",
    "tsconfig.json",
  ];
  for (const dir of ["src", "public"]) {
    for (const entry of readdirSync(join(root, dir), {
      recursive: true,
      withFileTypes: true,
    })) {
      if (entry.isFile()) {
        files.push(
          relative(root, join(entry.parentPath, entry.name))
            .split(sep)
            .join("/"),
        );
      }
    }
  }
  return Object.fromEntries(
    files.sort().map((file) => [
      file,
      createHash("sha256")
        .update(readFileSync(join(root, file)))
        .digest("hex"),
    ]),
  );
}

export default defineConfig({
  plugins: [
    react(),
    {
      name: "studio-build-sources",
      apply: "build",
      writeBundle(options, bundle) {
        const dist = options.dir!;
        const files = Object.keys(bundle).filter(
          (file) => file !== "sources.json",
        );
        const hashes = Object.fromEntries(
          files.map((name) => [
            name,
            createHash("sha256")
              .update(readFileSync(join(dist, name)))
              .digest("hex"),
          ]),
        );
        writeFileSync(join(dist, "bundle.json"), JSON.stringify(hashes));
      },
      buildStart() {
        this.emitFile({
          type: "asset",
          fileName: "sources.json",
          source: JSON.stringify(sourceHashes(process.cwd())),
        });
      },
    },
  ],
  server: {
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8767",
        changeOrigin: true,
        configure(proxy) {
          proxy.on("proxyReq", (forwarded, request) => {
            // Only rewrite a same-origin dev request. Other Origins stay denied.
            if (request.headers.origin === `http://${request.headers.host}`) {
              forwarded.setHeader("Origin", "http://127.0.0.1:8767");
            }
          });
        },
      },
    },
  },
  build: { target: "es2022" },
});
