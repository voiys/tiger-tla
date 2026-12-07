import { rollup } from "/tmp/cm6-bundle/node_modules/rollup/dist/es/rollup.js";
import nodeResolve from "/tmp/cm6-bundle/node_modules/@rollup/plugin-node-resolve/dist/es/index.js";
import { minify } from "/tmp/cm6-bundle/node_modules/terser/dist/bundle.min.js";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const entry = path.resolve(__dirname, "editor.mjs");
const miniMarked = path.resolve(__dirname, "mini-marked.mjs");
const outPath = path.resolve(__dirname, "../../docs/editor.bundle.js");

const bundle = await rollup({
  input: entry,
  plugins: [
    {
      name: "mini-marked-alias",
      resolveId(source) {
        if (source === "marked") return miniMarked;
        return null;
      },
    },
    nodeResolve({
      browser: true,
      modulePaths: ["/tmp/cm6-bundle/node_modules"],
    }),
  ],
  onwarn(warning, warn) {
    if (warning.code === "CIRCULAR_DEPENDENCY") return;
    warn(warning);
  },
});

const { output } = await bundle.generate({
  format: "iife",
  name: "TigerTlaEditorBundle",
  compact: true,
});
await bundle.close();

const rawCode = output[0].code;
const min = await minify(rawCode, {
  compress: { passes: 2, drop_console: false },
  mangle: true,
  format: { comments: false },
});

fs.writeFileSync(outPath, min.code, "utf8");
const gz = zlib.gzipSync(Buffer.from(min.code, "utf8"), { level: 9 });
console.log(
  `Built ${path.relative(process.cwd(), outPath)}: raw=${Buffer.byteLength(min.code)} B, gzip=${gz.length} B (${(gz.length / 1024).toFixed(1)} KB)`
);
