#!/usr/bin/env node
// The `autosim` executable (package.json `bin`). It checks the Node version against `engines.node`
// before the CLI (`index.ts`) loads: the CLI's modules import `node:sqlite`, and an older Node fails
// to resolve that import with a module-load stack trace before any code of AutoSim runs. This file
// imports nothing else, so the check runs on any Node that runs ES modules.

import { nodeVersionRefusal, requiredNode } from "../util/nodeVersion.js";

let refusal: string | null = null;
try {
  refusal = nodeVersionRefusal(process.version, requiredNode(), process.execPath);
} catch { /* package.json unreadable: the CLI starts, and `autosim doctor` reports the installation */ }
if (refusal) {
  process.stderr.write(refusal);
  process.exit(1);
}
await import("./index.js");
