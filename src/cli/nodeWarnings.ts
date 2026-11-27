// Node 22 prints "ExperimentalWarning: SQLite is an experimental feature and might change at any
// time" on stderr when a module loads `node:sqlite` (the KB does, in every command); later Node
// versions print nothing. The warning tells an AutoSim user nothing they can act on, and an agent
// tool that reads `autosim` output with stderr merged gets it after the JSON it parses. The CLI
// entry imports this module first, before any module that loads `node:sqlite`; every other warning
// is printed as before.

const emitWarning = process.emitWarning.bind(process) as (...args: unknown[]) => void;

process.emitWarning = ((warning: unknown, ...rest: unknown[]) => {
  const text = typeof warning === "string" ? warning : warning instanceof Error ? warning.message : "";
  if (text.startsWith("SQLite is an experimental feature")) return;
  emitWarning(warning, ...rest);
}) as typeof process.emitWarning;
