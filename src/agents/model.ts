// The default model of a harness, for a run whose agent names no model: the headless CLI always gets
// an explicit model, so its built-in fallback model is never used. The model comes from the
// harness's own model variable when the user set one, else from the model key of the harness's
// settings file; nothing else of that file is read or recorded.
//
//   Claude Code  ANTHROPIC_MODEL; `model` of $CLAUDE_CONFIG_DIR/settings.json (default ~/.claude)
//   Codex CLI    CODEX_MODEL; top-level `model` of $CODEX_HOME/config.toml (default ~/.codex)
//   Gemini CLI   GEMINI_MODEL; `model.name` of ~/.gemini/settings.json
//   OpenCode     `model` of $XDG_CONFIG_HOME/opencode/opencode.json (default ~/.config)
//   Pi           PI_CODING_AGENT_MODEL; `defaultProvider`/`defaultModel` of
//                $PI_CODING_AGENT_DIR/settings.json (default ~/.pi/agent)
//   Cursor CLI   none: name the model
//   Antigravity  `model` of ~/.gemini/antigravity-cli/settings.json
//   Sakana Code  SAKANA_MODEL; `model` of $SAKANA_HOME/state.json (default ~/.sakana)

import { readFileSync } from "node:fs";
import { join } from "node:path";

import type { Harness } from "./spec.js";

interface HarnessModel {
  model: string;
  /** Where the model came from: the variable name or the settings file path. */
  from: string;
}

function readJson(path: string): Record<string, unknown> | null {
  try {
    const v = JSON.parse(readFileSync(path, "utf8")) as unknown;
    return v && typeof v === "object" && !Array.isArray(v) ? v as Record<string, unknown> : null;
  } catch { return null; }
}

const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);

/** The top-level `model = "..."` of a TOML file (before its first table header), or null. */
function tomlTopLevelModel(path: string): string | null {
  let text: string;
  try { text = readFileSync(path, "utf8"); } catch { return null; }
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (line.startsWith("[")) return null;
    const m = /^model\s*=\s*(?:"([^"]+)"|'([^']+)')\s*(?:#.*)?$/.exec(line);
    if (m) return (m[1] ?? m[2] ?? "").trim() || null;
  }
  return null;
}

/** The default model of `harness` in `env` (see the header), or null. */
export function harnessDefaultModel(harness: Harness, env: NodeJS.ProcessEnv): HarnessModel | null {
  // Without HOME only the explicit directory variables point at a settings file.
  const home = env.HOME || null;
  const under = (dir: string | undefined, ...rest: string[]): string | null =>
    dir ? join(dir, ...rest) : null;
  const fromEnv = (name: string): HarnessModel | null => {
    const v = str(env[name]);
    return v ? { model: v, from: name } : null;
  };
  const fromFile = (path: string | null, pick: (j: Record<string, unknown>) => string | null): HarnessModel | null => {
    if (!path) return null;
    const j = readJson(path);
    const v = j ? pick(j) : null;
    return v ? { model: v, from: path } : null;
  };
  const homeDir = (...rest: string[]): string | null => (home ? join(home, ...rest) : null);
  switch (harness) {
    case "claude":
      return fromEnv("ANTHROPIC_MODEL")
        ?? fromFile(under(env.CLAUDE_CONFIG_DIR, "settings.json") ?? homeDir(".claude", "settings.json"), (j) => str(j.model));
    case "codex": {
      const env1 = fromEnv("CODEX_MODEL");
      if (env1) return env1;
      const path = under(env.CODEX_HOME, "config.toml") ?? homeDir(".codex", "config.toml");
      const m = path ? tomlTopLevelModel(path) : null;
      return m && path ? { model: m, from: path } : null;
    }
    case "gemini":
      return fromEnv("GEMINI_MODEL") ?? fromFile(homeDir(".gemini", "settings.json"), (j) => {
        const m = j.model;
        return str(m) ?? (m && typeof m === "object" ? str((m as Record<string, unknown>).name) : null);
      });
    case "opencode":
      return fromFile(under(env.XDG_CONFIG_HOME, "opencode", "opencode.json") ?? homeDir(".config", "opencode", "opencode.json"),
        (j) => str(j.model));
    case "pi":
      return fromEnv("PI_CODING_AGENT_MODEL")
        ?? fromFile(under(env.PI_CODING_AGENT_DIR, "settings.json") ?? homeDir(".pi", "agent", "settings.json"), (j) => {
          const model = str(j.defaultModel);
          const provider = str(j.defaultProvider);
          return model ? (provider && !model.includes("/") ? `${provider}/${model}` : model) : null;
        });
    case "cursor":
      return null;
    case "antigravity":
      return fromFile(homeDir(".gemini", "antigravity-cli", "settings.json"), (j) => str(j.model));
    case "sakana":
      return fromEnv("SAKANA_MODEL")
        ?? fromFile(under(env.SAKANA_HOME, "state.json") ?? homeDir(".sakana", "state.json"), (j) => str(j.model));
  }
}

/** Where a user sets the default model of `harness`, for the message of a run that has none. */
export function modelSettingHint(harness: Harness): string {
  switch (harness) {
    case "claude": return "`model` in ~/.claude/settings.json";
    case "codex": return "`model` in ~/.codex/config.toml";
    case "gemini": return "`model.name` in ~/.gemini/settings.json";
    case "opencode": return "`model` in ~/.config/opencode/opencode.json";
    case "pi": return "`defaultModel` in ~/.pi/agent/settings.json";
    case "cursor": return "no settings file (Cursor CLI needs the model named)";
    case "antigravity": return "`model` in ~/.gemini/antigravity-cli/settings.json";
    case "sakana": return "`SAKANA_MODEL` or `model` in ~/.sakana/state.json (set with `/model` in `sakana`)";
  }
}
