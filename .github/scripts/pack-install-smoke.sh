#!/usr/bin/env bash
# Install AutoSim outside any checkout and run it on an application directory that lives outside
# the installed package. Steps, each of which must succeed:
#   1. install the package into a fresh npm prefix (from `npm pack` of this checkout, a given .tgz,
#      or a Git URL) and record a checksum of every installed file;
#   2. autosim --version, autosim setup, autosim doctor;
#   3. copy the example application out of the package, make its wave data, and write a new
#      application directory from that data with autosim problem new;
#   4. autosim run --app on it: two iterations, the CI persistence stub (.github/scripts/persistence-agent.cjs, no provider call), the
#      subprocess evaluator; autosim doctor --app; the example application's reference program
#      scored on its staged data (core profile only);
#   5. check that no installed file changed, that the agent adapters are executable, that
#      autosim viz ui serves the viewer and the run's data without changing the run directory, and
#      that the run recorded the package and the application directory.
#
# Usage: pack-install-smoke.sh <work dir> [<package source>]
#   <package source>  a .tgz from npm pack, or a Git URL (git+file:///path#branch,
#                     github:owner/repo#branch). Default: npm pack of this checkout.
# Environment:
#   SMOKE_SETUP_ARGS  extra arguments of autosim setup (for example "--installer pip")
#   SMOKE_PYTHON      skip autosim setup and use this interpreter (exported as AUTOSIM_EVAL_PYTHON)
#   SMOKE_JULIA=1     also run autosim setup --extras julia and evaluate a Julia persistence program
#                     on the application (Linux with a working bubblewrap: the evaluator refuses
#                     Julia candidates without it); the Julia depot is JULIA_DEPOT_PATH, default
#                     <work dir>/julia-depot
set -euo pipefail

work="$(mkdir -p "$1" && cd "$1" && pwd)"
source_arg="${2:-}"
here="$(cd "$(dirname "$0")/../.." && pwd)"
log() { printf '[smoke] %s\n' "$*"; }

prefix="$work/prefix"
rm -rf "$prefix" "$work/damped-wave" "$work/project" "$work/run" "$work/config" "$work/skills-out" "$work/persistence-agent.cjs"
mkdir -p "$prefix"
# Configuration, caches and the Python environment stay inside the work directory.
export XDG_CONFIG_HOME="$work/config" XDG_CACHE_HOME="$work/cache" npm_config_cache="$work/npm-cache"
export npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false
unset AUTOSIM_APP_DIR AUTOSIM_EVAL_PYDIR

# 1. Install.
if [ -z "$source_arg" ]; then
  log "npm pack $here"
  source_arg="$(cd "$here" && npm pack --silent --pack-destination "$work" | tail -n 1)"
  source_arg="$work/$source_arg"
fi
log "npm install -g $source_arg (prefix $prefix)"
npm install --global --prefix "$prefix" "$source_arg" >"$work/npm-install.log" 2>&1 \
  || { tail -n 40 "$work/npm-install.log"; exit 1; }
autosim="$prefix/bin/autosim"
pkg="$(cd "$prefix/lib/node_modules/@sakana-ai/autosim" && pwd)"
manifest() { (cd "$pkg" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256); }
manifest >"$work/manifest-before.txt"
log "installed $(wc -l <"$work/manifest-before.txt" | tr -d ' ') files in $pkg"

# 2. Version, setup, doctor. The commands run from the work directory, outside the package.
cd "$work"
version="$("$autosim" --version)"
expected="$(node -p "require('$pkg/package.json').version")"
[ "$version" = "$expected" ] || { echo "autosim --version printed '$version', package.json says '$expected'" >&2; exit 1; }
log "autosim --version: $version"
if [ -n "${SMOKE_PYTHON:-}" ]; then
  export AUTOSIM_EVAL_PYTHON="$SMOKE_PYTHON"
  log "setup skipped; AUTOSIM_EVAL_PYTHON=$AUTOSIM_EVAL_PYTHON"
else
  unset AUTOSIM_EVAL_PYTHON
  # shellcheck disable=SC2086
  "$autosim" setup ${SMOKE_SETUP_ARGS:-}
fi
"$autosim" doctor

# 3. The example application, copied out of the package, makes the wave data; problem new writes a
#    new application directory from that data.
"$autosim" example copy "$work/damped-wave" >/dev/null
[ -f "$work/damped-wave/.gitignore" ] || { echo "autosim example copy wrote no .gitignore" >&2; exit 1; }
[ ! -e "$work/damped-wave/agents" ] || { echo "autosim example copy unexpectedly created agents/" >&2; exit 1; }
python="$(node -p "JSON.parse(require('fs').readFileSync('$XDG_CONFIG_HOME/autosim/python.json','utf8')).python" 2>/dev/null || true)"
python="${AUTOSIM_EVAL_PYTHON:-$python}"
mkdir -p "$work/data"
"$python" - "$work/damped-wave/autosim/tools/stage_damped_wave.py" "$work/data/wave.npz" <<'PY'
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("stage_damped_wave", sys.argv[1])
wave = importlib.util.module_from_spec(spec); spec.loader.exec_module(wave)
fields, scalars = zip(*(wave.trajectories(split, n) for split, n in wave.SPLITS.items()))
displacement = np.concatenate(fields)[..., 0]  # [trajectory, time, y, x]
s = np.concatenate(scalars)
np.savez(sys.argv[2], displacement=displacement, damping=s[:, 0], speed=s[:, 1])
print(f"[smoke] wave data {displacement.shape} -> {sys.argv[2]}")
PY
cat >"$work/data/draft.json" <<'JSON'
{"schema": "autosim-problem/1", "id": "custom_wave",
 "description": "A damped wave travelling along x on a 4 x 16 grid; one trajectory per damping and speed.",
 "fields": {"displacement": {"unit": "1", "description": "wave displacement"}},
 "scalars": {"damping": {"unit": "1/s", "description": "damping rate"}, "speed": {"unit": "rad/s", "description": "phase speed"}},
 "dt": 0.1,
 "windows": {"input": 4, "horizon": 8, "perTrajectory": "all"},
 "split": {"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.25}}}
JSON
mkdir -p "$work/project"
app="$work/project/autosim"
"$autosim" problem new --data "$work/data/wave.npz" --draft "$work/data/draft.json" --out "$app"
grep -qx 'data/\*/trajectories.npz' "$app/.gitignore" || { echo "problem new wrote no .gitignore for its data" >&2; exit 1; }

# 4. A short run with the CI scripted persistence stub: it answers each call kind with a fixed reply
#    and writes a persistence program; no provider is called. Copied into $work so it sits outside
#    the checkout and works under Linux bubblewrap (AUTOSIM_AGENT_SANDBOX=on).
agent="$work/persistence-agent.cjs"
cp "$here/.github/scripts/persistence-agent.cjs" "$agent"
chmod +x "$agent"
[ -x "$agent" ] || { echo "failed to stage executable $agent" >&2; exit 1; }
export AUTOSIM_AGENT_SANDBOX="${AUTOSIM_AGENT_SANDBOX:-none}"
"$autosim" run --app "$app" --datasets custom_wave --agent "$agent" --iterations 2 --kb "$work/run/kb.sqlite"
"$autosim" doctor --app "$app"

# 4a. The example application itself, on the core profile: its data staged into its copy, its
#     reference program scored by the evaluator at a near-zero error.
example="$work/damped-wave/autosim"
eval "$("$autosim" setup --show)"
"$AUTOSIM_EVAL_PYTHON" "$example/tools/stage_damped_wave.py" "$example/data" >/dev/null
"$autosim" doctor --app "$example" | grep -E "^(pass|warn|fail) +application"
"$autosim" evaluate --app "$example" --datasets damped_wave \
  --program "$example/tools/reference_damped_wave.py" >"$work/example-eval.json" || true
node -e 'const r=JSON.parse(require("fs").readFileSync(process.argv[1],"utf8")); const v=r.scored ? r.evaluation?.valRmse : undefined;
  if (!(v < 1e-3)) { console.error("[smoke] example reference not scored near zero: " + JSON.stringify(r).slice(0, 400)); process.exit(1); }
  console.log("[smoke] example: reference program scored, valRmse " + v.toExponential(2));' "$work/example-eval.json"
unset AUTOSIM_EVAL_PYDIR
[ -n "${SMOKE_PYTHON:-}" ] || unset AUTOSIM_EVAL_PYTHON

# 4b. Julia (optional): the julia extra, then one Julia program scored by the real evaluator.
if [ "${SMOKE_JULIA:-0}" = 1 ]; then
  export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-$work/julia-depot}"
  export AUTOSIM_JULIA_DEPOT="$JULIA_DEPOT_PATH"
  started=$(date +%s)
  # shellcheck disable=SC2086
  "$autosim" setup ${SMOKE_SETUP_ARGS:-} --extras julia
  log "julia extra in $(( $(date +%s) - started )) s; depot $(du -sh "$JULIA_DEPOT_PATH" | cut -f1)"
  cat >"$work/persist.jl" <<'JL'
# Persistence: every step repeats the last input frame.
function rollout(initial_window, scalars, dt, n_steps)
    rest = ntuple(_ -> Colon(), ndims(initial_window) - 1)
    last = initial_window[end:end, rest...]
    return repeat(last, n_steps, ntuple(_ -> 1, ndims(initial_window) - 1)...)
end
JL
  "$autosim" evaluate --app "$app" --datasets custom_wave \
    --program "$work/persist.jl" >"$work/julia-eval.json" || true
  node -e 'const r=JSON.parse(require("fs").readFileSync(process.argv[1],"utf8")); const v=r.scored ? r.evaluation?.valRmse : undefined;
    if (!Number.isFinite(v)) { console.error("[smoke] the Julia program was not scored: " + JSON.stringify(r).slice(0, 400)); process.exit(1); }
    console.log("[smoke] julia: persistence scored, valRmse " + v.toPrecision(4));' "$work/julia-eval.json"
  "$autosim" doctor --app "$app" | grep -E "^(pass|warn|info|fail) +julia"
fi

# 5. Checks.
manifest >"$work/manifest-after.txt"
if ! diff -u "$work/manifest-before.txt" "$work/manifest-after.txt" >"$work/manifest.diff"; then
  echo "the installed package changed:" >&2; head -n 40 "$work/manifest.diff" >&2; exit 1
fi
log "installed package unchanged ($(wc -l <"$work/manifest-after.txt" | tr -d ' ') files)"
# Files that setup, doctor, skills and the agent resolution read from the installed package.
for f in py/requirements.txt py/requirements-media.txt py/requirements-julia.txt py/julia-packages.json \
         viewer/index.html viewer/js/app.js adapters/headless.sh examples/damped-wave/autosim/__init__.py \
         skills/autosim-quickstart/SKILL.md skills/autosim-prepare-data/SKILL.md skills/autosim-search/SKILL.md \
         skills/autosim-find-literature/SKILL.md LICENSE; do
  [ -f "$pkg/$f" ] || { echo "the installed package lacks $f" >&2; exit 1; }
done
"$autosim" skills list --json >/dev/null
"$autosim" skills install --dir "$work/skills-out" >/dev/null
for s in autosim-quickstart autosim-prepare-data autosim-search autosim-find-literature; do
  [ -f "$work/skills-out/$s/SKILL.md" ] || { echo "autosim skills install missed $s" >&2; exit 1; }
done
[ -x "$pkg/adapters/headless.sh" ] || { echo "adapters/headless.sh is not executable" >&2; exit 1; }
[ -x "$pkg/node_modules/.bin/headless" ] || [ -x "$pkg/../.bin/headless" ] || [ -x "$pkg/../../.bin/headless" ] \
  || { echo "the headless CLI dependency is not installed with the package" >&2; exit 1; }
log "adapters: $(cd "$pkg/adapters" && ls | tr '\n' ' ')"
# Default analysis-content generation on the smoke run.
for f in analysis-content/discoveries.md analysis-content/parameters.json analysis-content/provenance.json; do
  [ -f "$work/run/$f" ] || { echo "smoke run lacks $f" >&2; exit 1; }
done
# The viewer: autosim viz ui serves the page and the run's data on 127.0.0.1 (no browser), writes its
# cache under TMPDIR and leaves the run directory unchanged.
run_files() { (cd "$work/run" && find . -type f -exec cksum {} + | sort); }
run_before="$(run_files)"
mkdir -p "$work/tmp"
TMPDIR="$work/tmp" "$autosim" viz ui --headless "$work/run" >"$work/viz-ui.out" 2>"$work/viz-ui.err" &
ui_pid=$!
ui_fail() { echo "[smoke] viz ui: $*" >&2; cat "$work/viz-ui.err" >&2; kill "$ui_pid" 2>/dev/null || true; exit 1; }
url=""
for _ in $(seq 1 60); do
  url="$(sed -n 's/^AutoSim viewer: //p' "$work/viz-ui.out")"
  [ -n "$url" ] && break
  kill -0 "$ui_pid" 2>/dev/null || break
  sleep 0.5
done
[ -n "$url" ] || ui_fail "no address printed"
node - "$url" <<'NODE' || ui_fail "a request failed"
const base = process.argv[2];
const get = async (p) => {
  const r = await fetch(new URL(p, base));
  if (!r.ok) throw new Error(`${p}: HTTP ${r.status}: ${(await r.text()).slice(0, 400)}`);
  return r;
};
(async () => {
  if (!(await (await get("")).text()).includes('src="js/app.js"')) throw new Error("/ is not the viewer page");
  await get("js/app.js");
  const runs = (await (await get("data/runs.json")).json()).runs;
  if (!runs?.length) throw new Error("data/runs.json lists no run");
  const key = encodeURIComponent(runs[0].key);
  const run = await (await get(`data/${key}/run.json`)).json();
  if (!run.versions?.length) throw new Error(`data/${key}/run.json has no version`);
  const status = await (await get(`data/${key}/status.json`)).json();
  if (status?.status !== "complete") throw new Error(`data/${key}/status.json: ${JSON.stringify(status)?.slice(0, 300)}`);
  console.log(`[smoke] viz ui: ${base} served the page and ${runs[0].key} (${run.versions.length} versions, status ${status.status})`);
})().catch((e) => { console.error(`[smoke] viz ui: ${e.message}`); process.exit(1); });
NODE
kill "$ui_pid"; wait "$ui_pid" 2>/dev/null || true
[ "$(run_files)" = "$run_before" ] || { echo "autosim viz ui changed the run directory" >&2; exit 1; }
ls "$work/tmp/autosim-viewer"/*/data >/dev/null || { echo "autosim viz ui wrote no cache under TMPDIR" >&2; exit 1; }
manifest | diff -q "$work/manifest-before.txt" - >/dev/null || { echo "autosim viz ui changed the installed package" >&2; exit 1; }
node - "$work/run" "$app" "$pkg" <<'NODE'
const fs = require("fs"), path = require("path");
const [run, app, pkg] = process.argv.slice(2);
const spec = JSON.parse(fs.readFileSync(path.join(run, "run.json"), "utf8"));
const trace = fs.readFileSync(path.join(run, "trace.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
const fail = (m) => { console.error(`[smoke] ${m}`); process.exit(1); };
const version = JSON.parse(fs.readFileSync(path.join(pkg, "package.json"), "utf8")).version;
if (spec.package?.version !== version) fail(`run.json package ${JSON.stringify(spec.package)}, expected version ${version}`);
if (spec.git?.sha !== null) fail(`run.json git.sha ${spec.git?.sha}: an installed package records no commit`);
const apps = (spec.applications ?? []).map((a) => a.dir);
if (!apps.includes(fs.realpathSync(app)) && !apps.includes(app)) fail(`run.json applications ${JSON.stringify(apps)} lack ${app}`);
if (apps.some((d) => d.startsWith(pkg))) fail("an application directory lies inside the installed package");
const scored = trace.filter((e) => Number.isFinite(e?.eval?.valRmse));
const waived = trace.filter((e) => e?.proposalWaived);
if (waived.length) fail(`the scripted agent's proposal was waived in ${waived.length} iteration(s): ${JSON.stringify(waived[0].proposalWaived)}`);
if (scored.length < 2) fail(`expected 2 scored iterations in trace.jsonl, found ${scored.length}`);
console.log(`[smoke] run: ${scored.length} scored iterations, valRmse ${scored.map((e) => e.eval.valRmse.toPrecision(4)).join(", ")}; ` +
  `package ${spec.package.name} ${spec.package.version}; application ${apps.join(", ")}`);
NODE
log "ok"
