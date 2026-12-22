// Status control in the header and the status drawer: the run's own status.json
// (autosim-run-status/1): state, iteration, step, agent and evaluation time, tokens, the error with
// its fix, the latest output lines, and the run information.

import { $, esc, duration, thousands, videoModeLabel } from "./util.js";
import { state, on, version, bestId } from "./state.js";

// The four steps of an iteration, in order, for the stepper. The other steps of a run (preparing,
// the reference controls, the held-out test, the start of the run, the analysis content) belong to
// a dataset or to the run and get no stepper.
const PHASES = ["Selection", "Modification", "Evaluation", "Write-up"];
const PHASE_INDEX = { selection: 0, generation: 1, evaluation: 2, confirm: 2, "write-up": 3 };

// Steps in plain words (phaseKey of status.json, and lastError.where.step).
const STEP_LABEL = {
  preparing: "preparing the run", controls: "scoring the reference controls", selection: "selecting a parent",
  generation: "writing the candidate model", evaluation: "evaluating the simulation", confirm: "confirming on a second seed",
  "write-up": "writing the analysis", test: "scoring the held-out test", startup: "starting the run", content: "writing the analysis content",
};
export const stepLabel = (k) => STEP_LABEL[k] || k || "";

// Every kind of lastError (src/loop/runError.ts and the ends that status.json adds).
const ERROR_KIND = {
  agentAuthentication: "agent sign-in failed", agentCli: "agent program failed", usageLimit: "usage limit reached",
  evaluator: "evaluator failed", failedCalls: "agent calls failed", stalledSearch: "search stalled",
  applicationCode: "application code failed its check", exception: "command failed", signal: "stopped by a signal",
  exit: "process ended early",
};
export const errorKind = (k) => ERROR_KIND[k] || k || "";

const STATUS_WORD = { running: "Running", waiting: "Waiting for the next step", complete: "Complete", usage_limit: "Usage limit", error: "Error", stopped: "Stopped" };
export const statusWord = (s) => STATUS_WORD[s] || s || "";

/** The run's latest status.json: the one read by the live refresh, else the copy in the bundle. */
export function runStatus() {
  return state.status !== undefined ? state.status : state.run?.runStatus || null;
}

/** Whether the run is still going: running, or a run executed in steps waiting for its next step. */
export function isLive(rs = runStatus()) {
  return !!rs && (rs.status === "running" || rs.status === "waiting");
}

/** Seconds since the status file was last written, when the run claims to be running and the file
 *  is much older than its refresh interval (the process ended without writing its stop). */
export function staleSeconds(rs = runStatus()) {
  if (!rs || rs.status !== "running" || !rs.updatedAt) return 0;
  const age = (Date.now() - Date.parse(rs.updatedAt)) / 1000;
  return age > 3 * (rs.refreshSeconds || 30) + 30 ? age : 0;
}

/** The step a stopped run failed in: the step in progress, else the step of the error. */
export function failedStep(rs) {
  return rs?.phaseKey || rs?.lastError?.where?.step || null;
}

function iterationText(rs) {
  return rs.iteration ? `iteration ${rs.iteration}${rs.totalIterations ? ` of ${rs.totalIterations}` : ""}` : "";
}

function stepper(now, failed) {
  return `<div class="stepper">${PHASES.map((p, i) => `<span class="${i < now ? "done" : i === now ? (failed ? "fail" : "now") : ""}">${i < now ? "✓ " : ""}${p}</span>`).join("")}</div>`;
}

// Elapsed time with seconds, for the step clock: "45 s", "3 min 05 s", "1 h 02 min".
function ago(iso) {
  if (!iso) return "";
  const s = Math.max(0, Math.round((Date.now() - Date.parse(iso)) / 1000));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
  return duration(s);
}

export function renderPill() {
  const pill = $("#status-pill");
  const run = state.run;
  if (!run) return;
  pill.className = "status-pill";
  const n = run.versions.length;
  const rs = runStatus();
  if (!rs) {
    pill.innerHTML = `<span class="dot"></span>No status file · ${n} version${n === 1 ? "" : "s"}${run.info?.durationS ? ` · ${duration(run.info.durationS)}` : ""}<span class="chev">›</span>`;
    return;
  }
  const word = statusWord(rs.status);
  const it = iterationText(rs);
  const stale = staleSeconds(rs);
  if (rs.status === "running" && !stale) pill.classList.add("running");
  if (["error", "usage_limit", "stopped"].includes(rs.status) || stale) pill.classList.add("error");
  let tail = "";
  if (stale) tail = ` · no update for ${duration(stale)}`;
  else if (rs.status === "running") tail = ` · ${esc(rs.phase || "between steps")}`;
  else if (rs.status === "complete") tail = state.dataPending ? " · updating the results" : ` · ${n} version${n === 1 ? "" : "s"} · ${duration(rs.elapsedSeconds)}`;
  else if (rs.lastError?.kind) tail = ` · ${esc(errorKind(rs.lastError.kind))}`;
  pill.innerHTML = `<span class="dot"></span>${esc(word)}${it ? ` · ${esc(it)}` : ""}${tail}<span class="chev">›</span>`;
}

function errorHtml(rs) {
  const err = rs.lastError;
  if (!err) return "";
  const where = err.where || {};
  const facts = [errorKind(err.kind), where.step ? `step: ${stepLabel(where.step)}` : "", where.datasetId || "",
    where.iteration != null ? `iteration ${where.iteration}` : "", err.resumable ? "the run can continue once the cause is fixed" : ""].filter(Boolean);
  return `<h3>Error</h3><div class="log"><span class="err">${esc(err.message || "")}</span></div>${err.fix ? `<p>${esc(err.fix)}</p>` : ""}<p class="muted" style="font-size:.75rem">${esc(facts.join(" · "))}</p>`;
}

function stepperHtml(rs) {
  const running = rs.status === "running" && !staleSeconds(rs);
  const stoppedOnError = !!rs.lastError && rs.status !== "complete" && rs.status !== "running";
  if (!running && !stoppedOnError) return "";
  const step = running ? rs.phaseKey : failedStep(rs);
  if (!(step in PHASE_INDEX)) return "";
  const iteration = running ? rs.iteration : rs.lastError?.where?.iteration ?? rs.iteration;
  return `<h3>Iteration ${esc(iteration ?? "")}</h3>${stepper(PHASE_INDEX[step], !running)}`;
}

function timeHtml(rs) {
  const agent = rs.agentSeconds || 0, ev = rs.evalSeconds || 0, tot = agent + ev;
  if (!tot) return "";
  const tk = rs.tokens;
  return `<h3>Time in this run</h3><div class="timebar"><span style="width:${(100 * agent / tot).toFixed(1)}%;background:#2166ac"></span><span style="width:${(100 * ev / tot).toFixed(1)}%;background:#b7b7b7"></span></div>
    <div class="muted" style="font-size:.75rem">Agent calls ${duration(agent)} · evaluation ${duration(ev)} · wall time ${duration(rs.elapsedSeconds)}${tk ? ` · ${thousands(tk.input)} input tokens, ${thousands(tk.output)} output` : ""}</div>`;
}

function headline(rs, n) {
  const stale = staleSeconds(rs);
  const where = [rs.datasetId && (rs.datasets?.length || 0) > 1 ? `Dataset ${esc(rs.datasetId)}` : "",
    rs.iteration ? esc(iterationText(rs)) : "",
    rs.status === "running" && rs.phase ? `${esc(rs.phase)}${rs.phaseStartedAt ? ` for <span id="step-clock">${ago(rs.phaseStartedAt)}</span>` : ""}` : ""].filter(Boolean).join(", ");
  const count = state.dataPending && !isLive(rs)
    ? "The results are being updated from the run directory."
    : `${n} version${n === 1 ? "" : "s"} evaluated${n && bestId() ? `; reported best version ${esc(version(bestId())?.short || "")}` : ""}.`;
  const staleNote = stale ? ` <span class="err">The status file has not changed for ${duration(stale)}: the process may have ended without writing its stop.</span>` : "";
  return `<p><b>${esc(statusWord(rs.status))}.</b> ${where ? `${where.charAt(0).toUpperCase()}${where.slice(1)}. ` : ""}${count} Status written ${esc(new Date(rs.updatedAt).toLocaleString())}.${staleNote}</p>`;
}

function rejectedHtml() {
  const rej = state.run.rejected || [];
  if (!rej.length) return "";
  return `<h3>Rejected attempts</h3><div class="log">${rej.map((r) => `iteration ${r.iteration + 1}: <span class="err">${esc(r.detail)}</span>`).join("\n\n")}</div>`;
}

function summaryHtml() {
  const lines = state.run.info?.lines || [];
  return lines.length ? `<h3>Run record (summary.md)</h3><div class="log">${lines.map((l) => esc(l)).join("\n")}</div>` : "";
}

// The run information of the exported data. While the run goes, its counts, duration and tokens
// are those of the last export, so the table leaves them to the live status above it.
function runInfoTable(live = false) {
  const i = state.run.info || {};
  const rows = [
    ["Agent", i.agent],
    ["Run", i.runId],
    ["Started", i.startedAt ? new Date(i.startedAt).toLocaleString() : ""],
    ["Source", i.source],
    ["Program language", i.language],
    ["Video mode", videoModeLabel(i)],
    ...(i.metricsFeedback === "minimal" ? [["Metrics feedback", "minimal (RMSE only)"]] : []),
    ...(live ? [] : [
      ["Iterations", `${i.iterations ?? "—"} (${i.admitted ?? "—"} admitted, ${i.rejected ?? 0} rejected)`],
      ["Duration", duration(i.durationS)],
      ["Tokens", i.tokens ? `${thousands(i.tokens.input)} in · ${thousands(i.tokens.output)} out` : "not recorded"],
    ]),
  ].filter(([, v]) => v);
  return `<table class="kv">${rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("")}</table>`;
}

export function renderDrawer() {
  const body = $("#drawer-body");
  const run = state.run;
  if (!run) return;
  const n = run.versions.length;
  const rs = runStatus();
  if (!rs) {
    body.innerHTML = `<p>This run directory has no status file (<code>status.json</code>), so its state is not known. ${n} version${n === 1 ? "" : "s"} evaluated${run.rejected?.length ? `, ${run.rejected.length} attempt${run.rejected.length > 1 ? "s" : ""} rejected` : ""}.${n ? ` Reported best version: <b>${esc(version(bestId())?.short || "—")}</b>.` : ""}</p>
      <h3>Run information</h3>${runInfoTable()}${summaryHtml()}${rejectedHtml()}`;
    return;
  }
  body.innerHTML = `${headline(rs, n)}${errorHtml(rs)}${stepperHtml(rs)}${timeHtml(rs)}
    ${rs.lastFailure && rs.lastFailure.message !== rs.lastError?.message ? `<h3>Last failed step</h3><div class="log">${esc(stepLabel(rs.lastFailure.where?.step))}: ${esc(rs.lastFailure.message)}</div>` : ""}
    ${rs.recentLines?.length ? `<h3>Latest output</h3><div class="log">${rs.recentLines.map((l) => esc(l)).join("\n")}</div>` : ""}
    <h3>Run information</h3>${runInfoTable(isLive(rs))}${summaryHtml()}${rejectedHtml()}`;
}

// The step clock in the drawer counts while a step runs; the status file itself changes only every
// refreshSeconds.
let clock = null;
function tick() {
  const el = $("#step-clock");
  const rs = runStatus();
  if (el && rs?.phaseStartedAt) el.textContent = ago(rs.phaseStartedAt);
}

function openDrawer() { renderDrawer(); $("#drawer").hidden = false; $("#scrim").hidden = false; clearInterval(clock); clock = setInterval(tick, 1000); }
function closeDrawer() { $("#drawer").hidden = true; $("#scrim").hidden = true; clearInterval(clock); clock = null; }

export function initStatus() {
  $("#status-pill").addEventListener("click", openDrawer);
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#scrim").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
  const refresh = () => {
    renderPill();
    if (!$("#drawer").hidden) renderDrawer();
  };
  on("run", refresh);
  on("status", refresh);
  on("open-status", openDrawer);
}
