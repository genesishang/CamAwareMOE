// The menu actions: what each does, its help text, and the remote commands it runs.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { REPO_ROOT, label, target, type RemoteConfig } from "./config.js";
import type { Tone } from "./output.js";
import {
  connectArgs, countFiles, disconnectArgs, downloadArgs, fetchArgs, q, remoteDirExpr, sshBase, syncArgs, type Result,
} from "./ssh.js";

export type Choice = { label: string; value: string; hint?: string };

/** What an action can do. Implemented by the UI. */
export interface Ctx {
  cfg: RemoteConfig;
  isConnected(): boolean;
  print(text: string, tone?: Tone): void;
  /** Run a local program, streaming its output into the panel. */
  exec(
    display: string,
    cmd: string,
    args: string[],
    opts?: { quiet?: boolean; hint?: boolean; onData?(chunk: string): void },
  ): Promise<Result>;
  /** Show or update a single live line (e.g. a progress bar) in the output panel. */
  progress(text: string): void;
  /** Run a shell command on the remote, in the project folder unless cd is false. */
  remote(cmd: string, opts?: { tty?: boolean; cd?: boolean; quiet?: boolean; display?: string; hint?: boolean }): Promise<Result>;
  confirm(question: string): Promise<boolean>;
  ask(question: string, initial: string): Promise<string | null>;
  choose(question: string, choices: Choice[]): Promise<string | null>;
  /** Hand the real terminal to a program (password prompts, tmux attach), then come back. */
  interactive(intro: string, cmd: string, args: string[]): Promise<number>;
  showStatus(pilot: boolean): void;
  editSettings(): void;
  openFile(file: string): void;
}

export type Action = {
  id: string;
  key: string; // shortcut
  label: string;
  summary: string;
  help: string[];
  needsConnection: boolean;
  run(ctx: Ctx): Promise<void>;
};

const PY = "uv run python -m generation";
const SESSION = "gen";
const gen = (ctx: Ctx, step: string, flags = "") =>
  `${PY}.${step} --config ${q(ctx.cfg.genConfig)}${flags ? " " + flags : ""}`;

function versionAtLeast(v: string, min: [number, number]): boolean {
  const [a, b] = v.split(".").map(Number);
  return a > min[0] || (a === min[0] && (b ?? 0) >= min[1]);
}

async function sessionRunning(ctx: Ctx): Promise<boolean> {
  const r = await ctx.remote(`tmux has-session -t ${SESSION} 2>/dev/null && echo RUNNING || true`, { cd: false, quiet: true, hint: false });
  return r.output.includes("RUNNING");
}

const EXP_SESSION = "exp";
const RUN_ALL = "uv run python -m camawaremoe.train.run_all";
const MISSING_DATA = 3; // run_all's exit code when data is missing
// pgrep patterns for the jobs themselves. The [x] keeps pgrep from matching the shell running it.
const GEN_PATTERN = "[g]eneration\\.(sources|manifest|generate|topup)";
const EXP_PATTERN = "[c]amawaremoe\\.train\\.run_all";
const GAN_PATTERN = "[g]eneration\\.gan\\.";
// Each GAN config runs in its own tmux session (gan-<config name>), so several can run at once. A run is
// found by its pipeline process, whose command line ends with the config. "gan" alone is the window of
// the older one-session UI.
const GAN_PIPELINE_PATTERN = "[g]an_pipeline\\.sh";
// The Tiny ImageNet baselines: the plan in tmux session "baselines", or one of their GPU steps run by hand.
const BASE_SESSION = "baselines";
const BASE_PATTERN = "[b]aselines(_plan\\.sh|\\.(train|test|classifier|wise_ft|calibrate))";
const LEGACY_GAN_SESSION = "gan";
/** tmux session of a GAN config name (tmux names can't contain "." or ":"). */
export const ganSession = (name: string) => `gan-${name.replace(/[^\w-]/g, "_")}`;

/** What's on the remote: the tmux windows (they stay open after their job ends, so the outcome can
 * be read) and whether the jobs in them are actually still running. */
export type Jobs = {
  genSession: boolean; genActive: boolean; expSession: boolean; expActive: boolean;
  /** Any GAN process (pipeline or a step run by hand): for the GPU warnings. */
  ganActive: boolean;
  /** Open GAN tmux sessions (gan-<name>, or the older "gan"), and the config names whose pipeline is running. */
  ganWindows: string[]; ganRunning: string[];
  /** The baselines plan's tmux window, and whether a baselines GPU job is running. */
  baseSession: boolean; baseActive: boolean;
};

async function jobs(ctx: Ctx): Promise<Jobs> {
  const r = await ctx.remote(
    [
      `tmux has-session -t ${SESSION} 2>/dev/null && echo GEN_SESSION`,
      `pgrep -f '${GEN_PATTERN}' >/dev/null && echo GEN_ACTIVE`,
      `tmux has-session -t ${EXP_SESSION} 2>/dev/null && echo EXP_SESSION`,
      `pgrep -f '${EXP_PATTERN}' >/dev/null && echo EXP_ACTIVE`,
      `pgrep -f '${GAN_PATTERN}' >/dev/null && echo GAN_ACTIVE`,
      `tmux ls -F 'GANWIN=#{session_name}' 2>/dev/null | grep -E '^GANWIN=gan(-|$)'`,
      `pgrep -af '${GAN_PIPELINE_PATTERN}' | sed 's/^/GANRUN=/'`,
      `tmux has-session -t ${BASE_SESSION} 2>/dev/null && echo BASE_SESSION`,
      `pgrep -f '${BASE_PATTERN}' >/dev/null && echo BASE_ACTIVE`,
      `true`,
    ].join("; "),
    { cd: false, quiet: true, hint: false },
  );
  const has = (flag: string) => r.output.split(/\s+/).includes(flag);
  const lines = r.output.split("\n").map((l) => l.trim());
  const ganWindows = lines.filter((l) => l.startsWith("GANWIN=")).map((l) => l.slice(7));
  // GANRUN=<pid> bash scripts/gan_pipeline.sh [--flags] configs/generate/<name>.yaml
  const ganRunning = [...new Set(lines.filter((l) => l.startsWith("GANRUN="))
    .map((l) => l.split(/\s+/).at(-1) ?? "").filter((a) => /\.ya?ml$/.test(a)).map(ganName))];
  return {
    genSession: has("GEN_SESSION"), genActive: has("GEN_ACTIVE"), expSession: has("EXP_SESSION"), expActive: has("EXP_ACTIVE"),
    ganActive: has("GAN_ACTIVE") || ganRunning.length > 0, ganWindows, ganRunning,
    baseSession: has("BASE_SESSION"), baseActive: has("BASE_ACTIVE"),
  };
}

type GanWindow = { session: string; name: string; running: boolean };

/** The open GAN windows, each with whether its run is still going. */
export function ganWindowList(j: Jobs): GanWindow[] {
  const own = new Set(j.ganWindows);
  const orphans = j.ganRunning.filter((n) => !own.has(ganSession(n))); // runs in the older "gan" window
  return j.ganWindows.map((session) => session === LEGACY_GAN_SESSION
    ? { session, name: orphans[0] ?? "gan (older window)", running: orphans.length > 0 }
    : { session, name: session.slice(4), running: j.ganRunning.some((n) => ganSession(n) === session) });
}

type GpuJob = "generation" | "experiments" | "gan" | "baselines";
const GPU_JOB_NAMES: Record<GpuJob, string> = {
  generation: "A generation run", experiments: "An experiment batch", gan: "A GAN/diffusion run", baselines: "The baselines plan",
};

/** Confirm before starting GPU work while any of the other GPU jobs is running (one remote check). */
async function gpuFree(ctx: Ctx, others: GpuJob[], starting: string): Promise<boolean> {
  const j = await jobs(ctx);
  const active = { generation: j.genActive, experiments: j.expActive, gan: j.ganActive, baselines: j.baseActive };
  const busy = others.filter((o) => active[o]);
  if (!busy.length) return true;
  for (const o of busy) ctx.print(`${GPU_JOB_NAMES[o]} is using the GPU. ${starting} now would compete for GPU memory.`, "warn");
  return ctx.confirm(`${starting} anyway?`);
}

/** Code that moved, so syncing (which never deletes) leaves an old copy behind on the remote.
 * Left there, `python -m camawaremoe.generation.generate` would still run the old code. */
export const STALE_PATHS = ["src/camawaremoe/generation"];

/** Remove code that moved (see STALE_PATHS); returns whether the remote has a Python environment yet. */
async function removeStaleCode(ctx: Ctx): Promise<{ hasVenv: boolean }> {
  const cmd = STALE_PATHS.map((p) => `[ -e ${p} ] && rm -rf ${p} && echo "REMOVED ${p}"`).join("; ") +
    "; [ -x .venv/bin/python ] || echo NO_VENV; true";
  const r = await ctx.remote(cmd, { quiet: true, display: "remove moved code, look for .venv" });
  for (const line of r.output.split("\n").filter((l) => l.startsWith("REMOVED "))) {
    ctx.print(`Removed the old ${line.slice(8)}/ (that code moved; see the README).`, "info");
  }
  return { hasVenv: r.code !== 0 || !r.output.includes("NO_VENV") };
}

/** Files whose change means the packages must be installed again. */
export const DEPENDENCY_FILES = ["pyproject.toml", "uv.lock", ".python-version"];

/** Create .venv if missing (a uv-managed Python 3.12), install the exact versions in uv.lock, check the GPU.
 * rebuild deletes .venv first. */
async function installEnv(ctx: Ctx, rebuild = false): Promise<boolean> {
  const check =
    `.venv/bin/python -c 'import torch; ok = torch.cuda.is_available(); ` +
    `print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if ok else "NOT AVAILABLE")'`;
  const cmd =
    (rebuild ? "rm -rf .venv && " : "") +
    `{ [ -d .venv ] || uv venv --python 3.12 --managed-python; } && uv sync && ${check}`;
  const r = await ctx.remote(cmd, { tty: true, display: rebuild ? "rebuild the Python environment" : "install packages (uv sync)" });
  if (r.code !== 0) return false;
  const noGpu = r.output.includes("NOT AVAILABLE");
  ctx.print(noGpu ? "Installed, but PyTorch can't see the GPU (run Check machine)." : "Environment ready.", noGpu ? "warn" : "ok");
  return true;
}

/** After a sync: install the packages when the dependency files changed or there's no .venv yet. Asks first while
 * a job is running, since packages would change under it. */
async function setupAfterSync(ctx: Ctx, changed: string[], hasVenv: boolean): Promise<void> {
  const deps = changed.filter((f) => DEPENDENCY_FILES.includes(f));
  if (hasVenv && !deps.length) {
    ctx.print("No dependency changes: the Python environment is up to date.", "info");
    return;
  }
  ctx.print(hasVenv ? `${deps.join(" and ")} changed: installing the new packages.` : "No Python environment on the remote yet: setting it up.", "info");
  if (hasVenv) {
    const j = await jobs(ctx);
    const busy = [j.genActive && "a generation run", j.expActive && "an experiment batch", j.ganActive && "a GAN/diffusion run",
      j.baseActive && "the baselines plan"].filter(Boolean);
    if (busy.length) {
      ctx.print(`${busy.join(", ")} is using the environment: installing changes packages under it.`, "warn");
      if (!(await ctx.confirm("Install the new packages now? (No: later with Setup env (e).)"))) return;
    }
  }
  await installEnv(ctx);
}

/** Filter → Top up: plan (dry run), confirm, then run generation.topup in the generation tmux session. */
async function topUp(ctx: Ctx): Promise<void> {
  const j = await jobs(ctx);
  if (j.genActive) {
    ctx.print(`A generation run is active in tmux session '${SESSION}'. Let it finish first.`, "warn");
    return;
  }
  if (!(await gpuFree(ctx, ["experiments", "gan", "baselines"], "A top-up"))) return;
  const answer = await ctx.ask("Images per class to reach?", "500");
  if (answer === null) return;
  const target = Number(answer);
  if (!Number.isInteger(target) || target < 1 || target > 5000) {
    ctx.print("Enter a whole number from 1 to 5000.", "error");
    return;
  }
  const base = `${PY}.topup --config ${q(ctx.cfg.genConfig)} --target ${target}`;
  const dry = await ctx.remote(`${base} --dry-run`, { display: "plan the top-up" });
  if (dry.code !== 0 || /Nothing to do/.test(dry.output)) return;
  if (!(await ctx.confirm(`Start the top-up in tmux session '${SESSION}'? (adds images to the run in place)`))) return;
  if (j.genSession) {
    const k = await ctx.remote(`tmux kill-session -t ${SESSION}`, { cd: false, quiet: true });
    if (k.code !== 0) return;
    ctx.print("Closed the finished run's window.", "info");
  }
  const launch = `bash scripts/remote_topup.sh ${q(ctx.cfg.genConfig)} ${target}`;
  const r = await ctx.remote(`tmux new-session -d -s ${SESSION} -c "$PWD" ${q(launch)}`, {
    display: `tmux new-session -d -s ${SESSION} '${launch}'`,
  });
  if (r.code !== 0) return;
  ctx.print("Started. Watch it with Attach (a); you can quit this UI meanwhile.", "ok");
}

/** Where Report only puts results/summary.csv on this Mac (tests point it elsewhere). */
const resultsDir = () => process.env.CAMAWARE_RESULTS_DIR || path.join(REPO_ROOT, "results");

/** The remote command that shows a tmux session until the user detaches. While it's shown, ← detaches too
 * (a root-table binding, removed again on detach so other tmux use keeps its Left arrow; copy mode is
 * unaffected). Ctrl+b, then d still works. */
export const tmuxAttach = (session: string) =>
  `tmux bind-key -n Left detach-client \\; attach -t ${session}; tmux unbind-key -n Left`;

/** Show a tmux window on the remote in this terminal until the user detaches (← or Ctrl+b, then d). */
async function attachWindow(ctx: Ctx, session: string, label: string, after = "Detached. Press a to watch something else."): Promise<void> {
  await ctx.interactive(
    `Showing ${label}. Detach with ← (or Ctrl+b, then d); it keeps going.`,
    "ssh",
    [...sshBase(ctx.cfg), "-tt", target(ctx.cfg), tmuxAttach(session)],
  );
  if (after) ctx.print(after, "info");
}

/** Experiments → Tiny ImageNet baselines (was the top-level Baselines menu): build the index, run the plan, stop,
 * results. */
async function baselinesMenu(ctx: Ctx, j: Jobs): Promise<void> {
  const state = j.baseActive ? "running" : j.baseSession ? "finished, window open" : "not running";
  const choice = await ctx.choose(`Tiny ImageNet baselines (plan: ${state}): what should it do?`, [
    { label: "Build index", value: "index", hint: "the splits every baseline reads; once, after the downloads" },
    { label: "Run the plan", value: "plan", hint: j.baseActive ? "already running" : "train and test every baseline, then the table (tmux; resumable)" },
    { label: "Progress", value: "progress", hint: "a bar per run and the ETA, once (Attach shows it live above the plan)" },
    { label: "Stop", value: "stop", hint: j.baseActive ? "end the plan; finished runs are kept" : j.baseSession ? "close the finished plan's window" : "nothing running" },
    { label: "Results", value: "results", hint: "rebuild the table, copy it to your Mac, show it" },
  ]);
  if (choice === null) return;
  if (choice === "index") {
    if (j.baseActive) {
      ctx.print("The plan is running: rebuilding its index now would change the files under it. Stop it first.", "warn");
      return;
    }
    await buildBaselinesIndex(ctx);
  } else if (choice === "plan") {
    await startBaselines(ctx, j);
  } else if (choice === "progress") {
    await ctx.remote("uv run --quiet python -m baselines.progress", { tty: true, display: "the experiment table's progress" });
  } else if (choice === "stop") {
    if (!j.baseSession) {
      ctx.print("The baselines plan isn't running.", "info");
      return;
    }
    const question = j.baseActive
      ? "Stop the baselines plan? (Finished runs are kept; Run the plan resumes. The step in progress starts over.)"
      : "The plan has finished. Close its window? (Attach (a) first to read its outcome.)";
    if (!(await ctx.confirm(question))) return;
    const r = await ctx.remote(
      `tmux send-keys -t ${BASE_SESSION} C-c; sleep ${j.baseActive ? 5 : 1}; tmux kill-session -t ${BASE_SESSION} 2>/dev/null; true`,
      { cd: false, display: `stop tmux session '${BASE_SESSION}'` },
    );
    if (r.code === 0) ctx.print(j.baseActive ? "Stopped." : "Closed.", "ok");
  } else {
    await baselineResults(ctx);
  }
}

async function attachExperiments(ctx: Ctx): Promise<void> {
  await attachWindow(ctx, EXP_SESSION, "the experiments");
}

/** An open tmux window, as Attach (a) lists it. running: null when it isn't one of ours (unknown). */
export type OpenWindow = { session: string; label: string; running: boolean | null };

/** Every open tmux window on the remote: the FLUX run, each GAN run, the experiment batch, dataset
 * downloads, then any other session, each with whether its job is still running. */
async function openWindows(ctx: Ctx): Promise<OpenWindow[] | null> {
  const j = await jobs(ctx);
  const r = await ctx.remote(
    [
      `tmux ls -F 'WIN=#{session_name}' 2>/dev/null`,
      ...DATASETS.map((d) => `pgrep -f '${scriptPattern(d.script)}' >/dev/null && echo DL=${d.session}`),
      `true`,
    ].join("; "),
    { cd: false, quiet: true, hint: false, display: "list the windows on the remote" },
  );
  if (r.code !== 0) return null;
  const lines = r.output.split("\n").map((l) => l.trim());
  const sessions = lines.filter((l) => l.startsWith("WIN=")).map((l) => l.slice(4));
  const downloading = new Set(lines.filter((l) => l.startsWith("DL=")).map((l) => l.slice(3)));
  const gans = new Map(ganWindowList(j).map((w) => [w.session, w]));
  const rank = (w: OpenWindow) => (w.session === SESSION ? 0 : gans.has(w.session) ? 1 : w.session === EXP_SESSION ? 2
    : w.session === BASE_SESSION ? 3 : DATASETS.some((d) => d.session === w.session) ? 4 : 5);
  return sessions.map((session): OpenWindow => {
    if (session === SESSION) return { session, label: "FLUX generation (full run / top-up)", running: j.genActive };
    if (session === EXP_SESSION) return { session, label: "Experiments", running: j.expActive };
    if (session === BASE_SESSION) return { session, label: "Baselines (experiment table)", running: j.baseActive };
    const gan = gans.get(session);
    if (gan) return { session, label: `${generatorKind(gan.name)}: ${gan.name}`, running: gan.running };
    const ds = DATASETS.find((d) => d.session === session);
    if (ds) return { session, label: `Download: ${ds.name}`, running: downloading.has(session) };
    return { session, label: `Other: ${session}`, running: null };
  }).sort((a, b) => rank(a) - rank(b) || a.label.localeCompare(b.label));
}

/** Rebuild results/summary.csv on the remote and copy it into this repo's results/. */
async function fetchReport(ctx: Ctx): Promise<void> {
  const r = await ctx.remote("uv run python -m camawaremoe.eval.report");
  if (r.code !== 0) {
    if (r.output.includes("No results under")) ctx.print("No results yet: run some experiments first.", "warn");
    else ctx.print("The report failed (above). Sync code (y), then try again.", "error");
    return;
  }
  const remotePath = r.output.match(/^Wrote (.+summary\.csv)\s*$/m)?.[1];
  if (!remotePath) {
    ctx.print("The report ran, but its output didn't say where it wrote summary.csv.", "error");
    return;
  }
  const local = path.join(resultsDir(), "summary.csv");
  fs.mkdirSync(path.dirname(local), { recursive: true });
  const f = await ctx.exec("copy the report to your Mac", "rsync", fetchArgs(ctx.cfg, remotePath, local), { quiet: true });
  if (f.code !== 0) {
    ctx.print(f.output.trim(), "error");
    return;
  }
  ctx.print(`Report: ${path.relative(REPO_ROOT, local)} (in git: commit it to share the results)`, "ok");
}

/** Build a manifest; if it conflicts with an existing pilot manifest, offer --force. */
async function buildManifest(ctx: Ctx, pilot: boolean): Promise<boolean> {
  // The source photos have to be prepared first (does nothing if they already are).
  const s = await ctx.remote(gen(ctx, "sources"), { tty: true });
  if (s.code !== 0) return false;
  const flags = pilot ? "--pilot --show 3" : "--show 3";
  let r = await ctx.remote(gen(ctx, "manifest", flags));
  if (r.code === 0) return true;
  if (pilot && r.output.includes("exists and differs")) {
    ctx.print("The pilot manifest was built with different settings or prompts.", "warn");
    if (await ctx.confirm("Rebuild the pilot manifest? Existing pilot images will no longer match it")) {
      r = await ctx.remote(gen(ctx, "manifest", `${flags} --force`));
      return r.code === 0;
    }
  }
  return false;
}

/** Top-level files of a run folder worth having locally (not images, not the CLIP cache). */
export const REPORT_FILES = ["/*.jsonl", "/*.csv", "/*.log", "/*.json", "/contact_sheet*.jpg"];

export function humanBytes(n: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${Number(n.toFixed(n >= 10 || i === 0 ? 0 : 1))} ${units[i]}`;
}

export function progressBar(done: number, total: number, width = 30): string {
  const f = total ? Math.min(1, done / total) : 1;
  const full = Math.round(f * width);
  return `Downloading ${"█".repeat(full)}${"░".repeat(width - full)} ${done.toLocaleString()}/${total.toLocaleString()} files ${Math.round(f * 100)}%`;
}

/** Local data folder: $CAMAWAREMOE_DATA_ROOT on this machine, else <repo>/data. */
export function localDataRoot(): string {
  const env = process.env.CAMAWAREMOE_DATA_ROOT;
  if (!env) return path.join(REPO_ROOT, "data");
  return env.startsWith("~/") ? path.join(os.homedir(), env.slice(2)) : path.resolve(REPO_ROOT, env);
}

/** Where a remote run folder goes locally: the same path relative to the data folder. */
export function localRunDir(remoteDataRoot: string, remoteRunDir: string): string {
  const rel = path.posix.relative(remoteDataRoot, remoteRunDir);
  const safe = rel && !rel.startsWith("..") && !path.posix.isAbsolute(rel) ? rel : path.posix.join("synthetic", path.posix.basename(remoteRunDir));
  return path.join(localDataRoot(), ...safe.split("/"));
}

/** A local path for display: relative inside the repo, otherwise absolute with ~ for home. */
export function displayPath(p: string): string {
  const rel = path.relative(REPO_ROOT, p);
  if (rel === "") return ".";
  if (!rel.startsWith("..") && !path.isAbsolute(rel)) return rel;
  const home = os.homedir();
  return p.startsWith(home + path.sep) ? "~" + p.slice(home.length) : p;
}

function freeBytes(dir: string): number | null {
  let d = dir;
  while (!fs.existsSync(d) && path.dirname(d) !== d) d = path.dirname(d);
  try {
    const s = fs.statfsSync(d);
    return s.bavail * s.bsize;
  } catch {
    return null;
  }
}

type RemotePaths = { project: string; dataRoot: string; full: string; pilot: string };

async function remotePaths(ctx: Ctx): Promise<RemotePaths | null> {
  const py =
    `.venv/bin/python -c 'import json, os; ` +
    `from generation.common import load_generation_config as L, run_dir; ` +
    `from camawaremoe.utils.paths import data_root; c = L(${JSON.stringify(ctx.cfg.genConfig)}); ` +
    `print(json.dumps({"project": os.getcwd(), "dataRoot": str(data_root()), "full": str(run_dir(c, False)), "pilot": str(run_dir(c, True))}))'`;
  const r = await ctx.remote(py, { quiet: true, display: "find the output folders on the remote" });
  if (r.code !== 0) return null;
  try {
    return JSON.parse(r.output.trim().split("\n").pop()!);
  } catch {
    ctx.print("Couldn't read the output folders from the remote.", "error");
    return null;
  }
}

/** What of a folder to copy: all of it, only its report files, or its images/ plus the report files. */
type CopyScope = "all" | "reports" | "images+reports";

/** rsync include filters for a scope (none = everything). */
const scopeFilters = (scope: CopyScope) =>
  scope === "reports" ? REPORT_FILES : scope === "images+reports" ? ["/images/***", ...REPORT_FILES] : undefined;

/** Count and size what's at a remote path, limited to a scope. */
function measureCommand(remotePath: string, scope: CopyScope): string {
  const p = q(remotePath);
  const names = REPORT_FILES.map((f) => `-name ${q(f.slice(1))}`).join(" -o ");
  const reports = `find ${p} -maxdepth 1 -type f \\( ${names} \\) -printf '%s\\n'`;
  const find = scope === "reports" ? reports
    : scope === "images+reports" ? `{ find ${q(`${remotePath}/images`)} -type f -printf '%s\\n'; ${reports}; }`
    : `find ${p} -type f -printf '%s\\n'`;
  return [
    `if [ -d ${p} ]; then echo KIND=dir; elif [ -f ${p} ]; then echo KIND=file; else echo KIND=missing; fi`,
    `${find} 2>/dev/null | awk '{s+=$1; n++} END {print "COUNT=" n+0; print "BYTES=" s+0}'`,
  ].join("; ");
}

/** One generated set in <data root>/synthetic on the remote. */
export type SyntheticSet = { name: string; images: number; bytes: number; state: "gan-running" | "generating" | "unfiltered" | "filtered" | "ready" | "empty" };

/** Lists <data root>/synthetic: per set SET=name|images|bytes of images/|state. A set is a top-level folder (a
 * FLUX run) or one inside a model's folder (a GAN or diffusion part, e.g. diff_es/diff_es_pc150_p0); a model
 * folder with no images of its own is left out. A set counts as running when a running config writes to its model
 * folder (its output_dir). */
export function syntheticSetsCommand(dataRoot: string): string {
  const syn = q(`${dataRoot}/synthetic`);
  return [
    `gr=$( { pgrep -af '${GAN_PIPELINE_PATTERN}'; pgrep -af '${GAN_PATTERN}'; } | grep -oE '[^ /]+\\.ya?ml' | sort -u)`,
    `gout=" $(for c in $gr; do sed -nE 's/^output_dir:[[:space:]]*([^[:space:]#]+).*/\\1/p' configs/generate/$c 2>/dev/null | xargs -r basename; done | tr '\\n' ' ')"`,
    `cd ${syn} 2>/dev/null || exit 0`,
    `for d in */ */*_pc*_p*/; do d=\${d%/}; [ -d "$d" ] || continue; ` +
      `n=$(find "$d/images" -type f 2>/dev/null | wc -l | tr -d ' '); b=$(du -sb "$d/images" 2>/dev/null | cut -f1); ` +
      `if [ "$n" = 0 ] && ls -d "$d"/*_pc*_p*/ >/dev/null 2>&1; then continue; fi; ` +
      `case "$gout" in *" \${d%%/*} "*) g=1;; *) g=0;; esac; ` +
      `if [ $g = 1 ]; then s=gan-running; ` +
      `elif grep -q '"state": "running"' "$d/progress.json" 2>/dev/null; then s=generating; ` +
      `elif [ -f "$d/manifest.jsonl" ] && [ ! -f "$d/metadata.jsonl" ]; then s=unfiltered; ` +
      `elif [ -f "$d/manifest.jsonl" ]; then s=filtered; ` +
      `elif [ "$n" -gt 0 ]; then s=ready; else s=empty; fi; ` +
      `echo "SET=$d|$n|\${b:-0}|$s"; done`,
  ].join("; ");
}

export function parseSyntheticSets(output: string): SyntheticSet[] {
  return output.split("\n").filter((l) => l.startsWith("SET=")).map((l) => {
    const [name, images, bytes, state] = l.slice(4).trim().split("|");
    return { name, images: Number(images) || 0, bytes: Number(bytes) || 0, state: state as SyntheticSet["state"] };
  });
}

const SET_STATE: Record<SyntheticSet["state"], string> = {
  "gan-running": "GAN/diffusion still running", generating: "still generating", unfiltered: "not filtered yet",
  filtered: "filtered", ready: "ready", empty: "no images yet",
};

/** Measure, check what's already local, confirm, copy with a progress bar, offer to open. */
async function copyToMac(ctx: Ctx, remote: string, local: string, scope: CopyScope, before?: () => Promise<boolean>): Promise<void> {
  const m = await ctx.remote(measureCommand(remote, scope), { cd: false, quiet: true, display: `measure ${remote}` });
  if (m.code !== 0) return;
  const kind = field(m.output, "KIND");
  const count = Number(field(m.output, "COUNT") ?? 0);
  const bytes = Number(field(m.output, "BYTES") ?? 0);
  if (kind === "missing" || count === 0) {
    ctx.print(`Nothing to copy: ${remote} ${kind === "missing" ? "doesn't exist" : "has no files"} on the remote yet.`, "warn");
    return;
  }
  if (before && !(await before())) return;

  fs.mkdirSync(local, { recursive: true });
  const opts = { isDir: kind === "dir", include: scopeFilters(scope) };
  const dry = await ctx.exec("check what's already on your Mac", "rsync", downloadArgs(ctx.cfg, remote, local, { ...opts, dryRun: true }), { quiet: true });
  if (dry.code !== 0) return;
  const toCopy = countFiles(dry.output);
  const rel = displayPath(local);
  if (toCopy === 0) {
    ctx.print(`Already up to date: all ${count.toLocaleString()} file(s) are in ${rel}.`, "ok");
    return;
  }
  const estimate = Math.round((bytes * toCopy) / count);
  const free = freeBytes(local);
  if (free !== null && estimate > free * 0.95) {
    ctx.print(`Not enough space on your Mac: needs ~${humanBytes(estimate)}, ${humanBytes(free)} free.`, "error");
    return;
  }
  const already = count - toCopy;
  if (!(await ctx.confirm(
    `Download ${toCopy.toLocaleString()} file(s) (~${humanBytes(estimate)}) to ${rel}?` +
      (already > 0 ? ` (${already.toLocaleString()} already there)` : ""),
  ))) return;

  let done = 0, partial = "";
  ctx.progress(progressBar(0, toCopy));
  const r = await ctx.exec(`rsync ← ${remote}`, "rsync", downloadArgs(ctx.cfg, remote, local, opts), {
    quiet: true,
    onData(chunk) {
      const lines = (partial + chunk).split("\n");
      partial = lines.pop() ?? "";
      done += countFiles(lines.join("\n"));
      ctx.progress(progressBar(done, toCopy));
    },
  });
  if (r.code === 130) {
    ctx.print(`Stopped after ${done.toLocaleString()} file(s). Run Download again to continue.`, "warn");
    return;
  }
  if (r.code !== 0) return;
  ctx.progress(progressBar(toCopy, toCopy));
  ctx.print(`Downloaded ${toCopy.toLocaleString()} file(s) to ${rel}.`, "ok");
  if (await ctx.confirm("Open the folder?")) ctx.openFile(local);
}

/** Download → Synthetic set: pick any generated set (FLUX, GAN or diffusion) and copy it into the local data folder,
 *  at the same place (a GAN or diffusion set inside its model's folder). */
async function downloadSyntheticSet(ctx: Ctx, dataRoot: string): Promise<void> {
  const r = await ctx.remote(syntheticSetsCommand(dataRoot), { quiet: true, display: "list the synthetic sets" });
  if (r.code !== 0) return;
  const sets = parseSyntheticSets(r.output);
  if (!sets.length) {
    ctx.print(`No synthetic sets on the remote yet (${dataRoot}/synthetic is empty). Make one with Full run (f) or Generation (n).`, "info");
    return;
  }
  const name = await ctx.choose("Which synthetic set?", sets.map((s) => ({
    label: s.name, value: s.name,
    hint: s.images ? `${s.images.toLocaleString()} images · ${humanBytes(s.bytes)} · ${SET_STATE[s.state]}` : SET_STATE[s.state],
  })));
  const set = sets.find((s) => s.name === name);
  if (!set) return;
  const scope = await ctx.choose(`Copy what of ${set.name}?`, [
    { label: "Images + metadata", value: "images+reports", hint: "images/ plus metadata.jsonl, counts.csv, …: what training reads" },
    { label: "Everything", value: "all", hint: "also rejected/, the pilot and GAN model/ (checkpoints, sample grids)" },
  ]) as CopyScope | undefined;
  if (!scope) return;

  const notes: string[] = [];
  if (set.state === "gan-running") notes.push("Its GAN/diffusion run is still going: you'll get what it has made so far.");
  if (set.state === "generating") notes.push("Generation is still running: you'll get the images made so far.");
  if (set.state === "unfiltered") notes.push("The filter hasn't been applied, so images/ still has every generated image, not the best 500/class.");
  const remote = `${dataRoot}/synthetic/${set.name}`;
  await copyToMac(ctx, remote, localRunDir(dataRoot, remote), scope, async () => {
    if (!notes.length) return true;
    for (const n of notes) ctx.print(n, "warn");
    return ctx.confirm("Download anyway?");
  });
}

function field(output: string, name: string): string | undefined {
  return output.match(new RegExp(`^${name}=(.*)$`, "m"))?.[1]?.trim();
}

export async function checkMachine(ctx: Ctx): Promise<void> {
  const D = remoteDirExpr(ctx.cfg);
  const script = [
    `echo "host:        $(hostname)"`,
    `if command -v nvidia-smi >/dev/null; then`,
    `  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/gpu:         /'`,
    `  nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | sed 's/^/driver:      /'`,
    `else echo "gpu:         nvidia-smi not found"; fi`,
    `df -h "$HOME" | awk 'NR==2 {print "disk (home): " $4 " free of " $2}'`,
    `command -v uv >/dev/null && echo "uv:          $(uv --version)" || echo "uv:          MISSING (see hint below)"`,
    `command -v tmux >/dev/null && echo "tmux:        ok" || echo "tmux:        MISSING (needed for Full run)"`,
    `if [ -d ${D} ]; then echo "project:     present"; else echo "project:     missing (run Sync code)"; fi`,
    `if [ -x ${D}/.venv/bin/python ]; then echo "venv:        $(${D}/.venv/bin/python --version 2>&1)"; else echo "venv:        missing (run Setup env)"; fi`,
    `if pgrep -f '${GEN_PATTERN}' >/dev/null; then echo "full run:    running (tmux session '${SESSION}')"; elif tmux has-session -t ${SESSION} 2>/dev/null; then echo "full run:    finished (window '${SESSION}' still open)"; else echo "full run:    not running"; fi`,
    `if pgrep -f '${EXP_PATTERN}' >/dev/null; then echo "experiments: running (tmux session '${EXP_SESSION}')"; elif tmux has-session -t ${EXP_SESSION} 2>/dev/null; then echo "experiments: finished (window '${EXP_SESSION}' still open)"; else echo "experiments: not running"; fi`,
    `gr=$(pgrep -af '${GAN_PIPELINE_PATTERN}' | grep -oE '[^ /]+\\.ya?ml' | sed 's/\\.ya*ml$//' | sort -u | tr '\\n' ' '); ` +
      `gw=$(tmux ls -F '#{session_name}' 2>/dev/null | grep -E '^gan(-|$)' | tr '\\n' ' '); ` +
      `echo "GAN/diffusion: running: \${gr:-none}  (windows: \${gw:-none})"`,
    ...DATASETS.map((d) => `pgrep -f '${scriptPattern(d.script)}' >/dev/null && echo "download:    ${d.name} running (tmux session '${d.session}')"`),
    `true`,
  ].join("\n");
  const r = await ctx.remote(script, { cd: false, display: "check GPU, driver, disk, tools, project" });
  if (r.code !== 0) return;
  const cuda = r.output.match(/CUDA Version: ([\d.]+)/)?.[1];
  if (cuda && !versionAtLeast(cuda, [13, 2])) {
    ctx.print(`The driver supports CUDA ${cuda}, but this project's PyTorch build needs 13.2+. See the README's setup section.`, "warn");
  }
  if (/uv: +MISSING/.test(r.output)) ctx.print("Install uv on the remote: curl -LsSf https://astral.sh/uv/install.sh | sh", "warn");
  ctx.print("Check complete.", "ok");
}

/** A downloadable dataset: scripts/<script> run in its own tmux session; `choices` pass their value as arguments. */
type Dataset = { id: string; name: string; hint: string; session: string; script: string; choices: Choice[] };

export const DATASETS: Dataset[] = [
  {
    id: "vizwiz", name: "VizWiz", session: "vizwiz", script: "download_vizwiz.sh",
    hint: "~19 GB · images for img2img + VizWiz-Classification (test set)",
    choices: [
      { label: "Everything", value: "", hint: "train, val, test + annotations; skips what's already there" },
      { label: "Val and test only", value: "val test", hint: "7.5 GB; for when train is already there" },
    ],
  },
  {
    id: "imagenet-es", name: "ImageNet-ES", session: "imagenet-es", script: "download_imagenet_es.sh",
    hint: "26 GB zip, ~54 GB at peak · real camera/lighting shifts (eval)",
    choices: [{ label: "Download es-val and es-test", value: "", hint: "resumes and skips what's already there" }],
  },
  {
    id: "tiny-imagenet", name: "Tiny ImageNet", session: "tiny-imagenet", script: "download_tiny_imagenet.sh",
    hint: "248 MB · 64×64 photos; 55 of its 200 classes are ours",
    choices: [{ label: "Download train and val", value: "", hint: "resumes and skips what's already there" }],
  },
];

/** pgrep pattern for a script that doesn't match the checking command's own line ("download_vizwi[z].sh"). */
const scriptPattern = (script: string) => `${script.slice(0, -4)}[${script.at(-4)}]${script.slice(-3)}`;

/** One dataset's menu: re-attach to a running download, or choose what to do (incl. --status). */
async function runDownload(ctx: Ctx, ds: Dataset, sessionOpen: boolean, downloading: boolean): Promise<void> {
  const status = `bash scripts/${ds.script} --status`;
  const attach = async () => {
    await ctx.interactive(
      "Showing the download. Detach with ← (or Ctrl+b, then d); it keeps going.",
      "ssh",
      [...sshBase(ctx.cfg), "-tt", target(ctx.cfg), tmuxAttach(ds.session)],
    );
    ctx.print("Detached. Press w again to check on the download.", "info");
  };
  if (downloading) {
    ctx.print(`A ${ds.name} download is running.`, "info");
    if (sessionOpen) await attach();
    else ctx.print(`It isn't in the '${ds.session}' tmux session, so it can't be shown here. Check on it with Datasets → ${ds.name} → Check what's there.`, "warn");
    return;
  }
  const what = await ctx.choose(`${ds.name}: what should it do?`, [
    ...ds.choices,
    { label: "Check what's there", value: "--status", hint: "counts, free disk, end of the log; downloads nothing" },
  ]);
  if (what === null) return;
  if (what === "--status") {
    await ctx.remote(status);
    return;
  }
  if (sessionOpen) {
    // An earlier download's window, kept open so its outcome could be read. Show where it got to, then replace it.
    ctx.print("An earlier download has ended. Where it got to:", "info");
    await ctx.remote(status, { display: "download status" });
    const k = await ctx.remote(`tmux kill-session -t ${ds.session}`, { quiet: true });
    if (k.code !== 0) return;
  }
  const args = what ? ` ${what}` : "";
  const launch = `bash scripts/${ds.script}${args}; echo; echo 'Type exit to close this window.'; exec bash`;
  const r = await ctx.remote(`tmux new-session -d -s ${ds.session} -c "$PWD" ${q(launch)}`, {
    display: `tmux new-session -d -s ${ds.session} 'bash scripts/${ds.script}${args}'`,
  });
  if (r.code !== 0) return;
  await attach();
}

/** The Generation menu's configs (configs/generate/): the GANs, then their diffusion versions. Every one makes
 *  Genesis-way sets (all 200 Tiny classes, 150 per class, parts 0/1/2). A copied config can be typed in instead. */
export const GAN_CONFIGS: Choice[] = [
  { label: "GAN · GAN 1: ImageNet-ES style", value: "configs/generate/gan_es_v2.yaml", hint: "learns from ImageNet-ES photo pairs, images keep their camera settings; makes the manual and auto sets" },
  { label: "GAN · GAN 2: VizWiz style", value: "configs/generate/cyclegan_vizwiz.yaml", hint: "CycleGAN from unpaired Tiny ImageNet and VizWiz photos; makes the VizWiz set" },
  { label: "Diffusion · Camera (GAN 1's twin)", value: "configs/generate/diff_es.yaml", hint: "conditional diffusion on the same pairs; makes the manual and auto sets" },
  { label: "Diffusion · VizWiz LoRA (GAN 2's twin)", value: "configs/generate/diff_vizwiz.yaml", hint: "SD 1.5 LoRA, then img2img; Train and check also draws the strength sweep" },
  { label: "Other config…", value: "other", hint: "a copied GAN or diffusion config in configs/generate/" },
];
/** "GAN" or "Diffusion", from a config name (the diffusion configs are diff_*). */
export const generatorKind = (name: string) => (name.startsWith("diff_") ? "Diffusion" : "GAN");
/** What Generation → Results copies from a run's model/ folder: sample grids, scores, settings (not checkpoints). */
export const GAN_RESULT_FILES = ["/*.png", "/*.csv", "/*.json"];

const ganName = (config: string) => path.posix.basename(config).replace(/\.ya?ml$/, "");

async function chooseGanConfig(ctx: Ctx, question: string): Promise<string | null> {
  const choice = await ctx.choose(question, GAN_CONFIGS);
  if (choice !== "other") return choice;
  const answer = await ctx.ask("Config (relative to the project folder):", "configs/generate/");
  if (!answer) return null;
  if (!/^[\w./-]+\.ya?ml$/.test(answer) || answer.split("/").includes("..")) {
    ctx.print("Give a .yaml path relative to the project folder: letters, digits, . _ - / (no spaces or ..).", "error");
    return null;
  }
  return answer;
}

/** A GAN config's data root, run folder and model folder on the remote, or null (saying why). */
async function ganPaths(ctx: Ctx, config: string): Promise<{ dataRoot: string; run: string; model: string } | null> {
  const py =
    `.venv/bin/python -c 'import json; ` +
    `from generation.gan.common import load_gan_config as L, model_dir, run_dir; ` +
    `from camawaremoe.utils.paths import data_root; c = L(${JSON.stringify(config)}); ` +
    `print(json.dumps({"dataRoot": str(data_root()), "run": str(run_dir(c)), "model": str(model_dir(c))}))'`;
  const r = await ctx.remote(py, { quiet: true, display: `find ${ganName(config)}'s folders on the remote` });
  if (r.code !== 0) {
    ctx.print("Couldn't read the config on the remote. Sync code (y), then try again.", "error");
    return null;
  }
  try {
    return JSON.parse(r.output.trim().split("\n").pop()!);
  } catch {
    ctx.print("Couldn't read the run folders from the remote.", "error");
    return null;
  }
}

async function attachGan(ctx: Ctx, w: { session: string; name: string }): Promise<void> {
  await attachWindow(ctx, w.session, w.name);
}

/** The one GAN window, or the one picked when several are open; null if none (or cancelled). */
async function pickGanWindow(ctx: Ctx, j: Jobs, question: string): Promise<GanWindow | null> {
  const windows = ganWindowList(j);
  if (!windows.length) {
    ctx.print("No GAN or diffusion run is open. Start one with Run all steps.", "info");
    return null;
  }
  if (windows.length === 1) return windows[0];
  const picked = await ctx.choose(question, windows.map((w) => ({
    label: w.name, value: w.session, hint: `${w.running ? "running" : "finished, window open"} (tmux '${w.session}')`,
  })));
  return windows.find((w) => w.session === picked) ?? null;
}

type GanStart = "run" | "check" | "retrain";

/** Below this many cores, two GAN runs (8 image-loading workers each) compete for the CPU too. */
export const GAN_PARALLEL_CORES = 16;

/** Generation → Run all steps / Train and check / Retrain: scripts/remote_gan.sh in the config's own tmux session
 * (gan-<name>), then attach. Another GAN can be running at the same time; the same one can't. */
async function startGan(ctx: Ctx, j: Jobs, how: GanStart): Promise<void> {
  const retrain = how === "retrain";
  const config = await chooseGanConfig(ctx, retrain ? "Retrain which model from scratch?" : how === "check" ? "Train and check which model?" : "Run which model?");
  if (!config) return;
  const name = ganName(config);
  const session = ganSession(name);
  const windows = ganWindowList(j);
  if (windows.some((w) => w.running && ganSession(w.name) === session)) {
    ctx.print(`${name} is already running in tmux session '${windows.find((w) => ganSession(w.name) === session)!.session}'. ` +
      "Watch it with Attach (a), or Stop (5) it here first.", "warn");
    return;
  }
  const pre = await ctx.remote(
    `command -v tmux >/dev/null || echo NO_TMUX; [ -f ${q(config)} ] && echo CONFIG; [ -f scripts/remote_gan.sh ] && echo SCRIPT; ` +
      `echo "NPROC=$(nproc 2>/dev/null || echo 0)"; true`,
    { quiet: true, display: "pre-flight checks" },
  );
  if (pre.code !== 0) return;
  if (pre.output.includes("NO_TMUX")) {
    ctx.print("tmux isn't installed on the remote. Install it with: sudo apt install tmux", "error");
    return;
  }
  if (!pre.output.includes("CONFIG") || !pre.output.includes("SCRIPT")) {
    ctx.print(`${!pre.output.includes("CONFIG") ? config : "scripts/remote_gan.sh"} isn't on the remote yet: Sync code (y) first.`, "error");
    return;
  }
  if (!(await gpuFree(ctx, ["generation", "experiments", "baselines"], "A GAN/diffusion run"))) return;
  const others = windows.filter((w) => w.running).map((w) => w.name);
  if (others.length) {
    ctx.print(`Also running: ${others.join(", ")}. They'll share the GPU, so each goes slower than alone.`, "info");
    const cores = Number(field(pre.output, "NPROC") ?? 0);
    if (cores > 0 && cores < GAN_PARALLEL_CORES) {
      ctx.print(`The remote has ${cores} CPU cores; each run uses 8 image-loading workers, so they'll also compete ` +
        "for the CPU and image loading may hold them back.", "warn");
    }
  }
  if (retrain) {
    ctx.print(`Retraining replaces ${name}'s model and remakes every image in its run folder. Experiments already`, "warn");
    ctx.print("trained on the old images can't be compared with ones trained on the new.", "warn");
  }
  const question = retrain
    ? `Retrain ${name} from scratch in tmux session '${session}'? (replaces its model and images)`
    : how === "check"
      ? `Train and check ${name} in tmux session '${session}'? (no images yet; Run all steps makes them later)`
      : `Start ${name} in tmux session '${session}'? (training takes hours; re-running resumes)`;
  if (!(await ctx.confirm(question))) return;
  if (!(await launchGan(ctx, j, config, how))) return;
  ctx.print(`Started ${name}. You can quit this UI: it keeps going on the remote. Start another from Generation (n) too.`, "ok");
  await attachGan(ctx, { session, name });
}

/** Starts scripts/remote_gan.sh for one config in its own tmux session (gan-<name>), first closing that config's
 *  finished window if one is still open. False if a remote command failed. */
async function launchGan(ctx: Ctx, j: Jobs, config: string, how: GanStart): Promise<boolean> {
  const name = ganName(config);
  const session = ganSession(name);
  if (j.ganWindows.includes(session)) {
    // This model's last window, kept open so its outcome could be read.
    const k = await ctx.remote(`tmux kill-session -t ${session}`, { cd: false, quiet: true });
    if (k.code !== 0) return false;
    ctx.print(`Closed ${name}'s finished window.`, "info");
  }
  const flags = { run: "", check: "--train-only ", retrain: "--force " }[how];
  const launch = `bash scripts/remote_gan.sh ${flags}${q(config)}`;
  const r = await ctx.remote(`tmux new-session -d -s ${session} -c "$PWD" ${q(launch)}`, {
    display: `tmux new-session -d -s ${session} '${launch}'`,
  });
  return r.code === 0;
}

/** The models Start all four starts: every config in the Generation list (GAN 1, GAN 2, then their diffusion twins). */
export const ALL_MODELS = GAN_CONFIGS.filter((c) => c.value !== "other").map((c) => c.value);

/** Generation → Start all four: Run all steps for every model in ALL_MODELS at once, each in its own tmux session,
 *  after one confirmation. One already running is left alone. Each run skips what's already done (a trained model,
 *  checks with a result file, images on disk), so this also resumes everything. Doesn't attach: Attach (a) picks one. */
async function startAll(ctx: Ctx, j: Jobs): Promise<void> {
  const running = new Set(ganWindowList(j).filter((w) => w.running).map((w) => ganSession(w.name)));
  const todo = ALL_MODELS.filter((c) => !running.has(ganSession(ganName(c))));
  const busy = ALL_MODELS.filter((c) => !todo.includes(c)).map(ganName);
  if (busy.length) ctx.print(`Already running, left alone: ${busy.join(", ")}.`, "info");
  if (!todo.length) {
    ctx.print("All four are already running. Watch one with Attach (a).", "info");
    return;
  }
  const pre = await ctx.remote(
    [
      "command -v tmux >/dev/null || echo NO_TMUX",
      ...[...todo, "scripts/remote_gan.sh"].map((f) => `[ -f ${q(f)} ] || echo MISSING=${f}`),
      `echo "NPROC=$(nproc 2>/dev/null || echo 0)"`,
      "true",
    ].join("; "),
    { quiet: true, display: "pre-flight checks" },
  );
  if (pre.code !== 0) return;
  if (pre.output.includes("NO_TMUX")) {
    ctx.print("tmux isn't installed on the remote. Install it with: sudo apt install tmux", "error");
    return;
  }
  const missing = pre.output.split("\n").filter((l) => l.startsWith("MISSING=")).map((l) => l.slice(8).trim());
  if (missing.length) {
    ctx.print(`${missing.join(", ")} ${missing.length > 1 ? "aren't" : "isn't"} on the remote yet: Sync code (y) first.`, "error");
    return;
  }
  if (!(await gpuFree(ctx, ["generation", "experiments", "baselines"], "A GAN/diffusion run"))) return;
  const together = todo.length + busy.length;
  if (together > 1) {
    ctx.print(`${together} runs will share the GPU, so each goes slower than alone. One that runs out of GPU memory ` +
      "stops on its own; Start all four again resumes it.", "info");
    const cores = Number(field(pre.output, "NPROC") ?? 0);
    if (cores > 0 && cores < 8 * together) {
      ctx.print(`The remote has ${cores} CPU cores; each run uses 8 image-loading workers, so they'll also compete ` +
        "for the CPU.", "warn");
    }
  }
  const names = todo.map(ganName);
  const question = `Start ${names.join(", ")}, each in its own tmux session (${names.map(ganSession).join(", ")})? ` +
    "Each skips what's already done: a trained model, finished checks, images on disk.";
  if (!(await ctx.confirm(question))) return;
  const started: string[] = [];
  for (const config of todo) {
    if (!(await launchGan(ctx, j, config, "run"))) break;
    started.push(ganName(config));
  }
  if (!started.length) return;
  const left = names.filter((n) => !started.includes(n));
  ctx.print(`Started ${started.join(", ")}.` + (left.length ? ` Not started (see above): ${left.join(", ")}.` : "") +
    " You can quit this UI: they keep going on the remote. Watch one with Attach (a).", left.length ? "warn" : "ok");
}

/** Generation → Results: copy a run's model/ folder (sample grids, scores) here, summarise it, open the latest grid. */
async function ganResults(ctx: Ctx): Promise<void> {
  const config = await chooseGanConfig(ctx, "Results of which model?");
  if (!config) return;
  const name = ganName(config);
  const paths = await ganPaths(ctx, config);
  if (!paths) return;
  const exists = await ctx.remote(`[ -d ${q(paths.model)} ] && echo MODEL_DIR; true`, { cd: false, quiet: true, display: `look for ${name}'s model folder` });
  if (exists.code !== 0) return;
  if (!exists.output.includes("MODEL_DIR")) {
    ctx.print(`${name} has no results yet: start it with Run all steps.`, "warn");
    return;
  }
  const local = localRunDir(paths.dataRoot, paths.model);
  fs.mkdirSync(local, { recursive: true });
  const r = await ctx.exec(`rsync ← ${paths.model}`, "rsync", downloadArgs(ctx.cfg, paths.model, local, { include: GAN_RESULT_FILES }), { quiet: true });
  if (r.code !== 0) return;
  const copied = countFiles(r.output);
  ctx.print(`${copied ? `Copied ${copied} new file(s)` : "Already up to date"}: ${displayPath(local)}`, "ok");

  const read = (file: string) => {
    try {
      return fs.readFileSync(path.join(local, file), "utf8");
    } catch {
      return null;
    }
  };
  const done = read("train_done.json");
  const realism = read("realism.json");
  const auc = realism ? JSON.parse(realism).history?.at(-1)?.auc : undefined;
  ctx.print(
    (done ? `Training finished (${JSON.parse(done).steps.toLocaleString()} steps).` : "Training hasn't finished (still running, or stopped).") +
      (auc !== undefined ? ` Realism AUC ${Number(auc).toFixed(3)} (0.5 = can't tell from real, 1.0 = easy to spot).` : ""),
    done ? "info" : "warn",
  );
  const checkFiles = fs.readdirSync(local).filter((f) => /^extra_checks(_G_epoch\d+)?\.json$/.test(f)).sort();
  for (const f of checkFiles) {
    const c = JSON.parse(read(f)!);
    ctx.print(
      `Checks, ${c.checkpoint}: L1 on held-out scenes ${Number(c.tune.l1_generated).toFixed(4)} ` +
        `(do nothing ${Number(c.tune.l1_do_nothing).toFixed(4)}), tune/train ${Number(c.tune_over_train_l1).toFixed(2)}`,
      "info",
    );
  }
  if (checkFiles.length > 1) {
    ctx.print(`Lower held-out L1 is better; tune/train well above 1.2 = memorising. Images from a snapshot: ` +
      `uv run python -m generation.gan.generate --config ${config} --checkpoint G_epochNN.pt --force`, "info");
  }
  ctx.print(`Per-camera tables: eval_per_setting*.csv there. Images: Download (g) → Custom path → ${paths.run}/images`, "info");
  const grids = fs.readdirSync(local).filter((f) => /^sample_\d+\.png$/.test(f)).sort();
  if (grids.length) {
    ctx.print(`Opening the latest sample grid: ${grids.at(-1)}`, "ok");
    ctx.openFile(path.join(local, grids.at(-1)!));
  }
}

/** What the Baselines menu needs to know about the remote: data root, which ImageNet-ES copies are there, the index. */
type BaselinesState = {
  dataRoot: string; esFull: boolean; es256: boolean; index: boolean; vizwiz: boolean; script: boolean; cores: number;
};

async function baselinesState(ctx: Ctx): Promise<BaselinesState | null> {
  const py =
    `.venv/bin/python -c 'import json; from camawaremoe.utils.paths import data_root; r = data_root(); ` +
    `print(json.dumps({"dataRoot": str(r), "esFull": (r / "imagenet_es/es-val").is_dir(), ` +
    `"es256": (r / "imagenet_es_256/es-val").is_dir(), "index": (r / "baselines/index/imagenet_es.csv").exists(), ` +
    `"vizwiz": (r / "baselines/index/vizwiz_test.csv").exists()}))'; [ -f scripts/remote_baselines.sh ] && echo SCRIPT; ` +
    `echo "NPROC=$(nproc 2>/dev/null || echo 0)"; true`;
  const r = await ctx.remote(py, { quiet: true, display: "look at the baselines' data on the remote" });
  const line = r.output.split("\n").find((l) => l.trim().startsWith("{"));
  if (r.code !== 0 || !line) {
    ctx.print("Couldn't read the remote's data folder. Sync code (y), then try again.", "error");
    return null;
  }
  return { ...JSON.parse(line), script: r.output.includes("SCRIPT"), cores: Number(field(r.output, "NPROC") ?? 0) };
}

/** Baselines → Build index: python -m baselines.index, on the full ImageNet-ES or the 256 px copies. */
async function buildBaselinesIndex(ctx: Ctx): Promise<void> {
  const st = await baselinesState(ctx);
  if (!st) return;
  if (!st.esFull && !st.es256) {
    ctx.print("No ImageNet-ES on the remote: download it with Datasets (w) → ImageNet-ES first (Tiny ImageNet too).", "error");
    return;
  }
  let esRoot = st.esFull ? "imagenet_es" : "imagenet_es_256";
  if (st.esFull && st.es256) {
    const pick = await ctx.choose("Index which ImageNet-ES copy?", [
      { label: "Full size", value: "imagenet_es", hint: "imagenet_es/ (Datasets → ImageNet-ES)" },
      { label: "256 px copies", value: "imagenet_es_256", hint: "imagenet_es_256/ (what the committed results used)" },
    ]);
    if (!pick) return;
    esRoot = pick;
  }
  if (st.index && !(await ctx.confirm("The index exists already. Build it again? (The same splits come out; runs are kept.)"))) return;
  const r = await ctx.remote(`uv run python -m baselines.index --es-root ${esRoot}`, { tty: true, display: `build the baselines index (${esRoot})` });
  if (r.code === 0) ctx.print("Index ready. Next: Baselines → Run the plan.", "ok");
}

/** Packed: the most runs at once (JOBS) by CPU cores, since image loading shares the CPU. Within it the plan keeps to
 * the table's GPU rules: one ResNet-152 at a time and never next to a ResNet-50, up to 2 ResNet-50s, 4 MobileNets. */
export function packedBaselineJobs(cores: number): number {
  return cores >= 24 ? 4 : cores >= 12 ? 3 : 2;
}

/** Workers per run (WORKERS, image-loading processes per step) for Run the plan. Auto is the plan's own default
 * (cores / runs at once, 2-8); More is 1.5x that, uncapped: each run's main process mostly waits on the GPU, so a
 * few workers more than cores can keep the GPU fed. Unknown cores: Auto only. */
export function baselineWorkers(cores: number, jobs: number): { auto: number; more: number } {
  const per = Math.floor(cores / Math.max(1, jobs));
  const auto = Math.min(8, Math.max(2, per));
  return { auto, more: Math.max(auto + 1, Math.floor((per * 3) / 2)) };
}

/** What Run the plan runs: env settings for scripts/baselines_plan.sh (the experiment table, EXPERIMENT_CHOICES.md 12). */
export const BASELINE_PARTS: Choice[] = [
  { label: "Everything", value: "STEPS=train,manual", hint: "rows 1-7, 11, 12 (x 3 seeds), then 14-16, 19, 20 (clean, seed 0); ResNet-152s last: train + test, ES-test manual, the table" },
  { label: "Everything + optional rows", value: "STEPS=train,manual OPTIONAL=1", hint: "also rows 10 (one synthetic part each), 13 (AugMix, ResNet-152 / MobileNet) and 17-18 (clean + geometric)" },
  { label: "Train + test only", value: "STEPS=train", hint: "skips the ES-test manual tests (54,000 photos per model)" },
  { label: "ES-test manual only", value: "STEPS=manual", hint: "for the models already trained" },
  { label: "MoE tuning grid only", value: "STEPS=train,manual ONLY=tune",
    hint: "row 23: tune1-tune8, nudge x load-balancing weight on row 20's data, seed 0 (EXPERIMENT_CHOICES.md 13.11); train + test, ES-test manual" },
  { label: "BLV flaws on ES only", value: "STEPS=train,manual ONLY=blv",
    hint: "row blv: blv_a ResNet-50, blv_d MoE, blv_t MoE + flaw teacher on real ES photos with VizWiz-rate flaws, 3 seeds (EXPERIMENT_CHOICES.md 14); counts the flaw rates first if needed" },
];

/** Experiments → MoE benchmarks: where the MoE's rows run (EXPERIMENT_CHOICES.md 13). */
export const MOE_INFO = "MoE benchmarks run inside the baselines plan (Tiny ImageNet baselines → Run the plan), next to " +
  "the baselines on the same data: 2d (real only), 3d (+ GAN set), 4d (+ diffusion set), and 14d-16d and 20d in clean mode. " +
  "Once every seed of 2d / 3d / 4d is done, the plan picks the best of them by mean ES-tune auto " +
  "(runs/baselines/moe_pick.json says which and why) and trains the ablations on that data: 8 (fixed equal gates), " +
  "9a (no settings), 9b (settings dropout, no KL), 9c (+ hand flaw labels). Row blv (Run the plan → BLV flaws on ES " +
  "only) trains blv_d and blv_t (+ flaw teacher) on real ES photos with BLV flaws. Tiny ImageNet baselines → Progress shows them.";

/** Baselines → Run the plan: scripts/remote_baselines.sh (the plan, resumable) in tmux 'baselines', then attach. */
async function startBaselines(ctx: Ctx, j: Jobs): Promise<void> {
  if (j.baseActive) {
    ctx.print(`The baselines plan is already running in tmux session '${BASE_SESSION}'. Watch it with Attach (a).`, "warn");
    return;
  }
  const st = await baselinesState(ctx);
  if (!st) return;
  if (!st.script) {
    ctx.print("scripts/remote_baselines.sh isn't on the remote yet: Sync code (y) first.", "error");
    return;
  }
  if (!st.index) {
    ctx.print("No baselines index on the remote yet: Baselines → Build index first.", "error");
    return;
  }
  if (!st.vizwiz) ctx.print("The index has no VizWiz test list (VizWiz-Classification wasn't on disk), so the VizWiz tests will fail. Get VizWiz with Datasets (w), then Build index again.", "warn");
  const steps = await ctx.choose("Run which part of the plan? (finished steps are skipped)", BASELINE_PARTS);
  if (!steps) return;
  const busy = j.genActive || j.expActive || j.ganActive;
  const packed = packedBaselineJobs(st.cores);
  const why = busy ? "another GPU job is running" : st.cores ? `${st.cores} CPU cores` : "core count unknown";
  const ways = [
    { label: `Packed by model${busy ? "" : " (recommended)"}`, value: String(packed),
      hint: `up to ${packed} at once: one ResNet-152 at a time and never next to a ResNet-50, up to 2 ResNet-50s, up to 4 MobileNets` },
    { label: `One at a time${busy ? " (recommended)" : ""}`, value: "1", hint: "one run after another: slowest, lightest" },
  ];
  if (busy) ways.reverse();
  const parallel = await ctx.choose(`How many runs at once? (same results either way; ${why})`, ways);
  if (!parallel) return;
  const w = baselineWorkers(st.cores, Number(parallel));
  const workerWays: Choice[] = [
    { label: `Auto (${st.cores ? w.auto : "cores / runs at once, 2-8"})`, value: "auto",
      hint: "the plan's default: the CPU cores split between the runs, between 2 and 8 each" },
    { label: "Custom", value: "custom", hint: "type how many per run (above the cores is allowed)" },
  ];
  if (st.cores) workerWays.splice(1, 0, { label: `More (${w.more})`, value: String(w.more),
    hint: `1.5x the cores' share per run (${w.more} x ${parallel} = ${w.more * Number(parallel)} on ${st.cores} cores): when the GPU waits on image loading` });
  let workers = await ctx.choose("Image-loading workers per run?", workerWays);
  if (workers === null) return;
  if (workers === "auto") workers = "";
  if (workers === "custom") {
    const typed = await ctx.ask("Workers per run (a whole number from 1 up):", String(w.more));
    if (typed === null) return;
    if (!/^[1-9][0-9]*$/.test(typed.trim())) {
      ctx.print(`Workers must be a whole number from 1 up, not '${typed}'.`, "error");
      return;
    }
    workers = typed.trim();
  }
  if (!(await gpuFree(ctx, ["generation", "experiments", "gan"], "The baselines plan"))) return;
  const how = (parallel === "1" ? "one run at a time" : `packed by model, up to ${parallel} runs at once`) +
    (workers ? `, ${workers} workers each` : "");
  if (!(await ctx.confirm(`Start the baselines plan in tmux session '${BASE_SESSION}', ${how}? ` +
    "(hours; Attach shows its progress)"))) return;
  if (j.baseSession) {
    const k = await ctx.remote(`tmux kill-session -t ${BASE_SESSION}`, { cd: false, quiet: true });
    if (k.code !== 0) return;
    ctx.print("Closed the finished plan's window.", "info");
  }
  const launch = `env ${steps} JOBS=${parallel}${workers ? ` WORKERS=${workers}` : ""} bash scripts/remote_baselines.sh`;
  const r = await ctx.remote(`tmux new-session -d -s ${BASE_SESSION} -c "$PWD" ${q(launch)}`, {
    display: `tmux new-session -d -s ${BASE_SESSION} '${launch}'`,
  });
  if (r.code !== 0) return;
  ctx.print("Started. You can quit this UI: the plan keeps going on the remote.", "ok");
  await attachWindow(ctx, BASE_SESSION, "the baselines plan");
}

/** Where Baselines → Results copies these from <data root>/runs/baselines/ on the remote: the table, the MoE's
 * pick of rows 8 / 9's data once baselines.pick_best has made it (EXPERIMENT_CHOICES.md 13.7), and every MoE run's
 * Grad-CAM pictures and summary (python -m baselines.gradcam: exp<row>_moe_s<seed>/gradcam/), not its weights. */
export const BASELINE_RESULT_FILES = ["/baseline_results.md", "/baseline_results.csv", "/baseline_runs.csv",
  "/moe_pick.json", "/moe_pick.md", "/exp*_moe_s*/", "/exp*_moe_s*/gradcam/", "/exp*_moe_s*/gradcam/**"];

/** Where Baselines → Results puts its copy: ~/Desktop/results_<yyyy>_<mm>_<dd> (today, local time), one folder per
 * day; CAMAWARE_BASELINE_RESULTS_PARENT replaces ~/Desktop (tests). */
export function baselineResultsDir(now: Date = new Date()): string {
  const parent = process.env.CAMAWARE_BASELINE_RESULTS_PARENT || path.join(os.homedir(), "Desktop");
  const p2 = (n: number) => String(n).padStart(2, "0");
  return path.join(parent, `results_${now.getFullYear()}_${p2(now.getMonth() + 1)}_${p2(now.getDate())}`);
}

/** Baselines → Results: rebuild the table on the remote, copy it (with the MoE pick and the Grad-CAM) to today's
 * results folder on the Desktop, show them and any failed steps. */
async function baselineResults(ctx: Ctx): Promise<void> {
  const st = await baselinesState(ctx);
  if (!st) return;
  const runs = `${st.dataRoot.replace(/\/+$/, "")}/runs/baselines`;
  const c = await ctx.remote(`uv run python -m baselines.collect > /dev/null && echo COLLECTED; grep -h 'FAIL ' ${q(runs)}/logs/plan.log 2>/dev/null | tail -20; true`,
    { quiet: true, display: "rebuild the baselines table" });
  if (c.code !== 0) return;
  if (!c.output.includes("COLLECTED")) {
    ctx.print("No baseline runs yet: start them with Baselines → Run the plan.", "warn");
    return;
  }
  const local = baselineResultsDir();
  fs.mkdirSync(local, { recursive: true });
  const r = await ctx.exec(`rsync ← ${runs}`, "rsync", downloadArgs(ctx.cfg, runs, local, { include: BASELINE_RESULT_FILES, pruneEmptyDirs: true }), { quiet: true });
  if (r.code !== 0) return;
  ctx.print(`Copied the table to ${displayPath(local)}`, "ok");
  const gradcam = fs.readdirSync(local).filter((d) => /^exp.*_moe_s\d+$/.test(d)
    && fs.existsSync(path.join(local, d, "gradcam", "summary.json"))).sort();
  if (gradcam.length) {
    ctx.print(`Grad-CAM of ${gradcam.length} MoE run(s) (${gradcam.join(", ")}): ${displayPath(local)}/<run>/gradcam/`, "ok");
  }
  const failed = c.output.split("\n").filter((l) => l.includes("FAIL "));
  for (const l of failed) ctx.print(l.trim(), "warn");
  if (failed.length) ctx.print("Each failed step's log: runs/baselines/logs/<step>.log on the remote. Run the plan again to retry them.", "info");
  try {
    for (const line of fs.readFileSync(path.join(local, "baseline_results.md"), "utf8").split("\n").filter((l) => l.startsWith("|"))) {
      ctx.print(line, "out");
    }
  } catch {
    // nothing copied: rsync printed why
  }
  ctx.print("To update the copy in git: uv run python -m baselines.collect --runs <that folder> --out results/mobilenet_baselines", "info");
  const pick = path.join(local, "moe_pick.md");
  if (fs.existsSync(pick)) {
    ctx.print("MoE pick (rows 8 / 9a-c):", "ok");
    for (const line of fs.readFileSync(pick, "utf8").split("\n").filter((l) => l.trim())) ctx.print(line, "out");
    ctx.print(`Copied to ${displayPath(pick)}: the entry for EXPERIMENT_CHOICES.md 13.8 (the pick log).`, "info");
  }
}

export const ACTIONS: Action[] = [
  {
    id: "connection", key: "c", label: "Connection", needsConnection: false,
    summary: "Connect (password once); when connected: check the machine or disconnect",
    help: [
      "Not connected: opens one shared SSH connection that every other action reuses, so you",
      "type the password once per session, then checks the machine. It stays open for 8 hours",
      "of inactivity, even after you quit. The first time, ssh may ask you to confirm the",
      "machine's fingerprint: type yes. Tip: press k to set up an SSH key and skip the password.",
      "Connected: Check machine shows the GPU and memory in use, the driver's CUDA version (13.2+",
      "needed), free disk, uv, tmux, the code and Python environment, and running jobs (full run,",
      "dataset downloads). Read-only. Disconnect closes the shared connection; jobs running in",
      "tmux keep going.",
    ],
    async run(ctx) {
      if (ctx.isConnected()) {
        const what = await ctx.choose(`Connection to ${label(ctx.cfg)}: what should it do?`, [
          { label: "Check machine", value: "check", hint: "GPU, driver/CUDA, disk, uv, tmux, project, running jobs" },
          { label: "Disconnect", value: "disconnect", hint: "close the shared SSH connection (running jobs keep going)" },
        ]);
        if (what === "check") return checkMachine(ctx);
        if (what === "disconnect") {
          const r = await ctx.exec("ssh -O exit", "ssh", disconnectArgs(ctx.cfg), { quiet: true, hint: false });
          ctx.print(r.code === 0 ? "Disconnected." : "Wasn't connected.", "info");
        }
        return;
      }
      const code = await ctx.interactive(
        `Connecting to ${label(ctx.cfg)}. Type the password when asked.`,
        "ssh",
        connectArgs(ctx.cfg),
      );
      if (code !== 0) {
        ctx.print("Couldn't connect. The reason was printed above the UI (scroll up). Common causes:", "error");
        ctx.print("  wrong password or user (s to edit settings) · wrong port · machine off or not reachable", "warn");
        return;
      }
      ctx.print(`Connected to ${label(ctx.cfg)}.`, "ok");
      await checkMachine(ctx);
    },
  },
  {
    id: "sync", key: "y", label: "Sync code", needsConnection: true,
    summary: "Copy the code to the remote and install new packages (preview first)",
    help: [
      "Copies pyproject.toml, uv.lock, src/, generation/, baselines/, configs/, scripts/, tests/ and the",
      "README to the remote project folder. Data, .venv and node_modules are never copied.",
      "Shows what would change and asks before copying. Only changed files are sent.",
      "It never deletes files on the remote. Safe to run during a full run: the run keeps",
      "using the code it started with until it is restarted.",
      "Then sets up the Python environment when it's needed: when pyproject.toml or uv.lock changed",
      "(uv sync installs the new packages), or the first time (no .venv yet). It asks first if a job is",
      "running, since packages would change under it. Setup env (e) does it on demand, or rebuilds.",
    ],
    async run(ctx) {
      const dry = await ctx.exec("rsync (preview)", "rsync", syncArgs(ctx.cfg, true), { quiet: true });
      if (dry.code !== 0) {
        ctx.print(dry.output.trim(), "error");
        return;
      }
      const changes = dry.output.split("\n").filter((l) => /^[<>c.][fdL]/.test(l) && !/^\.d/.test(l));
      const files = changes.filter((l) => /^[<>c]f/.test(l));
      if (files.length === 0) {
        ctx.print("The remote already has the latest code.", "ok");
        const v = await ctx.remote("[ -x .venv/bin/python ] || echo NO_VENV; true", { quiet: true, hint: false, display: "look for .venv" });
        if (v.code === 0 && v.output.includes("NO_VENV")) await setupAfterSync(ctx, [], false);
        return;
      }
      for (const l of files.slice(0, 15)) ctx.print(`  ${l.includes("+++++++") ? "+" : "~"} ${l.slice(12)}`, "out");
      if (files.length > 15) ctx.print(`  … and ${files.length - 15} more`, "out");
      if (!(await ctx.confirm(`Copy ${files.length} new/changed file(s) to ${ctx.cfg.remoteDir}?`))) return;
      const r = await ctx.exec("rsync", "rsync", syncArgs(ctx.cfg, false), { quiet: true });
      if (r.code !== 0) {
        ctx.print(r.output.trim(), "error");
        return;
      }
      ctx.print(`Copied ${files.length} file(s).`, "ok");
      const { hasVenv } = await removeStaleCode(ctx);
      await setupAfterSync(ctx, files.map((l) => l.slice(12).trim()), hasVenv);
    },
  },
  {
    id: "setup", key: "e", label: "Setup env", needsConnection: true,
    summary: "Python 3.12 + packages on the remote (Sync code does this when needed)",
    help: [
      "Sync code (y) already does this whenever pyproject.toml or uv.lock changed, or there's no .venv yet.",
      "Install / update: creates the Python environment if missing (a uv-managed Python 3.12,",
      "which includes the headers torch.compile needs), installs the exact package versions",
      "from uv.lock, then checks PyTorch can see the GPU.",
      "Rebuild from scratch: deletes .venv first. Fixes 'Python.h: No such file' errors and",
      "environments built with the wrong Python.",
      "The first install downloads PyTorch (a few GB) and can take several minutes.",
    ],
    async run(ctx) {
      const mode = await ctx.choose("Set up the Python environment", [
        { label: "Install / update now", value: "update", hint: "keep .venv, run uv sync (Sync code does this when needed)" },
        { label: "Rebuild from scratch", value: "rebuild", hint: "delete .venv first (fixes Python.h errors)" },
      ]);
      if (!mode) return;
      if (mode === "rebuild" && !(await ctx.confirm("Delete the remote .venv and rebuild it?"))) return;
      if (mode === "rebuild") {
        const j = await jobs(ctx);
        if (j.genActive || j.expActive || j.ganActive || j.baseActive) {
          const who = j.genActive ? "A generation run" : j.expActive ? "An experiment batch" : j.ganActive ? "A GAN/diffusion run" : "The baselines plan";
          ctx.print(`${who} is using this environment. Stop it first.`, "error");
          return;
        }
      }
      await installEnv(ctx, mode === "rebuild");
    },
  },
  {
    id: "manifest", key: "m", label: "Manifest", needsConnection: true,
    summary: "Plan the images: pilot (50) or full (115k)",
    help: [
      "Writes manifest.jsonl: every image's class, prompt, seed and settings, before any GPU",
      "work. Deterministic: rebuilding it gives the same file. Takes a few seconds.",
      "Refuses to overwrite an existing manifest built from different settings, so a run in",
      "progress can't switch prompts. For the pilot it offers to rebuild with --force.",
      "Sample run and Full run build their manifest automatically.",
    ],
    async run(ctx) {
      const which = await ctx.choose("Which manifest?", [
        { label: "Pilot", value: "pilot", hint: "5 classes × 10 images" },
        { label: "Full", value: "full", hint: "200 classes × 575 images" },
      ]);
      if (!which) return;
      if (await buildManifest(ctx, which === "pilot")) ctx.print("Manifest ready.", "ok");
    },
  },
  {
    id: "datasets", key: "w", label: "Datasets", needsConnection: true,
    summary: "Download VizWiz, ImageNet-ES or Tiny ImageNet on the remote, or check what's there",
    help: [
      "Pick a dataset, then what to do. Each downloads on the remote inside its own tmux session",
      "(named after the dataset), so it keeps going if you quit this UI or lose Wi-Fi.",
      "VizWiz: train/val/test images (~19 GB) + QualityIssues and VizWiz-Classification",
      "annotations into <data root>/vizwiz/, needed before img2img (schnell_i2i.yaml) runs.",
      "ImageNet-ES: es-val and es-test (26 GB zip, ~54 GB disk at peak) into <data root>/imagenet_es/.",
      "Tiny ImageNet: train and val (248 MB zip, 110k 64×64 photos) into <data root>/tiny_imagenet/.",
      "Check what's there: counts, free disk, the end of the log. Finished parts are skipped and a",
      "stopped download resumes. Detach with ← (or Ctrl+b then d); press w again to re-attach.",
    ],
    async run(ctx) {
      const checks = DATASETS.flatMap((d) => [
        `tmux has-session -t ${d.session} 2>/dev/null && echo SESSION:${d.id}`,
        `pgrep -f '${scriptPattern(d.script)}' >/dev/null && echo DOWNLOADING:${d.id}`,
      ]);
      const pre = await ctx.remote([`command -v tmux >/dev/null || echo NO_TMUX`, ...checks, `true`].join("; "), {
        quiet: true, display: "pre-flight checks",
      });
      if (pre.output.includes("NO_TMUX")) {
        ctx.print("tmux isn't installed on the remote. Install it with: sudo apt install tmux", "error");
        return;
      }
      const flag = (what: string, d: Dataset) => pre.output.split(/\s+/).includes(`${what}:${d.id}`);
      const id = await ctx.choose(
        "Datasets: which one?",
        DATASETS.map((d) => ({ label: d.name, value: d.id, hint: flag("DOWNLOADING", d) ? `downloading now · ${d.hint}` : d.hint })),
      );
      const ds = DATASETS.find((d) => d.id === id);
      if (!ds) return;
      await runDownload(ctx, ds, flag("SESSION", ds), flag("DOWNLOADING", ds));
    },
  },
  {
    id: "sample", key: "r", label: "Sample run", needsConnection: true,
    summary: "Generate a few pilot images, then open a contact sheet",
    help: [
      "Generates N images (default 10) from the pilot set (water bottle, remote control, pot,",
      "lion, grocery store) with a live progress bar, then builds a contact sheet, copies it",
      "to outputs/remote/ on your Mac and opens it. Re-running continues with the next images.",
      "The first run downloads the model (~34 GB) and compiles it (1–2 min), so it's slow.",
      "Esc cancels; finished images are kept.",
    ],
    async run(ctx) {
      const answer = await ctx.ask("How many images?", "10");
      if (answer === null) return;
      const n = Number(answer);
      if (!Number.isInteger(n) || n < 1 || n > 1000) {
        ctx.print("Enter a whole number from 1 to 1000.", "error");
        return;
      }
      if (!(await gpuFree(ctx, ["generation", "experiments", "gan", "baselines"], "A sample run"))) return;
      if (!(await buildManifest(ctx, true))) return;
      const g = await ctx.remote(gen(ctx, "generate", `--pilot --limit ${n}`), { tty: true });
      if (g.code !== 0) return;
      const cs = await ctx.remote(gen(ctx, "contact_sheet", "--pilot --per-class 10"));
      const remotePath = cs.output.match(/Wrote (\S+contact_sheet\.jpg)/)?.[1];
      if (cs.code !== 0 || !remotePath) return;
      const localDir = path.join(REPO_ROOT, "outputs", "remote");
      fs.mkdirSync(localDir, { recursive: true });
      const local = path.join(localDir, `contact_sheet_${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}.jpg`);
      const f = await ctx.exec("copy contact sheet to your Mac", "rsync", fetchArgs(ctx.cfg, remotePath, local), { quiet: true });
      if (f.code !== 0) {
        ctx.print(f.output.trim(), "error");
        return;
      }
      ctx.print(`Contact sheet: ${path.relative(REPO_ROOT, local)}`, "ok");
      ctx.openFile(local);
    },
  },
  {
    id: "full", key: "f", label: "Full run", needsConnection: true,
    summary: "Start the 115k-image run in tmux (survives logout)",
    help: [
      "Builds the full manifest, then generates all images inside a tmux session named 'gen'",
      "on the remote, so it keeps running if you quit this UI, close the laptop or lose Wi-Fi.",
      "Target: ~115k images in ~12 h. Watch it with Status (t); stop it with Stop run (x).",
      "Resumable: if it stops for any reason, Full run continues where it left off.",
    ],
    async run(ctx) {
      const pre = await ctx.remote(
        [
          `command -v tmux >/dev/null || echo NO_TMUX`,
          `tmux has-session -t ${SESSION} 2>/dev/null && echo SESSION_OPEN`,
          `pgrep -f '${GEN_PATTERN}' >/dev/null && echo GEN_ACTIVE`,
          `pgrep -f '${EXP_PATTERN}' >/dev/null && echo EXP_ACTIVE`,
          `pgrep -f '${GAN_PATTERN}' >/dev/null && echo GAN_ACTIVE`,
          `pgrep -f '${BASE_PATTERN}' >/dev/null && echo BASE_ACTIVE`,
          `true`,
        ].join("; "),
        { quiet: true, display: "pre-flight checks" },
      );
      if (pre.code !== 0) {
        ctx.print(pre.output.trim(), "error");
        return;
      }
      if (pre.output.includes("NO_TMUX")) {
        ctx.print("tmux isn't installed on the remote. Install it with: sudo apt install tmux", "error");
        return;
      }
      if (pre.output.includes("GEN_ACTIVE")) {
        ctx.print(`A run is already active in tmux session '${SESSION}'. Use Status (t), Attach (a) or Stop run (x).`, "warn");
        return;
      }
      if (["EXP_ACTIVE", "GAN_ACTIVE", "BASE_ACTIVE"].some((f) => pre.output.includes(f))) {
        const who = pre.output.includes("EXP_ACTIVE") ? "An experiment batch" : pre.output.includes("GAN_ACTIVE") ? "A GAN/diffusion run" : "The baselines plan";
        ctx.print(`${who} is using the GPU. A full run now would compete for GPU memory.`, "warn");
        if (!(await ctx.confirm("Start the full run anyway?"))) return;
      }
      if (!(await ctx.confirm(`Start the full run in tmux session '${SESSION}'? (~115k images, ~12 h)`))) return;
      if (pre.output.includes("SESSION_OPEN")) {
        // The last run's window, kept open so its outcome could be read.
        const k = await ctx.remote(`tmux kill-session -t ${SESSION}`, { cd: false, quiet: true });
        if (k.code !== 0) return;
        ctx.print("Closed the finished run's window.", "info");
      }
      const launch = `bash scripts/remote_full_run.sh ${q(ctx.cfg.genConfig)}`;
      const r = await ctx.remote(`tmux new-session -d -s ${SESSION} -c "$PWD" ${q(launch)} && sleep 3 && tmux has-session -t ${SESSION}`, {
        display: `tmux new-session -d -s ${SESSION} '${launch}'`,
      });
      if (r.code !== 0) {
        ctx.print("The session exited right away. Attach isn't possible; run the sample first to see the error.", "error");
        return;
      }
      ctx.print("Started. You can quit this UI: the run keeps going on the remote.", "ok");
      ctx.showStatus(false);
    },
  },
  {
    id: "status", key: "t", label: "Status", needsConnection: true,
    summary: "Live progress: count, img/h, ETA, VRAM, GPU use",
    help: [
      "Live view of the full run, refreshed every 5 seconds: progress bar, images per hour,",
      "time remaining, peak GPU memory, current GPU use, and the last lines of generate.log.",
      "Press p to switch between the full run and the pilot, Esc to go back.",
    ],
    async run(ctx) {
      ctx.showStatus(false);
    },
  },
  {
    id: "attach", key: "a", label: "Attach", needsConnection: true,
    summary: "Watch anything on the remote: FLUX run, GAN/diffusion runs, experiments, baselines, downloads",
    help: [
      "Lists every open window on the remote (the FLUX full run or top-up, each GAN/diffusion run, the experiment",
      "batch, the baselines plan, dataset downloads and any other tmux session), each marked running or",
      "finished, and shows the one you pick right here (just that one when only one is open). To come back without stopping",
      "it: press ← (or Ctrl+b, release, then d); that brings back this list. ← or Esc in the list goes back to",
      "the menu. Ctrl+c in there stops that job.",
    ],
    async run(ctx) {
      const state = (w: OpenWindow) => (w.running === null ? "tmux session" : w.running ? "running" : "finished, window open");
      for (let first = true; ; first = false) {
        const windows = await openWindows(ctx);
        if (!windows) return;
        if (!windows.length) {
          ctx.print(first
            ? "Nothing is open on the remote. Start something with Full run (f), Generation (n), Experiments (p) or Datasets (w)."
            : "Nothing is open on the remote any more.", "info");
          return;
        }
        let pick: OpenWindow | undefined = windows[0];
        if (!first || windows.length > 1) { // after a detach, always the list, so ← doesn't drop straight back in
          const chosen = await ctx.choose("Attach to which window? (detach: ←; back: ← or Esc)", windows.map((w) => ({
            label: w.label, value: w.session, hint: `${state(w)} · tmux '${w.session}'`,
          })));
          pick = windows.find((w) => w.session === chosen);
        }
        if (!pick) return;
        await attachWindow(ctx, pick.session, pick.label, "");
      }
    },
  },
  {
    id: "filter", key: "l", label: "Filter", needsConnection: true,
    summary: "CLIP-check images; keep the best 500/class",
    help: [
      "Scores every generated image with CLIP against all 200 classes. Report only prints pass",
      "rates and changes nothing. Apply keeps the best 500 per class in images/ and moves the",
      "rest to rejected/ (nothing is deleted; re-running is safe).",
      "Best run after the full run finishes; during a run it competes for GPU memory.",
      "ResNet-50 check: per-class rate at which an ImageNet ResNet-50 puts the true class in its",
      "top-5. Low classes are drawn in a way ImageNet doesn't recognise: improve their description.",
      `Top up: after Apply, generates more images for every class below a target, keeps those that`,
      `pass the same CLIP check, adds them to images/ and deletes the rest. Runs in tmux '${SESSION}'.`,
      "The first run downloads the CLIP model (~1.7 GB).",
    ],
    async run(ctx) {
      const mode = await ctx.choose("Filter which images?", [
        { label: "Full run: report only", value: "report", hint: "pass rates, no changes" },
        { label: "Full run: apply", value: "apply", hint: "keep best 500/class, move the rest" },
        { label: "Pilot: report only", value: "pilot", hint: "pass rates for the sample images" },
        { label: "Pilot: ResNet-50 check", value: "resnet", hint: "does an ImageNet ResNet-50 see the right class?" },
        { label: "Full run: top up", value: "topup", hint: "generate more for classes below a target, add those that pass" },
      ]);
      if (!mode) return;
      if (mode === "topup") {
        await topUp(ctx);
        return;
      }
      if (mode === "resnet") {
        const r = await ctx.remote(`${PY}.check_resnet --config ${q(ctx.cfg.genConfig)} --pilot`, { tty: true });
        if (r.code === 0) ctx.print("ResNet-50 check finished (per-class results in resnet_check.csv; Download → Pilot copies it).", "ok");
        return;
      }
      if (mode !== "pilot" && (await jobs(ctx)).genActive) {
        ctx.print("A full run is still generating. Filtering now uses extra GPU memory and only covers images so far.", "warn");
        if (!(await ctx.confirm("Filter anyway?"))) return;
      }
      if (!(await gpuFree(ctx, ["experiments", "gan", "baselines"], "Filtering"))) return;
      if (mode === "apply" && !(await ctx.confirm("Move images that don't make the cut into rejected/?"))) return;
      const flags = mode === "apply" ? "" : mode === "pilot" ? "--pilot --no-move" : "--no-move";
      const r = await ctx.remote(gen(ctx, "filter", flags), { tty: true });
      if (r.code === 0) ctx.print("Filter finished.", "ok");
    },
  },
  {
    id: "gans", key: "n", label: "Generation", needsConnection: true,
    summary: "Train a GAN or diffusion model and make its images (ImageNet-ES or VizWiz style)",
    help: [
      "Training images from Tiny ImageNet photos, Genesis's way (all 200 classes, 150 per class, parts 0/1/2).",
      "GANs: GAN 1 (ImageNet-ES style, keeps the camera settings it made each photo for; a snapshot every 4",
      "epochs) and GAN 2 (VizWiz style). Diffusion: their twins, Camera and VizWiz LoRA. Run all steps: index,",
      "train, evaluate and extra checks (each snapshot too), generate and the",
      "realism check (scripts/gan_pipeline.sh) in its own tmux session, gan-<config> (survives logout);",
      "training takes hours. Re-running resumes: a trained model isn't retrained, images on disk are kept.",
      "Train and check stops before making images (inspect Results first; with snapshots, pick an epoch).",
      "Retrain from scratch replaces the model and every image. Starting shows the run (detach: ← or Ctrl+b",
      "then d, or watch later with Attach (a)); Stop ends one (a training stopped midway starts over next time).",
      "Different models can run at the same time (they share the GPU); Start all four starts every one at once, each",
      "in its own tmux session, skipping what's done (trained models, finished checks, images on disk), so it also",
      "resumes them. Results copies the sample grids",
      "and scores to your Mac and opens the latest grid. Needs Tiny ImageNet plus ImageNet-ES or VizWiz (w).",
    ],
    async run(ctx) {
      const j = await jobs(ctx);
      const windows = ganWindowList(j);
      const running = windows.filter((w) => w.running).map((w) => w.name);
      const finished = windows.filter((w) => !w.running).map((w) => w.name);
      const state = [running.length && `running: ${running.join(", ")}`, finished.length && `finished: ${finished.join(", ")}`]
        .filter(Boolean).join("; ") || "nothing running";
      const choice = await ctx.choose(`Generation (${state}): what should it do?`, [
        { label: "Start all four", value: "all", hint: "GAN 1, GAN 2, Camera and VizWiz LoRA diffusion, each in its own tmux; skips what's done" },
        { label: "Run all steps", value: "run", hint: running.length ? "another model can run alongside (shares the GPU)" : "index, train, checks, generate, realism (tmux; resumable)" },
        { label: "Train and check", value: "check", hint: "the same up to the checks; no images yet" },
        { label: "Retrain from scratch", value: "retrain", hint: "replaces the model and remakes its images" },
        { label: "Stop", value: "stop", hint: running.length ? "end a run; finished steps are kept" : windows.length ? "close a finished run's window" : "nothing running" },
        { label: "Results", value: "results", hint: "copy sample grids and scores to your Mac, open the latest grid" },
      ]);
      if (choice === null) return;
      if (choice === "all") {
        await startAll(ctx, j);
      } else if (choice === "run" || choice === "check" || choice === "retrain") {
        await startGan(ctx, j, choice);
      } else if (choice === "stop") {
        const w = await pickGanWindow(ctx, j, "Stop which run?");
        if (!w) return;
        const question = w.running
          ? `Stop ${w.name}? (A trained model and images on disk are kept; a training stopped midway starts over.)`
          : `${w.name} has finished. Close its window? (Attach (a) first to read its outcome.)`;
        if (!(await ctx.confirm(question))) return;
        const r = await ctx.remote(
          `tmux send-keys -t ${w.session} C-c; sleep ${w.running ? 5 : 1}; tmux kill-session -t ${w.session} 2>/dev/null; true`,
          { cd: false, display: `stop tmux session '${w.session}'` },
        );
        if (r.code === 0) ctx.print(w.running ? `Stopped ${w.name}.` : `Closed ${w.name}'s window.`, "ok");
      } else {
        await ganResults(ctx);
      }
    },
  },
  {
    id: "experiments", key: "p", label: "Experiments", needsConnection: true,
    summary: "Check the data, train and score every experiment, write the report",
    help: [
      "Check data: lists every experiment as ready or missing data, and how to get what's missing.",
      `Run all: checks the data, then trains and scores every experiment in a tmux session named '${EXP_SESSION}'`,
      "(survives logout), then writes results/summary.csv. Expect a day or more for the full set.",
      "Re-running resumes: finished runs are skipped, a stopped one continues from its last epoch.",
      "Run all asks: All experiments, or Baselines only (the one-seed as-is r50 / r152 / mobilenet; minutes).",
      "Run what's ready: the same, skipping experiments whose data is missing.",
      "Attach (a) shows the batch, or a finished batch's outcome (detach: ←, or Ctrl+b then d). Stop ends it",
      "(progress is kept) or closes a finished batch's window. Report only rebuilds the report from",
      "the runs so far and copies results/summary.csv to your Mac. The numbers never change meaning.",
      "Tiny ImageNet baselines: the experiment table's rows 1-7 and 10-20 (baselines/; EXPERIMENT_CHOICES.md 12): Build",
      `index (the splits the Tiny-class sets need too), Run the plan (tmux session '${BASE_SESSION}'; resumable; a row`,
      "whose GAN / diffusion sets aren't made yet waits), Stop, Results (table to your Mac).",
      "MoE benchmarks: the table's MoE rows (2d, 3d, 4d, 8, 9). Coming soon: the MoE isn't built yet.",
    ],
    async run(ctx) {
      const j = await jobs(ctx);
      const state = j.expActive ? "running" : j.expSession ? "finished, window open" : "not running";
      const choice = await ctx.choose(`Experiments (batch: ${state}): what should it do?`, [
        { label: "Check data", value: "check", hint: "which experiments can run; changes nothing" },
        { label: "Run all", value: "all", hint: j.expActive ? "a batch is already running" : "check, train and score everything, report (tmux)" },
        { label: "Run what's ready", value: "ready", hint: j.expActive ? "a batch is already running" : "the same, skipping experiments missing data" },
        { label: "Stop", value: "stop", hint: j.expActive ? "end the batch; finished runs are kept" : j.expSession ? "close the finished batch's window" : "nothing running" },
        { label: "Report only", value: "report", hint: "rebuild results/summary.csv and copy it to your Mac" },
        { label: "Tiny ImageNet baselines", value: "tiny", hint: `experiment table rows 1-7, 10-20: build index, run, stop, results (plan: ${j.baseActive ? "running" : j.baseSession ? "finished" : "not running"})` },
        { label: "MoE benchmarks", value: "moe", hint: "rows 2d-5d, 14d-16d, 20d, 8, 9a-c: run with the baselines plan" },
      ]);
      if (choice === null) return;
      if (choice === "check") {
        await ctx.remote(`${RUN_ALL} --check`, { tty: true });
      } else if (choice === "stop") {
        if (!j.expSession) {
          ctx.print("No batch is running.", "info");
          return;
        }
        const question = j.expActive
          ? "Stop the experiments? (Finished runs are kept; Run all resumes.)"
          : "The batch has finished. Close its window? (Attach (a) first to read its outcome.)";
        if (!(await ctx.confirm(question))) return;
        const r = await ctx.remote(
          `tmux send-keys -t ${EXP_SESSION} C-c; sleep ${j.expActive ? 10 : 1}; tmux kill-session -t ${EXP_SESSION} 2>/dev/null; true`,
          { cd: false, display: `stop tmux session '${EXP_SESSION}'` },
        );
        if (r.code === 0) ctx.print(j.expActive ? "Stopped." : "Closed.", "ok");
      } else if (choice === "report") {
        await fetchReport(ctx);
      } else if (choice === "tiny") {
        await baselinesMenu(ctx, j);
      } else if (choice === "moe") {
        ctx.print(MOE_INFO, "info");
      } else {
        if (j.expActive) {
          ctx.print("A batch is already running. Watch it with Attach (a), or Stop (4) it first.", "warn");
          return;
        }
        let which = "";
        if (choice === "all") {
          const pick = await ctx.choose("Run all: which experiments?", [
            { label: "All experiments", value: "all", hint: "every experiment, every seed (a day or more)" },
            { label: "Baselines only (as-is, 1 seed)", value: "one", hint: "r50_asis, r152_asis, mobilenet_asis: no training, minutes" },
          ]);
          if (pick === null) return;
          if (pick === "one") which = " --one-seed";
        }
        if (!(await gpuFree(ctx, ["generation", "gan", "baselines"], "Experiments"))) return;
        const check = await ctx.remote(`${RUN_ALL} --check${which}`, { tty: true, display: "check the data" });
        if (check.code === 130) return; // cancelled with Esc
        if (check.code === MISSING_DATA && choice === "all") {
          ctx.print("Some experiments are missing data (above). Get it via Datasets / Filter, or choose Run what's ready.", "warn");
          return;
        }
        if (check.code !== 0 && check.code !== MISSING_DATA) {
          ctx.print(`The data check failed (exit ${check.code}, above). Sync code (y), then try again.`, "error");
          return;
        }
        const what = which ? "the one-seed baselines" : "the experiments";
        if (!(await ctx.confirm(`Start ${what} in tmux session '${EXP_SESSION}'?${which ? "" : " (can take a day or more)"}`))) return;
        if (j.expSession) {
          // The last batch's window, kept open so its outcome could be read.
          const k = await ctx.remote(`tmux kill-session -t ${EXP_SESSION}`, { cd: false, quiet: true });
          if (k.code !== 0) return;
          ctx.print("Closed the finished batch's window.", "info");
        }
        const launch = `bash scripts/remote_experiments.sh${choice === "ready" ? " --skip-missing" : which}`;
        const r = await ctx.remote(`tmux new-session -d -s ${EXP_SESSION} -c "$PWD" ${q(launch)}`, {
          display: `tmux new-session -d -s ${EXP_SESSION} '${launch}'`,
        });
        if (r.code !== 0) return;
        ctx.print("Started. You can quit this UI: the experiments keep going on the remote.", "ok");
        await attachExperiments(ctx);
      }
    },
  },
  {
    id: "download", key: "g", label: "Download", needsConnection: true,
    summary: "Copy reports, images or any file back to your Mac",
    help: [
      "Copies results from the remote to your Mac. Reports: counts, metadata, manifest, logs,",
      "contact sheets (small). Synthetic set: pick any generated set on the remote (FLUX, GAN or diffusion),",
      "with its image count, size and whether it's still being made. Training set: the kept",
      "images of the configured run. Also rejected images, the pilot,",
      "or any file/folder you name. Runs go into your local data folder (data/, or",
      "$CAMAWAREMOE_DATA_ROOT) at the same path as on the server, so training code finds them",
      "unchanged. Shows the size and asks first. Resumable: running it again skips files you",
      "already have. Never deletes anything on either side. Esc cancels.",
    ],
    async run(ctx) {
      const what = await ctx.choose("What do you want to copy to your Mac?", [
        { label: "Reports", value: "reports", hint: "counts.csv, metadata, manifest, logs, contact sheets" },
        { label: "Synthetic set", value: "synthetic", hint: "any generated set on the remote: FLUX, GAN and diffusion runs" },
        { label: "Training set", value: "images", hint: "kept images (~9–10 GB for the full run)" },
        { label: "Rejected images", value: "rejected", hint: "images the filter moved out" },
        { label: "Pilot", value: "pilot", hint: "everything from the pilot run" },
        { label: "Custom path", value: "custom", hint: "any file or folder on the remote" },
      ]);
      if (!what) return;
      const paths = await remotePaths(ctx);
      if (!paths) return;
      if (what === "synthetic") return downloadSyntheticSet(ctx, paths.dataRoot);

      const fullLocal = localRunDir(paths.dataRoot, paths.full);
      let remote: string, local: string, reportsOnly = false;
      if (what === "reports") [remote, local, reportsOnly] = [paths.full, fullLocal, true];
      else if (what === "images") [remote, local] = [`${paths.full}/images`, path.join(fullLocal, "images")];
      else if (what === "rejected") [remote, local] = [`${paths.full}/rejected`, path.join(fullLocal, "rejected")];
      else if (what === "pilot") [remote, local] = [paths.pilot, localRunDir(paths.dataRoot, paths.pilot)];
      else {
        const answer = await ctx.ask("Remote path (relative to the project folder, or absolute):", "");
        if (!answer) return;
        if (!/^[\w./@+-]+$/.test(answer) || answer.split("/").includes("..")) {
          ctx.print("Use a path relative to the project folder, or an absolute one: letters, digits, . _ - / (no spaces, ~ or ..).", "error");
          return;
        }
        remote = answer.startsWith("/") ? answer : `${paths.project}/${answer.replace(/^\.\//, "")}`;
        const dest = await ctx.ask("Save into (folder on your Mac, relative to the repo):", path.posix.join("outputs", "remote"));
        if (!dest) return;
        local = path.resolve(REPO_ROOT, dest);
      }

      await copyToMac(ctx, remote, local, reportsOnly ? "reports" : "all", async () => {
        if (what !== "images") return true;
        const facts = await ctx.remote(
          `grep -o '"state": "[a-z]*"' ${q(paths.full)}/progress.json 2>/dev/null; [ -f ${q(paths.full)}/metadata.jsonl ] && echo FILTERED; true`,
          { cd: false, quiet: true, hint: false, display: "check run and filter state" },
        );
        const notes: string[] = [];
        if (facts.output.includes('"running"')) notes.push("Generation is still running: you'll get the images made so far.");
        if (!facts.output.includes("FILTERED")) notes.push("The filter hasn't been applied, so images/ still has every generated image, not the best 500/class. For the final training set, run Filter → apply first.");
        if (!notes.length) return true;
        for (const n of notes) ctx.print(n, "warn");
        return ctx.confirm("Download anyway?");
      });
    },
  },
  {
    id: "stop", key: "x", label: "Stop run", needsConnection: true,
    summary: "Stop the full run (progress is kept)",
    help: [
      "Stops the full run cleanly and closes its tmux session. Every finished image is kept;",
      "Full run picks up where it stopped. At most the batch in progress (8 images) is redone.",
    ],
    async run(ctx) {
      if (!(await sessionRunning(ctx))) {
        ctx.print("No run is active.", "info");
        return;
      }
      if (!(await ctx.confirm("Stop the full run? (Finished images are kept; Full run resumes it.)"))) return;
      const r = await ctx.remote(
        `tmux send-keys -t ${SESSION} C-c; sleep 8; tmux kill-session -t ${SESSION} 2>/dev/null; true`,
        { cd: false, display: `stop tmux session '${SESSION}'` },
      );
      if (r.code === 0) ctx.print("Stopped.", "ok");
    },
  },
  {
    id: "sshkey", key: "k", label: "SSH key setup", needsConnection: false,
    summary: "Never type the password again (optional)",
    help: [
      "Creates an SSH key on your Mac if you don't have one (~/.ssh/id_ed25519; you can leave",
      "the passphrase empty), then installs it on the remote with ssh-copy-id. You type the",
      "remote password one last time. After that, connecting needs no password.",
    ],
    async run(ctx) {
      const key = path.join(os.homedir(), ".ssh", "id_ed25519");
      if (!fs.existsSync(key)) {
        const code = await ctx.interactive("Creating an SSH key. Press Enter for no passphrase.", "ssh-keygen", ["-t", "ed25519", "-f", key]);
        if (code !== 0) {
          ctx.print("Key creation was cancelled or failed.", "error");
          return;
        }
      }
      const code = await ctx.interactive(
        `Installing the key on ${label(ctx.cfg)}. Type the remote password one last time.`,
        "ssh-copy-id",
        ["-i", `${key}.pub`, "-p", String(ctx.cfg.port), target(ctx.cfg)],
      );
      ctx.print(code === 0 ? "Key installed. Connecting won't ask for a password any more." : "Couldn't install the key (see the message above the UI).", code === 0 ? "ok" : "error");
    },
  },
  {
    id: "settings", key: "s", label: "Settings", needsConnection: false,
    summary: "User, host, port, remote folder, generation config",
    help: ["Edit the connection settings. Saved in .camaware-remote.json (git-ignored, per person)."],
    async run(ctx) {
      ctx.editSettings();
    },
  },
];
