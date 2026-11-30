import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import { test } from "node:test";
import { findHint } from "../src/errors.js";
import { OutputBuffer } from "../src/output.js";
import { q, remoteArgs, remoteDirExpr, syncArgs, wrapRemote } from "../src/ssh.js";
import { describe as describeState, parseSnapshot, statusCommand } from "../src/status.js";
import { DEFAULTS, loadConfig, type RemoteConfig } from "../src/config.js";

const cfg: RemoteConfig = { user: "robel", host: "10.0.0.5", port: 8092, remoteDir: "diffusion", genConfig: "configs/generate/schnell_i2i.yaml" };
const texts = (b: OutputBuffer) => b.lines.map((l) => l.text);

test("progress bar redraws (\\r) update one line instead of adding lines", () => {
  const b = new OutputBuffer();
  b.write("Loading model ...\r\n");
  b.write("\rGenerating ░░░ 0/10");
  b.write("\rGenerating █░░ 4/10");
  b.write("\rGenerating ███ 10/10\r\nDone\r\n");
  assert.deepEqual(texts(b), ["Loading model ...", "Generating ███ 10/10", "Done"]);
});

test("output split across chunks, ANSI codes and ssh's closing message", () => {
  const b = new OutputBuffer();
  b.write("\x1b[32mhel");
  b.write("lo\x1b[0m wor");
  b.write("ld\nConnection to 10.0.0.5 closed.\r\n");
  assert.deepEqual(texts(b), ["hello world"]);
});

test("UI messages start on their own line", () => {
  const b = new OutputBuffer();
  b.write("partial");
  b.print("✗ Failed", "error");
  assert.deepEqual(texts(b), ["partial", "✗ Failed"]);
  assert.equal(b.lines[1].tone, "error");
});

test("error hints recognise common failures", () => {
  assert.match(findHint("ssh: connect to host x port 22: Connection refused")!.title, /Nothing accepted SSH/);
  assert.match(findHint("robel@x: Permission denied (publickey,password).")!.title, /refused the login/);
  assert.match(findHint("driver.c:9:10: fatal error: Python.h: No such file or directory")!.title, /headers/);
  assert.match(findHint("torch.OutOfMemoryError: CUDA out of memory.")!.title, /out of memory/);
  assert.match(findHint("Control socket connect(/x): No such file or directory")!.title, /Not connected/);
  assert.match(findHint("bash: line 1: cd: diffusion: No such file or directory")!.title, /folder doesn't exist/);
  assert.equal(findHint("all good"), null);
});

test("shell quoting and remote folder expressions", () => {
  assert.equal(q("it's"), `'it'\\''s'`);
  assert.equal(remoteDirExpr({ ...cfg, remoteDir: "diffusion" }), "'diffusion'");
  assert.equal(remoteDirExpr({ ...cfg, remoteDir: "~/my dir" }), `"$HOME"/'my dir'`);
  assert.equal(remoteDirExpr({ ...cfg, remoteDir: "/home/robel/diffusion" }), "'/home/robel/diffusion'");
  assert.match(wrapRemote(cfg, "uv sync"), /PATH=.*\.local\/bin.*; cd 'diffusion' && uv sync$/);
  assert.doesNotMatch(wrapRemote(cfg, "hostname", false), /cd /);
});

test("ssh and rsync arguments use the shared connection and the right target", () => {
  const args = remoteArgs(cfg, "echo hi", { tty: true });
  assert.ok(args.includes("-tt") && args.includes("BatchMode=yes"));
  assert.ok(args.some((a) => a.startsWith("ControlPath=")));
  assert.equal(args[args.length - 2], "robel@10.0.0.5");
  const sync = syncArgs(cfg, true);
  assert.ok(sync.includes("-n") && sync.includes("src") && sync.includes("uv.lock"));
  assert.equal(sync[sync.length - 1], "robel@10.0.0.5:diffusion/");
  assert.ok(!sync.includes(".venv"));
  // data/ is synced only for its READMEs: anchored rules, includes before the catch-all exclude.
  const rules = sync.flatMap((a, i) => (sync[i - 1] === "--include" || sync[i - 1] === "--exclude" ? [`${sync[i - 1]} ${a}`] : []));
  assert.ok(rules.includes("--include /data/**/README.md"));
  assert.ok(rules.indexOf("--include /data/**/README.md") < rules.indexOf("--exclude /data/**"));
  assert.ok(rules.every((r) => !r.includes("data") || r.includes("/data")), "unanchored data rules would hit src/camawaremoe/data");
  assert.ok(sync[0].includes("m"), "-m: don't create empty data folders on the remote");
});

test("status snapshot parsing and plain-language state", () => {
  const out = [
    "2026-11-26T10:00:00",
    "@@--@@",
    JSON.stringify({ state: "running", updated: "2026-11-26T09:59:55", manifest_done: 48000, manifest_total: 115000, img_per_h: 9850, eta_h: 6.8, peak_vram_gb: 27.1 }),
    "@@--@@", "running",
    "@@--@@", "97, 27800, 32607",
    "@@--@@", "line one\nline two",
  ].join("\n");
  const s = parseSnapshot(out);
  assert.equal(s.progress?.manifest_done, 48000);
  assert.deepEqual(s.gpu, { util: 97, used: 27800, total: 32607 });
  assert.equal(s.session, true);
  assert.deepEqual(s.log, ["line one", "line two"]);
  assert.equal(describeState(s, false).text, "Running");
  assert.match(describeState({ ...s, session: false }, false).text, /Not running/);
  assert.match(describeState({ ...s, progress: { ...s.progress!, updated: "2026-11-26T09:30:00" } }, false).text, /no progress for/);
  assert.equal(describeState({ ...s, progress: { ...s.progress!, state: "finished" } }, false).text, "Finished");
  assert.match(describeState(parseSnapshot("2026-11-26T10:00:00\n@@--@@\n\n@@--@@\nnone\n@@--@@\n\n@@--@@\n"), false).text, /No full run yet/);
  assert.match(statusCommand("/data/x y"), /cat '\/data\/x y'\/progress\.json/);
});

test("download arguments: resumable, per-file output, filters, file vs folder", async () => {
  const { downloadArgs, countFiles } = await import("../src/ssh.js");
  const dir = downloadArgs(cfg, "/data/run/images/", "/local/images", { dryRun: true });
  assert.ok(dir.includes("--partial") && dir.includes("--out-format=%n") && dir.includes("-n"));
  assert.deepEqual(dir.slice(-2), ["robel@10.0.0.5:/data/run/images/", "/local/images/"]);
  const reports = downloadArgs(cfg, "/data/run", "/local/run", { include: ["/*.csv", "/*.log"] });
  assert.deepEqual(reports.slice(reports.indexOf("--include"), reports.indexOf("-e")), ["--include", "/*.csv", "--include", "/*.log", "--exclude", "*"]);
  assert.ok(!reports.includes("-n"));
  const file = downloadArgs(cfg, "/data/run/counts.csv", "/local", { isDir: false });
  assert.equal(file[file.length - 2], "robel@10.0.0.5:/data/run/counts.csv");
  assert.equal(countFiles("./\na/\na/1.jpg\na/2.jpg\n"), 2);
});

test("download helpers: sizes, bar, local folder mirrors the remote layout", async () => {
  const { humanBytes, progressBar, localRunDir } = await import("../src/actions.js");
  assert.equal(humanBytes(512), "512 B");
  assert.equal(humanBytes(9.1 * 1024 ** 3), "9.1 GB");
  assert.match(progressBar(50, 200, 10), /^Downloading ██▌?░+ 50\/200 files 25%$|^Downloading ███░{7} 50\/200 files 25%$/);
  const prev = process.env.CAMAWAREMOE_DATA_ROOT;
  process.env.CAMAWAREMOE_DATA_ROOT = "/tmp/dr";
  assert.equal(localRunDir("/home/robel/diffusion/data", "/home/robel/diffusion/data/synthetic/schnell_i2i_v1"), "/tmp/dr/synthetic/schnell_i2i_v1");
  assert.equal(localRunDir("/home/robel/diffusion/data", "/scratch/elsewhere/run7"), "/tmp/dr/synthetic/run7");
  if (prev === undefined) delete process.env.CAMAWAREMOE_DATA_ROOT; else process.env.CAMAWAREMOE_DATA_ROOT = prev;
});

test("a saved text-to-image gen config falls back to the img2img default", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cfg-"));
  const file = path.join(dir, "remote.json");
  fs.writeFileSync(file, JSON.stringify({ user: "robel", host: "h", genConfig: "configs/generate/schnell_v2.yaml" }));
  assert.equal(loadConfig(file)?.genConfig, DEFAULTS.genConfig);
  fs.writeFileSync(file, JSON.stringify({ user: "robel", host: "h", genConfig: "configs/generate/mine.yaml" }));
  assert.equal(loadConfig(file)?.genConfig, "configs/generate/mine.yaml");
});

test("the synthetic set list finds GAN and diffusion sets inside their model folders", async () => {
  const { execFileSync } = await import("node:child_process");
  const { syntheticSetsCommand, parseSyntheticSets } = await import("../src/actions.js");
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-sets-"));
  const touch = (rel: string) => {
    fs.mkdirSync(path.dirname(path.join(root, rel)), { recursive: true });
    fs.writeFileSync(path.join(root, rel), "x");
  };
  touch("synthetic/schnell_i2i_v1/images/a/1.jpg");               // a FLUX run: a set of its own
  touch("synthetic/schnell_i2i_v1/manifest.jsonl");
  touch("synthetic/schnell_i2i_v1/metadata.jsonl");
  touch("synthetic/diff_es/model/last.pt");                       // a model folder: only its sets are listed
  touch("synthetic/diff_es/diff_es_pc150_p0/images/n1/a.jpg");
  touch("synthetic/diff_es/diff_es_pc150_p0/images/n1/b.jpg");
  touch("synthetic/diff_es/diff_es_pc150_p1/images/n1/a.jpg");
  touch("synthetic/gan_es_v2/model/last.pt");                     // a trained model with no set yet: listed, empty
  const out = execFileSync("bash", ["-c", syntheticSetsCommand(root)], { cwd: root, encoding: "utf8" });
  const sets = parseSyntheticSets(out);
  assert.deepEqual(sets.map((s) => [s.name, s.images, s.state]).sort(), [
    ["diff_es/diff_es_pc150_p0", 2, "ready"],
    ["diff_es/diff_es_pc150_p1", 1, "ready"],
    ["gan_es_v2", 0, "empty"],
    ["schnell_i2i_v1", 1, "filtered"],
  ]);
});
