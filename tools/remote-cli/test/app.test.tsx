// Drives the real UI with a fake Runner: no SSH, no remote machine.
import assert from "node:assert/strict";
import { test } from "node:test";
import { render } from "ink-testing-library";
import type { TestContext } from "node:test";
import React from "react";
import { App } from "../src/app.js";
import type { RemoteConfig } from "../src/config.js";
import type { Result, Runner } from "../src/ssh.js";

const cfg: RemoteConfig = { user: "robel", host: "10.0.0.5", port: 8092, remoteDir: "diffusion", genConfig: "configs/generate/schnell_i2i.yaml" };
const tick = (ms = 120) => new Promise((r) => setTimeout(r, ms));
/** What the UI runs on the remote to show a tmux session: ← detaches while it's shown. */
const attachCmd = (session: string) => `tmux bind-key -n Left detach-client \\; attach -t ${session}; tmux unbind-key -n Left`;

/** Render and always unmount, even if the test fails (a mounted UI keeps the process alive). */
function mount(t: TestContext, el: React.ReactElement) {
  const ui = render(el);
  t.after(() => ui.unmount());
  return ui;
}

type Call = { cmd: string; remote: string };

function fakeRunner(connected: boolean, respond: (c: Call) => Result) {
  const calls: Call[] = [];
  const runner: Runner = {
    isConnected: () => connected,
    async run(cmd, args, onData) {
      const call = { cmd, remote: cmd === "ssh" ? args[args.length - 1] : args.join(" ") };
      calls.push(call);
      const r = respond(call);
      onData(r.output);
      return r;
    },
    interactive: () => 0,
  };
  return { runner, calls };
}

test("first launch shows the settings form and saves the entered config", async (t) => {
  let saved: RemoteConfig | null = null;
  const { runner } = fakeRunner(false, () => ({ code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={null} runner={runner} saveConfig={(c) => (saved = c)} />);
  await tick();
  assert.match(ui.lastFrame()!, /Where is the GPU machine/);
  for (const ch of "robel") ui.stdin.write(ch);
  await tick(); ui.stdin.write("\r"); await tick();
  for (const ch of "10.0.0.5") ui.stdin.write(ch);
  await tick();
  for (let i = 0; i < 4; i++) { ui.stdin.write("\r"); await tick(); } // keep defaults for port, folder, config
  assert.deepEqual(saved, cfg);
  assert.match(ui.lastFrame()!, /CamAwareMOE remote/);
});

test("actions needing a connection explain how to connect instead of failing", async (t) => {
  const { runner, calls } = fakeRunner(false, () => ({ code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  assert.match(ui.lastFrame()!, /not connected/);
  ui.stdin.write("e"); // Setup env
  await tick();
  assert.match(ui.lastFrame()!, /needs a connection\. Press c/);
  assert.equal(calls.length, 0);
});

test("Connection → Check machine runs remotely and shows the output", async (t) => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "host:        gpu-box\ngpu:         NVIDIA GeForce RTX 5090, 580.1\ndriver:      CUDA Version: 13.2\n" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("c");
  await tick();
  assert.match(ui.lastFrame()!, /Check machine/);
  ui.stdin.write("1");
  await tick(200);
  const frame = ui.lastFrame()!;
  assert.match(frame, /RTX 5090/);
  assert.match(frame, /Check complete/);
  assert.match(calls[0].remote, /nvidia-smi/);
  assert.match(calls[0].remote, /download_vizwi\[z\]\.sh.*download_imagenet_e\[s\]\.sh/s); // running downloads too
});

test("an old driver gets a warning", async (t) => {
  const { runner } = fakeRunner(true, () => ({ code: 0, output: "driver:      CUDA Version: 12.8\n" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("c");
  await tick();
  ui.stdin.write("1");
  await tick(200);
  assert.match(ui.lastFrame()!, /needs 13\.2\+/);
});

test("failures show a hint", async (t) => {
  const { runner } = fakeRunner(true, () => ({ code: 1, output: "bash: line 1: uv: command not found\n" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("m"); // Manifest → choose
  await tick();
  assert.match(ui.lastFrame()!, /Which manifest/);
  ui.stdin.write("1"); // pilot
  await tick(200);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Failed \(exit code 1\)/);
  assert.match(frame, /uv isn't installed/);
});

test("Sync previews changes and copies only after confirmation", async (t) => {
  const preview = "<f+++++++++ src/camawaremoe/new.py\n<f.st...... README.md\n";
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: preview }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("y");
  await tick(200);
  let frame = ui.lastFrame()!;
  assert.match(frame, /\+ src\/camawaremoe\/new\.py/);
  assert.match(frame, /~ README\.md/);
  assert.match(frame, /Copy 2 new\/changed file\(s\)/);
  assert.equal(calls.length, 1); // only the dry run so far
  assert.match(calls[0].remote, / -n /);
  ui.stdin.write("y");
  await tick(200);
  frame = ui.lastFrame()!;
  assert.match(frame, /Copied 2 file\(s\)/);
  assert.equal(calls.length, 3);
  assert.doesNotMatch(calls[1].remote, / -n /);
  assert.match(calls[2].remote, /rm -rf src\/camawaremoe\/generation/); // code that moved: old copy removed
  assert.ok(!calls.some((c) => c.remote.includes("uv sync"))); // code only: no install
  assert.match(frame, /No dependency changes/);
});

/** Sync with this preview; the stale-code step answers staleOutput, the job check jobFlags. */
async function syncWith(t: TestContext, preview: string, staleOutput = "", jobFlags = "") {
  const { runner, calls } = fakeRunner(true, (c) =>
    c.remote.includes("rm -rf") ? { code: 0, output: staleOutput }
      : c.remote.includes("uv sync") ? { code: 0, output: "torch 2.15 | GPU: NVIDIA GeForce RTX 5090\n" }
        : c.remote.includes("pgrep") ? { code: 0, output: jobFlags }
          : { code: 0, output: preview });
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("y");
  await tick(200);
  ui.stdin.write("y");
  await tick(300);
  return { ui, calls, installs: () => calls.filter((c) => c.remote.includes("uv sync")) };
}

test("Sync installs the packages when uv.lock or pyproject.toml changed", async (t) => {
  const { ui, installs } = await syncWith(t, "<f.st...... uv.lock\n<f+++++++++ generation/x.py\n");
  assert.equal(installs().length, 1);
  assert.match(installs()[0].remote, /uv venv --python 3\.12 --managed-python; \} && uv sync && /);
  assert.match(ui.lastFrame()!, /uv\.lock changed: installing/);
  assert.match(ui.lastFrame()!, /Environment ready/);
});

test("Sync sets up the environment the first time (no .venv on the remote)", async (t) => {
  const { ui, installs } = await syncWith(t, "<f+++++++++ generation/x.py\n", "NO_VENV\n");
  assert.equal(installs().length, 1);
  assert.match(ui.lastFrame()!, /No Python environment on the remote yet/);
});

test("Sync asks before installing new packages while a job is running", async (t) => {
  const { ui, installs } = await syncWith(t, "<f.st...... pyproject.toml\n", "", "GAN_ACTIVE\n");
  assert.match(ui.lastFrame()!, /a GAN\/diffusion run is using the environment/);
  assert.match(ui.lastFrame()!, /Install the new packages now\?/);
  ui.stdin.write("n");
  await tick(150);
  assert.equal(installs().length, 0);
});

test("Sync says when it removed code that moved", async (t) => {
  const preview = "<f+++++++++ generation/new.py\n";
  const { runner } = fakeRunner(true, (c) =>
    c.remote.includes("rm -rf") ? { code: 0, output: "REMOVED src/camawaremoe/generation\n" } : { code: 0, output: preview });
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("y");
  await tick(200);
  ui.stdin.write("y");
  await tick(250);
  assert.match(ui.lastFrame()!, /Removed the old src\/camawaremoe\/generation/);
});

test("Full run refuses to start a second run", async (t) => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "SESSION_OPEN\nGEN_ACTIVE\n" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("f");
  await tick(200);
  assert.match(ui.lastFrame()!, /already active/);
  assert.equal(calls.length, 1); // pre-flight only, nothing launched
});

test("Full run closes a finished run's window instead of refusing", async (t) => {
  const { runner, calls } = fakeRunner(true, (c) => (c.remote.includes("pre-flight") || c.remote.includes("SESSION_OPEN")
    ? { code: 0, output: "SESSION_OPEN\n" } : { code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("f");
  await tick(200);
  assert.match(ui.lastFrame()!, /Start the full run/);
  ui.stdin.write("y");
  await tick(250);
  const kill = calls.findIndex((c) => c.remote.includes("tmux kill-session -t gen"));
  const launch = calls.findIndex((c) => c.remote.includes("tmux new-session -d -s gen"));
  assert.ok(kill >= 0 && launch > kill);
});

test("Full run warns when an experiment batch is using the GPU", async (t) => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "EXP_ACTIVE\n" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("f");
  await tick(200);
  assert.match(ui.lastFrame()!, /experiment batch is using the GPU/);
  ui.stdin.write("n");
  await tick(150);
  assert.ok(!calls.some((c) => c.remote.includes("tmux new-session")));
});

test("help screen opens and closes", async (t) => {
  const { runner } = fakeRunner(true, () => ({ code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("?");
  await tick();
  assert.match(ui.lastFrame()!, /How this works/);
  ui.stdin.write("?");
  await tick();
  assert.doesNotMatch(ui.lastFrame()!, /How this works/);
});

test("Download previews, confirms, copies with a progress bar and offers to open the folder", async (t) => {
  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const localRoot = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-dl-"));
  process.env.CAMAWAREMOE_DATA_ROOT = localRoot;
  const remoteRun = "/home/robel/diffusion/data/synthetic/schnell_i2i_v1";
  const { runner, calls } = fakeRunner(true, (c) => {
    if (c.remote.includes("data_root")) {
      return { code: 0, output: JSON.stringify({ project: "/home/robel/diffusion", dataRoot: "/home/robel/diffusion/data", full: remoteRun, pilot: `${remoteRun}/pilot` }) + "\n" };
    }
    if (c.remote.includes("KIND=")) return { code: 0, output: "KIND=dir\nCOUNT=4\nBYTES=4096\n" };
    if (c.remote.includes("progress.json")) return { code: 0, output: '"state": "finished"\nFILTERED\n' };
    if (c.cmd === "rsync") return { code: 0, output: "./\n898_water_bottle/\n898_water_bottle/a.jpg\n898_water_bottle/b.jpg\n898_water_bottle/c.jpg\n" };
    return { code: 0, output: "" };
  });
  let opened: string | null = null;
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={(f) => (opened = f)} />);
  await tick();
  ui.stdin.write("g");
  await tick();
  assert.match(ui.lastFrame()!, /What do you want to copy/);
  ui.stdin.write("3"); // Training set
  await tick(250);
  let frame = ui.lastFrame()!;
  assert.match(frame, /Download 3 file\(s\) \(~3 KB\) to .*images\? .*\(1 already there\)/s);
  const rsyncCalls = () => calls.filter((c) => c.cmd === "rsync");
  assert.equal(rsyncCalls().length, 1); // dry run only
  assert.match(rsyncCalls()[0].remote, /-n .*robel@10\.0\.0\.5:\/home\/robel\/diffusion\/data\/synthetic\/schnell_i2i_v1\/images\//);
  ui.stdin.write("y");
  await tick(250);
  frame = ui.lastFrame()!;
  assert.match(frame, /Downloading █+ 3\/3 files 100%/);
  assert.match(frame, /Downloaded 3 file\(s\)/);
  assert.equal(rsyncCalls().length, 2);
  ui.stdin.write("y"); // open the folder
  await tick();
  assert.equal(opened, path.join(localRoot, "synthetic", "schnell_i2i_v1", "images"));
  assert.ok(fs.existsSync(opened!));
  delete process.env.CAMAWAREMOE_DATA_ROOT;
  fs.rmSync(localRoot, { recursive: true, force: true });
});

test("Download warns when the filter hasn't been applied", async (t) => {
  const { runner, calls } = fakeRunner(true, (c) => {
    if (c.remote.includes("data_root")) return { code: 0, output: '{"project":"/p","dataRoot":"/p/data","full":"/p/data/synthetic/schnell_i2i_v1","pilot":"/p/data/synthetic/schnell_i2i_v1/pilot"}\n' };
    if (c.remote.includes("KIND=")) return { code: 0, output: "KIND=dir\nCOUNT=115000\nBYTES=10000000000\n" };
    if (c.remote.includes("progress.json")) return { code: 0, output: '"state": "running"\n' };
    return { code: 0, output: "" };
  });
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={() => {}} />);
  await tick();
  ui.stdin.write("g");
  await tick();
  ui.stdin.write("3"); // Training set
  await tick(250);
  const frame = ui.lastFrame()!;
  assert.match(frame, /still running/);
  assert.match(frame, /filter hasn't been applied/);
  assert.match(frame, /Download anyway\?/);
  ui.stdin.write("n");
  await tick();
  assert.equal(calls.filter((c) => c.cmd === "rsync").length, 0);
});

/** Download → Synthetic set: a fake remote with these SET= lines; rsync answers with `copied` files. */
function syntheticRemote(sets: string[], copied = ["images/898_water_bottle/a.jpg", "metadata.jsonl"]) {
  return fakeRunner(true, (c) => {
    if (c.remote.includes("data_root")) return { code: 0, output: '{"project":"/p","dataRoot":"/p/data","full":"/p/data/synthetic/schnell_i2i_v1","pilot":"/p/data/synthetic/schnell_i2i_v1/pilot"}\n' };
    if (c.remote.includes("SET=")) return { code: 0, output: sets.map((s) => `SET=${s}`).join("\n") + "\n" };
    if (c.remote.includes("KIND=")) return { code: 0, output: "KIND=dir\nCOUNT=2\nBYTES=2048\n" };
    if (c.cmd === "rsync") return { code: 0, output: ["./", ...copied].join("\n") + "\n" };
    return { code: 0, output: "" };
  });
}

test("Download → Synthetic set lists every set with its size and state", async (t) => {
  const { runner } = syntheticRemote(["schnell_i2i_v1|112430|10522669875|filtered", "gan_es_v2|41200|629145600|gan-running", "cyclegan_vizwiz_v1|0|0|empty"]);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={() => {}} />);
  await tick();
  ui.stdin.write("g");
  await tick();
  assert.match(ui.lastFrame()!, /Synthetic set/);
  ui.stdin.write("2");
  await tick(250);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Which synthetic set\?/);
  assert.match(frame, /schnell_i2i_v1\s+112,430 images · 9\.8 GB · filtered/);
  assert.match(frame, /gan_es_v2\s+41,200 images · 600 MB · GAN\/diffusion still running/);
  assert.match(frame, /cyclegan_vizwiz_v1\s+no images yet/);
});

test("Download → Synthetic set copies images + metadata into the local data folder", async (t) => {
  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const localRoot = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-syn-"));
  process.env.CAMAWAREMOE_DATA_ROOT = localRoot;
  t.after(() => { delete process.env.CAMAWAREMOE_DATA_ROOT; fs.rmSync(localRoot, { recursive: true, force: true }); });
  const { runner, calls } = syntheticRemote(["schnell_i2i_v1|2|2048|filtered"]);
  let opened: string | null = null;
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={(f) => (opened = f)} />);
  await tick();
  ui.stdin.write("g"); await tick();
  ui.stdin.write("2"); await tick(250);
  ui.stdin.write("1"); await tick(); // the set
  assert.match(ui.lastFrame()!, /Copy what of schnell_i2i_v1\?/);
  ui.stdin.write("1"); await tick(250); // Images + metadata
  assert.doesNotMatch(ui.lastFrame()!, /Download anyway/); // filtered and finished: no warning
  const measure = calls.find((c) => c.remote.includes("KIND="))!;
  assert.match(measure.remote, /find '\/p\/data\/synthetic\/schnell_i2i_v1\/images' -type f/);
  const dry = calls.find((c) => c.cmd === "rsync")!;
  assert.match(dry.remote, /--include \/images\/\*\*\* --include \/\*\.jsonl .*--exclude \* .*:\/p\/data\/synthetic\/schnell_i2i_v1\//);
  assert.match(ui.lastFrame()!, /Download 2 file\(s\)/);
  ui.stdin.write("y"); await tick(250);
  assert.match(ui.lastFrame()!, /Downloaded 2 file\(s\)/);
  ui.stdin.write("y"); await tick();
  assert.equal(opened, path.join(localRoot, "synthetic", "schnell_i2i_v1"));
});

test("Download → Synthetic set → Everything copies the whole folder", async (t) => {
  const { runner, calls } = syntheticRemote(["cyclegan_vizwiz_v1|2|2048|ready"]);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={() => {}} />);
  await tick();
  ui.stdin.write("g"); await tick();
  ui.stdin.write("2"); await tick(250);
  ui.stdin.write("1"); await tick();
  ui.stdin.write("2"); await tick(250); // Everything
  const dry = calls.find((c) => c.cmd === "rsync")!;
  assert.doesNotMatch(dry.remote, /--include|--exclude/);
  assert.match(calls.find((c) => c.remote.includes("KIND="))!.remote, /find '\/p\/data\/synthetic\/cyclegan_vizwiz_v1' -type f/);
  ui.stdin.write("n"); await tick();
});

test("Download → Synthetic set warns while its GAN/diffusion run is still going", async (t) => {
  const { runner, calls } = syntheticRemote(["gan_es_v2|41200|629145600|gan-running"]);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={() => {}} />);
  await tick();
  ui.stdin.write("g"); await tick();
  ui.stdin.write("2"); await tick(250);
  ui.stdin.write("1"); await tick();
  ui.stdin.write("1"); await tick(250);
  const frame = ui.lastFrame()!;
  assert.match(frame, /GAN\/diffusion run is still going/);
  assert.match(frame, /Download anyway\?/);
  ui.stdin.write("n"); await tick();
  assert.equal(calls.filter((c) => c.cmd === "rsync").length, 0);
});

test("Download → Synthetic set says so when there are none", async (t) => {
  const { runner } = syntheticRemote([]);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={() => {}} />);
  await tick();
  ui.stdin.write("g"); await tick();
  ui.stdin.write("2"); await tick(250);
  assert.match(ui.lastFrame()!, /No synthetic sets on the remote yet/);
});

/** Datasets: the fake remote answers the pre-flight check with `pre`; attaches are recorded. */
function datasetsRunner(pre: string) {
  const attached: string[] = [];
  const { runner, calls } = fakeRunner(true, (c) => ({ code: 0, output: c.remote.includes("pgrep") ? pre : "" }));
  runner.interactive = (_cmd, args) => (attached.push(args[args.length - 1]), 0);
  return { runner, calls, attached };
}

/** Press w, pick a dataset (1 = VizWiz, 2 = ImageNet-ES, 3 = Tiny ImageNet), then an option, if given. */
async function datasets(ui: ReturnType<typeof render>, dataset: string, option?: string) {
  ui.stdin.write("w");
  await tick(200);
  ui.stdin.write(dataset);
  await tick(200);
  if (option) {
    ui.stdin.write(option);
    await tick(300);
  }
}

test("Datasets asks which dataset, marking one that is downloading", async (t) => {
  const { runner, calls } = datasetsRunner("SESSION:imagenet-es\nDOWNLOADING:imagenet-es\n");
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("w");
  await tick(200);
  const frame = ui.lastFrame()!;
  assert.match(frame, /which one/);
  assert.match(frame, /VizWiz/);
  assert.match(frame, /ImageNet-ES\s+downloading now/);
  assert.match(frame, /Tiny ImageNet/);
  assert.match(calls[0].remote, /pgrep -f 'download_vizwi\[z\]\.sh'.*pgrep -f 'download_imagenet_e\[s\]\.sh'.*pgrep -f 'download_tiny_imagene\[t\]\.sh'/);
});

test("Datasets → VizWiz downloads only val and test when chosen, then attaches", async (t) => {
  const { runner, calls, attached } = datasetsRunner("");
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  await datasets(ui, "1");
  assert.match(ui.lastFrame()!, /Val and test only/);
  ui.stdin.write("2");
  await tick(300);
  const launch = calls.find((c) => c.remote.includes("tmux new-session"));
  assert.ok(launch, "a download was launched");
  assert.match(launch.remote, /-s vizwiz .*download_vizwiz\.sh val test;/);
  assert.ok(!calls.some((c) => c.remote.includes("kill-session")), "nothing to replace");
  assert.deepEqual(attached, [attachCmd("vizwiz")]);
});

test("Datasets re-attaches to a download that is still running", async (t) => {
  const { runner, calls, attached } = datasetsRunner("SESSION:vizwiz\nDOWNLOADING:vizwiz\n");
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  await datasets(ui, "1");
  await tick(200);
  assert.equal(calls.length, 1); // pre-flight only: no options menu, nothing launched
  assert.deepEqual(attached, [attachCmd("vizwiz")]);
});

test("Datasets replaces an ended download's window instead of re-attaching to it", async (t) => {
  const { runner, calls } = datasetsRunner("SESSION:vizwiz\n");
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  await datasets(ui, "1", "1"); // VizWiz → everything
  await tick(200);
  const order = calls.map((c) => c.remote);
  const status = order.findIndex((r) => r.includes("download_vizwiz.sh --status"));
  const kill = order.findIndex((r) => r.includes("tmux kill-session -t vizwiz"));
  const launch = order.findIndex((r) => r.includes("tmux new-session"));
  assert.ok(status > 0 && kill > status && launch > kill, order.join("\n"));
  assert.match(order[launch], /download_vizwiz\.sh;/); // no split names = everything
});

test("Datasets can just report what's there", async (t) => {
  const { runner, calls, attached } = datasetsRunner("");
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  await datasets(ui, "1", "3");
  assert.ok(calls.some((c) => c.remote.includes("download_vizwiz.sh --status")));
  assert.ok(!calls.some((c) => c.remote.includes("tmux new-session")));
  assert.deepEqual(attached, []);
});

test("Datasets → ImageNet-ES downloads in its own tmux session", async (t) => {
  const { runner, calls, attached } = datasetsRunner("SESSION:vizwiz\nDOWNLOADING:vizwiz\n"); // VizWiz busy doesn't matter
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  await datasets(ui, "2");
  assert.match(ui.lastFrame()!, /Download es-val and es-test/);
  ui.stdin.write("1");
  await tick(300);
  const launch = calls.find((c) => c.remote.includes("tmux new-session"));
  assert.ok(launch);
  assert.match(launch.remote, /-s imagenet-es .*download_imagenet_es\.sh;/);
  assert.deepEqual(attached, [attachCmd("imagenet-es")]);
});

test("Datasets → Tiny ImageNet downloads in its own tmux session", async (t) => {
  const { runner, calls, attached } = datasetsRunner("");
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  await datasets(ui, "3");
  assert.match(ui.lastFrame()!, /Download train and val/);
  ui.stdin.write("1");
  await tick(300);
  const launch = calls.find((c) => c.remote.includes("tmux new-session"));
  assert.ok(launch);
  assert.match(launch.remote, /-s tiny-imagenet .*download_tiny_imagenet\.sh;/);
  assert.deepEqual(attached, [attachCmd("tiny-imagenet")]);
});

test("Connection connects when not connected, then checks the machine", async (t) => {
  const { runner, calls } = fakeRunner(false, () => ({ code: 0, output: "host:        gpu-box\n" }));
  const opened: string[][] = [];
  runner.interactive = (cmd, args) => (opened.push([cmd, ...args]), 0);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("c");
  await tick(200);
  assert.equal(opened.length, 1); // the password prompt, no menu first
  assert.equal(opened[0][0], "ssh");
  assert.ok(calls.some((c) => /nvidia-smi/.test(c.remote)), "machine checked after connecting");
  assert.match(ui.lastFrame()!, /Connected to/);
});

test("Connection → Disconnect closes the shared connection", async (t) => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("c");
  await tick();
  ui.stdin.write("2");
  await tick(200);
  assert.equal(calls.length, 1); // one local `ssh -O exit`, nothing run on the remote
  assert.equal(calls[0].cmd, "ssh");
  assert.match(ui.lastFrame()!, /Disconnected\./);
});

/** A fake remote for the Experiments menu: job state flags, and the data check's exit code. */
function expRemote(flags: string, checkCode: number, extra?: (c: Call) => Result | undefined) {
  return (c: Call): Result => {
    const e = extra?.(c);
    if (e) return e;
    if (c.remote.includes("pgrep")) return { code: 0, output: flags };
    if (c.remote.includes("run_all --check")) return { code: checkCode, output: checkCode ? "  MISSING  r50_asis\n" : "  ready  r50_asis\n" };
    return { code: 0, output: "" };
  };
}

async function openExperiments(t: TestContext, respond: (c: Call) => Result) {
  const { runner, calls } = fakeRunner(true, respond);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("p");
  await tick(200);
  return { ui, calls, launched: () => calls.filter((c) => c.remote.includes("tmux new-session")) };
}

test("Experiments → Check data runs the data check and starts nothing", async (t) => {
  const { ui, calls, launched } = await openExperiments(t, expRemote("", 3));
  assert.match(ui.lastFrame()!, /Experiments \(batch: not running\)/);
  ui.stdin.write("1");
  await tick(200);
  assert.ok(calls.some((c) => c.remote.includes("camawaremoe.train.run_all --check")));
  assert.match(ui.lastFrame()!, /MISSING/);
  assert.equal(launched().length, 0);
});

test("Experiments → Run all → All experiments starts the batch when the data is ready", async (t) => {
  const { ui, launched } = await openExperiments(t, expRemote("", 0));
  ui.stdin.write("2");
  await tick(200);
  assert.match(ui.lastFrame()!, /Run all: which experiments\?/);
  ui.stdin.write("1"); // All experiments
  await tick(250);
  ui.stdin.write("y");
  await tick(250);
  const [launch] = launched();
  assert.ok(launch && launch.remote.includes("-s exp") && launch.remote.includes("remote_experiments.sh"));
  assert.ok(!launch.remote.includes("--skip-missing") && !launch.remote.includes("--one-seed"));
});

test("Experiments → Run all → Baselines only checks and runs just the one-seed experiments", async (t) => {
  // The full check reports missing data; the one-seed check doesn't, so the baselines still start.
  const { ui, calls, launched } = await openExperiments(t, expRemote("", 3, (c) =>
    c.remote.includes("run_all --check --one-seed") ? { code: 0, output: "  ready  r50_asis\n" } : undefined));
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("2"); // Baselines only
  await tick(250);
  assert.ok(calls.some((c) => c.remote.includes("run_all --check --one-seed")));
  assert.match(ui.lastFrame()!, /Start the one-seed baselines in tmux session 'exp'/);
  ui.stdin.write("y");
  await tick(250);
  assert.ok(launched()[0]?.remote.includes("remote_experiments.sh --one-seed"));
});

test("Experiments → Run all stops when data is missing", async (t) => {
  const { ui, launched } = await openExperiments(t, expRemote("", 3));
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("1");
  await tick(250);
  assert.match(ui.lastFrame()!, /missing data/);
  assert.equal(launched().length, 0);
});

test("Experiments → Run what's ready starts with --skip-missing when data is missing", async (t) => {
  const { ui, launched } = await openExperiments(t, expRemote("", 3));
  ui.stdin.write("3");
  await tick(250);
  assert.match(ui.lastFrame()!, /Start the experiments in tmux session 'exp'/);
  ui.stdin.write("y");
  await tick(250);
  assert.ok(launched()[0]?.remote.includes("remote_experiments.sh --skip-missing"));
});

test("Experiments → Run what's ready refuses when the data check crashed", async (t) => {
  const { ui, launched } = await openExperiments(t, expRemote("", 1));
  ui.stdin.write("3");
  await tick(250);
  assert.match(ui.lastFrame()!, /data check failed \(exit 1/);
  assert.equal(launched().length, 0);
});

test("Experiments keeps its numbers while a batch runs: 2 starts nothing, 4 stops", async (t) => {
  const { ui, calls, launched } = await openExperiments(t, expRemote("EXP_SESSION\nEXP_ACTIVE\n", 0));
  assert.match(ui.lastFrame()!, /batch: running/);
  ui.stdin.write("2"); // Run all
  await tick(200);
  assert.match(ui.lastFrame()!, /already running/);
  assert.equal(launched().length, 0);
  ui.stdin.write("p");
  await tick(200);
  ui.stdin.write("4"); // Stop
  await tick();
  ui.stdin.write("n"); // decline: nothing is killed
  await tick(150);
  assert.ok(!calls.some((c) => c.remote.includes("kill-session")));
  ui.stdin.write("p");
  await tick(200);
  ui.stdin.write("4");
  await tick();
  ui.stdin.write("y");
  await tick(200);
  assert.ok(calls.some((c) => c.remote.includes("tmux kill-session -t exp")));
});

test("Experiments sees a finished batch whose window is still open", async (t) => {
  const { ui, calls, launched } = await openExperiments(t, expRemote("EXP_SESSION\n", 0));
  assert.match(ui.lastFrame()!, /batch: finished, window open/);
  ui.stdin.write("2"); // Run all: the finished window is closed, then a new batch starts
  await tick(200);
  ui.stdin.write("1"); // All experiments
  await tick(250);
  ui.stdin.write("y");
  await tick(250);
  const kill = calls.findIndex((c) => c.remote.includes("tmux kill-session -t exp"));
  assert.ok(kill >= 0 && calls.indexOf(launched()[0]) > kill);
});

test("Experiments warns before training while a generation run is using the GPU", async (t) => {
  const { ui, launched } = await openExperiments(t, expRemote("GEN_SESSION\nGEN_ACTIVE\n", 0));
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("1");
  await tick(200);
  assert.match(ui.lastFrame()!, /generation run is using the GPU/);
  ui.stdin.write("n");
  await tick(150);
  assert.equal(launched().length, 0);
});

test("Experiments → Report only copies the report into the results folder", async (t) => {
  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-results-"));
  process.env.CAMAWARE_RESULTS_DIR = dir;
  t.after(() => delete process.env.CAMAWARE_RESULTS_DIR);
  const { ui, calls } = await openExperiments(t, expRemote("", 0, (c) => (c.remote.includes("camawaremoe.eval.report")
    ? { code: 0, output: "r50_asis vizwiz_cls 1 40.0%\n\nWrote /home/robel/my project/results/summary.csv\n" } : undefined)));
  ui.stdin.write("5");
  await tick(250);
  const rsync = calls.find((c) => c.cmd === "rsync");
  assert.ok(rsync, "rsync was called");
  assert.ok(rsync.remote.includes(":/home/robel/my project/results/summary.csv")); // a path with a space
  assert.ok(rsync.remote.endsWith(path.join(dir, "summary.csv"))); // into the results folder, not the repo
});

test("Experiments → Report only says when there are no results yet", async (t) => {
  const { ui, calls } = await openExperiments(t, expRemote("", 0, (c) => (c.remote.includes("camawaremoe.eval.report")
    ? { code: 1, output: "No results under /home/robel/diffusion/data/runs yet.\n" } : undefined)));
  ui.stdin.write("5");
  await tick(250);
  assert.match(ui.lastFrame()!, /No results yet/);
  assert.ok(!calls.some((c) => c.cmd === "rsync"));
});

test("Filter → Top up plans first, then starts in the generation tmux session", async (t) => {
  const { runner, calls } = fakeRunner(true, (c) => (c.remote.includes("--dry-run")
    ? { code: 0, output: "Top-up round 1: 19007 images for 123 classes\n" } : { code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("l");
  await tick();
  ui.stdin.write("5"); // Full run: top up
  await tick(300); // two remote checks run before the question appears
  assert.match(ui.lastFrame()!, /Images per class to reach/);
  ui.stdin.write("\r"); // the default, 500
  await tick(250);
  const dry = calls.find((c) => c.remote.includes("--dry-run"));
  assert.ok(dry, "planned with a dry run first");
  assert.match(dry.remote, /generation\.topup --config .*schnell_i2i\.yaml.* --target 500 --dry-run/);
  assert.match(ui.lastFrame()!, /Start the top-up/);
  ui.stdin.write("y");
  await tick(250);
  const launch = calls.find((c) => c.remote.includes("tmux new-session"));
  assert.ok(launch && launch.remote.includes("-s gen") && launch.remote.includes("remote_topup.sh") && launch.remote.includes("500"));
});

test("Filter → Top up refuses a target that isn't a whole number", async (t) => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("l");
  await tick();
  ui.stdin.write("5");
  await tick(300);
  ui.stdin.write("x"); // "500x"
  await tick();
  ui.stdin.write("\r");
  await tick(200);
  assert.match(ui.lastFrame()!, /Enter a whole number/);
  assert.ok(!calls.some((c) => c.remote.includes("generation.topup")));
});

test("Filter → Top up does nothing when every class is at the target", async (t) => {
  const { runner, calls } = fakeRunner(true, (c) => (c.remote.includes("--dry-run")
    ? { code: 0, output: "Every class already has at least 500 images. Nothing to do.\n" } : { code: 0, output: "" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("l");
  await tick();
  ui.stdin.write("5");
  await tick(300);
  ui.stdin.write("\r");
  await tick(250);
  assert.ok(calls.some((c) => c.remote.includes("--dry-run")));
  assert.ok(!calls.some((c) => c.remote.includes("tmux new-session")));
});

/** A fake remote for the GANs menu: job state flags, whether the config is synced, the run folders. */
/** Job-check output for GAN runs: an open window per name, and a running pipeline for each running one. */
function ganJobs(running: string[], finished: string[] = []) {
  return [
    ...running.flatMap((n) => [`GANWIN=gan-${n}`, `GANRUN=1${n.length} bash scripts/gan_pipeline.sh configs/generate/${n}.yaml`]),
    ...finished.map((n) => `GANWIN=gan-${n}`),
    ...(running.length ? ["GAN_ACTIVE"] : []),
  ].join("\n") + "\n";
}

function ganRemote(flags: string, opts: { synced?: boolean; modelDir?: boolean; dataRoot?: string; cores?: number } = {}) {
  const { synced = true, modelDir = true, dataRoot = "/home/robel/diffusion/data", cores = 32 } = opts;
  return (c: Call): Result => {
    if (c.remote.includes("pgrep")) return { code: 0, output: flags };
    if (c.remote.includes("command -v tmux")) return { code: 0, output: (synced ? "CONFIG\nSCRIPT\n" : "SCRIPT\n") + `NPROC=${cores}\n` };
    if (c.remote.includes("generation.gan.common")) {
      const run = `${dataRoot}/synthetic/gan_es_v2`;
      return { code: 0, output: JSON.stringify({ dataRoot, run, model: `${run}/model` }) + "\n" };
    }
    if (c.remote.includes("[ -d ")) return { code: 0, output: modelDir ? "MODEL_DIR\n" : "" };
    return { code: 0, output: "" };
  };
}

async function openGans(t: TestContext, respond: (c: Call) => Result, openFile?: (f: string) => void) {
  const { runner, calls } = fakeRunner(true, respond);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} openFile={openFile ?? (() => {})} />);
  await tick();
  ui.stdin.write("n");
  await tick(200);
  return { ui, calls, launched: () => calls.filter((c) => c.remote.includes("tmux new-session")) };
}

test("Generation → Run all steps asks which model, then starts it in its own tmux session", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote(""));
  assert.match(ui.lastFrame()!, /Generation \(nothing running\)/);
  ui.stdin.write("2"); // Run all steps
  await tick(200);
  const list = ui.lastFrame()!;
  assert.match(list, /Run which model\?/);
  // One list: the GANs first, then their diffusion twins
  const at = ["GAN · GAN 1: ImageNet-ES style", "GAN · GAN 2: VizWiz style", "Diffusion · Camera (GAN 1's twin)",
    "Diffusion · VizWiz LoRA (GAN 2's twin)", "Other config…"].map((l) => list.indexOf(l));
  assert.ok(at.every((i, k) => i >= 0 && (k === 0 || i > at[k - 1])), `order: ${at}`);
  ui.stdin.write("2"); // GAN 2: VizWiz style
  await tick(250);
  assert.match(ui.lastFrame()!, /Start cyclegan_vizwiz in tmux session 'gan-cyclegan_vizwiz'/);
  assert.equal(launched().length, 0); // not before the confirmation
  ui.stdin.write("y");
  await tick(250);
  const [launch] = launched();
  assert.ok(launch && launch.remote.includes("-s gan-cyclegan_vizwiz ") && launch.remote.includes("remote_gan.sh"));
  assert.ok(launch.remote.includes("configs/generate/cyclegan_vizwiz.yaml") && !launch.remote.includes("--force"));
});

test("Generation → Start all four starts every model in its own tmux session after one confirmation", async (t) => {
  const { ui, calls, launched } = await openGans(t, ganRemote(""));
  assert.match(ui.lastFrame()!, /1\. Start all four/);
  ui.stdin.write("1"); // Start all four
  await tick(300);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Start gan_es_v2, cyclegan_vizwiz, diff_es, diff_vizwiz, each in its own tmux session/);
  assert.match(frame, /4 runs will share the GPU/);
  assert.equal(launched().length, 0); // not before the confirmation
  ui.stdin.write("y");
  await tick(400);
  const starts = launched();
  assert.equal(starts.length, 4);
  for (const name of ["gan_es_v2", "cyclegan_vizwiz", "diff_es", "diff_vizwiz"]) {
    const s = starts.find((c) => c.remote.includes(`-s gan-${name} `));
    assert.ok(s && s.remote.includes("remote_gan.sh") && s.remote.includes(`configs/generate/${name}.yaml`), name);
    assert.ok(!s.remote.includes("--force") && !s.remote.includes("--train-only"), name);
  }
  assert.match(ui.lastFrame()!, /Started gan_es_v2, cyclegan_vizwiz, diff_es, diff_vizwiz\. You can quit this UI/);
  assert.ok(!calls.some((c) => c.remote.includes("kill-session"))); // no old windows to close
});

test("Generation → Start all four leaves a running model alone, and starts nothing without the confirmation", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote(ganJobs(["diff_es"], ["gan_es_v2"])));
  ui.stdin.write("1");
  await tick(300);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Already running, left alone: diff_es\./);
  assert.match(frame, /Start gan_es_v2, cyclegan_vizwiz, diff_vizwiz, each/);
  ui.stdin.write("n");
  await tick(250);
  assert.equal(launched().length, 0);

  const again = await openGans(t, ganRemote(ganJobs(["diff_es"], ["gan_es_v2"])));
  again.ui.stdin.write("1");
  await tick(300);
  again.ui.stdin.write("y");
  await tick(400);
  const starts = again.launched();
  assert.equal(starts.length, 3);
  assert.ok(!starts.some((c) => c.remote.includes("-s gan-diff_es ")));
  // gan_es_v2's finished window is closed first, then started again
  const kill = again.calls.findIndex((c) => c.remote.includes("tmux kill-session -t gan-gan_es_v2"));
  const start = again.calls.findIndex((c) => c.remote.includes("tmux new-session -d -s gan-gan_es_v2 "));
  assert.ok(kill >= 0 && start > kill);
});

test("Generation → Start all four says to sync when a config isn't on the remote, and when all are running", async (t) => {
  const respond = ganRemote("");
  const { ui, launched } = await openGans(t, (c) => (c.remote.includes("MISSING=")
    ? { code: 0, output: "MISSING=configs/generate/diff_vizwiz.yaml\nNPROC=32\n" } : respond(c)));
  ui.stdin.write("1");
  await tick(300);
  assert.match(ui.lastFrame()!, /configs\/generate\/diff_vizwiz\.yaml isn't on the remote yet: Sync code/);
  assert.equal(launched().length, 0);

  const all = await openGans(t, ganRemote(ganJobs(["gan_es_v2", "cyclegan_vizwiz", "diff_es", "diff_vizwiz"])));
  all.ui.stdin.write("1");
  await tick(300);
  assert.match(all.ui.lastFrame()!, /All four are already running/);
  assert.equal(all.launched().length, 0);
});

test("Generation → Retrain from scratch warns and passes --force", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote(""));
  ui.stdin.write("4"); // Retrain
  await tick(200);
  ui.stdin.write("1"); // ImageNet-ES style
  await tick(250);
  assert.match(ui.lastFrame()!, /Retrain gan_es_v2 from scratch/);
  ui.stdin.write("y");
  await tick(250);
  assert.ok(launched()[0]?.remote.includes("remote_gan.sh --force"));
});

test("Generation → Other config takes a typed path and refuses one outside the project", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote(""));
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("5"); // Other config…
  await tick(150);
  for (const ch of "../x.yaml") ui.stdin.write(ch);
  await tick();
  ui.stdin.write("\r");
  await tick(150);
  assert.match(ui.lastFrame()!, /relative to the project folder/);
  assert.equal(launched().length, 0);
});

test("Generation refuses to start the same GAN twice, and says to sync when the config isn't on the remote", async (t) => {
  const busy = await openGans(t, ganRemote(ganJobs(["gan_es_v2"])));
  assert.match(busy.ui.lastFrame()!, /Generation \(running: gan_es_v2\)/);
  busy.ui.stdin.write("2"); // Run all steps
  await tick(200);
  busy.ui.stdin.write("1"); // ImageNet-ES style: the one already running
  await tick(250);
  assert.match(busy.ui.lastFrame()!, /gan_es_v2 is already running in tmux session 'gan-gan_es_v2'/);
  assert.equal(busy.launched().length, 0);

  const unsynced = await openGans(t, ganRemote("", { synced: false }));
  unsynced.ui.stdin.write("2");
  await tick(200);
  unsynced.ui.stdin.write("1");
  await tick(250);
  assert.match(unsynced.ui.lastFrame()!, /isn't on the remote yet: Sync code/);
  assert.equal(unsynced.launched().length, 0);
});

test("Generation warns before starting while an experiment batch is using the GPU", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote("EXP_SESSION\nEXP_ACTIVE\n"));
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("1");
  await tick(250);
  assert.match(ui.lastFrame()!, /experiment batch is using the GPU/);
  ui.stdin.write("n");
  await tick(150);
  assert.equal(launched().length, 0);
});

test("Generation → Stop with one run open asks, then ends that run's session", async (t) => {
  const { ui, calls } = await openGans(t, ganRemote(ganJobs(["gan_es"])));
  ui.stdin.write("5");
  await tick();
  assert.match(ui.lastFrame()!, /Stop gan_es\?/);
  ui.stdin.write("y");
  await tick(200);
  assert.ok(calls.some((c) => c.remote.includes("tmux kill-session -t gan-gan_es")));
});

test("Generation starts a different GAN alongside a running one, warning when CPU cores are few", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote(ganJobs(["gan_es"]), { cores: 8 }));
  assert.match(ui.lastFrame()!, /another model can run alongside/);
  ui.stdin.write("2"); // Run all steps
  await tick(200);
  ui.stdin.write("2"); // VizWiz style
  await tick(250);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Also running: gan_es\. They'll share the GPU/);
  assert.match(frame, /The remote has 8 CPU cores/);
  assert.doesNotMatch(frame, /using the GPU\. A GAN\/diffusion run now/); // a GAN beside a GAN needs no extra confirmation
  assert.match(frame, /Start cyclegan_vizwiz in tmux session 'gan-cyclegan_vizwiz'/);
  ui.stdin.write("y");
  await tick(250);
  const [launch] = launched();
  assert.ok(launch && launch.remote.includes("-s gan-cyclegan_vizwiz ") && launch.remote.includes("cyclegan_vizwiz.yaml"));
  assert.ok(!launched().some((c) => c.remote.includes("kill-session"))); // the running GAN is left alone
});

test("Generation → Stop asks which run when several windows are open, and touches only that one", async (t) => {
  const { ui, calls } = await openGans(t, ganRemote(ganJobs(["gan_es"], ["cyclegan_vizwiz"])));
  assert.match(ui.lastFrame()!, /running: gan_es; finished: cyclegan_vizwiz/);
  ui.stdin.write("5"); // Stop
  await tick(200);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Stop which run\?/);
  assert.match(frame, /gan_es\s+running \(tmux 'gan-gan_es'\)/);
  assert.match(frame, /cyclegan_vizwiz\s+finished, window open/);
  ui.stdin.write("2"); // the finished one
  await tick(200);
  assert.match(ui.lastFrame()!, /cyclegan_vizwiz has finished\. Close its window\?/);
  ui.stdin.write("y");
  await tick(200);
  const kills = calls.filter((c) => c.remote.includes("kill-session"));
  assert.equal(kills.length, 1);
  assert.ok(kills[0].remote.includes("-t gan-cyclegan_vizwiz") && !kills[0].remote.includes("gan-gan_es"));

});

test("Generation still recognises the older single 'gan' window", async (t) => {
  const flags = "GANWIN=gan\nGANRUN=77 bash scripts/gan_pipeline.sh configs/generate/gan_es_v2.yaml\nGAN_ACTIVE\n";
  const { ui, calls, launched } = await openGans(t, ganRemote(flags));
  assert.match(ui.lastFrame()!, /running: gan_es/);
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("1"); // gan_es_v2: already running, in the old window
  await tick(250);
  assert.match(ui.lastFrame()!, /gan_es_v2 is already running in tmux session 'gan'/);
  assert.equal(launched().length, 0);
  ui.stdin.write("n");
  await tick(200);
  ui.stdin.write("5"); // Stop: the only window, the old one
  await tick(200);
  ui.stdin.write("y");
  await tick(200);
  assert.ok(calls.some((c) => /tmux kill-session -t gan 2>/.test(c.remote)));
});

test("Experiments and Full run warn while a GAN/diffusion run is using the GPU", async (t) => {
  const exp = await openExperiments(t, expRemote("GAN_SESSION\nGAN_ACTIVE\n", 0));
  exp.ui.stdin.write("2");
  await tick(200);
  exp.ui.stdin.write("1"); // All experiments
  await tick(200);
  assert.match(exp.ui.lastFrame()!, /GAN\/diffusion run is using the GPU/);

  const { runner } = fakeRunner(true, () => ({ code: 0, output: "GAN_ACTIVE\n" }));
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("f");
  await tick(200);
  assert.match(ui.lastFrame()!, /GAN\/diffusion run is using the GPU/);
});

test("Generation → Results copies the model folder's grids and scores, summarises them and opens the latest grid", async (t) => {
  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-data-"));
  process.env.CAMAWAREMOE_DATA_ROOT = root;
  t.after(() => delete process.env.CAMAWAREMOE_DATA_ROOT);
  const local = path.join(root, "synthetic", "gan_es_v2", "model"); // what rsync would have copied
  fs.mkdirSync(local, { recursive: true });
  for (const f of ["sample_000001.png", "sample_000500.png", "check_pairs.png"]) fs.writeFileSync(path.join(local, f), "");
  fs.writeFileSync(path.join(local, "train_done.json"), JSON.stringify({ steps: 48000 }));
  fs.writeFileSync(path.join(local, "realism.json"), JSON.stringify({ n: 4000, history: [{ auc: 0.9 }, { auc: 0.6123 }] }));
  const opened: string[] = [];
  const { ui, calls } = await openGans(t, ganRemote(""), (f) => opened.push(f));
  ui.stdin.write("6"); // Results
  await tick(200);
  ui.stdin.write("1"); // ImageNet-ES style
  await tick(300);
  const rsync = calls.find((c) => c.cmd === "rsync");
  assert.ok(rsync, "rsync was called");
  assert.ok(rsync.remote.includes(":/home/robel/diffusion/data/synthetic/gan_es_v2/model/"));
  assert.ok(rsync.remote.includes("--include /*.png") && rsync.remote.includes("--exclude *")); // no checkpoints
  assert.ok(rsync.remote.endsWith(local + "/"));
  const frame = ui.lastFrame()!;
  assert.match(frame, /AUC 0\.612/);
  assert.match(frame, /48,000 steps/);
  assert.deepEqual(opened, [path.join(local, "sample_000500.png")]);
});

test("Generation → Results shows the extra checks of last.pt and each snapshot, and how to use a snapshot", async (t) => {
  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-data-"));
  process.env.CAMAWAREMOE_DATA_ROOT = root;
  t.after(() => delete process.env.CAMAWAREMOE_DATA_ROOT);
  const local = path.join(root, "synthetic", "gan_es_v2", "model");
  fs.mkdirSync(local, { recursive: true });
  fs.writeFileSync(path.join(local, "train_done.json"), JSON.stringify({ steps: 19200 }));
  const check = (checkpoint: string, l1: number) => JSON.stringify({
    checkpoint, tune: { l1_generated: l1, l1_do_nothing: 0.3 }, train: { l1_generated: l1 * 0.9 }, tune_over_train_l1: 1.11,
  });
  fs.writeFileSync(path.join(local, "extra_checks.json"), check("last.pt", 0.21));
  fs.writeFileSync(path.join(local, "extra_checks_G_epoch04.json"), check("G_epoch04.pt", 0.19));
  const { ui } = await openGans(t, ganRemote(""));
  ui.stdin.write("6"); // Results
  await tick(200);
  ui.stdin.write("1"); // ImageNet-ES style
  await tick(300);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Checks, last\.pt: L1 on held-out scenes 0\.2100/);
  assert.match(frame, /Checks, G_epoch04\.pt: L1 on held-out scenes 0\.1900 \(do nothing 0\.3000\), tune\/train 1\.11/);
  assert.match(frame, /Images from a snapshot/);
});

test("Generation → Results says when a GAN has no results yet", async (t) => {
  const { ui, calls } = await openGans(t, ganRemote("", { modelDir: false }));
  ui.stdin.write("6");
  await tick(200);
  ui.stdin.write("2");
  await tick(300);
  assert.match(ui.lastFrame()!, /has no results yet/);
  assert.ok(!calls.some((c) => c.cmd === "rsync"));
});

test("Generation → Train and check starts GAN 1 with --train-only", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote(""));
  assert.match(ui.lastFrame()!, /Train and check/);
  ui.stdin.write("3"); // Train and check
  await tick(200);
  assert.match(ui.lastFrame()!, /Train and check which model\?/);
  ui.stdin.write("1"); // ImageNet-ES style
  await tick(250);
  assert.match(ui.lastFrame()!, /Train and check gan_es_v2 in tmux session 'gan-gan_es_v2'\? \(no images yet/);
  ui.stdin.write("y");
  await tick(250);
  const [launch] = launched();
  assert.ok(launch && launch.remote.includes("remote_gan.sh --train-only") && launch.remote.includes("configs/generate/gan_es_v2.yaml"));
});

/** A fake remote for Attach (a): the job flags (jobs()) and the tmux windows + running downloads. */
function attachRemote(jobFlags: string, windows: string[], downloading: string[] = []) {
  return (c: Call): Result => {
    if (c.remote.includes("'WIN=#{session_name}'")) { // Attach's window list (not jobs()' GANWIN=)
      return { code: 0, output: [...windows.map((w) => `WIN=${w}`), ...downloading.map((d) => `DL=${d}`)].join("\n") + "\n" };
    }
    if (c.remote.includes("pgrep")) return { code: 0, output: jobFlags };
    return { code: 0, output: "" };
  };
}

function mountWithAttach(t: TestContext, respond: (c: Call) => Result) {
  const { runner, calls } = fakeRunner(true, respond);
  const attached: string[] = [];
  runner.interactive = (_cmd, args) => {
    attached.push(args[args.length - 1]);
    return 0;
  };
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  return { ui, calls, attached };
}

test("Attach lists every open window with its state, and attaches to the one picked", async (t) => {
  const flags = ganJobs(["gan_es_v2", "cyclegan_vizwiz"]) + "GEN_SESSION\nEXP_SESSION\n"; // FLUX and experiments: finished
  const { ui, attached } = mountWithAttach(t, attachRemote(flags,
    ["vizdl", "exp", "gan-cyclegan_vizwiz", "gen", "imagenet-es", "gan-gan_es_v2"], ["imagenet-es"]));
  await tick();
  ui.stdin.write("a");
  await tick(250);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Attach to which window\?/);
  // FLUX first, then the GANs, the experiments, downloads and anything else
  const order = ["FLUX generation", "GAN: cyclegan_vizwiz", "GAN: gan_es_v2", "Experiments", "Download: ImageNet-ES", "Other: vizdl"];
  const list = frame.slice(frame.indexOf("Attach to which window?")); // not the menu on the left
  const at = order.map((l) => list.indexOf(l));
  assert.ok(at.every((i, k) => i >= 0 && (k === 0 || i > at[k - 1])), `order: ${at}`);
  assert.match(frame, /FLUX generation \(full run \/ top-up\)\s+finished, window open · tmux 'gen'/);
  assert.match(frame, /GAN: gan_es_v2\s+running · tmux 'gan-gan_es_v2'/);
  assert.match(frame, /Download: ImageNet-ES\s+running/);
  assert.match(frame, /Other: vizdl\s+tmux session/);
  ui.stdin.write("3"); // GAN: gan_es_v2
  await tick(250);
  assert.deepEqual(attached, [attachCmd("gan-gan_es_v2")]);
  // Detaching brings the list back; another pick attaches again, ← goes back to the menu
  assert.match(ui.lastFrame()!, /Attach to which window\?/);
  ui.stdin.write("2"); // GAN: cyclegan_vizwiz
  await tick(250);
  assert.deepEqual(attached, [attachCmd("gan-gan_es_v2"), attachCmd("gan-cyclegan_vizwiz")]);
  ui.stdin.write("\u001b[D"); // ←
  await tick(200);
  assert.doesNotMatch(ui.lastFrame()!, /Attach to which window\?/);
  assert.equal(attached.length, 2);
});

test("Attach labels a diffusion run as Diffusion and a GAN run as GAN", async (t) => {
  const { ui } = mountWithAttach(t, attachRemote(ganJobs(["diff_es", "gan_es_v2"]), ["gan-diff_es", "gan-gan_es_v2"]));
  await tick();
  ui.stdin.write("a");
  await tick(250);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Diffusion: diff_es\s+running · tmux 'gan-diff_es'/);
  assert.match(frame, /GAN: gan_es_v2\s+running · tmux 'gan-gan_es_v2'/);
});

test("Attach goes straight to the only open window, and says when nothing is open", async (t) => {
  const one = mountWithAttach(t, attachRemote(ganJobs(["gan_es"]), ["gan-gan_es"]));
  await tick();
  one.ui.stdin.write("a");
  await tick(250);
  assert.deepEqual(one.attached, [attachCmd("gan-gan_es")]);
  // after detaching, the list (of one) shows instead of attaching again; Esc goes back
  assert.match(one.ui.lastFrame()!, /Attach to which window/);
  one.ui.stdin.write("\u001b");
  await tick(200);
  assert.doesNotMatch(one.ui.lastFrame()!, /Attach to which window/);
  assert.equal(one.attached.length, 1);

  const none = mountWithAttach(t, attachRemote("", []));
  await tick();
  none.ui.stdin.write("a");
  await tick(250);
  assert.match(none.ui.lastFrame()!, /Nothing is open on the remote/);
  assert.equal(none.attached.length, 0);
});

test("the GANs and Experiments menus no longer have their own Attach", async (t) => {
  const gans = await openGans(t, ganRemote(ganJobs(["gan_es"])));
  assert.doesNotMatch(gans.ui.lastFrame()!, /\d\. Attach/);
  assert.match(gans.ui.lastFrame()!, /5\. Stop/);
  const exp = await openExperiments(t, expRemote("EXP_SESSION\nEXP_ACTIVE\n", 0));
  assert.doesNotMatch(exp.ui.lastFrame()!, /\d\. Attach/);
  assert.match(exp.ui.lastFrame()!, /4\. Stop/);
  exp.ui.stdin.write("2"); // Run all while running: points to Attach (a)
  await tick(200);
  assert.match(exp.ui.lastFrame()!, /Watch it with Attach \(a\)/);
});


function baseRemote(opts: { esFull?: boolean; es256?: boolean; index?: boolean; flags?: string; script?: boolean; cores?: number } = {}) {
  const { esFull = true, es256 = false, index = true, flags = "", script = true, cores = 0 } = opts;
  return (c: Call): Result => {
    if (c.remote.includes("imagenet_es_256/es-val")) {
      const st = { dataRoot: "/home/robel/diffusion/data", esFull, es256, index, vizwiz: index };
      return { code: 0, output: JSON.stringify(st) + "\n" + (script ? "SCRIPT\n" : "") + `NPROC=${cores}\n` };
    }
    if (c.remote.includes("baselines.collect")) return { code: 0, output: "COLLECTED\n[2026-11-30 01:00:00] FAIL  train_flaws_s1 (exit 1, see x.log)\n" };
    if (c.remote.includes("pgrep")) return { code: 0, output: flags };
    return { code: 0, output: "" };
  };
}

async function openBaselines(t: TestContext, respond: (c: Call) => Result) {
  const { runner, calls } = fakeRunner(true, respond);
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("p"); // Experiments
  await tick(200);
  ui.stdin.write("6"); // Tiny ImageNet baselines
  await tick(200);
  return { ui, calls, launched: () => calls.filter((c) => c.remote.includes("tmux new-session")) };
}

test("Baselines → Build index runs baselines.index on the ImageNet-ES copy there is", async (t) => {
  const { ui, calls } = await openBaselines(t, baseRemote({ esFull: false, es256: true, index: false }));
  assert.match(ui.lastFrame()!, /Tiny ImageNet baselines \(plan: not running\)/);
  ui.stdin.write("1");
  await tick(250);
  const run = calls.find((c) => c.remote.includes("-m baselines.index"));
  assert.ok(run && run.remote.includes("--es-root imagenet_es_256"));
  assert.match(ui.lastFrame()!, /Index ready/);
});

test("Baselines → Build index says to download ImageNet-ES when there's none", async (t) => {
  const { ui, calls } = await openBaselines(t, baseRemote({ esFull: false }));
  ui.stdin.write("1");
  await tick(250);
  assert.match(ui.lastFrame()!, /No ImageNet-ES on the remote/);
  assert.ok(!calls.some((c) => c.remote.includes("-m baselines.index")));
});

test("Baselines → Run the plan refuses without the index", async (t) => {
  const { ui, launched } = await openBaselines(t, baseRemote({ index: false }));
  ui.stdin.write("2");
  await tick(250);
  assert.match(ui.lastFrame()!, /No baselines index on the remote yet/);
  assert.equal(launched().length, 0);
});

test("Baselines → Run the plan starts the chosen part in tmux session 'baselines'", async (t) => {
  const { ui, launched } = await openBaselines(t, baseRemote());
  ui.stdin.write("2"); // Run the plan
  await tick(250);
  assert.match(ui.lastFrame()!, /Run which part of the plan\?/);
  ui.stdin.write("3"); // Train + test only
  await tick(250);
  assert.match(ui.lastFrame()!, /How many runs at once\?/);
  ui.stdin.write("2"); // One at a time
  await tick(250);
  assert.match(ui.lastFrame()!, /Image-loading workers per run\?/);
  ui.stdin.write("1"); // Auto workers
  await tick(250);
  assert.match(ui.lastFrame()!, /Start the baselines plan in tmux session 'baselines', one run at a time/);
  assert.equal(launched().length, 0);
  ui.stdin.write("y");
  await tick(250);
  const [launch] = launched();
  assert.ok(launch && launch.remote.includes("-s baselines ") && launch.remote.includes("STEPS=train JOBS=1 bash scripts/remote_baselines.sh"));
});

test("Baselines → Run the plan: Everything + optional rows adds OPTIONAL=1", async (t) => {
  const { ui, launched } = await openBaselines(t, baseRemote());
  ui.stdin.write("2"); // Run the plan
  await tick(250);
  ui.stdin.write("2"); // Everything + optional rows
  await tick(250);
  ui.stdin.write("2"); // One at a time
  await tick(250);
  ui.stdin.write("1"); // Auto workers
  await tick(250);
  ui.stdin.write("y");
  await tick(250);
  assert.ok(launched()[0]?.remote.includes("env STEPS=train,manual OPTIONAL=1 JOBS=1 bash scripts/remote_baselines.sh"));
});

test("Baselines → Run the plan: BLV flaws on ES only runs row blv (ONLY=blv)", async (t) => {
  const { ui, launched } = await openBaselines(t, baseRemote());
  ui.stdin.write("2"); // Run the plan
  await tick(250);
  assert.match(ui.lastFrame()!, /BLV flaws on ES only/);
  ui.stdin.write("6"); // BLV flaws on ES only
  await tick(250);
  ui.stdin.write("2"); // One at a time
  await tick(250);
  ui.stdin.write("1"); // Auto workers
  await tick(250);
  ui.stdin.write("y");
  await tick(250);
  assert.ok(launched()[0]?.remote.includes("env STEPS=train,manual ONLY=blv JOBS=1 bash scripts/remote_baselines.sh"));
});

test("Experiments → MoE benchmarks says they run with the baselines plan and runs nothing", async (t) => {
  const { runner, calls } = fakeRunner(true, baseRemote());
  const ui = mount(t, <App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("p"); // Experiments
  await tick(200);
  assert.match(ui.lastFrame()!, /MoE benchmarks/);
  const before = calls.length;
  ui.stdin.write("7"); // MoE benchmarks
  await tick(200);
  assert.match(ui.lastFrame()!, /run inside the baselines plan/);
  assert.ok(calls.slice(before).every((c) => !c.remote.includes("tmux new-session")));
});

test("Baselines → Run the plan suggests packing by model (up to 4 on a big machine), and one at a time while a GAN runs", async (t) => {
  const big = await openBaselines(t, baseRemote({ cores: 32 }));
  big.ui.stdin.write("2");
  await tick(250);
  big.ui.stdin.write("1"); // Everything
  await tick(250);
  assert.match(big.ui.lastFrame()!, /32 CPU cores/);
  assert.match(big.ui.lastFrame()!, /1\. Packed by model \(recommended\)/);
  big.ui.stdin.write("1");
  await tick(250);
  big.ui.stdin.write("1"); // Auto workers
  await tick(250);
  assert.match(big.ui.lastFrame()!, /packed by model, up to 4 runs at once/);
  big.ui.stdin.write("y");
  await tick(250);
  assert.ok(big.launched()[0]?.remote.includes("STEPS=train,manual JOBS=4 "));

  const busy = await openBaselines(t, baseRemote({ cores: 32, flags: "GAN_ACTIVE\n" }));
  busy.ui.stdin.write("2");
  await tick(250);
  busy.ui.stdin.write("1");
  await tick(250);
  assert.match(busy.ui.lastFrame()!, /another GPU job is running/);
  assert.match(busy.ui.lastFrame()!, /1\. One at a time \(recommended\)/);
});

test("Baselines → Run the plan: workers per run (More on 24 cores, or typed) adds WORKERS", async (t) => {
  const more = await openBaselines(t, baseRemote({ cores: 24 }));
  more.ui.stdin.write("2"); // Run the plan
  await tick(250);
  more.ui.stdin.write("2"); // Everything + optional rows
  await tick(250);
  more.ui.stdin.write("1"); // Packed by model: 4 at once on 24 cores
  await tick(250);
  assert.match(more.ui.lastFrame()!, /Auto \(6\)/);
  assert.match(more.ui.lastFrame()!, /More \(9\)/);
  more.ui.stdin.write("2"); // More
  await tick(250);
  assert.match(more.ui.lastFrame()!, /up to 4 runs at once, 9 workers each/);
  more.ui.stdin.write("y");
  await tick(250);
  assert.ok(more.launched()[0]?.remote.includes("env STEPS=train,manual OPTIONAL=1 JOBS=4 WORKERS=9 bash scripts/remote_baselines.sh"));

  const typed = await openBaselines(t, baseRemote({ cores: 24 }));
  typed.ui.stdin.write("2");
  await tick(250);
  typed.ui.stdin.write("1"); // Everything
  await tick(250);
  typed.ui.stdin.write("2"); // One at a time
  await tick(250);
  typed.ui.stdin.write("3"); // Custom
  await tick(250);
  assert.match(typed.ui.lastFrame()!, /Workers per run/);
  for (let i = 0; i < 4; i++) typed.ui.stdin.write("\x7f");
  typed.ui.stdin.write("12");
  await tick(100);
  typed.ui.stdin.write("\r");
  await tick(250);
  typed.ui.stdin.write("y");
  await tick(250);
  assert.ok(typed.launched()[0]?.remote.includes("JOBS=1 WORKERS=12 bash scripts/remote_baselines.sh"));
});

test("Baselines → Run the plan warns when a GAN is using the GPU", async (t) => {
  const { ui, launched } = await openBaselines(t, baseRemote({ flags: "GAN_ACTIVE\n" }));
  ui.stdin.write("2");
  await tick(250);
  ui.stdin.write("1"); // Everything
  await tick(250);
  ui.stdin.write("1"); // One at a time (recommended while a GAN runs)
  await tick(250);
  ui.stdin.write("1"); // Auto workers
  await tick(250);
  assert.match(ui.lastFrame()!, /A GAN\/diffusion run is using the GPU/);
  ui.stdin.write("n");
  await tick(150);
  assert.equal(launched().length, 0);
});

test("Baselines → Progress shows the board once, on the remote", async (t) => {
  const { ui, calls } = await openBaselines(t, baseRemote());
  ui.stdin.write("3");
  await tick(250);
  assert.ok(calls.some((c) => c.remote.includes("python -m baselines.progress") && !c.remote.includes("--watch")));
});

test("Baselines → Results rebuilds the table, copies it and lists failed steps", async (t) => {
  const fs = await import("node:fs");
  const os = await import("node:os");
  const path = await import("node:path");
  const { baselineResultsDir } = await import("../src/actions.js");
  const parent = fs.mkdtempSync(path.join(os.tmpdir(), "camaware-desktop-"));
  process.env.CAMAWARE_BASELINE_RESULTS_PARENT = parent;
  t.after(() => { delete process.env.CAMAWARE_BASELINE_RESULTS_PARENT; fs.rmSync(parent, { recursive: true, force: true }); });
  const { ui, calls } = await openBaselines(t, baseRemote());
  ui.stdin.write("5");
  await tick(300);
  const copy = calls.find((c) => c.cmd === "rsync");
  assert.ok(copy && copy.remote.includes("--include /baseline_results.md") && copy.remote.includes("data/runs/baselines/"));
  assert.ok(copy.remote.includes("--include /moe_pick.json") && copy.remote.includes("--include /moe_pick.md"));
  // every MoE run's Grad-CAM folder, nothing else of the run, and no empty folders for runs without one
  assert.ok(copy.remote.includes("--include /exp*_moe_s*/gradcam/**") && copy.remote.includes(" -m "));
  assert.ok(copy.remote.indexOf("--include /exp*_moe_s*/gradcam/**") < copy.remote.indexOf("--exclude *"));
  // into today's results_<yyyy>_<mm>_<dd> on the Desktop (here a temporary folder), not the local data folder
  const day = path.basename(baselineResultsDir());
  assert.match(day, /^results_\d{4}_\d{2}_\d{2}$/);
  assert.ok(copy.remote.endsWith(`${path.join(parent, day)}/`) && fs.existsSync(path.join(parent, day)));
  assert.match(ui.lastFrame()!, /FAIL {2}train_flaws_s1/);
});

test("Generation warn when the baselines plan is using the GPU", async (t) => {
  const { ui, launched } = await openGans(t, ganRemote("BASE_ACTIVE\n"));
  ui.stdin.write("2");
  await tick(200);
  ui.stdin.write("1");
  await tick(250);
  assert.match(ui.lastFrame()!, /The baselines plan is using the GPU/);
  ui.stdin.write("n");
  await tick(150);
  assert.equal(launched().length, 0);
});
