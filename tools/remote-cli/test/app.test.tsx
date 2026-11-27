// Drives the real UI with a fake Runner: no SSH, no remote machine.
import assert from "node:assert/strict";
import { test } from "node:test";
import { render } from "ink-testing-library";
import React from "react";
import { App } from "../src/app.js";
import type { RemoteConfig } from "../src/config.js";
import type { Result, Runner } from "../src/ssh.js";

const cfg: RemoteConfig = { user: "robel", host: "10.0.0.5", port: 8092, remoteDir: "diffusion", genConfig: "configs/generate/schnell.yaml" };
const tick = (ms = 120) => new Promise((r) => setTimeout(r, ms));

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

test("first launch shows the settings form and saves the entered config", async () => {
  let saved: RemoteConfig | null = null;
  const { runner } = fakeRunner(false, () => ({ code: 0, output: "" }));
  const ui = render(<App initialConfig={null} runner={runner} saveConfig={(c) => (saved = c)} />);
  await tick();
  assert.match(ui.lastFrame()!, /Where is the GPU machine/);
  for (const ch of "robel") ui.stdin.write(ch);
  await tick(); ui.stdin.write("\r"); await tick();
  for (const ch of "10.0.0.5") ui.stdin.write(ch);
  await tick();
  for (let i = 0; i < 4; i++) { ui.stdin.write("\r"); await tick(); } // keep defaults for port, folder, config
  assert.deepEqual(saved, cfg);
  assert.match(ui.lastFrame()!, /CamAwareMOE remote/);
  ui.unmount();
});

test("actions needing a connection explain how to connect instead of failing", async () => {
  const { runner, calls } = fakeRunner(false, () => ({ code: 0, output: "" }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  assert.match(ui.lastFrame()!, /not connected/);
  ui.stdin.write("i");
  await tick();
  assert.match(ui.lastFrame()!, /needs a connection\. Press c/);
  assert.equal(calls.length, 0);
  ui.unmount();
});

test("Check machine runs remotely and shows the output", async () => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "host:        gpu-box\ngpu:         NVIDIA GeForce RTX 5090, 580.1\ndriver:      CUDA Version: 13.2\n" }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("i");
  await tick(200);
  const frame = ui.lastFrame()!;
  assert.match(frame, /RTX 5090/);
  assert.match(frame, /Check complete/);
  assert.match(calls[0].remote, /nvidia-smi/);
  ui.unmount();
});

test("an old driver gets a warning", async () => {
  const { runner } = fakeRunner(true, () => ({ code: 0, output: "driver:      CUDA Version: 12.8\n" }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("i");
  await tick(200);
  assert.match(ui.lastFrame()!, /needs 13\.2\+/);
  ui.unmount();
});

test("failures show a hint", async () => {
  const { runner } = fakeRunner(true, () => ({ code: 1, output: "bash: line 1: uv: command not found\n" }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("m"); // Manifest → choose
  await tick();
  assert.match(ui.lastFrame()!, /Which manifest/);
  ui.stdin.write("1"); // pilot
  await tick(200);
  const frame = ui.lastFrame()!;
  assert.match(frame, /Failed \(exit code 1\)/);
  assert.match(frame, /uv isn't installed/);
  ui.unmount();
});

test("Sync previews changes and copies only after confirmation", async () => {
  const preview = "<f+++++++++ src/camawaremoe/new.py\n<f.st...... README.md\n";
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: preview }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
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
  assert.equal(calls.length, 2);
  assert.doesNotMatch(calls[1].remote, / -n /);
  ui.unmount();
});

test("Full run refuses to start a second run", async () => {
  const { runner, calls } = fakeRunner(true, () => ({ code: 0, output: "SESSION_RUNNING\n" }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("f");
  await tick(200);
  assert.match(ui.lastFrame()!, /already active/);
  assert.equal(calls.length, 1); // pre-flight only, nothing launched
  ui.unmount();
});

test("help screen opens and closes", async () => {
  const { runner } = fakeRunner(true, () => ({ code: 0, output: "" }));
  const ui = render(<App initialConfig={cfg} runner={runner} saveConfig={() => {}} />);
  await tick();
  ui.stdin.write("?");
  await tick();
  assert.match(ui.lastFrame()!, /How this works/);
  ui.stdin.write("?");
  await tick();
  assert.doesNotMatch(ui.lastFrame()!, /How this works/);
  ui.unmount();
});
