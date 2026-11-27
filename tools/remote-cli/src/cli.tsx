// Entry point: `npm start` in tools/remote-cli, or scripts/remote from the repo root.
import { render } from "ink";
import React from "react";
import { App } from "./app.js";
import { loadConfig, saveConfig } from "./config.js";
import { systemRunner } from "./ssh.js";

if (!process.stdin.isTTY || !process.stdout.isTTY) {
  console.error("camaware-remote is interactive: run it directly in a terminal (not piped).");
  process.exit(1);
}

const app = render(<App initialConfig={loadConfig()} runner={systemRunner} saveConfig={saveConfig} />, {
  exitOnCtrlC: true,
});
await app.waitUntilExit();
