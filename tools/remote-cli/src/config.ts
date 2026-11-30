// Connection settings, stored per person in <repo>/.camaware-remote.json (git-ignored).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
export const CONFIG_PATH = path.join(REPO_ROOT, ".camaware-remote.json");

export type RemoteConfig = {
  user: string;
  host: string;
  port: number;
  /** Project folder on the remote; relative paths are relative to the remote home. */
  remoteDir: string;
  /** Generation config passed as --config (path inside the repo). */
  genConfig: string;
};

export const DEFAULTS: RemoteConfig = {
  user: "",
  host: "",
  port: 8092,
  remoteDir: "diffusion",
  genConfig: "configs/generate/schnell_i2i.yaml",
};

/** Text-to-image configs that were removed; a saved setting pointing at one falls back to the default. */
const REMOVED_CONFIGS = ["schnell.yaml", "schnell_v2.yaml", "dev.yaml"].map((f) => `configs/generate/${f}`);

export function loadConfig(file = CONFIG_PATH): RemoteConfig | null {
  try {
    const data = JSON.parse(fs.readFileSync(file, "utf8"));
    const cfg = { ...DEFAULTS, ...data, port: Number(data.port ?? DEFAULTS.port) };
    if (REMOVED_CONFIGS.includes(cfg.genConfig)) cfg.genConfig = DEFAULTS.genConfig;
    return cfg.user && cfg.host ? cfg : null;
  } catch {
    return null;
  }
}

export function saveConfig(cfg: RemoteConfig, file = CONFIG_PATH): void {
  fs.writeFileSync(file, JSON.stringify(cfg, null, 2) + "\n");
}

export const target = (cfg: RemoteConfig) => `${cfg.user}@${cfg.host}`;
export const label = (cfg: RemoteConfig) => `${cfg.user}@${cfg.host}:${cfg.port}`;
