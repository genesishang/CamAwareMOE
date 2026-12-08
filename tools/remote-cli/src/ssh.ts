// Everything that talks to the remote: one shared SSH connection (password typed once),
// remote commands over it, and rsync for copying.
import { spawn, spawnSync } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { REPO_ROOT, type RemoteConfig, target } from "./config.js";

export type Result = { code: number; output: string };

/** Runs processes. The UI only talks to the outside world through this, so tests can fake it. */
export interface Runner {
  isConnected(cfg: RemoteConfig): boolean;
  run(
    cmd: string,
    args: string[],
    onData: (chunk: string) => void,
    opts?: { cwd?: string; signal?: AbortSignal },
  ): Promise<Result>;
  /** Run with the real terminal attached (password prompts, tmux attach). Ink must be suspended. */
  interactive(cmd: string, args: string[]): number;
}

/** Files and folders copied to the remote. Data, .venv and node_modules never are. */
export const SYNC_PATHS = ["pyproject.toml", "uv.lock", ".python-version", "README.md", "src", "generation", "baselines", "configs", "scripts", "tests", "data"];
/** From data/, only what's in git is copied: the folder READMEs and ImageNet-ES's settings tables,
 * never the data itself. The rules are anchored (/data) so they can't touch src/camawaremoe/data/;
 * -m skips folders left empty. */
export const DATA_FILTERS = [
  "--include", "/data/", "--include", "/data/**/", "--include", "/data/**/README.md",
  "--include", "/data/imagenet_es/settings/*.csv", "--exclude", "/data/**",
];

// %C is a hash of user/host/port: short (Unix socket paths are length-limited) and unique.
const controlPath = () => path.join(os.homedir(), ".ssh", "camaware-%C");

export function sshBase(cfg: RemoteConfig): string[] {
  return ["-p", String(cfg.port), "-o", `ControlPath=${controlPath()}`, "-o", "ServerAliveInterval=30"];
}

/** Open the shared connection: the only step that may ask for a password. Lasts 8 h idle. */
export function connectArgs(cfg: RemoteConfig): string[] {
  return [...sshBase(cfg), "-o", "ControlMaster=yes", "-o", "ControlPersist=8h", "-f", "-N", target(cfg)];
}

export function disconnectArgs(cfg: RemoteConfig): string[] {
  return [...sshBase(cfg), "-O", "exit", target(cfg)];
}

/** Single-quote for a POSIX shell. */
export const q = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

/** The remote project folder as a shell expression ("~/x" and relative paths live under $HOME). */
export function remoteDirExpr(cfg: RemoteConfig): string {
  const d = cfg.remoteDir.trim();
  if (d === "~") return '"$HOME"';
  if (d.startsWith("~/")) return `"$HOME"/${q(d.slice(2))}`;
  return q(d);
}

/** uv usually lives in ~/.local/bin, which non-interactive SSH shells often leave off PATH. */
export function wrapRemote(cfg: RemoteConfig, cmd: string, cd = true): string {
  const env = 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"';
  return cd ? `${env}; cd ${remoteDirExpr(cfg)} && ${cmd}` : `${env}; ${cmd}`;
}

/** ssh arguments for a remote command over the shared connection. tty=true for progress bars. */
export function remoteArgs(cfg: RemoteConfig, cmd: string, opts: { tty?: boolean; cd?: boolean } = {}): string[] {
  return [...sshBase(cfg), "-o", "BatchMode=yes", opts.tty ? "-tt" : "-T", target(cfg), wrapRemote(cfg, cmd, opts.cd ?? true)];
}

function rsyncShell(cfg: RemoteConfig): string {
  return ["ssh", ...sshBase(cfg).map((a) => (a.includes(" ") ? q(a) : a)), "-o", "BatchMode=yes"].join(" ");
}

export function syncArgs(cfg: RemoteConfig, dryRun: boolean): string[] {
  return [
    "-azm", "--itemize-changes", ...(dryRun ? ["-n"] : []),
    "--exclude", "__pycache__", "--exclude", ".DS_Store", ...DATA_FILTERS,
    "-e", rsyncShell(cfg),
    ...SYNC_PATHS,
    `${target(cfg)}:${cfg.remoteDir.replace(/\/+$/, "")}/`,
  ];
}

export function fetchArgs(cfg: RemoteConfig, remotePath: string, localPath: string): string[] {
  return ["-az", "-e", rsyncShell(cfg), `${target(cfg)}:${remotePath}`, localPath];
}

/**
 * rsync arguments to copy from the remote into a local folder. Resumable (--partial; files
 * already here are skipped) and prints one line per transferred file (--out-format=%n), which
 * the UI counts for its progress bar. `include` limits a folder copy to matching top-level
 * files (e.g. reports); `isDir: false` copies a single file.
 */
export function downloadArgs(
  cfg: RemoteConfig,
  remotePath: string,
  localDir: string,
  opts: { isDir?: boolean; include?: string[]; dryRun?: boolean; pruneEmptyDirs?: boolean } = {},
): string[] {
  const isDir = opts.isDir ?? true;
  const filters = opts.include ? [...opts.include.flatMap((p) => ["--include", p]), "--exclude", "*"] : [];
  const source = isDir ? `${remotePath.replace(/\/+$/, "")}/` : remotePath;
  return [
    "-az", "--partial", "--out-format=%n", ...(opts.dryRun ? ["-n"] : []), ...(opts.pruneEmptyDirs ? ["-m"] : []),
    ...filters,
    "-e", rsyncShell(cfg),
    `${target(cfg)}:${source}`,
    `${localDir.replace(/\/+$/, "")}/`,
  ];
}

/** Files (not folders) in rsync --out-format=%n output. */
export function countFiles(output: string): number {
  return output.split("\n").filter((l) => l.trim() && !l.trim().endsWith("/")).length;
}

export const systemRunner: Runner = {
  isConnected(cfg) {
    return spawnSync("ssh", [...sshBase(cfg), "-O", "check", target(cfg)], { stdio: "ignore" }).status === 0;
  },

  run(cmd, args, onData, opts = {}) {
    return new Promise((resolve) => {
      let output = "";
      const child = spawn(cmd, args, { cwd: opts.cwd ?? REPO_ROOT, signal: opts.signal, stdio: ["ignore", "pipe", "pipe"] });
      const take = (b: Buffer) => {
        const s = b.toString("utf8");
        output = (output + s).slice(-200_000); // keep the tail for error hints
        onData(s);
      };
      child.stdout.on("data", take);
      child.stderr.on("data", take);
      child.on("error", (e: NodeJS.ErrnoException) => {
        if (e.name === "AbortError") return; // reported via close
        take(Buffer.from(`\n${e.code === "ENOENT" ? `${cmd}: command not found` : e.message}\n`));
      });
      child.on("close", (code, signal) => resolve({ code: code ?? (signal ? 130 : 1), output }));
    });
  },

  interactive(cmd, args) {
    return spawnSync(cmd, args, { stdio: "inherit", cwd: REPO_ROOT }).status ?? 1;
  },
};
