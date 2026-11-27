// Live status of a generation run, from progress.json, tmux, nvidia-smi and generate.log.
import { Box, Text, useInput } from "ink";
import React, { useEffect, useRef, useState } from "react";
import type { RemoteConfig } from "./config.js";
import { q, remoteArgs, type Runner } from "./ssh.js";

type Progress = {
  state?: string;
  updated?: string;
  manifest_done?: number;
  manifest_total?: number;
  done?: number;
  total?: number;
  img_per_h?: number;
  eta_h?: number | null;
  peak_vram_gb?: number | null;
};

export type Snapshot = {
  now: string;
  progress: Progress | null;
  session: boolean;
  gpu: { util: number; used: number; total: number } | null;
  log: string[];
};

const SEP = "@@--@@";

export function statusCommand(outDir: string): string {
  const o = q(outDir);
  return [
    "date +%Y-%m-%dT%H:%M:%S",
    `echo ${SEP}; cat ${o}/progress.json 2>/dev/null; echo`,
    `echo ${SEP}; tmux has-session -t gen 2>/dev/null && echo running || echo none`,
    `echo ${SEP}; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1`,
    `echo ${SEP}; tail -n 6 ${o}/generate.log 2>/dev/null`,
    "true",
  ].join("; ");
}

export function parseSnapshot(output: string): Snapshot {
  const [now = "", prog = "", sess = "", gpu = "", log = ""] = output.split(SEP).map((s) => s.trim());
  let progress: Progress | null = null;
  try {
    progress = prog ? JSON.parse(prog) : null;
  } catch {
    progress = null;
  }
  const g = gpu.split(",").map((x) => Number(x.trim()));
  return {
    now,
    progress,
    session: sess === "running",
    gpu: g.length === 3 && g.every((x) => !Number.isNaN(x)) ? { util: g[0], used: g[1], total: g[2] } : null,
    log: log ? log.split("\n").map((l) => l.replace(/\r/g, "")) : [],
  };
}

/** Seconds between two remote timestamps (both from the remote clock, so no skew). */
function ageSeconds(now: string, then?: string): number | null {
  if (!then) return null;
  const a = Date.parse(now), b = Date.parse(then);
  return Number.isNaN(a) || Number.isNaN(b) ? null : Math.max(0, (a - b) / 1000);
}

function fmtAge(s: number | null): string {
  if (s === null) return "?";
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  return `${(s / 3600).toFixed(1)} h ago`;
}

function bar(fraction: number, width: number): string {
  const f = Math.min(1, Math.max(0, fraction));
  const full = Math.floor(f * width);
  return "█".repeat(full) + "░".repeat(width - full);
}

/** Plain-language state, combining progress.json with whether tmux is still alive. */
export function describe(s: Snapshot, pilot: boolean): { text: string; color: string } {
  const p = s.progress;
  const age = ageSeconds(s.now, p?.updated);
  if (!p) return { text: pilot ? "No pilot run yet" : "No full run yet (start one with Full run)", color: "gray" };
  if (p.state === "finished") return { text: "Finished", color: "green" };
  if (p.state === "stopped") return { text: "Stopped (resume with Full run)", color: "yellow" };
  if (p.state === "crashed") return { text: "Crashed: see the log below, then resume with Full run", color: "red" };
  if (!pilot && !s.session) return { text: "Not running: the process ended without finishing (see log)", color: "red" };
  if (age !== null && age > 600) return { text: `Running, but no progress for ${fmtAge(age).replace(" ago", "")}`, color: "yellow" };
  return { text: "Running", color: "green" };
}

type Props = { cfg: RemoteConfig; runner: Runner; pilot: boolean; width: number; onTogglePilot(): void; onBack(): void };

export function StatusView({ cfg, runner, pilot, width, onTogglePilot, onBack }: Props) {
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const outDir = useRef<string | null>(null);

  useInput((input, key) => {
    if (key.escape || input === "q") onBack();
    else if (input === "p") {
      outDir.current = null;
      setSnap(null);
      onTogglePilot();
    } else if (input === "r") setTick((t) => t + 1);
  });

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      if (!outDir.current) {
        const py =
          `.venv/bin/python -c 'from camawaremoe.generation.common import load_generation_config as L, run_dir; ` +
          `print(run_dir(L(${JSON.stringify(cfg.genConfig)}), ${pilot ? "True" : "False"}))'`;
        const r = await runner.run("ssh", remoteArgs(cfg, py), () => {});
        if (!alive) return;
        if (r.code !== 0) {
          setError(r.output.trim().split("\n").slice(-3).join("\n") || "Couldn't find the output folder (run Setup env?)");
          return;
        }
        outDir.current = r.output.trim().split("\n").pop() ?? null;
      }
      const r = await runner.run("ssh", remoteArgs(cfg, statusCommand(outDir.current!), { cd: false }), () => {});
      if (!alive) return;
      if (r.code !== 0) setError(r.output.trim().split("\n").slice(-3).join("\n"));
      else {
        setError(null);
        setSnap(parseSnapshot(r.output));
      }
    };
    void poll();
    const id = setInterval(() => void poll(), 5000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [cfg, runner, pilot, tick]);

  const p = snap?.progress;
  const done = p?.manifest_done ?? 0;
  const total = p?.manifest_total ?? 0;
  const barWidth = Math.max(10, Math.min(60, width - 30));
  const state = snap ? describe(snap, pilot) : null;

  return (
    <Box flexDirection="column" borderStyle="round" borderColor="cyan" paddingX={1}>
      <Text bold>
        Status: {pilot ? "pilot" : "full run"} <Text dimColor>(p switch · r refresh · Esc back · updates every 5 s)</Text>
      </Text>
      {error && <Text color="red">{error}</Text>}
      {!snap && !error && <Text dimColor>Loading…</Text>}
      {snap && state && (
        <>
          <Text>
            State: <Text color={state.color}>{state.text}</Text>
            {p?.updated && <Text dimColor>   last update {fmtAge(ageSeconds(snap.now, p.updated))}</Text>}
          </Text>
          {p && total > 0 && (
            <>
              <Text>
                <Text color="green">{bar(done / total, barWidth)}</Text> {done.toLocaleString()}/{total.toLocaleString()}{" "}
                ({((100 * done) / total).toFixed(1)}%)
              </Text>
              <Text>
                Speed {Math.round(p.img_per_h ?? 0).toLocaleString()} img/h · ETA{" "}
                {p.eta_h != null && p.state === "running" ? `${p.eta_h.toFixed(1)} h` : "—"} · peak VRAM{" "}
                {p.peak_vram_gb != null ? `${p.peak_vram_gb} GB` : "—"}
                {p.total !== undefined && p.total !== total && <Text dimColor> · this session {p.done}/{p.total}</Text>}
              </Text>
            </>
          )}
          <Text>
            GPU now: {snap.gpu ? `${snap.gpu.util}% busy · ${(snap.gpu.used / 1024).toFixed(1)}/${(snap.gpu.total / 1024).toFixed(1)} GB` : "unknown"}
            {"   "}tmux session: {snap.session ? <Text color="green">running</Text> : <Text dimColor>none</Text>}
          </Text>
          {snap.log.length > 0 && (
            <Box flexDirection="column" marginTop={1}>
              <Text dimColor>generate.log (last lines):</Text>
              {snap.log.map((l, i) => (
                <Text key={i} dimColor wrap="truncate-end">
                  {l}
                </Text>
              ))}
            </Box>
          )}
        </>
      )}
    </Box>
  );
}
