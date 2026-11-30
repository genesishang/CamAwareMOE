// The terminal UI: menu + details on top, live output below, prompts and help as overlays.
import { spawn } from "node:child_process";
import { Box, Text, useApp, useInput, useWindowSize } from "ink";
import React, { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ACTIONS, type Action, type Choice, type Ctx } from "./actions.js";
import { DEFAULTS, label, type RemoteConfig } from "./config.js";
import { findHint } from "./errors.js";
import { OutputBuffer, type Tone } from "./output.js";
import { SettingsForm } from "./settings.js";
import { remoteArgs, type Runner } from "./ssh.js";
import { StatusView } from "./status.js";

type Prompt =
  | { kind: "confirm"; question: string; resolve(v: boolean): void }
  | { kind: "ask"; question: string; value: string; resolve(v: string | null): void }
  | { kind: "choose"; question: string; choices: Choice[]; index: number; resolve(v: string | null): void };

type Props = {
  initialConfig: RemoteConfig | null;
  runner: Runner;
  saveConfig(cfg: RemoteConfig): void;
  /** Opens a local file (contact sheet). Injected so tests don't launch viewers. */
  openFile?(file: string): void;
};

const TONE_COLOR: Record<Tone, string | undefined> = {
  out: undefined, cmd: "cyan", info: "white", ok: "green", warn: "yellow", error: "red",
};
const SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

function defaultOpen(file: string) {
  const opener = process.platform === "darwin" ? "open" : "xdg-open";
  spawn(opener, [file], { stdio: "ignore", detached: true }).on("error", () => {}).unref();
}

export function App({ initialConfig, runner, saveConfig, openFile = defaultOpen }: Props) {
  const { exit, suspendTerminal } = useApp();
  const { columns, rows } = useWindowSize();
  const [cfg, setCfg] = useState<RemoteConfig | null>(initialConfig);
  const [mode, setMode] = useState<"menu" | "settings" | "status">(initialConfig ? "menu" : "settings");
  const [selected, setSelected] = useState(0);
  const [busy, setBusy] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [prompt, setPrompt] = useState<Prompt | null>(null);
  const [help, setHelp] = useState(false);
  const [statusPilot, setStatusPilot] = useState(false);
  const [frame, setFrame] = useState(0);
  const buffer = useRef(new OutputBuffer());
  const abort = useRef<AbortController | null>(null);
  const [, rerender] = useReducer((x: number) => x + 1, 0);
  const pending = useRef(false);

  // Coalesce output-driven re-renders (progress bars can emit hundreds of updates/second).
  const refresh = useCallback(() => {
    if (pending.current) return;
    pending.current = true;
    setTimeout(() => {
      pending.current = false;
      rerender();
    }, 50);
  }, []);

  const print = useCallback((text: string, tone: Tone = "info") => {
    buffer.current.print(text, tone);
    refresh();
  }, [refresh]);

  const checkConnection = useCallback(() => {
    if (cfg) setConnected(runner.isConnected(cfg));
  }, [cfg, runner]);

  useEffect(() => {
    checkConnection();
    if (cfg && !runner.isConnected(cfg)) print(`Not connected to ${label(cfg)}. Press c to connect, ? for help.`, "warn");
    else if (cfg) print(`Connected to ${label(cfg)}. Press ? for help.`, "ok");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cfg]);

  useEffect(() => {
    if (!busy) return;
    const id = setInterval(() => setFrame((f) => (f + 1) % SPINNER.length), 80);
    return () => clearInterval(id);
  }, [busy]);

  const ctx = useMemo<Ctx | null>(() => {
    if (!cfg) return null;
    const exec: Ctx["exec"] = async (display, cmd, args, opts = {}) => {
      print(`$ ${display}`, "cmd");
      const controller = new AbortController();
      abort.current = controller;
      const result = await runner.run(cmd, args, (chunk) => {
        opts.onData?.(chunk);
        if (!opts.quiet) {
          buffer.current.write(chunk);
          refresh();
        }
      }, { signal: controller.signal });
      abort.current = null;
      if (controller.signal.aborted) {
        print("Cancelled.", "warn");
        return { code: 130, output: result.output };
      }
      if (result.code !== 0 && opts.hint !== false) {
        print(`✗ Failed (exit code ${result.code}).`, "error");
        if (opts.quiet) print(result.output.trim().split("\n").slice(-8).join("\n"), "out");
        const hint = findHint(result.output);
        if (hint) {
          print(`Hint: ${hint.title}`, "warn");
          for (const f of hint.fix) print(`  • ${f}`, "warn");
        }
      }
      return result;
    };
    return {
      cfg,
      isConnected: () => runner.isConnected(cfg),
      print,
      exec,
      progress: (text) => {
        buffer.current.write(`\r${text}`);
        refresh();
      },
      remote: (cmd, opts = {}) =>
        exec(opts.display ?? `remote$ ${cmd.split("\n")[0]}`, "ssh", remoteArgs(cfg, cmd, opts), opts),
      confirm: (question) => new Promise((resolve) => setPrompt({ kind: "confirm", question, resolve })),
      ask: (question, initial) => new Promise((resolve) => setPrompt({ kind: "ask", question, value: initial, resolve })),
      choose: (question, choices) => new Promise((resolve) => setPrompt({ kind: "choose", question, choices, index: 0, resolve })),
      interactive: async (intro, cmd, args) => {
        let code = 1;
        await suspendTerminal(() => {
          process.stdout.write(`\n\x1b[36m${intro}\x1b[0m\n`);
          code = runner.interactive(cmd, args);
        });
        return code;
      },
      showStatus: (pilot) => {
        setStatusPilot(pilot);
        setMode("status");
      },
      editSettings: () => setMode("settings"),
      openFile,
    };
  }, [cfg, runner, print, refresh, suspendTerminal, openFile]);

  const runAction = useCallback(async (action: Action) => {
    if (!ctx || busy) return;
    if (action.needsConnection && !runner.isConnected(ctx.cfg)) {
      setConnected(false);
      print(`${action.label} needs a connection. Press c to connect first.`, "warn");
      return;
    }
    print(`── ${action.label} ${"─".repeat(Math.max(0, 40 - action.label.length))}`, "info");
    setBusy(action.label);
    try {
      await action.run(ctx);
    } catch (e) {
      print(`Unexpected error: ${(e as Error).message}`, "error");
    } finally {
      setBusy(null);
      checkConnection();
    }
  }, [ctx, busy, runner, print, checkConnection]);

  useInput((input, key) => {
    if (mode !== "menu") return; // settings and status screens handle their own keys
    if (prompt) {
      if (prompt.kind === "confirm") {
        if (input === "y" || input === "Y") { setPrompt(null); prompt.resolve(true); }
        else if (input === "n" || input === "N" || key.escape || key.return) { setPrompt(null); prompt.resolve(false); }
      } else if (prompt.kind === "ask") {
        if (key.return) { setPrompt(null); prompt.resolve(prompt.value.trim()); }
        else if (key.escape) { setPrompt(null); prompt.resolve(null); }
        else if (key.backspace || key.delete) setPrompt({ ...prompt, value: prompt.value.slice(0, -1) });
        else if (input && !key.ctrl && !key.meta) setPrompt({ ...prompt, value: prompt.value + input });
      } else {
        const n = prompt.choices.length;
        if (key.upArrow) setPrompt({ ...prompt, index: (prompt.index - 1 + n) % n });
        else if (key.downArrow) setPrompt({ ...prompt, index: (prompt.index + 1) % n });
        else if (key.return) { setPrompt(null); prompt.resolve(prompt.choices[prompt.index].value); }
        else if (key.escape || key.leftArrow) { setPrompt(null); prompt.resolve(null); }
        else if (/^[1-9]$/.test(input) && Number(input) <= n) { setPrompt(null); prompt.resolve(prompt.choices[Number(input) - 1].value); }
      }
      return;
    }
    if (help) {
      if (key.escape || input === "?" || input === "q") setHelp(false);
      return;
    }
    if (busy) {
      if (key.escape && abort.current) abort.current.abort();
      return;
    }
    if (input === "q") return exit();
    if (input === "?") return setHelp(true);
    if (key.upArrow) return setSelected((s) => (s - 1 + ACTIONS.length) % ACTIONS.length);
    if (key.downArrow) return setSelected((s) => (s + 1) % ACTIONS.length);
    if (key.return) return void runAction(ACTIONS[selected]);
    if (input === "C") { buffer.current.clear(); return rerender(); }
    const byKey = ACTIONS.findIndex((a) => a.key === input);
    if (byKey >= 0) {
      setSelected(byKey);
      void runAction(ACTIONS[byKey]);
    }
  });

  if (mode === "settings") {
    return (
      <SettingsForm
        initial={cfg ?? DEFAULTS}
        firstRun={!cfg}
        onSave={(c) => {
          saveConfig(c);
          setCfg(c);
          setMode("menu");
          print("Settings saved.", "ok");
        }}
        onCancel={() => (cfg ? setMode("menu") : exit())}
      />
    );
  }
  if (!cfg) return null;

  const header = (
    <Box justifyContent="space-between" paddingX={1}>
      <Text bold color="cyan">CamAwareMOE remote</Text>
      <Text>
        {label(cfg)} <Text dimColor>→ {cfg.remoteDir}</Text>{"  "}
        {connected ? <Text color="green">● connected</Text> : <Text color="red">● not connected</Text>}
      </Text>
    </Box>
  );

  if (mode === "status") {
    return (
      <Box flexDirection="column">
        {header}
        <StatusView
          cfg={cfg}
          runner={runner}
          pilot={statusPilot}
          width={columns}
          onTogglePilot={() => setStatusPilot((p) => !p)}
          onBack={() => setMode("menu")}
        />
      </Box>
    );
  }

  const current = ACTIONS[selected];
  const menuHeight = ACTIONS.length + 2;
  const outputHeight = Math.max(6, rows - menuHeight - 6 - (prompt ? 4 : 0));

  return (
    <Box flexDirection="column">
      {header}
      {help ? (
        <HelpScreen />
      ) : (
        <Box>
          <Box flexDirection="column" borderStyle="round" borderColor="gray" paddingX={1} width={24} flexShrink={0}>
            {ACTIONS.map((a, i) => (
              <Text key={a.id} color={i === selected ? "cyan" : undefined} dimColor={a.needsConnection && !connected && i !== selected}>
                {i === selected ? "❯ " : "  "}
                <Text bold={i === selected}>{a.label}</Text>
                <Text dimColor> {a.key}</Text>
              </Text>
            ))}
          </Box>
          <Box flexDirection="column" borderStyle="round" borderColor="gray" paddingX={1} flexGrow={1} height={menuHeight} overflow="hidden">
            <Text bold>{current.label}: <Text>{current.summary}</Text></Text>
            <Text dimColor wrap="wrap">{current.help.join(" ")}</Text>
            {current.needsConnection && !connected && <Text color="yellow">Needs a connection: press c first.</Text>}
          </Box>
        </Box>
      )}
      {prompt && <PromptBox prompt={prompt} />}
      <Box flexDirection="column" borderStyle="round" borderColor={busy ? "cyan" : "gray"} paddingX={1} height={outputHeight + 2}>
        {buffer.current.tail(outputHeight).map((l, i) => (
          <Text key={i} color={TONE_COLOR[l.tone]} bold={l.tone === "cmd"} wrap="truncate-end">
            {l.text || " "}
          </Text>
        ))}
      </Box>
      <Box paddingX={1}>
        {busy ? (
          <Text>
            <Text color="cyan">{SPINNER[frame]} {busy}</Text>
            <Text dimColor>{prompt ? "  · answer the question above" : "  · Esc cancel"}</Text>
          </Text>
        ) : (
          <Text dimColor>↑↓ move · Enter run · letter = shortcut · ? help · C clear output · q quit</Text>
        )}
      </Box>
    </Box>
  );
}

function PromptBox({ prompt }: { prompt: Prompt }) {
  return (
    <Box flexDirection="column" borderStyle="double" borderColor="yellow" paddingX={1}>
      {prompt.kind === "confirm" && (
        <Text>
          {prompt.question} <Text bold color="yellow">[y/N]</Text>
        </Text>
      )}
      {prompt.kind === "ask" && (
        <Text>
          {prompt.question} <Text color="cyan">{prompt.value}</Text>
          <Text inverse> </Text> <Text dimColor>(Enter ok · Esc cancel)</Text>
        </Text>
      )}
      {prompt.kind === "choose" && (
        <>
          <Text>{prompt.question} <Text dimColor>(↑↓ Enter · ← or Esc back)</Text></Text>
          {prompt.choices.map((c, i) => (
            <Text key={c.value} color={i === prompt.index ? "cyan" : undefined}>
              {i === prompt.index ? "❯ " : "  "}{i + 1}. {c.label}
              {c.hint && <Text dimColor>  {c.hint}</Text>}
            </Text>
          ))}
        </>
      )}
    </Box>
  );
}

function HelpScreen() {
  return (
    <Box flexDirection="column" borderStyle="round" borderColor="cyan" paddingX={1}>
      <Text bold>How this works</Text>
      <Text>
        This UI runs the image-generation pipeline on the remote GPU machine. The usual order is:
      </Text>
      <Text color="cyan">
        {"  "}c Connection → y Sync code (installs packages too) → r Sample run (check quality) → f Full run → t Status → l Filter → g Download
      </Text>
      <Text color="cyan">
        {"  "}GAN / diffusion images: w Datasets (Tiny ImageNet + ImageNet-ES or VizWiz) → n Generation → Run all steps → Results
      </Text>
      <Text dimColor>
        Full runs, GAN/diffusion runs, experiments and the baselines plan live in tmux on the remote: quitting this UI, sleeping your laptop or losing Wi-Fi doesn't stop them.
      </Text>
      <Text> </Text>
      <Text bold>Actions</Text>
      {ACTIONS.map((a) => (
        <Text key={a.id}>
          <Text color="cyan">{a.key}</Text>  <Text bold>{a.label.padEnd(14)}</Text> {a.summary}
        </Text>
      ))}
      <Text> </Text>
      <Text bold>Keys</Text>
      <Text>↑↓ move · Enter run selected · letter runs that action · Esc cancels a running command · C clears output · q quit</Text>
      <Text dimColor>When a command fails, a hint explains the likely cause and the fix. Press Esc or ? to close.</Text>
    </Box>
  );
}
