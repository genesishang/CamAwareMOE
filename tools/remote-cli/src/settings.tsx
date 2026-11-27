// Connection settings form: shown on first launch and from the Settings action.
import { Box, Text, useInput } from "ink";
import React, { useState } from "react";
import type { RemoteConfig } from "./config.js";

type Field = { key: keyof RemoteConfig; label: string; help: string };

const FIELDS: Field[] = [
  { key: "user", label: "User", help: "Your login on the remote machine, e.g. robel" },
  { key: "host", label: "Host", help: "IP address or name of the machine, e.g. 192.168.1.50" },
  { key: "port", label: "Port", help: "SSH port (8092 for the lab machine)" },
  { key: "remoteDir", label: "Remote folder", help: "Project folder on the remote; relative = inside your home folder" },
  { key: "genConfig", label: "Gen config", help: "Generation config to run (schnell = fast default, dev = slower/higher quality)" },
];

type Props = { initial: RemoteConfig; firstRun: boolean; onSave(cfg: RemoteConfig): void; onCancel(): void };

export function SettingsForm({ initial, firstRun, onSave, onCancel }: Props) {
  const [values, setValues] = useState<Record<string, string>>(
    Object.fromEntries(FIELDS.map((f) => [f.key, String(initial[f.key] ?? "")])),
  );
  const [index, setIndex] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const validate = (): RemoteConfig | null => {
    const port = Number(values.port);
    if (!values.user.trim()) return setError("User is required."), null;
    if (!values.host.trim()) return setError("Host is required."), null;
    if (!Number.isInteger(port) || port < 1 || port > 65535) return setError("Port must be a number from 1 to 65535."), null;
    if (!values.remoteDir.trim()) return setError("Remote folder is required."), null;
    return {
      user: values.user.trim(), host: values.host.trim(), port,
      remoteDir: values.remoteDir.trim(), genConfig: values.genConfig.trim() || "configs/generate/schnell.yaml",
    };
  };

  useInput((input, key) => {
    const field = FIELDS[index].key;
    if (key.escape) return onCancel();
    if (key.upArrow) return setIndex((i) => Math.max(0, i - 1));
    if (key.downArrow || key.tab) return setIndex((i) => Math.min(FIELDS.length - 1, i + 1));
    if (key.return) {
      if (index < FIELDS.length - 1) return setIndex(index + 1);
      const cfg = validate();
      if (cfg) onSave(cfg);
      return;
    }
    setError(null);
    if (key.backspace || key.delete) setValues((v) => ({ ...v, [field]: v[field].slice(0, -1) }));
    else if (input && !key.ctrl && !key.meta) setValues((v) => ({ ...v, [field]: v[field] + input }));
  });

  return (
    <Box flexDirection="column" borderStyle="round" borderColor="cyan" paddingX={1}>
      <Text bold color="cyan">{firstRun ? "Welcome! Where is the GPU machine?" : "Settings"}</Text>
      <Text dimColor>Saved to .camaware-remote.json in the repo (git-ignored, so each teammate has their own).</Text>
      <Text> </Text>
      {FIELDS.map((f, i) => (
        <Text key={f.key}>
          <Text color={i === index ? "cyan" : undefined}>{i === index ? "❯ " : "  "}{f.label.padEnd(14)}</Text>
          {values[f.key]}
          {i === index && <Text inverse> </Text>}
        </Text>
      ))}
      <Text> </Text>
      <Text dimColor>{FIELDS[index].help}</Text>
      {error && <Text color="red">{error}</Text>}
      <Text dimColor>Type to edit · ↑↓ move · Enter next / save on the last field · Esc {firstRun ? "quit" : "cancel"}</Text>
    </Box>
  );
}
