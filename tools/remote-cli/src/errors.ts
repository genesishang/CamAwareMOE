// Known failures -> plain explanation + what to do. Checked against a failed command's output.
export type Hint = { title: string; fix: string[] };

const HINTS: Array<[RegExp, Hint]> = [
  [/Control socket connect|master is not running|mux_client_request_session|No ControlPath specified/i, {
    title: "Not connected",
    fix: ["Press c to connect (you type the password once per session)."],
  }],
  [/Host key verification failed|REMOTE HOST IDENTIFICATION HAS CHANGED/i, {
    title: "The machine's SSH fingerprint is unknown or has changed",
    fix: [
      "First time connecting? Press c: ssh will ask you to confirm the fingerprint (type yes).",
      "If the machine was reinstalled, remove the old entry on your Mac: ssh-keygen -R '[HOST]:PORT'.",
      "If neither applies, stop and ask whoever manages the machine.",
    ],
  }],
  [/Permission denied \(|Permission denied, please try again|Too many authentication failures/i, {
    title: "The remote refused the login",
    fix: [
      "Check the user name in settings (s).",
      "Press c to connect again and re-type the password.",
      "Or press k to set up an SSH key, so no password is needed.",
    ],
  }],
  [/Connection refused/i, {
    title: "Nothing accepted SSH on that host and port",
    fix: ["Check the port in settings (s).", "Make sure the machine is on and its SSH server is running."],
  }],
  [/Could not resolve hostname|Name or service not known|nodename nor servname/i, {
    title: "Host name not found",
    fix: ["Check the host in settings (s): an IP like 192.168.1.50, or a full name.", "If you reach it through a VPN or Tailscale, make sure that's connected."],
  }],
  [/timed out|No route to host|Network is unreachable/i, {
    title: "Couldn't reach the machine",
    fix: ["Check you're on the right network or VPN.", "Check the host and port in settings (s)."],
  }],
  [/cd: .*No such file or directory|can't cd to/i, {
    title: "The project folder doesn't exist on the remote yet",
    fix: ["Run Sync code first."],
  }],
  [/uv: command not found|uv: not found/i, {
    title: "uv isn't installed on the remote",
    fix: ["On the remote: curl -LsSf https://astral.sh/uv/install.sh | sh", "Then run Setup env."],
  }],
  [/tmux: command not found|tmux: not found/i, {
    title: "tmux isn't installed on the remote",
    fix: ["On the remote: sudo apt install tmux"],
  }],
  [/rsync: command not found|rsync: not found/i, {
    title: "rsync is missing (on your Mac or the remote)",
    fix: ["On the remote: sudo apt install rsync"],
  }],
  [/\.venv\/bin\/python: No such file|No module named ['"]?camawaremoe/i, {
    title: "The Python environment isn't set up on the remote",
    fix: ["Run Setup env."],
  }],
  [/Python\.h: No such file/i, {
    title: "Python headers are missing (torch.compile needs them)",
    fix: ["Run Setup env → Rebuild from scratch: it uses a uv-managed Python that includes headers.", "Or set compile: false in the generation config."],
  }],
  [/CUDA out of memory|OutOfMemoryError/i, {
    title: "The GPU ran out of memory",
    fix: ["Lower batch_size in the generation config, Sync code, and start again (it resumes).", "Check nothing else is using the GPU (Connection → Check machine shows memory in use)."],
  }],
  [/exists and differs from the current config/i, {
    title: "The manifest on the remote doesn't match the current config",
    fix: [
      "The config or prompt code changed since that manifest was built.",
      "For the pilot, the Manifest action can rebuild it with --force.",
      "For the full run, find out what changed first: rebuilding changes the prompts of a run in progress.",
    ],
  }],
  [/CUDA is not available|no CUDA-capable device|NVIDIA driver/i, {
    title: "PyTorch can't use the GPU",
    fix: ["Connection → Check machine: the driver's CUDA version must be 13.2 or newer for this PyTorch build.", "See the README's setup section for older drivers."],
  }],
  [/gated repo|401 Client Error|Access to model .* is restricted|Cannot access gated repo/i, {
    title: "Hugging Face refused the model download",
    fix: ["FLUX.1-schnell needs no login: check the config's model_id.", "For a gated model, accept its license on huggingface.co, then run `uv run hf auth login` on the remote."],
  }],
  [/No space left on device|Not enough free disk space/i, {
    title: "Out of disk space",
    fix: ["Free space on the remote, or point CAMAWAREMOE_DATA_ROOT at a bigger disk."],
  }],
  [/No manifest at/i, {
    title: "No manifest yet",
    fix: ["Run Manifest first (Sample run and Full run do this automatically)."],
  }],
];

export function findHint(output: string): Hint | null {
  for (const [pattern, hint] of HINTS) if (pattern.test(output)) return hint;
  return null;
}
