// Scrollback for the output panel. Handles "\r" redraws (progress bars) so a bar updates a
// single line instead of printing hundreds.
export type Tone = "out" | "cmd" | "info" | "ok" | "warn" | "error";
export type Line = { text: string; tone: Tone };

// CSI sequences (colors, cursor moves) and OSC sequences (window titles, links).
const ANSI = /\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[=>]/g;
// ssh -tt prints this when the command ends; it's noise.
const SSH_CLOSED = /^Connection to \S+ closed\.$/;

export class OutputBuffer {
  lines: Line[] = [];
  private open = false; // last line is still being written
  private overwrite = false; // a "\r" was seen: next text replaces the current line

  constructor(private max = 2000) {}

  /** Raw process output. */
  write(chunk: string): void {
    const text = chunk.replace(ANSI, "");
    for (const part of text.split(/(\r\n|\n|\r)/)) {
      if (part === "\n" || part === "\r\n") {
        this.endLine();
      } else if (part === "\r") {
        this.overwrite = true;
      } else if (part) {
        if (!this.open) {
          this.lines.push({ text: "", tone: "out" });
          this.open = true;
        }
        const last = this.lines[this.lines.length - 1];
        last.text = this.overwrite ? part : last.text + part;
        this.overwrite = false;
      }
    }
    this.trim();
  }

  /** A whole message line from the UI itself. */
  print(text: string, tone: Tone = "info"): void {
    if (this.open) this.endLine();
    for (const t of text.split("\n")) this.lines.push({ text: t, tone });
    this.trim();
  }

  clear(): void {
    this.lines = [];
    this.open = this.overwrite = false;
  }

  tail(n: number): Line[] {
    return this.lines.slice(-n);
  }

  private endLine(): void {
    if (!this.open) this.lines.push({ text: "", tone: "out" });
    const last = this.lines[this.lines.length - 1];
    if (SSH_CLOSED.test(last.text.trim())) this.lines.pop();
    this.open = this.overwrite = false;
  }

  private trim(): void {
    if (this.lines.length > this.max) this.lines.splice(0, this.lines.length - this.max);
  }
}
