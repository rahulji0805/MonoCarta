"""The start screen: choose a video, press Start, and watch the map grow in the 3D viewer.

It only prepares a config and runs apps/run_slam.py in a second process, so the window stays
responsive and the result is the same as on the command line.
"""

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import yaml

from monocarta.config import load_config
from monocarta.quickstart import (
    REPO,
    available_examples,
    can_use_learned_features,
    choose_frontend,
    config_for_video,
    describe_progress,
)

OUTPUT = REPO / "runs" / "app"
VIDEO_TYPES = [("Videos", "*.mp4 *.MP4 *.mov *.MOV *.mkv *.avi *.webm *.3gp"), ("All files", "*")]
GUESSED_CAMERA = "This video has no calibration, so the camera is guessed: the map may be bent."
BACKGROUND, TEXT, MUTED, ACCENT = "#0f1115", "#e6e6e6", "#9aa0a6", "#ffb74d"


class StartScreen:
    """One window with three steps: choose, start, watch."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.examples = available_examples()
        self.video: Path | None = None
        self.process: subprocess.Popen | None = None
        self.stopped = False
        # Tkinter may only be used from the main thread; the worker leaves its messages here.
        self.messages: queue.Queue[tuple[str, str]] = queue.Queue()
        self.choice = tk.StringVar(value=next(iter(self.examples), ""))
        self.note = tk.StringVar()
        self.status = tk.StringVar(value="Choose a video or an example, then press Start.")
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll()

    def _build(self) -> None:
        self.root.title("Monocarta")
        self.root.configure(bg=BACKGROUND, padx=28, pady=22)
        self.root.resizable(False, False)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BACKGROUND, foreground=TEXT, font=("sans-serif", 12))
        style.configure("Title.TLabel", font=("sans-serif", 22, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Note.TLabel", foreground=ACCENT)
        style.configure("TButton", background="#20242c", padding=(16, 8), borderwidth=0)
        style.map("TButton", background=[("active", "#2c323d")], foreground=[("disabled", MUTED)])
        style.configure("Start.TButton", background=ACCENT, foreground="#191919")
        style.map("Start.TButton", background=[("disabled", "#20242c"), ("active", "#ffc979")])
        style.configure("TCombobox", fieldbackground="#20242c", arrowcolor=TEXT, padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", "#20242c")])

        ttk.Label(self.root, text="Monocarta", style="Title.TLabel").pack(anchor="w")
        ttk.Label(self.root, text="One camera in, a 3D map out.", style="Muted.TLabel").pack(
            anchor="w", pady=(0, 18)
        )
        ttk.Label(self.root, text="1.  Choose an example, or your own video").pack(anchor="w")
        row = ttk.Frame(self.root)
        row.pack(fill="x", pady=(8, 4))
        self.box = ttk.Combobox(
            row, textvariable=self.choice, values=list(self.examples), state="readonly", width=36
        )
        self.box.pack(side="left", padx=(0, 10))
        self.box.bind("<<ComboboxSelected>>", lambda _: self._use_example())
        self.open_button = ttk.Button(row, text="Open video...", command=self._open_video)
        self.open_button.pack(side="left")
        ttk.Label(self.root, textvariable=self.note, style="Note.TLabel", wraplength=520).pack(
            anchor="w", pady=(0, 14)
        )
        ttk.Label(self.root, text="2.  Watch the map grow").pack(anchor="w")
        row = ttk.Frame(self.root)
        row.pack(fill="x", pady=8)
        self.start_button = ttk.Button(
            row, text="Start", command=self._start, style="Start.TButton"
        )
        self.start_button.pack(side="left", padx=(0, 10))
        self.stop_button = ttk.Button(row, text="Stop", command=self._stop)
        self.stop_button.pack(side="left")
        ttk.Label(self.root, textvariable=self.status, style="Muted.TLabel", wraplength=520).pack(
            anchor="w", pady=(6, 0)
        )
        self._set_running(False)

    def _use_example(self) -> None:
        self.video = None
        self.note.set("")
        self.box.selection_clear()
        self._set_running(False)

    def _open_video(self) -> None:
        chosen = filedialog.askopenfilename(title="Open video", filetypes=VIDEO_TYPES)
        if chosen:
            self.use_video(Path(chosen))

    def use_video(self, path: Path) -> None:
        """Select a video file instead of an example."""
        self.video = path
        self.choice.set(path.name)
        self.note.set(GUESSED_CAMERA)
        self._set_running(False)

    def _start(self) -> None:
        source = self.video or self.examples[self.choice.get()]
        self.stopped = False
        self._set_running(True)
        self.status.set("Starting; the 3D window opens in a few seconds...")
        threading.Thread(target=self._work, args=(source,), daemon=True).start()

    def _work(self, source: Path) -> None:
        """Runs in a second thread: prepare the config, then pass on what SLAM prints."""
        last_line = ""
        try:
            config = load_config(source) if source.suffix == ".yaml" else config_for_video(source)
            has_gpu = can_use_learned_features()
            config = choose_frontend(config, has_gpu)
            OUTPUT.mkdir(parents=True, exist_ok=True)
            config_file = OUTPUT / "config.yaml"
            config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            if self.stopped:
                self.messages.put(("done", "Stopped."))
                return
            self.process = subprocess.Popen(
                [sys.executable, "-u", "apps/run_slam.py", "--viewer", "--display-cloud"]
                + ["--config", str(config_file), "--output", str(OUTPUT)]
                + (["--detailed"] if has_gpu else []),
                cwd=REPO,
                env=_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in self.process.stdout:
                last_line = line.strip() or last_line
                message = describe_progress(line)
                if message:
                    self.messages.put(("status", message))
            code = self.process.wait()
        except Exception as error:  # shown to the user, who may not see a terminal
            self.messages.put(("done", f"This did not work: {error}"))
            return
        if self.stopped:
            self.messages.put(("done", "Stopped."))
        elif code != 0:
            self.messages.put(("done", f"This did not work: {last_line}"))
        else:
            self.messages.put(("done", ""))

    def _poll(self) -> None:
        while not self.messages.empty():
            kind, text = self.messages.get()
            if text:
                self.status.set(text)
            if kind == "done":
                self.process = None
                self._set_running(False)
        self.root.after(100, self._poll)

    def _set_running(self, running: bool) -> None:
        self.box.configure(state="disabled" if running else "readonly")
        self.open_button.configure(state="disabled" if running else "normal")
        ready = not running and bool(self.choice.get())
        self.start_button.configure(state="normal" if ready else "disabled")
        self.stop_button.configure(state="normal" if running else "disabled")

    def _stop(self) -> None:
        self.stopped = True
        if self.process is not None:
            self.process.terminate()

    def close(self) -> None:
        """Stop SLAM and close the window. The 3D viewer stays open until it is closed."""
        self._stop()
        self.root.destroy()


def _environment() -> dict[str, str]:
    """Let the viewer be found even if the virtual environment is not activated."""
    folder = str(Path(sys.executable).parent)
    return {**os.environ, "PATH": folder + os.pathsep + os.environ.get("PATH", "")}


def main() -> None:
    """Open the start screen."""
    root = tk.Tk()
    StartScreen(root)
    root.mainloop()


if __name__ == "__main__":
    main()
