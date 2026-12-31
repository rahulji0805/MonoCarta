"""The start screen: choose a video, press Start, and watch the map grow in the 3D viewer.

It only prepares a config and runs monocarta.commands.run_slam in a second process, so the window
stays responsive and the result is the same as on the command line.
"""

from __future__ import annotations  # the hints below name tkinter, which may be missing

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from monocarta.config import load_config
from monocarta.paths import RUN_COMMAND, WORKSPACE
from monocarta.profiles import list_profiles, load_profile
from monocarta.quickstart import (
    GUESSED_CAMERA,
    RunOptions,
    available_examples,
    can_make_mesh,
    can_use_learned_features,
    choose_frontend,
    config_for_video,
    describe_progress,
    explain_failure,
    results_folder,
)

try:
    import tkinter as tk
    from tkinter import filedialog, ttk
except ImportError:  # some systems package it separately from Python
    tk = None

OUTPUT = WORKSPACE / "runs" / "app"
RUN_MODULE = "monocarta.commands.run_slam"
VIDEO_TYPES = [("Videos", "*.mp4 *.MP4 *.mov *.MOV *.mkv *.avi *.webm *.3gp"), ("All files", "*")]
NO_PROFILE = "Guess (not calibrated)"
EXAMPLE_CAMERA = "Camera of the example"
SWITCHES = {
    "export": "Save the clouds as PLY files, with a description of the run",
    "clean_outliers": "Also save cleaned copies: drop points far from their neighbours",
    "clean_radius": "Also save cleaned copies: drop points with hardly any neighbours",
    "voxel": "Also save cleaned copies: thin out to an even spacing",
    "mesh": "Also save a surface (mesh) of the detailed view",
}
NO_TK = f"""The start screen needs Tk, which this Python does not have. To install it:

  Debian, Ubuntu    sudo apt install python3-tk
  Fedora            sudo dnf install python3-tkinter
  Arch              sudo pacman -S tk
  macOS, Homebrew   brew install python-tk@{sys.version_info.major}.{sys.version_info.minor}

Everything also works without the start screen, for example:

  {RUN_COMMAND} --video room.mp4 --viewer"""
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
        self.camera = tk.StringVar(value=EXAMPLE_CAMERA)
        self.switches = {name: tk.BooleanVar(value=False) for name in SWITCHES}
        self.switches["export"].set(True)
        self.has_gpu: bool | None = None  # unknown until the first start; PyTorch loads slowly
        self.has_mesh = can_make_mesh()
        self.elapsed = tk.StringVar()
        self.started_at: float | None = None
        self.results: Path | None = None  # folder of the last run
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
        style.configure("Link.TButton", background=BACKGROUND, foreground=MUTED, padding=(0, 4))
        style.map("Link.TButton", background=[("active", BACKGROUND)])
        style.configure("TCheckbutton", font=("sans-serif", 11), indicatorbackground="#20242c")
        style.map(
            "TCheckbutton",
            background=[("active", BACKGROUND)],
            foreground=[("disabled", MUTED)],
            indicatorforeground=[("disabled", MUTED), ("!disabled", ACCENT)],
        )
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
            anchor="w", pady=(0, 6)
        )
        self._build_advanced()
        ttk.Label(self.root, text="2.  Watch the map grow").pack(anchor="w", pady=(14, 0))
        row = ttk.Frame(self.root)
        row.pack(fill="x", pady=8)
        self.start_button = ttk.Button(
            row, text="Start", command=self._start, style="Start.TButton"
        )
        self.start_button.pack(side="left", padx=(0, 10))
        self.stop_button = ttk.Button(row, text="Stop", command=self._stop)
        self.stop_button.pack(side="left", padx=(0, 10))
        self.folder_button = ttk.Button(row, text="Open results folder", command=self._open_folder)
        self.folder_button.pack(side="left")
        ttk.Label(row, textvariable=self.elapsed, style="Muted.TLabel").pack(side="right")
        ttk.Label(self.root, textvariable=self.status, style="Muted.TLabel", wraplength=520).pack(
            anchor="w", pady=(6, 0)
        )
        self._set_running(False)

    def _build_advanced(self) -> None:
        self.advanced_button = ttk.Button(
            self.root, text="Advanced  +", command=self._toggle_advanced, style="Link.TButton"
        )
        self.advanced_button.pack(anchor="w")
        self.advanced = ttk.Frame(self.root)
        row = ttk.Frame(self.advanced)
        row.pack(fill="x", pady=(4, 8))
        ttk.Label(row, text="Camera profile").pack(side="left", padx=(0, 10))
        self.camera_box = ttk.Combobox(row, textvariable=self.camera, state="readonly", width=30)
        self.camera_box.pack(side="left")
        self.camera_box.bind("<<ComboboxSelected>>", lambda _: self._choose_camera())
        self.switch_boxes = {}
        for name, text in SWITCHES.items():
            box = ttk.Checkbutton(
                self.advanced,
                text=text,
                variable=self.switches[name],
                command=lambda: self._set_running(False),
            )
            box.pack(anchor="w", padx=(0 if name == "export" else 24, 0), pady=1)
            self.switch_boxes[name] = box

    def _toggle_advanced(self) -> None:
        if self.advanced.winfo_manager():
            self.advanced.pack_forget()
            self.advanced_button.configure(text="Advanced  +")
        else:
            self.advanced.pack(fill="x", after=self.advanced_button)
            self.advanced_button.configure(text="Advanced  -")

    def _use_example(self) -> None:
        self.video = None
        self.camera.set(EXAMPLE_CAMERA)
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
        if self.camera.get() == EXAMPLE_CAMERA:
            self.camera.set(NO_PROFILE)
        self._set_running(False)

    def _choose_camera(self) -> None:
        self.camera_box.selection_clear()
        self._set_running(False)

    def _start(self) -> None:
        source = self.video or self.examples[self.choice.get()]
        name = self.camera.get()
        profile = None if self.video is None or name == NO_PROFILE else name
        chosen = {name: bool(switch.get()) for name, switch in self.switches.items()}
        self.stopped = False
        self.started_at = time.monotonic()
        self.results = results_folder(source, OUTPUT)
        self._set_running(True)
        self.status.set("Starting; the 3D window opens in a few seconds...")
        threading.Thread(
            target=self._work, args=(source, profile, chosen, self.results), daemon=True
        ).start()

    def _work(
        self, source: Path, profile: str | None, chosen: dict[str, bool], folder: Path
    ) -> None:
        """Runs in a second thread: prepare the config, then pass on what SLAM prints."""
        printed: list[str] = []
        try:
            if source.suffix == ".yaml":
                config = load_config(source)
            else:
                config = config_for_video(source, load_profile(profile) if profile else None)
            self.has_gpu = can_use_learned_features()
            config = choose_frontend(config, self.has_gpu)
            folder.mkdir(parents=True)
            config_file = folder / "config.yaml"
            config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            if self.stopped:
                self.messages.put(("done", "Stopped."))
                return
            options = RunOptions(detailed=self.has_gpu, **chosen)
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", RUN_MODULE, *options.arguments()]
                + ["--config", str(config_file), "--output", str(folder)],
                cwd=WORKSPACE,  # paths in the example configs start here
                env=_environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            )
            if self.stopped:  # Stop was pressed while the program was starting
                self._send_stop()
            with open(folder / "log.txt", "w", encoding="utf-8") as log:
                for line in self.process.stdout:
                    log.write(line)
                    printed.append(line)
                    message = describe_progress(line)
                    if message:
                        self.messages.put(("status", message))
            code = self.process.wait()
        except Exception as error:  # shown to the user, who may not see a terminal
            self.messages.put(("done", f"This did not work: {error}"))
            return
        if code != 0:
            reason = explain_failure(printed)
            self.messages.put(("done", f"This did not work: {reason} (details: log.txt)"))
        elif self.stopped:
            self.messages.put(("done", "Stopped. Everything up to that point is saved."))
        else:
            self.messages.put(("done", ""))

    def _poll(self) -> None:
        while not self.messages.empty():
            kind, text = self.messages.get()
            if text:
                self.status.set(text)
            if kind == "done":
                self.process = None
                self._show_elapsed()
                self.started_at = None
                self._set_running(False)
        self._show_elapsed()
        self.root.after(100, self._poll)

    def _show_elapsed(self) -> None:
        if self.started_at is not None:
            minutes, seconds = divmod(int(time.monotonic() - self.started_at), 60)
            self.elapsed.set(f"Elapsed {minutes}:{seconds:02d}")

    def _open_folder(self) -> None:
        try:
            open_folder(self.results)
        except OSError:
            self.status.set(f"The results are in {self.results}")

    def _set_running(self, running: bool) -> None:
        self.box.configure(state="disabled" if running else "readonly")
        self.open_button.configure(state="disabled" if running else "normal")
        # Examples bring their own camera; a profile only makes sense for one's own video.
        own_video = self.video is not None
        self.camera_box.configure(
            state="readonly" if own_video and not running else "disabled",
            values=[NO_PROFILE, *(p.name for p in list_profiles())],
        )
        guessed = own_video and self.camera.get() == NO_PROFILE
        self.note.set(f"{GUESSED_CAMERA}\nProfiles are under Advanced." if guessed else "")
        export = self.switches["export"].get()
        for name, box in self.switch_boxes.items():
            usable = not running and (name == "export" or export)
            if name == "mesh":  # it is made from the detailed view, which needs a GPU
                usable = usable and self.has_mesh and self.has_gpu is not False
            box.configure(state="normal" if usable else "disabled")
        has_results = self.results is not None and self.results.is_dir()
        self.folder_button.configure(state="normal" if has_results else "disabled")
        ready = not running and bool(self.choice.get())
        self.start_button.configure(state="normal" if ready else "disabled")
        self.stop_button.configure(state="normal" if running else "disabled")

    def _stop(self) -> None:
        """Ask SLAM to finish the current frame and to save its results."""
        self.stopped = True
        if self.process is not None:
            self.status.set("Stopping, and saving the results...")
            self.stop_button.configure(state="disabled")
            self._send_stop()

    def _send_stop(self) -> None:
        try:
            self.process.stdin.write("stop\n")
            self.process.stdin.flush()
        except OSError:  # it has just ended by itself
            pass

    def close(self) -> None:
        """End SLAM at once and close the window. The 3D viewer stays open until it is closed."""
        self.stopped = True
        if self.process is not None:
            self.process.terminate()
        self.root.destroy()


def open_folder(folder: Path) -> None:
    """Show a folder in the file manager of the system."""
    if sys.platform == "win32":
        os.startfile(folder)
    else:
        command = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen(
            [command, str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )


def _environment() -> dict[str, str]:
    """Let the viewer be found without an activated environment, and any file name be printed."""
    folder = str(Path(sys.executable).parent)
    path = folder + os.pathsep + os.environ.get("PATH", "")
    return {**os.environ, "PATH": path, "PYTHONIOENCODING": "utf-8"}


def main() -> None:
    """Open the start screen."""
    if tk is None:
        raise SystemExit(NO_TK)
    root = tk.Tk()
    StartScreen(root)
    root.mainloop()


if __name__ == "__main__":
    main()
