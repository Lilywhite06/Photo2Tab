from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import ctypes
import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageGrab, ImageOps, ImageTk

from engraved_effects import Technique, find_engraved_techniques
from recognizer import Box, Recognition, recognize
from samples import sample_image
from score import TAPPING_MARK, TimedBar, append_measures, measure_count, parse_preview
from techniques import find_tapping


APP_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
BACKGROUND = "#f4f6fa"
TEXT = "#152943"
SUBTLE = "#53657b"
WARNING = "#9e441d"
SUCCESS = "#1c624d"
SOURCE_DURATIONS = "优先识别谱面"
DRAFT_DURATIONS = {"自动草稿": None, "四分音符": 4, "八分音符": 8, "十六分音符": 16, "三十二分音符": 32}


@dataclass
class Capture:
    image: Image.Image
    source: str
    automatic: bool = False


def clipboard_sequence() -> int:
    return ctypes.windll.user32.GetClipboardSequenceNumber() if os.name == "nt" else 0


class Photo2Tab:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.target = tk.StringVar(value=str(APP_DIR / "demo.gp5"))
        self.total = tk.StringVar()
        self.recording = tk.BooleanVar()
        self.duration = tk.StringVar(value=SOURCE_DURATIONS)
        self.detect_techniques = tk.BooleanVar(value=False)
        self.queue = deque[Capture]()
        self.note_tags: dict[Box, str] = {}
        self.tapping_marks: dict[tuple[int, int], Box] = {}
        self.note_effects: list[Technique] = []
        self.current: Capture | None = None
        self.result: Recognition | None = None
        self.display_image: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.last_clipboard = clipboard_sequence()
        self._build_window()
        try:
            self._update_total()
        except (ValueError, OSError) as error:
            self._status(str(error), WARNING)
        self.root.after(350, self._watch_clipboard)

    def _build_window(self) -> None:
        self.root.title("Photo2Tab")
        self.root.geometry("1060x760")
        self.root.minsize(760, 600)
        self.root.configure(bg=BACKGROUND)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BACKGROUND)
        style.configure("TLabel", background=BACKGROUND, foreground=TEXT, font=("Microsoft YaHei UI", 10))
        style.configure("TCheckbutton", background=BACKGROUND, foreground=TEXT, font=("Microsoft YaHei UI", 10))
        style.configure("TButton", padding=(10, 5), font=("Microsoft YaHei UI", 10))
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 24, "bold"))
        style.configure("Help.TLabel", foreground=SUBTLE)
        style.configure("Append.TButton", background="#155d9c", foreground="white", padding=(18, 8))
        style.map("Append.TButton", background=[("disabled", "#e2e8f0"), ("active", "#0c477d")],
                  foreground=[("disabled", SUBTLE), ("active", "white")])

        panel = ttk.Frame(self.root, padding=(22, 16))
        panel.pack(fill="both", expand=True)
        header = ttk.Frame(panel)
        header.pack(fill="x")
        ttk.Label(header, text="Photo2Tab", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.total).pack(side="right")

        target = ttk.Frame(panel)
        target.pack(fill="x", pady=(10, 12))
        ttk.Label(target, text="目标谱").pack(side="left", padx=(0, 9))
        ttk.Entry(target, textvariable=self.target, state="readonly").pack(side="left", fill="x", expand=True)
        self.choose_target = ttk.Button(target, text="选择 .gp5", command=self._choose_target)
        self.choose_target.pack(side="left", padx=(8, 4))
        ttk.Button(target, text="打开文件夹", command=self._open_folder).pack(side="left")

        tools = ttk.Frame(panel)
        tools.pack(fill="x")
        ttk.Button(tools, text="粘贴截图", command=self.paste).pack(side="left")
        ttk.Button(tools, text="打开图片", command=self._open_image).pack(side="left", padx=5)
        for index in (1, 2):
            ttk.Button(tools, text=f"样例 {index}", command=lambda number=index: self.load_sample(number)).pack(side="left", padx=(0, 5))
        ttk.Checkbutton(tools, text="连续截图自动追加", variable=self.recording, command=self._toggle_recording).pack(side="right")

        self.canvas = tk.Canvas(panel, bg="white", highlightbackground="#d8e0eb", highlightthickness=1, height=220)
        self.canvas.pack(fill="both", expand=True, pady=(10, 9))
        self.canvas.bind("<Configure>", lambda _event: self._draw_preview())

        settings = ttk.Frame(panel)
        settings.pack(fill="x")
        ttk.Label(settings, text="每行一个小节。删掉一行可跳过该小节。", style="Help.TLabel").pack(side="left")
        duration_modes = (SOURCE_DURATIONS, *DRAFT_DURATIONS)
        ttk.Combobox(settings, textvariable=self.duration, values=duration_modes, state="readonly", width=14).pack(side="right")
        ttk.Label(settings, text="时值", style="Help.TLabel").pack(side="right", padx=(0, 7))
        ttk.Checkbutton(settings, text="导入时识别演奏技法", variable=self.detect_techniques).pack(side="right", padx=(0, 12))

        editor_frame = ttk.Frame(panel)
        editor_frame.pack(fill="x", pady=(5, 5))
        scrollbar = ttk.Scrollbar(editor_frame, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        self.editor = tk.Text(editor_frame, height=7, wrap="word", undo=True, padx=10, pady=7, relief="flat",
                              bg="white", fg=TEXT, insertbackground=TEXT, font=("Consolas", 12), state="disabled",
                              yscrollcommand=scrollbar.set)
        self.editor.pack(side="left", fill="x", expand=True)
        scrollbar.configure(command=self.editor.yview)
        self.editor.tag_configure("uncertain", foreground=WARNING, background="#fff0db")
        self.editor.tag_configure("technique", foreground=SUCCESS)
        ttk.Label(panel, text="/8. 附点八分 · /8t3 八分三连音 · /8t3b 带括号 · -/4 四分休止。", style="Help.TLabel").pack(anchor="w")

        footer = ttk.Frame(panel)
        footer.pack(fill="x", pady=(12, 0))
        self.append_button = ttk.Button(footer, text="追加到谱尾", style="Append.TButton", command=self._append, state="disabled")
        self.append_button.pack(side="right")
        self.skip_button = ttk.Button(footer, text="跳过本批", command=self._skip_capture, state="disabled")
        self.skip_button.pack(side="right", padx=8)
        self.pending = ttk.Label(footer, style="Help.TLabel")
        self.pending.pack(side="right", padx=5)
        self.status = ttk.Label(footer, style="Help.TLabel", wraplength=500, justify="left")
        self.status.pack(side="left", fill="x", expand=True)
        footer.bind("<Configure>", lambda event: self.status.configure(wraplength=max(190, event.width - 320)))
        self._status("可以先试样例 1，或按 Win + Shift + S 后粘贴截图。")

    def _status(self, message: str, color: str = SUBTLE) -> None:
        self.status.configure(text=message, foreground=color)

    def _update_total(self) -> None:
        self.total.set(f"共 {measure_count(self.target.get())} 小节")

    def _choose_target(self) -> None:
        current = Path(self.target.get())
        chosen = filedialog.asksaveasfilename(parent=self.root, title="选择要续写的 GP5 谱",
                                             initialdir=str(current.parent), initialfile=current.name,
                                             defaultextension=".gp5", filetypes=(("Guitar Pro 5", "*.gp5"),),
                                             confirmoverwrite=False)
        if not chosen:
            return
        try:
            total = measure_count(chosen)
        except (ValueError, OSError) as error:
            self._status(str(error), WARNING)
            return
        self.target.set(str(Path(chosen).resolve()))
        self.total.set(f"共 {total} 小节")
        self._status("已选择目标谱，后续小节会追加到它的末尾。")

    def _open_folder(self) -> None:
        try:
            os.startfile(str(Path(self.target.get()).parent))
        except OSError as error:
            self._status(f"无法打开文件夹。{error}", WARNING)

    def _open_image(self) -> None:
        selected = filedialog.askopenfilename(parent=self.root, title="打开 TAB 截图",
                                              filetypes=(("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")))
        if not selected:
            return
        try:
            with Image.open(selected) as image:
                self._enqueue(Capture(ImageOps.exif_transpose(image), Path(selected).name))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self._status(f"无法读取这张图片。{error}", WARNING)

    def load_sample(self, index: int) -> None:
        self._enqueue(Capture(sample_image(index), f"样例 {index}"))

    def paste(self) -> None:
        try:
            image = ImageGrab.grabclipboard()
            self.last_clipboard = clipboard_sequence()
            if not isinstance(image, Image.Image):
                self._status("剪贴板没有截图。按 Win + Shift + S 框选谱面后再试。", WARNING)
                return
            self._enqueue(Capture(image.convert("RGB"), "剪贴板截图"))
        except (OSError, ValueError) as error:
            self._status(f"暂时无法读取剪贴板。{error}", WARNING)

    def _toggle_recording(self) -> None:
        self.last_clipboard = clipboard_sequence()
        self._update_controls()
        if self.recording.get():
            self._status("录谱中。按 Win + Shift + S，每次框选几个完整小节。")
        else:
            self._status("已停止接收新截图。")

    def _watch_clipboard(self) -> None:
        try:
            sequence = clipboard_sequence()
            if self.recording.get() and sequence != self.last_clipboard:
                try:
                    image = ImageGrab.grabclipboard()
                except (OSError, ValueError):
                    return  # The snipping tool may still own the clipboard. Try on the next tick.
                self.last_clipboard = sequence
                if isinstance(image, Image.Image):
                    self._enqueue(Capture(image.convert("RGB"), "剪贴板截图", automatic=True))
        finally:
            self.root.after(350, self._watch_clipboard)

    def _enqueue(self, capture: Capture) -> None:
        self.queue.append(capture)
        self._show_next_capture()
        self._update_controls()

    def _update_controls(self) -> None:
        self.choose_target.configure(state="disabled" if self.recording.get() or self.queue else "normal")
        self.pending.configure(text=f"等候 {len(self.queue)} 批" if self.queue else "")
        self.skip_button.configure(state="normal" if self.current else "disabled")
        self.append_button.configure(state="normal" if self.current and self.result and self.result.measures else "disabled")

    def _show_next_capture(self) -> None:
        if self.current is not None or not self.queue:
            return
        capture = self.queue.popleft()
        self.current = capture
        self.display_image = capture.image
        self.result = None
        self.note_tags.clear()
        self.tapping_marks.clear()
        self.note_effects.clear()
        self.editor.configure(state="normal")
        self.editor.delete("1.0", "end")
        detect_techniques = self.detect_techniques.get()
        try:
            self.result = recognize(capture.image, detect_slides=detect_techniques)
        except ValueError as error:
            self._status(str(error), WARNING)
            self.editor.configure(state="disabled")
            self._draw_preview()
            self._update_controls()
            return
        warnings = self.result.warnings
        if detect_techniques:
            try:
                self.tapping_marks = find_tapping(capture.image, self.result.measures)
                for effect in find_engraved_techniques(capture.image, self.result.measures):
                    if effect.code == "T":
                        self.tapping_marks[effect.column] = effect.box
                    else:
                        self.note_effects.append(effect)
            except (ValueError, OSError):
                warnings = [*warnings, "暂时无法读取部分演奏技法，可核对原谱后追加。"]
        self._write_preview(self.result)
        self._draw_preview()
        self._update_controls()
        if warnings:
            self._status(" ".join(warnings), WARNING)
        elif self.note_tags:
            self._status("请核对橙色标记，把问号替换为原谱的品位数字或 x。", WARNING)
        elif capture.automatic and self.recording.get():
            self._append(automatic=True)
        else:
            timing = "已读取谱面时值" if any(bar.durations is not None for bar in self.result.measures) else "可以用草稿时值追加"
            self._status(f"{capture.source} · 识别出 {len(self.result.measures)} 小节，{timing}。")

    def _write_preview(self, result: Recognition) -> None:
        marks = {}
        for effect in self.note_effects:
            marks.setdefault((*effect.column, effect.string), set()).add(effect.code)
        for measure_number, measure in enumerate(result.measures):
            if measure_number:
                self.editor.insert("end", "\n")
            if not measure.columns and not measure.rests:
                self.editor.insert("end", "-")
                continue
            rhythm = measure.rhythm_marks
            triplets = {i: ("t3b" if group.bracket else "t3")
                        for group in rhythm.triplets for i in range(group.first, group.last + 1)} if rhythm else {}
            rests = {}
            for i, (before, duration, _) in enumerate(measure.rests):
                rests.setdefault(before, []).append((i, duration))
            beat_index = 0
            for column_number in range(len(measure.columns) + 1):
                for rest_index, duration in rests.get(column_number, ()):
                    self.editor.insert("end", " -" if beat_index else "-")
                    self._write_duration(duration, bool(rhythm and rest_index in rhythm.dotted_rests), triplets.get(beat_index, ""))
                    beat_index += 1
                if column_number == len(measure.columns):
                    break
                if beat_index:
                    self.editor.insert("end", " ")
                for note_number, note in enumerate(measure.columns[column_number]):
                    if note_number:
                        self.editor.insert("end", "+")
                    self.editor.insert("end", f"{note.string}:")
                    value = str(note.fret) if note.fret is not None else "?"
                    tags = ()
                    if not note.confident or note.fret is None:
                        tag = f"note-{len(self.note_tags)}"
                        self.note_tags[note.box] = tag
                        tags = ("uncertain", tag)
                    self.editor.insert("end", value, tags)
                    note_marks = marks.get((measure_number, column_number, note.string), ())
                    for code in sorted(note_marks):
                        self.editor.insert("end", f"[{code}]", ("technique",))
                if measure.durations is not None:
                    dotted = bool(rhythm and column_number in rhythm.dotted_notes)
                    self._write_duration(measure.durations[column_number], dotted, triplets.get(beat_index, ""))
                if (measure_number, column_number) in self.tapping_marks:
                    self.editor.insert("end", TAPPING_MARK, ("technique",))
                beat_index += 1
        self.editor.edit_reset()

    def _write_duration(self, duration: int | None, dotted: bool, triplet: str) -> None:
        value = duration if duration is not None else "?"
        dot = "." if dotted else ""
        self.editor.insert("end", f"/{value}{dot}{triplet}", ("uncertain",) if duration is None else ())

    def _focus_note(self, tag: str) -> None:
        if self.current is None:
            return
        ranges = self.editor.tag_ranges(tag)
        if not ranges:
            return
        start, end = ranges[:2]
        self.editor.tag_remove("sel", "1.0", "end")
        self.editor.tag_add("sel", start, end)
        self.editor.mark_set("insert", end)
        self.editor.see(start)
        self.editor.focus_set()

    def _draw_preview(self) -> None:
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.display_image is None:
            self.canvas.create_text(width / 2, height / 2, text="粘贴截图、打开图片或载入样例",
                                    fill=SUBTLE, font=("Microsoft YaHei UI", 12))
            return
        image = self.display_image
        scale = min((width - 20) / image.width, (height - 20) / image.height, 2.0)
        if scale <= 0:
            return
        resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized, master=self.root)
        left, top = (width - resized.width) / 2, (height - resized.height) / 2
        self.canvas.create_image(left, top, anchor="nw", image=self.photo)
        if self.result is None:
            return
        for number, measure in enumerate(self.result.measures, start=1):
            x0, y0, x1, y1 = measure.box
            self.canvas.create_rectangle(left + x0 * scale, top + y0 * scale, left + x1 * scale, top + y1 * scale,
                                         outline="#92abc4", dash=(3, 3))
            self.canvas.create_text(left + x0 * scale + 4, top + y0 * scale, anchor="sw", text=str(number), fill=TEXT)
            for column in measure.columns:
                for note in column:
                    tag = self.note_tags.get(note.box)
                    if tag is not None:
                        x0, y0, x1, y1 = note.box
                        outlined = self.canvas.create_rectangle(
                            left + x0 * scale, top + y0 * scale, left + x1 * scale, top + y1 * scale,
                            outline="#dc752c", width=2, fill="#f9a855", stipple="gray12",
                        )
                        self.canvas.tag_bind(outlined, "<Button-1>", lambda _event, name=tag: self._focus_note(name))
        technique_boxes = set(self.tapping_marks.values()) | {effect.box for effect in self.note_effects}
        for x0, y0, x1, y1 in technique_boxes:
            self.canvas.create_rectangle(
                left + x0 * scale, top + y0 * scale, left + x1 * scale, top + y1 * scale,
                outline=SUCCESS, width=2,
            )

    def _append(self, *, automatic: bool = False) -> None:
        if self.current is None or self.result is None:
            return
        try:
            mode = self.duration.get()
            bars = parse_preview(self.editor.get("1.0", "end-1c"), draft=mode != SOURCE_DURATIONS)
            added = append_measures(self.target.get(), bars, DRAFT_DURATIONS.get(mode), check_overlap=automatic)
        except (ValueError, OSError) as error:
            self._status(str(error), WARNING)
            return
        self.total.set(f"共 {added.last} 小节")
        timing = any(bar and (not isinstance(bar, TimedBar) or bar.durations is None) for bar in bars)
        effect_count = sum(len(bar.tapped_columns) + len(bar.note_marks) for bar in bars if isinstance(bar, TimedBar))
        status = f"已追加第 {added.first}–{added.last} 小节。"
        if timing:
            status += "部分音组使用了草稿时值。"
        if effect_count:
            status += f"写入 {effect_count} 处技法。"
        self._status(status, SUCCESS)
        self._finish_capture()

    def _skip_capture(self) -> None:
        self._status("已跳过本批截图。")
        self._finish_capture()

    def _finish_capture(self) -> None:
        self.current = None
        self.editor.configure(state="disabled")
        self._update_controls()
        self.root.after_idle(self._show_next_capture)


def main() -> None:
    root = tk.Tk()
    Photo2Tab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
