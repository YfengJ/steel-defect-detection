"""Theme-aware controls, plots and image canvases shared by the desktop pages."""

import sys
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog

import ttkbootstrap as ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageOps, ImageTk
from ttkbootstrap.style import ThemeDefinition

from ..runtime import open_path

UI_FONTS = (
    "PingFang SC",
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Helvetica Neue",
    "Segoe UI",
    "DejaVu Sans",
)
MONO_FONTS = ("SF Mono", "Menlo", "Cascadia Mono", "Consolas", "JetBrains Mono", "DejaVu Sans Mono", "Courier New")
# matplotlib 中文字体候选（Windows / macOS / Linux）
CJK_FONTS = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Heiti TC",
    "Arial Unicode MS",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]

IMAGE_TYPES = [("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")]
MODEL_TYPES = [("PyTorch 权重", "*.pt"), ("所有文件", "*.*")]
YAML_TYPES = [("数据集配置", "*.yaml *.yml"), ("所有文件", "*.*")]
VIDEO_TYPES = [("视频", "*.mp4 *.avi *.mkv *.mov"), ("所有文件", "*.*")]

THEMES = {
    "dark": {
        "ttk": dict(
            primary="#4f8cff",
            secondary="#2b323c",
            success="#2fb67c",
            info="#3fa7d6",
            warning="#e9a23b",
            danger="#e5534b",
            light="#c5ccd6",
            dark="#0b0e12",
            bg="#161b22",
            fg="#e6edf3",
            selectbg="#2d4a7a",
            selectfg="#ffffff",
            border="#2a313b",
            inputfg="#e6edf3",
            inputbg="#0f1318",
            active="#1f2630",
        ),
        "page": "#0d1117",
        "sidebar": "#0a0d12",
        "surface": "#161b22",
        "raised": "#1c222b",
        "border": "#262d37",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "subtle": "#5c6672",
        "canvas": "#0a0d12",
        "nav_hover": "#141a22",
        "nav_active": "#1a2230",
    },
    "light": {
        "ttk": dict(
            primary="#2563eb",
            secondary="#64748b",
            success="#16a34a",
            info="#0891b2",
            warning="#d97706",
            danger="#dc2626",
            light="#f1f5f9",
            dark="#1e293b",
            bg="#ffffff",
            fg="#0f172a",
            selectbg="#dbe7ff",
            selectfg="#0f172a",
            border="#d5dbe3",
            inputfg="#0f172a",
            inputbg="#ffffff",
            active="#eef2f7",
        ),
        "page": "#f3f5f8",
        "sidebar": "#eaeef3",
        "surface": "#ffffff",
        "raised": "#f6f8fa",
        "border": "#e1e6ed",
        "text": "#0f172a",
        "muted": "#5b6675",
        "subtle": "#94a3b8",
        "canvas": "#eef1f5",
        "nav_hover": "#e1e7ef",
        "nav_active": "#d8e1ee",
    },
}
CHART_COLORS = ["#4f8cff", "#2fb67c", "#e9a23b", "#e5534b", "#a371f7", "#3fa7d6"]


def pick_font_family(candidates):
    families = set(tkfont.families())
    return next((name for name in candidates if name in families), "TkDefaultFont")


class Widgets:
    def _register_themes(self):
        for mode, theme in THEMES.items():
            name = f"steel-{mode}"
            if name not in self.style.theme_names():
                # 第三个位置参数在 ttkbootstrap 1.x 为 themetype，2.x 为 mode
                self.style.register_theme(ThemeDefinition(name, theme["ttk"], mode))

    def _build_fonts(self):
        family = pick_font_family(UI_FONTS)
        mono = pick_font_family(MONO_FONTS)
        base = 13 if sys.platform == "darwin" else 10
        self.fonts = {
            "body": tkfont.Font(family=family, size=base),
            "body_bold": tkfont.Font(family=family, size=base, weight="bold"),
            "small": tkfont.Font(family=family, size=base - 2),
            "small_bold": tkfont.Font(family=family, size=base - 2, weight="bold"),
            "title": tkfont.Font(family=family, size=base + 8, weight="bold"),
            "h2": tkfont.Font(family=family, size=base + 1, weight="bold"),
            "brand": tkfont.Font(family=family, size=base + 3, weight="bold"),
            "metric": tkfont.Font(family=family, size=base + 10, weight="bold"),
            "nav": tkfont.Font(family=family, size=base + 1),
            "nav_icon": tkfont.Font(family=family, size=base + 2),
            "mono": tkfont.Font(family=mono, size=base - 1),
        }
        self.master.option_add("*Font", self.fonts["body"])

    def paint(self, widget, **options):
        """Register palette-driven colors so they follow theme switches."""
        self._painted.append((widget, options))
        self._apply_paint(widget, options)
        return widget

    def _apply_paint(self, widget, options):
        try:
            widget.configure(**{key: self.palette[value] for key, value in options.items()})
        except tk.TclError:
            pass

    def apply_theme(self, mode):
        self.theme_mode = mode
        self.palette = THEMES[mode]
        theme = f"steel-{mode}"
        if self.style.theme_use() != theme:
            self.style.theme_use(theme)
        p = self.palette
        self.style.configure(
            "Treeview",
            rowheight=int(self.fonts["body"].metrics("linespace") * 1.9),
            font=self.fonts["body"],
            background=p["surface"],
            fieldbackground=p["surface"],
            foreground=p["text"],
            borderwidth=0,
        )
        self.style.configure(
            "Treeview.Heading",
            font=self.fonts["small_bold"],
            background=p["raised"],
            foreground=p["muted"],
            relief="flat",
        )
        self.style.map(
            "Treeview", background=[("selected", p["ttk"]["selectbg"])], foreground=[("selected", p["ttk"]["selectfg"])]
        )
        alive = []
        for widget, options in self._painted:
            if widget.winfo_exists():
                self._apply_paint(widget, options)
                alive.append((widget, options))
        self._painted = alive
        self._select_nav(getattr(self, "current_page", "predict"))
        self.theme_button.configure(text="浅色模式" if mode == "dark" else "深色模式")
        for canvas in (self.predict_canvas, self.video_canvas):
            self._render_canvas(canvas)
        self._restyle_charts()

    def toggle_theme(self):
        self.apply_theme("light" if self.theme_mode == "dark" else "dark")

    # ------------------------------------------------------------- components

    def label(self, parent, text="", font="body", color="text", bg="surface", **kwargs):
        widget = tk.Label(parent, text=text, font=self.fonts[font], anchor="w", **kwargs)
        return self.paint(widget, fg=color, bg=bg)

    def frame(self, parent, bg="surface", **kwargs):
        return self.paint(tk.Frame(parent, **kwargs), bg=bg)

    def card(self, parent, title=None, subtitle=None, padding=16):
        outer = tk.Frame(parent, highlightthickness=1, bd=0)
        self.paint(outer, bg="surface", highlightbackground="border", highlightcolor="border")
        body = self.frame(outer)
        body.pack(fill="both", expand=True, padx=padding, pady=padding)
        if title:
            header = self.frame(body)
            header.pack(fill="x", pady=(0, 12))
            self.label(header, title, font="h2").pack(side="left")
            if subtitle:
                self.label(header, subtitle, font="small", color="muted").pack(side="right")
            body.header = header
        return outer, body

    def field(self, parent, text, variable, kind="file", filetypes=None, on_pick=None):
        """Label above an entry with a browse button."""
        self.label(parent, text, font="small", color="muted").pack(fill="x", pady=(0, 4))
        row = self.frame(parent)
        row.pack(fill="x", pady=(0, 12))
        ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True)

        def browse():
            if kind == "dir":
                path = filedialog.askdirectory(parent=self.master)
            else:
                path = filedialog.askopenfilename(parent=self.master, filetypes=filetypes or [])
            if path:
                variable.set(path)
                if on_pick:
                    on_pick(path)

        ttk.Button(row, text="浏览", command=browse, bootstyle="secondary", padding=(10, 4)).pack(
            side="left", padx=(8, 0)
        )
        return row

    def model_field(self, parent, variable):
        def share(path):
            for other in self._model_vars:
                if not other.get():
                    other.set(path)

        return self.field(parent, "模型权重 (.pt)", variable, filetypes=MODEL_TYPES, on_pick=share)

    def choice(self, parent, text, variable, values, width=10):
        box = self.frame(parent)
        self.label(box, text, font="small", color="muted").pack(fill="x", pady=(0, 4))
        # 用 Menubutton 代替 Combobox：Tk 9 在 macOS 上把下拉框弹出层改成原生菜单，
        # ttkbootstrap 1.x 切换主题时重设该弹出层会直接报错
        button = ttk.Menubutton(box, textvariable=variable, bootstyle="secondary", width=width, padding=(10, 6))
        menu = tk.Menu(button, tearoff=False)
        for value in values:
            menu.add_radiobutton(label=value, value=value, variable=variable)
        button.configure(menu=menu)
        button.pack(fill="x")
        return box

    def number(self, parent, text, variable, low, high, step=1, width=8):
        box = self.frame(parent)
        self.label(box, text, font="small", color="muted").pack(fill="x", pady=(0, 4))
        ttk.Spinbox(box, from_=low, to=high, increment=step, textvariable=variable, width=width).pack(fill="x")
        return box

    def conf_slider(self, parent, variable):
        header = self.frame(parent)
        header.pack(fill="x", pady=(0, 4))
        self.label(header, "置信度阈值", font="small", color="muted").pack(side="left")
        value = self.label(header, f"{variable.get():.2f}", font="small_bold", color="text")
        value.pack(side="right")

        def changed(raw):
            snapped = round(float(raw) / 0.05) * 0.05
            variable.set(round(min(max(snapped, 0.05), 0.95), 2))
            value.configure(text=f"{variable.get():.2f}")

        ttk.Scale(parent, from_=0.05, to=0.95, value=variable.get(), command=changed, bootstyle="primary").pack(
            fill="x", pady=(0, 12)
        )

    def two_columns(self, parent, left, right):
        row = self.frame(parent)
        row.pack(fill="x", pady=(0, 12))
        row.columnconfigure((0, 1), weight=1, uniform="pair")
        left(row).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        right(row).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        return row

    def device_choice(self, parent, variable):
        return lambda row: self.choice(row, "推理设备", variable, self.device_choices)

    def stat_tile(self, parent, caption, value="—"):
        outer = tk.Frame(parent, highlightthickness=1, bd=0)
        self.paint(outer, bg="raised", highlightbackground="border", highlightcolor="border")
        inner = self.frame(outer, bg="raised")
        inner.pack(fill="both", expand=True, padx=14, pady=10)
        self.label(inner, caption, font="small", color="muted", bg="raised").pack(fill="x")
        value_label = self.label(inner, value, font="metric", bg="raised")
        value_label.pack(fill="x")
        return outer, value_label

    def tile_row(self, parent, captions):
        row = self.frame(parent, bg="page")
        values = []
        for index, caption in enumerate(captions):
            row.columnconfigure(index, weight=1, uniform="tiles")
            tile, value = self.stat_tile(row, caption)
            tile.grid(row=0, column=index, sticky="nsew", padx=(0 if index == 0 else 6, 0))
            values.append(value)
        return row, values

    def table(self, parent, columns, height=8):
        """columns: (key, heading, width, anchor)"""
        box = self.frame(parent)
        tree = ttk.Treeview(box, columns=[c[0] for c in columns], show="headings", height=height)
        for index, (key, heading, width, anchor) in enumerate(columns):
            tree.heading(key, text=heading, anchor=anchor)
            tree.column(key, width=width, minwidth=width, anchor=anchor, stretch=index == 0)
        scroll = ttk.Scrollbar(box, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return box, tree

    def image_canvas(self, parent, placeholder):
        canvas = tk.Canvas(parent, highlightthickness=0, bd=0)
        self.paint(canvas, bg="canvas")
        canvas.placeholder = placeholder
        self._canvas_sources[canvas] = None
        canvas.bind("<Configure>", lambda _e: self._render_canvas(canvas))
        return canvas

    def chart(self, parent, height=2.6):
        figure = Figure(figsize=(4, height), dpi=100)
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return figure, canvas

    def settings_column(self, body):
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        left = self.frame(body, bg="page", width=340)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 16))
        left.pack_propagate(False)
        return left

    def _open_output(self, path):
        if path is None:
            return
        try:
            open_path(path)
        except OSError as exc:
            self.log(f"无法打开 {path}: {exc}", "WARNING")

    def _style_axes(self, figure, ax):
        p = self.palette
        figure.set_facecolor(p["surface"])
        ax.set_facecolor(p["surface"])
        ax.tick_params(colors=p["muted"], labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(p["border"])
        ax.grid(True, axis="x" if ax.get_label() == "barh" else "y", color=p["border"], linewidth=0.6)
        ax.set_axisbelow(True)

    def _empty_chart(self, figure, canvas, text):
        figure.clear()
        figure.set_facecolor(self.palette["surface"])
        figure.text(0.5, 0.5, text, ha="center", va="center", color=self.palette["subtle"], fontsize=9)
        canvas.draw_idle()

    # ------------------------------------------------------------ image canvas

    def show_image_on_canvas(self, img_path_or_pil, canvas, resample=Image.Resampling.LANCZOS):
        try:
            if isinstance(img_path_or_pil, (str, Path)):
                # 读取后立即关闭文件句柄，避免结果文件被长期占用
                with Image.open(img_path_or_pil) as opened:
                    pil_img = ImageOps.exif_transpose(opened)
                    pil_img.load()
            else:
                pil_img = img_path_or_pil
            self._canvas_sources[canvas] = (pil_img, resample)
            self._render_canvas(canvas)
        except Exception as e:
            self.log(f"显示图片错误: {e}", "ERROR")

    def _render_canvas(self, canvas):
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 10 or height < 10:
            return
        canvas.delete("all")
        source = self._canvas_sources.get(canvas)
        if source is None:
            canvas.create_text(
                width // 2, height // 2, text=canvas.placeholder, font=self.fonts["body"], fill=self.palette["subtle"]
            )
            return
        pil_img, resample = source
        ratio = min(width / pil_img.width, height / pil_img.height)
        size = (max(1, int(pil_img.width * ratio)), max(1, int(pil_img.height * ratio)))
        tk_img = ImageTk.PhotoImage(pil_img.resize(size, resample))
        canvas.create_image(width // 2, height // 2, anchor="center", image=tk_img)
        canvas.image = tk_img
