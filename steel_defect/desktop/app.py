"""Desktop window lifecycle, navigation, status and event processing."""

import queue
import tkinter as tk
from datetime import datetime
from tkinter import messagebox

import matplotlib
import ttkbootstrap as ttk

from ..runtime import DEVICE_AUTO, detect_devices, is_windows, window_geometry
from .inspection import InspectionPages
from .processes import ROOT
from .tasks import TaskController
from .training import TrainingPages
from .widgets import CJK_FONTS, THEMES, Widgets

APP_NAME = "钢材表面缺陷检测"
APP_VERSION = "0.2.1"
# 日志控件最多保留的行数，防止长时间训练时内存与渲染开销持续增长
MAX_LOG_LINES = 2000

PAGES = (
    ("predict", "单图检测", "加载一张钢材表面图片，查看缺陷位置与置信度"),
    ("batch", "批量检测", "对整个文件夹运行检测，并生成缺陷统计报告"),
    ("video", "视频检测", "对视频文件或摄像头画面进行实时推理"),
    ("train", "模型训练", "在本地数据集上训练 YOLOv8，并实时查看训练曲线"),
    ("val", "模型验证", "评估权重在验证集上的精度、召回率与 mAP"),
)


class YOLOv8_GUI(InspectionPages, TrainingPages, Widgets):
    def __init__(self, master):
        self.master = master
        self.master.title(f"{APP_NAME} · YOLOv8")
        self._fit_window()

        self.style = master.style if hasattr(master, "style") else ttk.Style()
        self.theme_mode = "dark"
        self.palette = THEMES[self.theme_mode]
        self._painted = []
        self._register_themes()
        self._build_fonts()

        self.setup_variables()
        self.log_queue = queue.Queue()
        self.tasks = TaskController(self)
        self.create_ui()
        self.apply_theme(self.theme_mode)
        self.process_log_queue()

        self.master.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------ setup

    def _fit_window(self):
        """按屏幕和 DPI 缩放决定窗口尺寸，避免 1366x768 等小屏幕上窗口超出屏幕。"""
        scale = self.master.winfo_fpixels("1i") / 96 if is_windows() else 1.0
        width, height, min_w, min_h = window_geometry(
            self.master.winfo_screenwidth(), self.master.winfo_screenheight(), scale
        )
        x = max((self.master.winfo_screenwidth() - width) // 2, 0)
        y = max((self.master.winfo_screenheight() - height) // 3, 0)
        self.master.geometry(f"{width}x{height}+{x}+{y}")
        self.master.minsize(min_w, min_h)

    def setup_variables(self):
        """初始化所有界面变量与运行状态"""
        self.device_choices, self.device_label = detect_devices()

        self.train_model = ttk.StringVar()
        self.train_data = ttk.StringVar(value=str(ROOT / "dataset.yaml") if (ROOT / "dataset.yaml").is_file() else "")
        self.train_epochs = ttk.StringVar(value="50")
        self.train_batch = ttk.StringVar(value="16")
        self.train_imgsz = ttk.StringVar(value="640")
        self.train_workers = ttk.StringVar(value="2")
        self.train_device = ttk.StringVar(value=DEVICE_AUTO)

        self.val_model = ttk.StringVar()
        self.val_data = ttk.StringVar(value=self.train_data.get())
        self.val_split = ttk.StringVar(value="val")
        self.val_device = ttk.StringVar(value=DEVICE_AUTO)

        self.predict_model = ttk.StringVar()
        self.predict_source = ttk.StringVar()
        self.predict_conf = ttk.DoubleVar(value=0.25)
        self.predict_device = ttk.StringVar(value=DEVICE_AUTO)

        self.batch_model = ttk.StringVar()
        self.batch_data = ttk.StringVar()
        self.batch_conf = ttk.DoubleVar(value=0.25)
        self.batch_device = ttk.StringVar(value=DEVICE_AUTO)

        self.video_model = ttk.StringVar()
        self.video_source = ttk.StringVar()
        self.video_camera = ttk.StringVar(value="0")
        self.video_conf = ttk.DoubleVar(value=0.25)
        self.video_device = ttk.StringVar(value=DEVICE_AUTO)

        # 选择任一模型后，自动填充其余为空的模型输入，减少重复操作
        self._model_vars = (self.predict_model, self.batch_model, self.video_model, self.val_model)

        self._poll_job = None
        self._canvas_sources = {}
        self._train_run_dir = None
        self._train_epochs_total = 0
        self._train_started_at = None
        self._last_batch = None
        self._last_metrics = None
        self._toast_job = None

        matplotlib.rcParams["font.sans-serif"] = CJK_FONTS
        matplotlib.rcParams["axes.unicode_minus"] = False

    # -------------------------------------------------------------- main layout

    def create_ui(self):
        """主界面：左侧导航 + 右侧页面 + 可折叠日志 + 状态栏"""
        root = self.frame(self.master, bg="page")
        root.pack(fill="both", expand=True)

        self._build_sidebar(root)

        main = self.frame(root, bg="page")
        main.pack(side="left", fill="both", expand=True)
        self.main_area = main

        self._build_statusbar(main)
        self.setup_log_area(main)

        self.page_host = self.frame(main, bg="page")
        self.page_host.pack(fill="both", expand=True, padx=24, pady=(20, 12))
        self.page_host.rowconfigure(0, weight=1)
        self.page_host.columnconfigure(0, weight=1)

        self.pages = {}
        builders = {
            "predict": self.setup_predict_tab,
            "batch": self.setup_batch_tab,
            "video": self.setup_video_tab,
            "train": self.setup_train_tab,
            "val": self.setup_val_tab,
        }
        for key, title, subtitle in PAGES:
            page = self.frame(self.page_host, bg="page")
            page.grid(row=0, column=0, sticky="nsew")
            header = self.frame(page, bg="page")
            header.pack(fill="x", pady=(0, 16))
            self.label(header, title, font="title", bg="page").pack(fill="x")
            self.label(header, subtitle, font="body", color="muted", bg="page").pack(fill="x", pady=(2, 0))
            body = self.frame(page, bg="page")
            body.pack(fill="both", expand=True)
            builders[key](body)
            self.pages[key] = page

        self._build_toast(main)
        self.show_page("predict")

    def _build_sidebar(self, parent):
        side = self.frame(parent, bg="sidebar", width=232)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        brand = self.frame(side, bg="sidebar")
        brand.pack(fill="x", padx=20, pady=(24, 28))
        mark = tk.Canvas(brand, width=34, height=34, highlightthickness=0, bd=0)
        self.paint(mark, bg="sidebar")
        mark.create_rectangle(2, 2, 32, 32, fill=THEMES["dark"]["ttk"]["primary"], outline="")
        mark.create_rectangle(9, 9, 25, 25, outline="#ffffff", width=2)
        mark.create_line(9, 17, 25, 17, fill="#ffffff", width=2)
        mark.pack(side="left", padx=(0, 12))
        names = self.frame(brand, bg="sidebar")
        names.pack(side="left", fill="x")
        self.label(names, APP_NAME, font="brand", bg="sidebar").pack(fill="x")
        self.label(names, f"YOLOv8 · v{APP_VERSION}", font="small", color="muted", bg="sidebar").pack(fill="x")

        self.label(side, "工作台", font="small_bold", color="subtle", bg="sidebar").pack(fill="x", padx=22, pady=(0, 6))
        icons = {"predict": "◧", "batch": "▦", "video": "▶", "train": "◆", "val": "✓"}
        self.nav_items = {}
        for key, title, _subtitle in PAGES:
            item = tk.Frame(side, cursor="hand2")
            item.pack(fill="x", padx=10, pady=1)
            bar = tk.Frame(item, width=3)
            bar.pack(side="left", fill="y")
            icon = tk.Label(item, text=icons[key], font=self.fonts["nav_icon"], width=2)
            icon.pack(side="left", padx=(12, 6), pady=9)
            text = tk.Label(item, text=title, font=self.fonts["nav"], anchor="w")
            text.pack(side="left", fill="x", expand=True)
            for widget in (item, icon, text):
                widget.bind("<Button-1>", lambda _e, k=key: self.show_page(k))
                widget.bind("<Enter>", lambda _e, k=key: self._hover_nav(k, True))
                widget.bind("<Leave>", lambda _e, k=key: self._hover_nav(k, False))
            self.nav_items[key] = (item, bar, icon, text)

        footer = self.frame(side, bg="sidebar")
        footer.pack(side="bottom", fill="x", padx=20, pady=20)
        self.label(footer, "计算设备", font="small_bold", color="subtle", bg="sidebar").pack(fill="x")
        device_row = self.frame(footer, bg="sidebar")
        device_row.pack(fill="x", pady=(4, 14))
        dot = tk.Canvas(device_row, width=10, height=10, highlightthickness=0, bd=0)
        self.paint(dot, bg="sidebar")
        accelerated = self.device_label != "CPU"
        dot.create_oval(1, 1, 9, 9, fill="#2fb67c" if accelerated else "#e9a23b", outline="")
        dot.pack(side="left", padx=(0, 8))
        self.label(device_row, self.device_label, font="small", bg="sidebar").pack(side="left", fill="x")
        self.theme_button = ttk.Button(
            footer, text="浅色模式", command=self.toggle_theme, bootstyle="secondary", padding=(10, 6)
        )
        self.theme_button.pack(fill="x")

    def _hover_nav(self, key, inside):
        if key == getattr(self, "current_page", None):
            return
        color = self.palette["nav_hover"] if inside else self.palette["sidebar"]
        item, bar, icon, text = self.nav_items[key]
        for widget in (item, bar, icon, text):
            widget.configure(bg=color)

    def _select_nav(self, active):
        p = self.palette
        for key, (item, bar, icon, text) in self.nav_items.items():
            selected = key == active
            bg = p["nav_active"] if selected else p["sidebar"]
            for widget in (item, icon, text):
                widget.configure(bg=bg)
            bar.configure(bg=p["ttk"]["primary"] if selected else bg)
            icon.configure(fg=p["ttk"]["primary"] if selected else p["muted"])
            text.configure(
                fg=p["text"] if selected else p["muted"],
                font=self.fonts["body_bold"] if selected else self.fonts["nav"],
            )

    def show_page(self, key):
        self.current_page = key
        self.pages[key].tkraise()
        self._select_nav(key)

    def _build_statusbar(self, parent):
        bar = self.frame(parent, bg="sidebar")
        bar.pack(side="bottom", fill="x")
        inner = self.frame(bar, bg="sidebar")
        inner.pack(fill="x", padx=24, pady=8)
        self.status_dot = tk.Canvas(inner, width=10, height=10, highlightthickness=0, bd=0)
        self.paint(self.status_dot, bg="sidebar")
        self.status_dot.pack(side="left", padx=(0, 8))
        self.status_label = self.label(inner, "就绪", font="small", bg="sidebar")
        self.status_label.pack(side="left")
        self.log_toggle = ttk.Button(
            inner, text="显示日志", command=self.toggle_log, bootstyle="primary-link", padding=(6, 0)
        )
        self.log_toggle.pack(side="right")
        self.label(inner, "Ultralytics YOLOv8 · NEU-DET", font="small", color="subtle", bg="sidebar").pack(
            side="right", padx=12
        )
        self.update_status("就绪 · 先选择模型权重和输入", "secondary")

    def update_status(self, text, style="secondary"):
        """更新底部状态栏；style 取 secondary/primary/success/warning/danger/info"""
        colors = self.palette["ttk"]
        color = colors.get(style, self.palette["muted"]) if style != "secondary" else self.palette["muted"]
        self.status_label.configure(text=text)
        self.status_dot.delete("all")
        self.status_dot.create_oval(1, 1, 9, 9, fill=color, outline="")

    def _build_toast(self, parent):
        self.toast = tk.Frame(parent, highlightthickness=1, bd=0)
        self.paint(self.toast, bg="raised", highlightbackground="border", highlightcolor="border")
        self.toast_accent = tk.Frame(self.toast, width=4)
        self.toast_accent.pack(side="left", fill="y")
        body = self.frame(self.toast, bg="raised")
        body.pack(side="left", fill="both", padx=14, pady=10)
        self.toast_title = self.label(body, "", font="body_bold", bg="raised")
        self.toast_title.pack(fill="x")
        self.toast_message = self.label(body, "", font="small", color="muted", bg="raised")
        self.toast_message.pack(fill="x")

    def show_toast(self, title, message, bootstyle="success"):
        """应用内通知，3 秒后自动消失（不依赖 ttkbootstrap 的 Toast 窗口实现）"""
        self.toast_accent.configure(bg=self.palette["ttk"].get(bootstyle, self.palette["ttk"]["primary"]))
        self.toast_title.configure(text=title)
        self.toast_message.configure(text=message)
        self.toast.place(relx=1.0, x=-24, y=20, anchor="ne")
        self.toast.lift()
        if self._toast_job:
            self.master.after_cancel(self._toast_job)
        self._toast_job = self.master.after(3000, self.toast.place_forget)

    # --------------------------------------------------------------- log area

    def setup_log_area(self, parent):
        """底部可折叠日志控制台"""
        self.log_frame = self.frame(parent, bg="canvas")
        header = self.frame(self.log_frame, bg="canvas")
        header.pack(fill="x", padx=24, pady=(8, 0))
        self.label(header, "运行日志", font="small_bold", color="muted", bg="canvas").pack(side="left")
        ttk.Button(header, text="清空", command=self.clear_log, bootstyle="primary-link", padding=(6, 0)).pack(
            side="right"
        )
        body = self.frame(self.log_frame, bg="canvas")
        body.pack(fill="both", expand=True, padx=24, pady=(4, 10))
        self.log_text = tk.Text(
            body, height=9, font=self.fonts["mono"], state="disabled", relief="flat", bd=0, wrap="none", padx=4, pady=4
        )
        self.paint(self.log_text, bg="canvas", fg="muted", insertbackground="text")
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        for tag, key in (("INFO", "muted"), ("SYSTEM", "text")):
            self.log_text.tag_configure(tag, foreground=self.palette[key])
        self.log_text.tag_configure("WARNING", foreground=THEMES["dark"]["ttk"]["warning"])
        self.log_text.tag_configure("ERROR", foreground=THEMES["dark"]["ttk"]["danger"])
        self.log_visible = False

    def toggle_log(self):
        self.show_log(not self.log_visible)

    def show_log(self, visible=True):
        if visible and not self.log_visible:
            self.log_frame.pack(side="bottom", fill="x", before=self.page_host)
        elif not visible and self.log_visible:
            self.log_frame.pack_forget()
        self.log_visible = visible
        self.log_toggle.configure(text="隐藏日志" if visible else "显示日志")

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state="disabled")
        self.log("日志已清空", "SYSTEM")

    def _restyle_charts(self):
        self._draw_batch_charts()
        self._draw_train_chart(getattr(self, "_train_rows", []))

    # ------------------------------------------------------------------ logging

    def log(self, message, level="INFO"):
        timestamp = datetime.now().strftime("%H:%M:%S")
        full_msg = f"[{timestamp}] {message}"
        self.log_queue.put((full_msg, level))
        print(full_msg)

    def process_log_queue(self):
        # 每个周期批量写入，并裁剪旧日志，避免训练输出刷屏时界面卡顿
        entries = []
        while not self.log_queue.empty():
            entries.append(self.log_queue.get())
        if entries:
            self.log_text.configure(state="normal")
            for msg, level in entries:
                self.log_text.insert(tk.END, msg + "\n", level)
            line_count = int(self.log_text.index("end-1c").split(".")[0])
            if line_count > MAX_LOG_LINES:
                self.log_text.delete("1.0", f"{line_count - MAX_LOG_LINES + 1}.0")
            self.log_text.see(tk.END)
            self.log_text.configure(state="disabled")
        self.tasks.drain_callbacks()
        if not self.tasks.closing:
            # 视频推理时更频繁地取帧，其余时间 100ms 足够
            self.master.after(30 if self.tasks.video_worker_active else 100, self.process_log_queue)

    def show_validation_error(self, message):
        """Show an actionable local setup error without starting background work."""
        self.log(message, "WARNING")
        messagebox.showerror("输入未就绪", message, parent=self.master)

    def on_close(self):
        if self.tasks.processes.active and not messagebox.askyesno(
            "任务仍在运行", "关闭窗口会终止正在运行的训练/验证/检测任务，确定退出吗？", parent=self.master
        ):
            return
        self.tasks.shutdown()
        self.master.destroy()


def enable_windows_dpi_awareness():
    """Render crisp text on scaled Windows displays instead of a blurry bitmap-stretched window."""
    if not is_windows():
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass
    try:
        # 任务栏使用本应用自己的图标分组，而不是归到 python.exe 下
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("YfengJ.SteelDefectDetection")
    except (AttributeError, OSError):
        pass


def main():
    enable_windows_dpi_awareness()
    app = ttk.Window()
    YOLOv8_GUI(app)
    app.mainloop()
