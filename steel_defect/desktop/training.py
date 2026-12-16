"""Training progress, plots and validation metrics views."""

import time
from pathlib import Path

import ttkbootstrap as ttk

from ..classes import display_name
from ..results import read_training_progress
from .widgets import CHART_COLORS, MODEL_TYPES, YAML_TYPES


class TrainingPages:
    def setup_train_tab(self, body):
        """训练：参数表单 + 进度 + 实时曲线"""
        left = self.settings_column(body)
        card, form = self.card(left, "训练参数")
        card.pack(fill="x")
        self.field(form, "预训练权重 (.pt)", self.train_model, filetypes=MODEL_TYPES)
        self.field(form, "数据集配置 (.yaml)", self.train_data, filetypes=YAML_TYPES)
        self.two_columns(
            form,
            lambda row: self.number(row, "训练轮数", self.train_epochs, 1, 3000),
            lambda row: self.number(row, "批大小", self.train_batch, 1, 256),
        )
        self.two_columns(
            form,
            lambda row: self.choice(row, "图像尺寸", self.train_imgsz, ["320", "416", "512", "640", "800", "1024"]),
            lambda row: self.number(row, "数据加载进程", self.train_workers, 0, 16),
        )
        self.choice(form, "训练设备", self.train_device, self.device_choices).pack(fill="x", pady=(0, 16))
        buttons = self.frame(form)
        buttons.pack(fill="x")
        buttons.columnconfigure(0, weight=2)
        buttons.columnconfigure(1, weight=1)
        self.train_button = ttk.Button(
            buttons, text="开始训练", command=self.tasks.start_training, bootstyle="primary", padding=(10, 9)
        )
        self.train_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.train_stop = ttk.Button(
            buttons,
            text="停止",
            command=self.tasks.stop_training,
            bootstyle="danger-outline",
            padding=(10, 9),
            state="disabled",
        )
        self.train_stop.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        card, tips = self.card(left, "提示")
        card.pack(fill="x", pady=(16, 0))
        for tip in (
            "首次训练建议用 yolov8n.pt 快速跑通流程",
            "Windows 出现多进程报错时，把数据加载进程设为 0",
            "显存不足时降低批大小；Apple 芯片可选 mps",
            "每次训练写入独立目录，不会覆盖旧结果",
        ):
            self.label(tips, f"·  {tip}", font="small", color="muted", wraplength=290, justify="left").pack(
                fill="x", pady=2
            )

        right = self.frame(body, bg="page")
        right.grid(row=0, column=1, sticky="nsew")
        card, progress = self.card(right, "训练进度")
        card.pack(fill="x", pady=(0, 16))
        top = self.frame(progress)
        top.pack(fill="x")
        self.train_epoch_label = self.label(top, "尚未开始", font="metric")
        self.train_epoch_label.pack(side="left")
        self.train_time_label = self.label(top, "", font="small", color="muted")
        self.train_time_label.pack(side="right", anchor="s")
        self.train_progress = ttk.Progressbar(progress, mode="determinate", maximum=100, bootstyle="primary")
        self.train_progress.pack(fill="x", pady=(10, 10))
        footer = self.frame(progress)
        footer.pack(fill="x")
        self.train_dir_label = self.label(footer, "", font="small", color="muted")
        self.train_dir_label.pack(side="left", fill="x", expand=True)
        self.train_open = ttk.Button(
            footer,
            text="打开目录",
            bootstyle="primary-link",
            padding=(6, 0),
            state="disabled",
            command=lambda: self._open_output(self._train_run_dir),
        )
        self.train_open.pack(side="right")

        tiles, values = self.tile_row(right, ("Precision", "Recall", "mAP50", "mAP50-95"))
        tiles.pack(fill="x", pady=(0, 16))
        self.train_metric_labels = values

        card, inner = self.card(right, "训练曲线", subtitle="每个 epoch 结束后更新")
        card.pack(fill="both", expand=True)
        self.train_fig, self.train_canvas = self.chart(inner, height=3.2)
        self._draw_train_chart([])

    def on_training_started(self, run_dir, epochs):
        self._train_run_dir = run_dir
        self._train_epochs_total = epochs
        self._train_started_at = time.monotonic()
        self.train_button.configure(state="disabled")
        self.train_stop.configure(state="normal")
        self.train_open.configure(state="disabled")
        self.train_epoch_label.configure(text=f"准备中 · 0 / {epochs}")
        self.train_progress.configure(value=0)
        self.train_dir_label.configure(text=str(run_dir))
        for value in self.train_metric_labels:
            value.configure(text="—")
        self._draw_train_chart([])
        self._poll_training()

    def on_training_finished(self, returncode, run_dir):
        if self._poll_job is not None:
            self.master.after_cancel(self._poll_job)
            self._poll_job = None
        self.train_button.configure(state="normal")
        self.train_stop.configure(state="disabled")
        self._refresh_training(final=True)
        if Path(run_dir).is_dir():
            self.train_open.configure(state="normal")
        if returncode == 0:
            self.train_progress.configure(value=100)

    def _poll_training(self):
        if not self.tasks.training_active:
            return
        self._refresh_training()
        self._poll_job = self.master.after(2000, self._poll_training)

    def _refresh_training(self, final=False):
        if self._train_run_dir is None:
            return
        rows = read_training_progress(self._train_run_dir / "results.csv")
        total = self._train_epochs_total or 1
        done = int(rows[-1]["epoch"]) if rows else 0  # results.csv 的 epoch 从 1 开始
        elapsed = time.monotonic() - (self._train_started_at or time.monotonic())
        if rows:
            last = rows[-1]
            keys = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
            for label, key in zip(self.train_metric_labels, keys):
                if key in last:
                    label.configure(text=f"{last[key]:.3f}")
        state = "已结束" if final else "训练中"
        self.train_epoch_label.configure(text=f"{state} · {min(done, total)} / {total}")
        self.train_progress.configure(value=min(done / total * 100, 100))
        text = f"已用 {self._format_duration(elapsed)}"
        if done and not final and done < total:
            text += f" · 预计剩余 {self._format_duration(elapsed / done * (total - done))}"
        self.train_time_label.configure(text=text)
        self._draw_train_chart(rows)

    @staticmethod
    def _format_duration(seconds):
        seconds = int(seconds)
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"

    def _draw_train_chart(self, rows):
        self._train_rows = rows
        if not rows:
            self._empty_chart(self.train_fig, self.train_canvas, "开始训练后，这里会显示 mAP 与损失曲线")
            return
        fig = self.train_fig
        fig.clear()
        epochs = [row["epoch"] for row in rows]
        ax = fig.add_subplot(1, 2, 1)
        for key, name, color in (
            ("metrics/mAP50(B)", "mAP50", CHART_COLORS[0]),
            ("metrics/mAP50-95(B)", "mAP50-95", CHART_COLORS[1]),
        ):
            ax.plot(epochs, [row.get(key, 0) for row in rows], label=name, color=color, linewidth=2)
        ax.set_title("验证 mAP", color=self.palette["text"], fontsize=10)
        self._style_axes(fig, ax)
        ax.legend(fontsize=8, frameon=False, labelcolor=self.palette["muted"])
        ax2 = fig.add_subplot(1, 2, 2)
        for key, name, color in (
            ("train/box_loss", "box", CHART_COLORS[2]),
            ("train/cls_loss", "cls", CHART_COLORS[3]),
            ("train/dfl_loss", "dfl", CHART_COLORS[4]),
        ):
            ax2.plot(epochs, [row.get(key, 0) for row in rows], label=name, color=color, linewidth=2)
        ax2.set_title("训练损失", color=self.palette["text"], fontsize=10)
        self._style_axes(fig, ax2)
        ax2.legend(fontsize=8, frameon=False, labelcolor=self.palette["muted"])
        fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.12, wspace=0.22)
        self.train_canvas.draw_idle()

    # ---------------------------------------------------------------- val page

    def setup_val_tab(self, body):
        """验证：整体指标卡片 + 各类别明细"""
        left = self.settings_column(body)
        card, form = self.card(left, "验证设置")
        card.pack(fill="x")
        self.model_field(form, self.val_model)
        self.field(form, "数据集配置 (.yaml)", self.val_data, filetypes=YAML_TYPES)
        self.two_columns(
            form,
            lambda row: self.choice(row, "数据划分", self.val_split, ["val", "test"]),
            self.device_choice(form, self.val_device),
        )
        self.val_button = ttk.Button(
            form, text="开始验证", command=self.tasks.start_validation, bootstyle="primary", padding=(10, 9)
        )
        self.val_button.pack(fill="x", pady=(4, 0))
        self._val_run_dir = None
        self.val_open = ttk.Button(
            form,
            text="打开验证目录",
            state="disabled",
            bootstyle="secondary",
            command=lambda: self._open_output(self._val_run_dir),
        )
        self.val_open.pack(fill="x", pady=(8, 0))

        card, notes = self.card(left, "指标说明")
        card.pack(fill="x", pady=(16, 0))
        for line in (
            "Precision：检出结果中正确的比例",
            "Recall：真实缺陷被检出的比例",
            "mAP50：IoU=0.5 时的平均精度",
            "mAP50-95：IoU 0.5~0.95 的平均精度",
        ):
            self.label(notes, line, font="small", color="muted", wraplength=290).pack(fill="x", pady=2)

        right = self.frame(body, bg="page")
        right.grid(row=0, column=1, sticky="nsew")
        tiles, values = self.tile_row(right, ("Precision", "Recall", "mAP50", "mAP50-95"))
        tiles.pack(fill="x", pady=(0, 16))
        self.val_metric_labels = values
        card, inner = self.card(right, "各类别结果")
        card.pack(fill="both", expand=True)
        self.val_state = self.label(inner.header, "", font="small", color="muted")
        self.val_state.pack(side="right")
        box, self.val_table = self.table(
            inner,
            (
                ("name", "类别", 160, "w"),
                ("p", "Precision", 100, "e"),
                ("r", "Recall", 100, "e"),
                ("m50", "mAP50", 100, "e"),
                ("m", "mAP50-95", 100, "e"),
            ),
        )
        box.pack(fill="both", expand=True)

    def on_validation_started(self):
        self._last_metrics = None
        self._val_run_dir = None
        self.val_open.configure(state="disabled")
        self.val_button.configure(state="disabled")
        self.val_state.configure(text="验证中…")
        self.val_table.delete(*self.val_table.get_children())
        for value in self.val_metric_labels:
            value.configure(text="—")

    def on_validation_finished(self, returncode):
        self.val_button.configure(state="normal")
        self.val_state.configure(text="完成" if returncode == 0 else "失败，请查看日志")

    def show_validation_metrics(self, metrics, directory=None):
        self._last_metrics = metrics
        self._val_run_dir = directory
        self.val_open.configure(state="normal" if directory else "disabled")
        for label, key in zip(self.val_metric_labels, ("precision", "recall", "map50", "map")):
            label.configure(text=f"{metrics.get(key, 0):.3f}")
        self.val_table.delete(*self.val_table.get_children())
        for row in metrics.get("classes", []):
            name = display_name(row["name"], bilingual=True)
            self.val_table.insert(
                "",
                "end",
                values=(
                    name,
                    f"{row['precision']:.3f}",
                    f"{row['recall']:.3f}",
                    f"{row['map50']:.3f}",
                    f"{row['map']:.3f}",
                ),
            )
