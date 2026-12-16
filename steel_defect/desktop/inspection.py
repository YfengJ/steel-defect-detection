"""Single-image, batch and live video views."""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import ttkbootstrap as ttk
from PIL import Image

from ..reports import export_batch_csv
from ..results import batch_verdict, find_result_image, format_conf
from ..video import video_capture
from .widgets import CHART_COLORS, IMAGE_TYPES, VIDEO_TYPES


class InspectionPages:
    def setup_predict_tab(self, body):
        """单图检测：左侧设置与结果，右侧图像对比"""
        left = self.settings_column(body)
        card, form = self.card(left, "检测设置")
        card.pack(fill="x")
        self.model_field(form, self.predict_model)
        self.field(form, "待检测图片", self.predict_source, filetypes=IMAGE_TYPES, on_pick=self._preview_predict_source)
        self.conf_slider(form, self.predict_conf)
        self.choice(form, "推理设备", self.predict_device, self.device_choices).pack(fill="x", pady=(0, 16))
        self.predict_button = ttk.Button(
            form, text="开始检测", command=self.tasks.start_prediction, bootstyle="primary", padding=(10, 9)
        )
        self.predict_button.pack(fill="x")

        card, result = self.card(left, "检测结果")
        card.pack(fill="both", expand=True, pady=(16, 0))
        tiles = self.frame(result)
        tiles.pack(fill="x", pady=(0, 12))
        tiles.columnconfigure((0, 1), weight=1, uniform="t")
        tile, self.predict_count = self.stat_tile(tiles, "缺陷数量")
        tile.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        tile, self.predict_best = self.stat_tile(tiles, "最高置信度")
        tile.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        box, self.predict_table = self.table(
            result,
            (
                ("cls", "类别", 90, "w"),
                ("conf", "置信度", 70, "e"),
                ("size", "面积占比", 80, "e"),
            ),
            height=5,
        )
        box.pack(fill="both", expand=True)
        self.predict_output = self.label(result, "", font="small", color="muted", wraplength=290)
        self.predict_output.pack(fill="x", pady=(10, 0))

        viewer_card, viewer = self.card(body, "图像")
        viewer_card.grid(row=0, column=1, sticky="nsew")
        switch = self.frame(viewer.header)
        switch.pack(side="right")
        self.predict_view = tk.StringVar(value="result")
        self.predict_view_buttons = {}
        for key, text in (("source", "原图"), ("result", "检测结果")):
            button = ttk.Radiobutton(
                switch,
                text=text,
                value=key,
                variable=self.predict_view,
                command=self._switch_predict_view,
                bootstyle="primary-toolbutton",
                padding=(12, 4),
            )
            button.pack(side="left")
            self.predict_view_buttons[key] = button
        self.predict_canvas = self.image_canvas(viewer, "选择一张图片开始检测")
        self.predict_canvas.pack(fill="both", expand=True)
        self._predict_images = {"source": None, "result": None}

    def _preview_predict_source(self, path):
        self._predict_images = {"source": path, "result": None}
        self.predict_view.set("source")
        self.show_image_on_canvas(path, self.predict_canvas)
        self._reset_prediction_result()

    def _switch_predict_view(self):
        image = self._predict_images.get(self.predict_view.get())
        if image is not None:
            self.show_image_on_canvas(image, self.predict_canvas)

    def _reset_prediction_result(self):
        self.predict_count.configure(text="—")
        self.predict_best.configure(text="—")
        self.predict_table.delete(*self.predict_table.get_children())
        self.predict_output.configure(text="")

    def show_prediction_result(self, image_path, detections, save_dir):
        self._predict_images["result"] = image_path
        self.predict_view.set("result")
        self.show_image_on_canvas(image_path, self.predict_canvas)
        self.predict_table.delete(*self.predict_table.get_children())
        for det in sorted(detections, key=lambda d: d.conf or 0, reverse=True):
            self.predict_table.insert("", "end", values=(det.name, format_conf(det.conf), f"{det.area:.1%}"))
        confs = [d.conf for d in detections if d.conf is not None]
        self.predict_count.configure(text=str(len(detections)))
        self.predict_best.configure(text=format_conf(max(confs)) if confs else "—")
        message = f"结果已保存到 {save_dir}" if detections else f"未检出缺陷 · 结果已保存到 {save_dir}"
        self.predict_output.configure(text=message)

    # -------------------------------------------------------------- batch page

    def setup_batch_tab(self, body):
        """批量检测：统计卡片 + 图表 + 逐图明细"""
        left = self.settings_column(body)
        card, form = self.card(left, "批量设置")
        card.pack(fill="x")
        self.model_field(form, self.batch_model)
        self.field(form, "图片文件夹", self.batch_data, kind="dir")
        self.conf_slider(form, self.batch_conf)
        self.choice(form, "推理设备", self.batch_device, self.device_choices).pack(fill="x", pady=(0, 16))
        self.batch_button = ttk.Button(
            form, text="开始批量检测", command=self.tasks.start_batch_prediction, bootstyle="primary", padding=(10, 9)
        )
        self.batch_button.pack(fill="x")
        actions = self.frame(form)
        actions.pack(fill="x", pady=(8, 0))
        actions.columnconfigure((0, 1), weight=1, uniform="actions")
        self.batch_open = ttk.Button(
            actions,
            text="打开输出目录",
            state="disabled",
            bootstyle="secondary",
            padding=(10, 7),
            command=lambda: self._open_output(self._last_batch_dir),
        )
        self.batch_open.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.batch_report = ttk.Button(
            actions,
            text="导出 CSV",
            state="disabled",
            bootstyle="secondary-outline",
            padding=(10, 7),
            command=self._export_batch,
        )
        self.batch_report.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self._last_batch_dir = None

        card, verdict = self.card(left, "结论")
        card.pack(fill="x", pady=(16, 0))
        self.batch_verdict = self.label(verdict, "运行批量检测后显示结论", color="muted", wraplength=290)
        self.batch_verdict.pack(fill="x")

        right = self.frame(body, bg="page")
        right.grid(row=0, column=1, sticky="nsew")
        tiles, values = self.tile_row(right, ("处理图片", "含缺陷图片", "缺陷总数", "平均置信度"))
        tiles.pack(fill="x", pady=(0, 16))
        (self.batch_images, self.batch_defect_images, self.batch_total, self.batch_mean) = values

        charts = self.frame(right, bg="page")
        charts.pack(fill="x", pady=(0, 16))
        charts.columnconfigure((0, 1), weight=1, uniform="charts")
        card, inner = self.card(charts, "缺陷类别分布", padding=12)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.batch_class_fig, self.batch_class_canvas = self.chart(inner)
        card, inner = self.card(charts, "置信度分布", padding=12)
        card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.batch_conf_fig, self.batch_conf_canvas = self.chart(inner)

        card, inner = self.card(right, "逐图明细", subtitle="双击打开结果图")
        card.pack(fill="both", expand=True)
        box, self.batch_table = self.table(
            inner,
            (
                ("name", "文件", 220, "w"),
                ("count", "缺陷数", 70, "e"),
                ("top", "主要类别", 100, "w"),
                ("best", "最高置信度", 100, "e"),
            ),
        )
        box.pack(fill="both", expand=True)
        self.batch_table.bind("<Double-1>", self._open_batch_row)

    def show_batch_summary(self, summary, output_dir):
        self._last_batch = summary
        self._last_batch_dir = output_dir
        self.batch_open.configure(state="normal" if Path(output_dir).is_dir() else "disabled")
        self.batch_report.configure(state="normal" if summary.image_count else "disabled")
        self.batch_images.configure(text=str(summary.image_count))
        self.batch_defect_images.configure(text=str(summary.defect_images))
        self.batch_total.configure(text=str(summary.total_defects))
        self.batch_mean.configure(text=format_conf(summary.mean_conf))
        verdict, level = batch_verdict(summary)
        self.batch_verdict.configure(text=verdict, fg=self.palette["ttk"].get(level, self.palette["text"]))
        self.batch_table.delete(*self.batch_table.get_children())
        for image in sorted(summary.images, key=lambda i: len(i.detections), reverse=True):
            self.batch_table.insert(
                "", "end", values=(image.name, len(image.detections), image.top_class, format_conf(image.max_conf))
            )
        self._draw_batch_charts()

    def _export_batch(self):
        summary = self._last_batch
        if summary is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.master,
            title="导出批量检测报告",
            initialdir=str(self._last_batch_dir),
            initialfile="batch.csv",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        try:
            export_batch_csv(Path(path), summary)
        except OSError as error:
            self.show_validation_error(f"无法导出报告，请检查目录权限或关闭已打开的文件。{error}")
            return
        self.show_toast("报告已导出", f"{summary.image_count} 张图片", bootstyle="success")

    def _open_batch_row(self, _event):
        selection = self.batch_table.selection()
        if not selection or self._last_batch_dir is None:
            return
        name = self.batch_table.item(selection[0], "values")[0]
        path = find_result_image(Path(self._last_batch_dir), Path(name))
        if path is not None:
            self._open_output(path)

    def _draw_batch_charts(self):
        summary = self._last_batch
        class_counts = summary.class_counts if summary else {}
        confidences = summary.confidences if summary else []
        if not class_counts:
            self._empty_chart(self.batch_class_fig, self.batch_class_canvas, "暂无缺陷数据")
        else:
            fig = self.batch_class_fig
            fig.clear()
            ax = fig.add_subplot(label="barh")
            names = list(class_counts)[::-1]
            counts = [class_counts[name] for name in names]
            ax.barh(names, counts, color=CHART_COLORS[0], height=0.6)
            self._style_axes(fig, ax)
            ax.tick_params(axis="y", colors=self.palette["text"], labelsize=9)
            fig.subplots_adjust(left=0.22, right=0.96, top=0.95, bottom=0.12)
            self.batch_class_canvas.draw_idle()

        if not confidences:
            self._empty_chart(self.batch_conf_fig, self.batch_conf_canvas, "暂无置信度数据")
        else:
            fig = self.batch_conf_fig
            fig.clear()
            ax = fig.add_subplot()
            ax.hist(
                confidences,
                bins=[i / 20 for i in range(21)],
                color=CHART_COLORS[1],
                edgecolor=self.palette["surface"],
                linewidth=1,
            )
            ax.set_xlim(0, 1)
            self._style_axes(fig, ax)
            fig.subplots_adjust(left=0.12, right=0.96, top=0.95, bottom=0.14)
            self.batch_conf_canvas.draw_idle()

    # -------------------------------------------------------------- video page

    def setup_video_tab(self, body):
        """视频检测：左侧控制与实时统计，右侧画面"""
        left = self.settings_column(body)
        card, form = self.card(left, "视频设置")
        card.pack(fill="x")
        self.model_field(form, self.video_model)
        self.field(form, "视频文件", self.video_source, filetypes=VIDEO_TYPES, on_pick=self._preview_video)
        self.conf_slider(form, self.video_conf)
        self.two_columns(
            form,
            lambda row: self.number(row, "摄像头编号", self.video_camera, 0, 9),
            self.device_choice(form, self.video_device),
        )
        buttons = self.frame(form)
        buttons.pack(fill="x", pady=(4, 0))
        buttons.columnconfigure((0, 1), weight=1, uniform="b")
        self.video_start = ttk.Button(
            buttons, text="检测视频", command=self.tasks.start_video_prediction, bootstyle="primary", padding=(10, 9)
        )
        self.video_start.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.video_cam = ttk.Button(
            buttons,
            text="打开摄像头",
            command=self.tasks.start_camera_prediction,
            bootstyle="secondary",
            padding=(10, 9),
        )
        self.video_cam.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.video_stop = ttk.Button(
            form,
            text="停止",
            command=self.tasks.stop_video_prediction,
            bootstyle="danger-outline",
            padding=(10, 7),
            state="disabled",
        )
        self.video_stop.pack(fill="x", pady=(8, 0))

        card, stats = self.card(left, "实时统计")
        card.pack(fill="x", pady=(16, 0))
        tiles = self.frame(stats)
        tiles.pack(fill="x")
        tiles.columnconfigure((0, 1, 2), weight=1, uniform="v")
        self.video_stat_labels = {}
        for index, (key, caption) in enumerate((("fps", "FPS"), ("boxes", "当前缺陷"), ("frames", "已处理帧"))):
            tile, value = self.stat_tile(tiles, caption)
            tile.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 6, 0))
            self.video_stat_labels[key] = value
        self.video_status = self.label(stats, "等待开始", font="small", color="muted")
        self.video_status.pack(fill="x", pady=(12, 0))

        viewer_card, viewer = self.card(body, "画面")
        viewer_card.grid(row=0, column=1, sticky="nsew")
        self.video_canvas = self.image_canvas(viewer, "选择视频文件或打开摄像头")
        self.video_canvas.pack(fill="both", expand=True)

    def _preview_video(self, path):
        try:
            with video_capture(path) as cap:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"无法读取视频首帧: {path}")
                self.show_image_on_canvas(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), self.video_canvas)
                self.video_status.configure(text="视频已加载，点击「检测视频」开始")
        except (cv2.error, ValueError) as error:
            self.log(str(error), "WARNING")

    def on_video_started(self):
        self.video_start.configure(state="disabled")
        self.video_cam.configure(state="disabled")
        self.video_stop.configure(state="normal")
        self.video_status.configure(text="推理中…", fg=self.palette["ttk"]["primary"])
        for value in self.video_stat_labels.values():
            value.configure(text="—")

    def on_video_finished(self, error):
        self.video_start.configure(state="normal")
        self.video_cam.configure(state="normal")
        self.video_stop.configure(state="disabled")
        if error is not None:
            self.video_status.configure(text=f"失败：{error}", fg=self.palette["ttk"]["danger"])
        else:
            self.video_status.configure(text="已停止", fg=self.palette["muted"])

    def update_video_stats(self, stats):
        self.video_stat_labels["fps"].configure(text=f"{stats['fps']:.1f}")
        self.video_stat_labels["boxes"].configure(text=str(stats["boxes"]))
        self.video_stat_labels["frames"].configure(text=str(stats["frames"]))
