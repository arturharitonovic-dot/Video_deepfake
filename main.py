import os
import time
import threading
import tkinter.filedialog as fd
import cv2
import torch
import customtkinter as ctk
from PIL import Image

# Обход для совместимости с PyTorch 2.6+ при загрузке чекпоинтов facenet-pytorch
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

import config
from detector import DeepfakeDetector
from analyzer import TemporalAnalyzer

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class DeepfakeApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(config.APP_TITLE)
        self.geometry(config.APP_GEOMETRY)

        weights_path = config.MODEL_WEIGHTS_PATH if os.path.exists(config.MODEL_WEIGHTS_PATH) else None
        self.detector = DeepfakeDetector(model_weights_path=weights_path)
        self.analyzer = TemporalAnalyzer()

        self.is_processing = False
        self.cap = None
        self._build_ui()

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        container = ctk.CTkFrame(self)
        container.grid(row=0, column=0, padx=14, pady=14, sticky="nsew")
        container.grid_columnconfigure(0, weight=3)
        container.grid_columnconfigure(1, weight=1)
        container.grid_rowconfigure(0, weight=1)

        # Левая панель — видеопоток
        self.video_panel = ctk.CTkFrame(container)
        self.video_panel.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        self.video_label = ctk.CTkLabel(
            self.video_panel,
            text="Загрузите видеофайл для локального анализа",
            font=("Arial", 16)
        )
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

        # Правая панель — управление и метрики
        self.control_panel = ctk.CTkFrame(container)
        self.control_panel.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        self.btn_open = ctk.CTkButton(
            self.control_panel, text="Открыть видеофайл", height=40,
            font=("Arial", 14), command=self.start_video_analysis
        )
        self.btn_open.pack(pady=(20, 8), padx=15, fill="x")

        self.btn_stop = ctk.CTkButton(
            self.control_panel, text="Остановить", height=38,
            font=("Arial", 14), fg_color="#D32F2F", hover_color="#B71C1C",
            state="disabled", command=self.stop_analysis
        )
        self.btn_stop.pack(pady=4, padx=15, fill="x")

        weights_text = "Веса модели: загружены" if self.detector.weights_loaded else "Веса модели: не найдены (тест)"
        weights_color = "#4CAF50" if self.detector.weights_loaded else "#FFB300"
        self.lbl_device = ctk.CTkLabel(
            self.control_panel,
            text=f"Устройство: {str(self.detector.device).upper()}\n{weights_text}",
            font=("Arial", 12), text_color=weights_color
        )
        self.lbl_device.pack(pady=(12, 8))

        ctk.CTkFrame(self.control_panel, height=2, fg_color="gray30").pack(pady=10, padx=15, fill="x")

        ctk.CTkLabel(
            self.control_panel, text="МОНИТОРИНГ МЕТРИК", font=("Arial", 14, "bold")
        ).pack(pady=(4, 10))

        self.lbl_prob = ctk.CTkLabel(self.control_panel, text="EMA Probability: --", font=("Arial", 13))
        self.lbl_prob.pack(pady=5, anchor="w", padx=20)

        self.lbl_var = ctk.CTkLabel(self.control_panel, text="Temporal Variance: --", font=("Arial", 13))
        self.lbl_var.pack(pady=5, anchor="w", padx=20)

        self.lbl_flicker = ctk.CTkLabel(self.control_panel, text="Flickering: --", font=("Arial", 13))
        self.lbl_flicker.pack(pady=5, anchor="w", padx=20)

        self.lbl_fps = ctk.CTkLabel(self.control_panel, text="FPS обработки: --", font=("Arial", 13))
        self.lbl_fps.pack(pady=5, anchor="w", padx=20)

        self.verdict_box = ctk.CTkFrame(self.control_panel, height=84, fg_color="gray20")
        self.verdict_box.pack(pady=28, padx=15, fill="x")
        self.verdict_box.pack_propagate(False)

        self.lbl_verdict = ctk.CTkLabel(
            self.verdict_box, text="ВЕРДИКТ: ОЖИДАНИЕ",
            font=("Arial", 15, "bold"), text_color="gray65"
        )
        self.lbl_verdict.pack(expand=True)

    def start_video_analysis(self):
        path = fd.askopenfilename(
            title="Выберите видеофайл",
            filetypes=[("Видеофайлы", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return

        self.stop_analysis()
        self.analyzer.reset()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            self.lbl_verdict.configure(text="ОШИБКА ОТКРЫТИЯ", text_color="#E53935")
            return

        self.is_processing = True
        self.btn_open.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        worker = threading.Thread(target=self._process_loop, daemon=True)
        worker.start()

    def stop_analysis(self):
        self.is_processing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_open.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def _process_loop(self):
        while self.is_processing and self.cap is not None and self.cap.isOpened():
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                break

            h, w, _ = frame.shape
            scale = config.MAX_DISPLAY_SIZE / max(h, w)
            disp_w, disp_h = max(1, int(w * scale)), max(1, int(h * scale))
            display_frame = cv2.resize(frame, (disp_w, disp_h))

            prob, bbox = self.detector.process_frame(frame)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            fps = 1.0 / elapsed

            if prob is not None and bbox is not None:
                metrics = self.analyzer.update(prob)
                xr, yr = disp_w / w, disp_h / h
                x1, y1, x2, y2 = bbox
                color = (0, 0, 255) if metrics["decision"] == "FAKE" else (0, 255, 0)
                cv2.rectangle(
                    display_frame,
                    (int(x1 * xr), int(y1 * yr)),
                    (int(x2 * xr), int(y2 * yr)),
                    color, 2
                )
                self.after(0, self._update_metrics, metrics, fps)
            else:
                self.after(0, self._update_no_face, fps)

            rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(disp_w, disp_h))
            self.after(0, self._update_frame, ctk_img)

        summary = self.analyzer.get_summary()
        self.after(0, self._on_finished, summary)

    def _update_frame(self, ctk_img):
        if self.is_processing:
            self.video_label.configure(image=ctk_img, text="")
            self.video_label._image_ref = ctk_img

    def _update_metrics(self, metrics, fps):
        self.lbl_prob.configure(text=f"EMA Probability: {metrics['smoothed_probability']:.4f}")
        self.lbl_var.configure(text=f"Temporal Variance: {metrics['variance']:.6f}")
        flicker_txt = "ОБНАРУЖЕНО" if metrics["is_flickering"] else "НОРМА"
        flicker_col = "#E53935" if metrics["is_flickering"] else "#4CAF50"
        self.lbl_flicker.configure(text=f"Flickering: {flicker_txt}", text_color=flicker_col)
        self.lbl_fps.configure(text=f"FPS обработки: {fps:.1f}")

        if metrics["decision"] == "FAKE":
            self.lbl_verdict.configure(text="ВЕРДИКТ: ИИ-ВИДЕО (FAKE)", text_color="#E53935")
        else:
            self.lbl_verdict.configure(text="ВЕРДИКТ: РЕАЛЬНОЕ (REAL)", text_color="#4CAF50")

    def _update_no_face(self, fps):
        self.lbl_prob.configure(text="EMA Probability: лицо не найдено")
        self.lbl_fps.configure(text=f"FPS обработки: {fps:.1f}")

    def _on_finished(self, summary):
        self.stop_analysis()
        if summary["total_frames"] > 0:
            pct = summary["fake_ratio"] * 100
            if summary["overall_decision"] == "FAKE":
                self.lbl_verdict.configure(text=f"ИТОГ: FAKE ({pct:.0f}%)", text_color="#E53935")
            else:
                self.lbl_verdict.configure(text=f"ИТОГ: REAL ({100 - pct:.0f}%)", text_color="#4CAF50")


if __name__ == "__main__":
    app = DeepfakeApp()
    app.mainloop()