"""Starter beam profiler for Alvium U-501. Run this file to launch the GUI."""
import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty, Full
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Circle

from camera import Camera
from analysis import analyze, synthetic_image

class Acquisition(Thread):
    """All physical VmbPy communication takes place on this one thread."""
    def __init__(self, mode, camera_id, frames, events, commands, stop):
        super().__init__(daemon=True)
        self.mode, self.camera_id = mode, camera_id
        self.frames, self.events, self.commands, self.stop = frames, events, commands, stop

    def run(self):
        try:
            if self.mode == "Simulation":
                self.loop(None)
            else:
                with Camera(self.camera_id) as camera:
                    self.loop(camera)
        except Exception as exc:
            self.events.put(("error", str(exc)))
        finally:
            self.events.put(("ended", None))

    def loop(self, camera):
        exposure = 100.0 if camera is None else camera.exposure_us
        metadata = {
            "mode": self.mode,
            "camera_id": "SIMULATED" if camera is None else camera.camera_id,
            "model": "Synthetic Gaussian" if camera is None else camera.model,
            "pixel_um": 2.2,
            "full_scale": {Camera.full_scale},
            "gain": None if camera is None else camera.gain,
        }
        limits = (1, 1000) if camera is None else camera.exposure_range
        self.events.put(("ready", (metadata, exposure, limits)))
        i = 0
        while not self.stop.is_set():
            try:
                while True:
                    requested = self.commands.get_nowait()
                    try:
                        if not limits[0] <= requested <= limits[1]:
                            raise ValueError(f"Allowed exposure: {limits[0]:g} to {limits[1]:g} µs")
                        exposure = requested if camera is None else camera.set_exposure(requested)
                        self.events.put(("exposure", exposure))
                    except Exception as exc:
                        self.events.put(("setting_error", str(exc)))
            except Empty:
                pass
            image = synthetic_image(seed=i, phase=i/20, exposure_us=exposure)
            packet = (image, dict(metadata, exposure_us=exposure,
                                  timestamp=datetime.now().astimezone().isoformat()), time.monotonic())
            try:
                self.frames.put_nowait(packet)
            except Full:
                try:
                    self.frames.get_nowait()
                except Empty:
                    pass
                self.frames.put_nowait(packet)
            i += 1
            self.stop.wait(0.08)


class Profiler:
    def __init__(self, root):
        self.root = root
        root.title("Alvium Beam Profiler")
        root.geometry("1120x820")
        root.minsize(820, 650)
        self.worker = None
        self.frames = Queue(maxsize=1)
        self.events = Queue()
        self.commands = Queue()
        self.stop_event = Event()
        self.last = None
        self.dark = None
        self.dark_key = None
        self.last_center = None
        self.last_frame_time = None
        self.fps = 0
        self.log_path = None
        self.closing = False

        self.mode = tk.StringVar(value="Simulation")
        self.camera_id = tk.StringVar()
        self.exposure = tk.StringVar(value="100")
        self.roi_x = tk.StringVar()
        self.roi_y = tk.StringVar()
        self.roi_radius = tk.StringVar()
        self.track = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Choose Simulation or Alvium, then press Start.")
        self.details = tk.StringVar(value="No image yet.")
        self.warning = tk.StringVar(value="Live use requires a blocked beam or verified lab-approved attenuation.")

        controls = ttk.Frame(root, padding=10)
        controls.pack(fill="x")
        ttk.Label(controls, text="Source").grid(row=0, column=0, sticky="w")
        self.mode_select = ttk.Combobox(controls, textvariable=self.mode, values=("Simulation", "Alvium"), state="readonly", width=13)
        self.mode_select.grid(row=0, column=1, padx=4)
        ttk.Label(controls, text="Camera ID (optional)").grid(row=0, column=2, padx=5)
        self.id_entry = ttk.Entry(controls, textvariable=self.camera_id, width=22)
        self.id_entry.grid(row=0, column=3, padx=4)
        self.start_button = ttk.Button(controls, text="Start", command=self.start)
        self.start_button.grid(row=0, column=4, padx=5)
        self.stop_button = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=5, padx=5)

        ttk.Label(controls, text="Exposure (µs)").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(controls, textvariable=self.exposure, width=14).grid(row=1, column=1)
        ttk.Button(controls, text="Apply exposure", command=self.apply_exposure).grid(row=1, column=2, padx=4)
        ttk.Button(controls, text="Capture dark", command=self.capture_dark).grid(row=1, column=3)
        ttk.Button(controls, text="Clear dark", command=self.clear_dark).grid(row=1, column=4)
        ttk.Button(controls, text="Save snapshot", command=self.save).grid(row=1, column=5)

        roi = ttk.Frame(root, padding=(10, 0, 10, 5))
        roi.pack(fill="x")
        for col, (label, variable) in enumerate((("ROI x (px)", self.roi_x), ("ROI y (px)", self.roi_y), ("Radius (px)", self.roi_radius))):
            ttk.Label(roi, text=label).grid(row=0, column=2*col)
            ttk.Entry(roi, textvariable=variable, width=9).grid(row=0, column=2*col+1, padx=6)
        ttk.Checkbutton(roi, text="Track centroid", variable=self.track).grid(row=0, column=6, padx=7)
        self.log_button = ttk.Button(roi, text="Start CSV log", command=self.toggle_log)
        self.log_button.grid(row=0, column=7, padx=4)

        ttk.Label(root, textvariable=self.status, padding=(10, 2)).pack(anchor="w")
        ttk.Label(root, textvariable=self.details, padding=(10, 2), wraplength=1050).pack(anchor="w")
        tk.Label(root, textvariable=self.warning, foreground="#a13a17", anchor="w", justify="left",
                 wraplength=1050, padx=10).pack(fill="x")

        self.fig = Figure(figsize=(10, 6), dpi=100, layout="constrained")
        self.ax_raw, self.ax_color, self.ax_x, self.ax_y = self.fig.subplots(2, 2).ravel()
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=6)
        self.setup_plot()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(60, self.poll)

    def setup_plot(self):
        placeholder = np.zeros((20, 20))
        self.raw_artist = self.ax_raw.imshow(placeholder, cmap="gray", vmin=0, vmax={Camera.full_scale})
        self.color_artist = self.ax_color.imshow(placeholder, cmap="inferno", vmin=0, vmax={Camera.full_scale})
        self.ax_raw.set_title("Raw camera counts")
        self.ax_color.set_title("Beam intensity (false color)")
        self.fig.colorbar(self.color_artist, ax=self.ax_color, label="Digital counts")
        self.circle = Circle((0, 0), 1, fill=False, color="cyan", linestyle="--")
        self.ax_color.add_patch(self.circle)
        self.marker_x = self.ax_color.axvline(0, color="white", alpha=0.7)
        self.marker_y = self.ax_color.axhline(0, color="white", alpha=0.7)
        for ax, axis in ((self.ax_x, "x"), (self.ax_y, "y")):
            ax.set_title(f"{axis.upper()} lineout through centroid")
            ax.set_xlabel(f"{axis} (sensor pixels)")
            ax.set_ylabel("Counts")
            ax.set_ylim(0, {Camera.full_scale})
        self.line_x, = self.ax_x.plot([], [], color="#1574a8")
        self.line_y, = self.ax_y.plot([], [], color="#c05020")
        self.canvas.draw_idle()

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        if self.mode.get() == "Alvium":
            if not messagebox.askokcancel(
                "Before opening the physical camera",
                "Block the laser or verify lab-approved optical attenuation before proceeding. "
                "Software exposure control and saturation detection cannot protect the sensor. "
                "The program starts at the camera's allowed minimum exposure, disables auto exposure, "
                "and requires full-resolution unbinned Mono8/10. Continue?"
            ):
                return
        self.last = self.dark = self.dark_key = self.last_center = self.last_frame_time = None
        self.roi_x.set("")
        self.roi_y.set("")
        self.roi_radius.set("")
        self.stop_event = Event()
        self.frames = Queue(maxsize=1)
        self.events, self.commands = Queue(), Queue()
        self.worker = Acquisition(self.mode.get(), self.camera_id.get().strip(), self.frames,
                                  self.events, self.commands, self.stop_event)
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.mode_select.config(state="disabled")
        self.id_entry.config(state="disabled")
        self.status.set("Starting selected source…")
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.stop_button.config(state="disabled")
        self.log_path = None
        self.log_button.config(text="Start CSV log")
        self.status.set("Stopping acquisition…")

    def apply_exposure(self):
        if not self.worker or not self.worker.is_alive():
            return
        try:
            value = float(self.exposure.get())
            if not np.isfinite(value) or value <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid exposure", "Enter a positive number in microseconds.")
            return
        self.commands.put(value)

    @staticmethod
    def settings_key(meta, image):
        return meta["mode"], meta["camera_id"], meta["exposure_us"], meta["gain"], image.shape

    def capture_dark(self):
        if not self.last:
            return
        image, meta, _ = self.last
        if meta["mode"] == "Simulation":
            messagebox.showinfo("Simulation", "Dark acquisition is available for the physical camera only.")
            return
        if messagebox.askokcancel("Capture dark frame", "Confirm the displayed frame was acquired with the beam blocked, at the same exposure and gain."):
            self.dark = image.copy()
            self.dark_key = self.settings_key(meta, image)
            self.status.set("Dark frame recorded. Unblock only after confirming optical attenuation.")

    def clear_dark(self):
        self.dark = self.dark_key = None

    def poll(self):
        try:
            while True:
                event, data = self.events.get_nowait()
                if event == "ready":
                    meta, exp, limits = data
                    self.exposure.set(f"{exp:g}")
                    self.status.set(f"{meta['mode']} | {meta['model']} | Exposure range: {limits[0]:g}–{limits[1]:g} µs")
                elif event == "exposure":
                    self.exposure.set(f"{data:g}")
                elif event in ("error", "setting_error"):
                    self.status.set(data)
                    if not self.closing:
                        messagebox.showerror("Camera / settings error", data)
                elif event == "ended":
                    self.start_button.config(state="normal")
                    self.mode_select.config(state="readonly")
                    self.id_entry.config(state="normal")
                    self.stop_button.config(state="disabled")
        except Empty:
            pass

        if self.closing:
            if not self.worker or not self.worker.is_alive():
                self.root.destroy()
            else:
                self.root.after(100, self.poll)
            return

        try:
            image, meta, stamp = self.frames.get_nowait()
        except Empty:
            pass
        else:
            try:
                if self.last_frame_time is not None and stamp > self.last_frame_time:
                    self.fps = 1 / (stamp-self.last_frame_time)
                self.last_frame_time = stamp
                self.update_image(image, meta)
            except Exception as exc:
                self.warning.set(f"Analysis error: {exc}")
        self.root.after(100, self.poll)

    def update_image(self, image, meta):
        h, w = image.shape
        if not self.roi_x.get():
            self.roi_x.set(f"{(w-1)/2:.1f}")
        if not self.roi_y.get():
            self.roi_y.set(f"{(h-1)/2:.1f}")
        if not self.roi_radius.get():
            self.roi_radius.set(f"{min(h,w)/3:.1f}")
        if self.track.get() and self.last_center:
            self.roi_x.set(f"{self.last_center[0]:.2f}")
            self.roi_y.set(f"{self.last_center[1]:.2f}")
        roi = tuple(float(v.get()) for v in (self.roi_x, self.roi_y, self.roi_radius))

        dark = self.dark if self.dark_key == self.settings_key(meta, image) else None
        m = analyze(image, pixel_um=meta["pixel_um"], full_scale=meta["full_scale"], roi=roi, dark=dark)
        self.last = image, meta, m
        if m.valid:
            self.last_center = (m.centroid_x, m.centroid_y)
        else:
            self.last_center = None

        # Downsample FOR DISPLAY ONLY. Analysis always uses the original array.
        step = max(1, int(np.ceil(max(h, w)/800)))
        show = image[::step, ::step]
        corrected = image.astype(np.float32)
        if dark is not None:
            corrected -= dark
            np.maximum(corrected, 0, out=corrected)
        extent = (-0.5, w-0.5, h-0.5, -0.5)
        self.raw_artist.set_data(show)
        self.color_artist.set_data(corrected[::step, ::step])
        for artist, ax in ((self.raw_artist, self.ax_raw), (self.color_artist, self.ax_color)):
            artist.set_extent(extent)
            ax.set_xlim(-0.5, w-0.5)
            ax.set_ylim(h-0.5, -0.5)
        self.circle.center = (m.roi_x, m.roi_y)
        self.circle.set_radius(m.roi_radius)

        self.marker_x.set_visible(m.valid)
        self.marker_y.set_visible(m.valid)
        if m.valid:
            self.marker_x.set_xdata([m.centroid_x, m.centroid_x])
            self.marker_y.set_ydata([m.centroid_y, m.centroid_y])
            self.line_x.set_data(np.arange(w), corrected[int(round(m.centroid_y)), :])
            self.line_y.set_data(np.arange(h), corrected[:, int(round(m.centroid_x))])
        else:
            self.line_x.set_data([], [])
            self.line_y.set_data([], [])
        self.ax_x.set_xlim(0, w-1)
        self.ax_y.set_xlim(0, h-1)
        self.details.set(
            f"{meta['mode'].upper()} | {w} × {h} | {meta['exposure_us']:.4g} µs | "
            f"Display update rate ~{self.fps:.1f} fps\n"
            f"Centroid: ({m.centroid_x:.2f}, {m.centroid_y:.2f}) px | "
            f"D4σ X/Y: {m.d4x_um:.2f}, {m.d4y_um:.2f} µm | "
            f"Peak ROI counts: {m.peak_raw}/{Camera.full_scale} | Integrated ROI counts: {m.integrated_counts:.0f}"
        )
        warnings = []
        if meta["mode"] == "Simulation":
            warnings.append("SIMULATED DATA, not a physical measurement")
        if m.saturated_full:
            warnings.append(f"{m.saturated_full} saturated pixels in full frame ({m.saturated_roi} in ROI); measurements unreliable")
        if m.roi_clipped:
            warnings.append("ROI extends past the sensor")
        if dark is None:
            warnings.append("No matching dark subtraction; moments may be biased")
        if not m.valid:
            warnings.append("No positive signal in ROI")
        self.warning.set(" | ".join(warnings) or "No flagged image issues. Optical safety is not verified by software.")
        self.canvas.draw_idle()
        if self.log_path:
            try:
                self.append_csv(self.log_path, self.record())
            except OSError as exc:
                self.warning.set(f"Logging error: {exc}")
                self.log_path = None
                self.log_button.config(text="Start CSV log")

    def record(self):
        image, meta, m = self.last
        return {**meta, "width": image.shape[1], "height": image.shape[0],
                "dark_subtracted": self.dark_key == self.settings_key(meta, image),
                **asdict(m)}

    @staticmethod
    def append_csv(path, data):
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data))
            if not exists:
                writer.writeheader()
            writer.writerow(data)

    def save(self):
        if not self.last:
            messagebox.showinfo("Save", "Start acquisition and wait for an image first.")
            return
        image, meta, m = self.last
        dest = Path(__file__).resolve().parent / "saves" / (
            meta["mode"].lower() + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        dest.mkdir(parents=True)
        try:
            Image.fromarray(image).save(dest / "raw_mono8.tif")
            if self.dark_key == self.settings_key(meta, image):
                Image.fromarray(self.dark).save(dest / "dark_frame.tif")
            self.fig.savefig(dest / "beam_and_lineouts.png", dpi=150)
            self.append_csv(dest / "measurements.csv", self.record())
            self.status.set(f"Saved: {dest}")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))

    def toggle_log(self):
        if self.log_path:
            self.status.set(f"Log saved: {self.log_path}")
            self.log_path = None
            self.log_button.config(text="Start CSV log")
            return
        if not self.last or not self.worker or not self.worker.is_alive():
            return
        dest = Path(__file__).resolve().parent / "saves"
        dest.mkdir(exist_ok=True)
        self.log_path = dest / (self.mode.get().lower()+"_log_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".csv")
        self.log_button.config(text="Stop CSV log")
        self.status.set(f"Logging displayed measurements: {self.log_path}")

    def close(self):
        self.closing = True
        self.stop_event.set()


if __name__ == "__main__":
    root = tk.Tk()
    app = Profiler(root)
    root.mainloop()
