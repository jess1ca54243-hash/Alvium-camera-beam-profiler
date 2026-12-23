"""Camera acquisition for Allied Vision Alvium 1800 U-501 (monochrome).

VmbPy is imported only when a physical camera is requested.
All calls to Camera.open/read/set_exposure/close must run on the same thread.
Physical sensor protection is an optical task, not a software feature.
"""
from contextlib import ExitStack
import math
import numpy as np


class Camera:
    native_width = 2592
    native_height = 1944
    pixel_um = 2.2
    full_scale = 255

    def __init__(self, camera_id=None):
        self.camera_id = camera_id or None
        self._stack = None
        self.cam = None
        self.exposure_us = None
        self.exposure_range = None
        self.model = None

    def open(self):
        """Keep both Vimba X and camera contexts open until close()."""
        if self._stack is not None:
            raise RuntimeError("Camera is already open.")
        try:
            from vmbpy import VmbSystem, PixelFormat
        except ImportError as exc:
            raise RuntimeError(
                "VmbPy is missing. Install Vimba X and its matching VmbPy wheel."
            ) from exc

        with ExitStack() as stack:
            vmb = stack.enter_context(VmbSystem.get_instance())
            cameras = vmb.get_all_cameras()
            matching = [c for c in cameras if "501" in c.get_model().lower()]
            if self.camera_id:
                matching = [c for c in matching if c.get_id() == self.camera_id]
            if len(matching) != 1:
                found = ", ".join(f"{c.get_model()} ({c.get_id()})" for c in cameras)
                raise RuntimeError(
                    "Expected exactly one Alvium U-501 matching the optional ID. "
                    f"Detected: {found or 'none'}. Check Vimba X Viewer."
                )
            cam = stack.enter_context(matching[0])
            if PixelFormat.Mono8 not in cam.get_pixel_formats():
                raise RuntimeError("Unpacked Mono8 is not supported in the current camera configuration.")
            cam.set_pixel_format(PixelFormat.Mono8)

            # Use an existing full-resolution, unbinned configuration.
            # Do not silently measure a cropped or binned sensor image.
            for name in ("BinningHorizontal", "BinningVertical",
                         "DecimationHorizontal", "DecimationVertical"):
                feature = getattr(cam, name, None)
                if feature is not None and int(feature.get()) != 1:
                    raise RuntimeError(f"Set {name}=1 in Vimba X Viewer before running.")
            if (int(cam.Width.get()), int(cam.Height.get())) != (
                self.native_width, self.native_height
            ):
                raise RuntimeError("Set Width=2592 and Height=1944 in Vimba X Viewer.")

            if getattr(cam, "ExposureAuto", None) is not None:
                cam.ExposureAuto.set("Off")
            if getattr(cam, "GainAuto", None) is not None:
                cam.GainAuto.set("Off")
            if getattr(cam, "TriggerMode", None) is not None:
                cam.TriggerMode.set("Off")
            if getattr(cam, "AcquisitionMode", None) is not None:
                cam.AcquisitionMode.set("Continuous")

            # Start at the smallest exposure allowed by the current hardware.
            # This does NOT limit the optical irradiance on the sensor.
            exposure_range = tuple(float(x) for x in cam.ExposureTime.get_range())
            cam.ExposureTime.set(exposure_range[0])
            exposure_us = float(cam.ExposureTime.get())
            gain_feature = getattr(cam, "Gain", None)
            gain = float(gain_feature.get()) if gain_feature is not None else None

            self.model = cam.get_model()
            self.camera_id = cam.get_id()
            self.exposure_range = exposure_range
            self.exposure_us = exposure_us
            self.gain = gain
            self.cam = cam
            self._stack = stack.pop_all()
        return self

    def set_exposure(self, exposure_us):
        if self.cam is None:
            raise RuntimeError("Open the camera first.")
        value = float(exposure_us)
        low, high = self.exposure_range
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Exposure must be between {low:g} and {high:g} microseconds.")
        self.cam.ExposureTime.set(value)
        self.exposure_us = float(self.cam.ExposureTime.get())
        return self.exposure_us

    def read(self):
        """Return an independent H × W NumPy array of original digital counts."""
        if self.cam is None:
            raise RuntimeError("Open the camera first.")
        frame = self.cam.get_frame(timeout_ms=max(2000, int(self.exposure_us / 1000) + 2000))
        from vmbpy import FrameStatus
        if frame.get_status() != FrameStatus.Complete:
            raise RuntimeError(f"Incomplete frame: {frame.get_status()}")
        image = np.asarray(frame.as_numpy_ndarray())
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        if image.shape != (self.native_height, self.native_width):
            raise RuntimeError(f"Unexpected image shape: {image.shape}")
        if image.dtype != np.uint8:
            raise RuntimeError(f"Expected Mono8, got {image.dtype}.")
        return image.copy()

    def close(self):
        stack, self._stack = self._stack, None
        self.cam = None
        if stack is not None:
            stack.close()

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def list_cameras():
    """List connected Vimba cameras without opening them for image acquisition."""
    from vmbpy import VmbSystem
    with VmbSystem.get_instance() as vmb:
        return [(cam.get_model(), cam.get_id()) for cam in vmb.get_all_cameras()]


if __name__ == "__main__":
    try:
        devices = list_cameras()
        if not devices:
            print("No Vimba X cameras detected.")
        for model, camera_id in devices:
            print(f"Model: {model}\nID: {camera_id}")
    except Exception as exc:
        print(f"Camera discovery failed: {exc}")
        raise SystemExit(1)
