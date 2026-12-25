from __future__ import annotations

import ctypes
import importlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import CameraConfig
from src.models import CalibrationModel, CameraFrame, HardwareError
from src.sim_world import VirtualSampleWorld

logger = logging.getLogger(__name__)

_IS_SUCCESS = 0
_IS_WAIT = 0x0001
_IS_SET_DM_DIB = 1
_IS_CM_MONO8 = 6
_IS_CM_MONO12 = 26
_IS_EXPOSURE_CMD_SET_EXPOSURE = 12
_IS_SET_ENABLE_AUTO_GAIN = 0x8800
_IS_SET_ENABLE_AUTO_SHUTTER = 0x8802
_IS_SET_ENABLE_AUTO_FRAMERATE = 0x8806

DCX_DLL_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Windows\System32\uc480_64.dll"),
    Path(r"C:\Program Files\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib\uc480_64.dll"),
    Path(r"C:\Program Files\Thorlabs\Scientific Imaging\ThorCam\uc480_64.dll"),
    Path(r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib\uc480_64.dll"),
    Path(r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\ThorCam\uc480_64.dll"),
)


class _DCxSensorInfo(ctypes.Structure):
    _fields_ = [
        ("SensorID", ctypes.c_uint16),
        ("strSensorName", ctypes.c_char * 32),
        ("nColorMode", ctypes.c_char),
        ("nMaxWidth", ctypes.c_uint32),
        ("nMaxHeight", ctypes.c_uint32),
        ("bMasterGain", ctypes.c_int32),
        ("bRGain", ctypes.c_int32),
        ("bGGain", ctypes.c_int32),
        ("bBGain", ctypes.c_int32),
        ("bGlobShutter", ctypes.c_int32),
        ("wPixelSize", ctypes.c_uint16),
        ("nUpperLeftBayerPixel", ctypes.c_char),
        ("Reserved", ctypes.c_char * 13),
    ]


class ThorCamDriver:
    """Driver for Thorlabs scientific cameras (ThorCam) with high-speed NumPy simulation mode."""

    DEFAULT_REF_EXPOSURE_MS: float = 30.0
    SIM_PEDESTAL_ADU: float = 150.0
    SIM_BG_ILLUMINATION_ADU: float = 250.0
    SIM_READ_NOISE_ADU: float = 8.0

    def __init__(
        self,
        config: CameraConfig,
        calibration: CalibrationModel,
        sim_world: VirtualSampleWorld | None = None,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.calibration = calibration
        self.sim_world = sim_world

        self._lock = threading.RLock()
        self._connected: bool = False
        self._exposure_ms: float = float(config.exposure_ms)
        self._bit_depth: int = 16
        self._rng = np.random.default_rng(seed)

        self._sdk: Any = None
        self._camera: Any = None
        self._backend: str = "sim"  # "sim" | "tsi" | "dcx"
        self._dcx_dll: Any = None
        self._dcx_hcam: ctypes.c_uint32 | None = None
        self._dcx_mem_ptr: ctypes.c_void_p | None = None
        self._dcx_mem_id: ctypes.c_int | None = None
        self._dcx_width: int = 0
        self._dcx_height: int = 0
        self._dcx_bpp: int = 8
        self._dcx_pitch: int = 0
        self._dll_dir_handles: list[Any] = []
        self._registered_dll_dirs: set[str] = set()
        self._vignette_shape: tuple[int, int] | None = None
        self._vignette_map: np.ndarray | None = None
        self._sim_bg_key: tuple[int, int, float] | None = None
        self._sim_bg_map: np.ndarray | None = None

    def _register_thorlabs_dll_dirs(self) -> None:
        candidates = (
            Path(r"C:\Program Files\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib"),
            Path(r"C:\Program Files\Thorlabs\Scientific Imaging\ThorCam"),
            Path(r"C:\Program Files\Thorlabs\Scientific Imaging\Scientific Camera Support\Scientific_Camera_Interfaces\SDK\Native Toolkit\dlls\Native_64_lib"),
            Path(r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\DCx Camera Support\Develop\Lib"),
            Path(r"C:\Program Files (x86)\Thorlabs\Scientific Imaging\ThorCam"),
        )
        for d in candidates:
            if not d.is_dir():
                continue
            d_str = str(d)
            if d_str in self._registered_dll_dirs:
                continue
            if d_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    self._dll_dir_handles.append(os.add_dll_directory(d_str))
                    self._registered_dll_dirs.add(d_str)
                except OSError:
                    pass
            else:
                self._registered_dll_dirs.add(d_str)

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def exposure_ms(self) -> float:
        with self._lock:
            return self._exposure_ms

    @property
    def bit_depth(self) -> int:
        with self._lock:
            return self._bit_depth

    def __enter__(self) -> "ThorCamDriver":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()

    def connect(self) -> None:
        with self._lock:
            if self._connected:
                return

            if self.config.simulation:
                self._backend = "sim"
                self._bit_depth = 16
                self._connected = True
                return

            self._register_thorlabs_dll_dirs()
            tsi_err: str | None = None

            # 1) Try Thorlabs TSI SDK (Zelux / CS / Kiralux)
            try:
                tl_camera_mod = importlib.import_module("thorlabs_tsi_sdk.tl_camera")
                sdk = None
                camera = None
                try:
                    sdk = tl_camera_mod.TLCameraSDK()
                    available = sdk.discover_available_cameras()
                    if available:
                        camera = sdk.open_camera(available[0])
                        camera.exposure_time_us = int(round(self._exposure_ms * 1000.0))
                        camera.frames_per_trigger_zero_for_unlimited = 1
                        camera.image_poll_timeout_ms = max(2000, int(round(self._exposure_ms)) + 1500)
                        camera.arm(2)

                        self._bit_depth = int(getattr(camera, "bit_depth", 16))
                        w_px = int(getattr(camera, "image_width_pixels", self.config.width_px))
                        h_px = int(getattr(camera, "image_height_pixels", self.config.height_px))
                        self._sync_sensor_dimensions(w_px, h_px)
                        self._sdk = sdk
                        self._camera = camera
                        self._backend = "tsi"
                        self._connected = True
                        return
                    self._cleanup_real_handles(None, sdk)
                    tsi_err = "No TSI cameras detected"
                except Exception as exc:
                    self._cleanup_real_handles(camera, sdk)
                    tsi_err = str(exc)
            except ImportError:
                tsi_err = "thorlabs_tsi_sdk not installed"

            # 2) Fallback to Thorlabs DCx SDK (uc480_64.dll, e.g. DCC1545M / DCC3240)
            try:
                self._connect_dcx()
                self._backend = "dcx"
                self._connected = True
                return
            except Exception as dcx_exc:
                self._cleanup_dcx_handles()
                raise HardwareError(
                    f"No ThorCam devices detected (TSI: {tsi_err}; DCx uc480_64.dll: {dcx_exc})."
                ) from dcx_exc

    def _load_dcx_dll(self) -> Any:
        if not hasattr(ctypes, "WinDLL"):
            raise HardwareError("uc480_64.dll requires Windows.")
        search_candidates: list[str] = ["uc480_64.dll"]
        for dll_path in DCX_DLL_CANDIDATES:
            if dll_path.is_file():
                s = str(dll_path)
                if s not in search_candidates:
                    search_candidates.append(s)
        last_exc: Exception | None = None
        for candidate in search_candidates:
            try:
                cand_path = Path(candidate)
                if cand_path.is_absolute() and cand_path.parent.is_dir() and hasattr(os, "add_dll_directory"):
                    d_str = str(cand_path.parent)
                    if d_str not in self._registered_dll_dirs:
                        try:
                            self._dll_dir_handles.append(os.add_dll_directory(d_str))
                            self._registered_dll_dirs.add(d_str)
                        except OSError:
                            pass
                return ctypes.WinDLL(candidate)
            except OSError as exc:
                last_exc = exc
        raise HardwareError(f"Failed to load uc480_64.dll: {last_exc}") from last_exc

    def _connect_dcx(self) -> None:
        dll = self._load_dcx_dll()
        dll.is_InitCamera.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        dll.is_InitCamera.restype = ctypes.c_int
        dll.is_ExitCamera.argtypes = [ctypes.c_uint32]
        dll.is_ExitCamera.restype = ctypes.c_int
        dll.is_GetSensorInfo.argtypes = [ctypes.c_uint32, ctypes.POINTER(_DCxSensorInfo)]
        dll.is_GetSensorInfo.restype = ctypes.c_int
        dll.is_SetDisplayMode.argtypes = [ctypes.c_uint32, ctypes.c_int]
        dll.is_SetDisplayMode.restype = ctypes.c_int
        dll.is_SetColorMode.argtypes = [ctypes.c_uint32, ctypes.c_int]
        dll.is_SetColorMode.restype = ctypes.c_int
        dll.is_AllocImageMem.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
        ]
        dll.is_AllocImageMem.restype = ctypes.c_int
        dll.is_SetImageMem.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        dll.is_SetImageMem.restype = ctypes.c_int
        dll.is_FreeImageMem.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        dll.is_FreeImageMem.restype = ctypes.c_int
        dll.is_GetImageMemPitch.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_int)]
        dll.is_GetImageMemPitch.restype = ctypes.c_int
        dll.is_Exposure.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        dll.is_Exposure.restype = ctypes.c_int
        dll.is_FreezeVideo.argtypes = [ctypes.c_uint32, ctypes.c_int]
        dll.is_FreezeVideo.restype = ctypes.c_int
        if hasattr(dll, "is_SetAutoParameter"):
            dll.is_SetAutoParameter.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            dll.is_SetAutoParameter.restype = ctypes.c_int
        if hasattr(dll, "is_SetFrameRate"):
            dll.is_SetFrameRate.argtypes = [
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_double),
            ]
            dll.is_SetFrameRate.restype = ctypes.c_int

        hcam = ctypes.c_uint32(0)
        rc = dll.is_InitCamera(ctypes.byref(hcam), None)
        if rc != _IS_SUCCESS:
            raise HardwareError(f"is_InitCamera failed (code={rc})")

        self._dcx_dll = dll
        self._dcx_hcam = hcam

        sinfo = _DCxSensorInfo()
        rc = dll.is_GetSensorInfo(hcam, ctypes.byref(sinfo))
        if rc != _IS_SUCCESS or sinfo.nMaxWidth == 0 or sinfo.nMaxHeight == 0:
            raise HardwareError(f"is_GetSensorInfo failed (code={rc})")

        width = int(sinfo.nMaxWidth)
        height = int(sinfo.nMaxHeight)
        rc = dll.is_SetDisplayMode(hcam, _IS_SET_DM_DIB)
        if rc != _IS_SUCCESS:
            raise HardwareError(f"is_SetDisplayMode failed (code={rc})")

        # Try 12-bit mono first, fallback to 8-bit mono (DCC1545M is 8-bit)
        if dll.is_SetColorMode(hcam, _IS_CM_MONO12) == _IS_SUCCESS:
            bpp = 16
            self._bit_depth = 12
        elif dll.is_SetColorMode(hcam, _IS_CM_MONO8) == _IS_SUCCESS:
            bpp = 8
            self._bit_depth = 8
        else:
            raise HardwareError("Failed to set DCx monochrome color mode.")

        mem_ptr = ctypes.c_void_p()
        mem_id = ctypes.c_int(0)
        rc = dll.is_AllocImageMem(hcam, width, height, bpp, ctypes.byref(mem_ptr), ctypes.byref(mem_id))
        if rc != _IS_SUCCESS or not mem_ptr.value:
            raise HardwareError(f"is_AllocImageMem failed (code={rc})")
        self._dcx_mem_ptr = mem_ptr
        self._dcx_mem_id = mem_id
        self._dcx_width = width
        self._dcx_height = height
        self._dcx_bpp = bpp

        rc = dll.is_SetImageMem(hcam, mem_ptr, mem_id)
        if rc != _IS_SUCCESS:
            raise HardwareError(f"is_SetImageMem failed (code={rc})")

        bytes_per_px = 2 if bpp == 16 else 1
        min_pitch = width * bytes_per_px
        pitch = ctypes.c_int(min_pitch)
        rc = dll.is_GetImageMemPitch(hcam, ctypes.byref(pitch))
        if rc != _IS_SUCCESS or pitch.value < min_pitch:
            raise HardwareError(f"is_GetImageMemPitch failed (code={rc}, pitch={pitch.value})")
        self._dcx_pitch = int(pitch.value)

        self._disable_dcx_auto_params(dll, hcam)
        achieved = self._apply_dcx_exposure(dll, hcam, self._exposure_ms)
        self._exposure_ms = achieved
        self.config.exposure_ms = achieved
        self._sync_sensor_dimensions(width, height)

    def _disable_dcx_auto_params(self, dll: Any, hcam: ctypes.c_uint32) -> None:
        if not hasattr(dll, "is_SetAutoParameter"):
            return
        zero = ctypes.c_double(0.0)
        dummy = ctypes.c_double(0.0)
        for name, param in (
            ("AUTO_GAIN", _IS_SET_ENABLE_AUTO_GAIN),
            ("AUTO_SHUTTER", _IS_SET_ENABLE_AUTO_SHUTTER),
            ("AUTO_FRAMERATE", _IS_SET_ENABLE_AUTO_FRAMERATE),
        ):
            try:
                rc = dll.is_SetAutoParameter(hcam, param, ctypes.byref(zero), ctypes.byref(dummy))
                if rc != _IS_SUCCESS:
                    logger.debug("DCx is_SetAutoParameter(%s=0) returned code=%s", name, rc)
            except Exception as exc:
                logger.debug("DCx is_SetAutoParameter(%s=0) failed: %s", name, exc)

    def _apply_dcx_exposure(self, dll: Any, hcam: ctypes.c_uint32, target_ms: float) -> float:
        self._disable_dcx_auto_params(dll, hcam)
        new_fps_val = 0.0
        if hasattr(dll, "is_SetFrameRate"):
            # Lower FPS cap first so requested exposure (e.g. >= 80 ms) is not silently clamped by default frame time
            target_fps = max(0.05, min(100.0, 950.0 / max(1.0, float(target_ms))))
            new_fps = ctypes.c_double(0.0)
            try:
                fps_rc = dll.is_SetFrameRate(hcam, ctypes.c_double(target_fps), ctypes.byref(new_fps))
                new_fps_val = float(new_fps.value)
                if fps_rc != _IS_SUCCESS:
                    logger.warning(
                        "DCx is_SetFrameRate(%.3f) returned code=%s (new_fps=%.3f)",
                        target_fps,
                        fps_rc,
                        new_fps_val,
                    )
            except Exception as exc:
                logger.warning("DCx is_SetFrameRate(%.3f) failed: %s", target_fps, exc)

        exp_ms = ctypes.c_double(float(target_ms))
        rc = dll.is_Exposure(hcam, _IS_EXPOSURE_CMD_SET_EXPOSURE, ctypes.byref(exp_ms), ctypes.sizeof(exp_ms))
        if rc != _IS_SUCCESS:
            raise HardwareError(f"is_Exposure failed (code={rc})")
        achieved = float(exp_ms.value) if (exp_ms.value > 0.0 and np.isfinite(exp_ms.value)) else float(target_ms)
        if abs(achieved - float(target_ms)) > max(1.0, 0.05 * float(target_ms)):
            logger.warning(
                "ThorCam DCx exposure clamped: requested %.2f ms -> actual %.2f ms (fps=%.3f)",
                target_ms,
                achieved,
                new_fps_val,
            )
        return achieved

    def _sync_sensor_dimensions(self, width: int, height: int) -> None:
        self.config.width_px = int(width)
        self.config.height_px = int(height)
        old_w = int(self.calibration.image_width_px)
        old_h = int(self.calibration.image_height_px)
        if (old_w, old_h) != (width, height):
            if self.calibration.laser_center_px == (old_w * 0.5, old_h * 0.5):
                self.calibration.laser_center_px = (width * 0.5, height * 0.5)
            self.calibration.image_width_px = int(width)
            self.calibration.image_height_px = int(height)

    def _cleanup_dcx_handles(self) -> None:
        if self._dcx_dll is not None and self._dcx_hcam is not None:
            if self._dcx_mem_ptr is not None and self._dcx_mem_id is not None:
                try:
                    self._dcx_dll.is_FreeImageMem(self._dcx_hcam, self._dcx_mem_ptr, self._dcx_mem_id)
                except Exception:
                    pass
            try:
                self._dcx_dll.is_ExitCamera(self._dcx_hcam)
            except Exception:
                pass
        self._dcx_dll = None
        self._dcx_hcam = None
        self._dcx_mem_ptr = None
        self._dcx_mem_id = None
        self._dcx_pitch = 0

    def disconnect(self) -> None:
        with self._lock:
            if not self._connected and self._camera is None and self._sdk is None and self._dcx_hcam is None:
                return
            self._cleanup_real_handles(self._camera, self._sdk)
            self._cleanup_dcx_handles()
            self._camera = None
            self._sdk = None
            self._connected = False

    def set_exposure_ms(self, exposure_ms: float) -> None:
        val = float(exposure_ms)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"exposure_ms must be positive and finite, got {exposure_ms}")

        with self._lock:
            if not self.config.simulation and self._connected:
                if self._backend == "tsi" and self._camera is not None:
                    try:
                        self._camera.exposure_time_us = int(round(val * 1000.0))
                        self._camera.image_poll_timeout_ms = max(2000, int(round(val)) + 1500)
                        achieved_us = getattr(self._camera, "exposure_time_us", None)
                        self._exposure_ms = float(achieved_us) / 1000.0 if achieved_us else val
                        return
                    except Exception as exc:
                        raise HardwareError(f"Failed to set ThorCam exposure: {exc}") from exc
                elif self._backend == "dcx" and self._dcx_dll is not None and self._dcx_hcam is not None:
                    try:
                        achieved = self._apply_dcx_exposure(self._dcx_dll, self._dcx_hcam, val)
                        self._exposure_ms = achieved
                        self.config.exposure_ms = achieved
                        return
                    except HardwareError:
                        raise
                    except Exception as exc:
                        raise HardwareError(f"Failed to set DCx ThorCam exposure: {exc}") from exc
            self._exposure_ms = val

    def capture_frame(self, stage_x_um: float, stage_y_um: float) -> CameraFrame:
        with self._lock:
            if not self._connected:
                raise HardwareError("ThorCam is not connected. Call connect() before capture_frame().")

            if self.config.simulation:
                return self._capture_simulated_frame(float(stage_x_um), float(stage_y_um))
            if self._backend == "dcx":
                return self._capture_dcx_frame(float(stage_x_um), float(stage_y_um))
            return self._capture_real_frame(float(stage_x_um), float(stage_y_um))

    def _capture_dcx_frame(self, stage_x_um: float, stage_y_um: float) -> CameraFrame:
        assert self._dcx_dll is not None and self._dcx_hcam is not None and self._dcx_mem_ptr is not None
        rc = _IS_SUCCESS
        for attempt in range(3):
            rc = self._dcx_dll.is_FreezeVideo(self._dcx_hcam, _IS_WAIT)
            if rc == _IS_SUCCESS:
                break
            if attempt < 2:
                time.sleep(0.06)
        if rc != _IS_SUCCESS:
            raise HardwareError(f"DCx is_FreezeVideo failed after retries (code={rc})")
        bytes_per_px = 2 if self._dcx_bpp == 16 else 1
        row_bytes = self._dcx_width * bytes_per_px
        pitch = self._dcx_pitch if self._dcx_pitch >= row_bytes else row_bytes
        nbytes = pitch * self._dcx_height
        if not self._dcx_mem_ptr.value:
            raise HardwareError("DCx image buffer pointer is NULL.")
        dtype = np.uint16 if bytes_per_px == 2 else np.uint8
        raw_c_buf = (ctypes.c_uint8 * nbytes).from_address(self._dcx_mem_ptr.value)
        raw_view = np.ctypeslib.as_array(raw_c_buf)
        if pitch == row_bytes:
            arr = raw_view.view(dtype).reshape((self._dcx_height, self._dcx_width))
            image = arr.astype(np.uint16, copy=True)
        else:
            rows = raw_view.reshape((self._dcx_height, pitch))
            packed = np.ascontiguousarray(rows[:, :row_bytes])
            arr = packed.view(dtype).reshape((self._dcx_height, self._dcx_width))
            image = arr.astype(np.uint16, copy=True)
        return CameraFrame(
            image=image,
            stage_x_um=stage_x_um,
            stage_y_um=stage_y_um,
            exposure_ms=self._exposure_ms,
            timestamp=time.time(),
            bit_depth=self._bit_depth,
        )

    def _capture_real_frame(self, stage_x_um: float, stage_y_um: float) -> CameraFrame:
        try:
            self._camera.issue_software_trigger()
            raw_frame = self._camera.get_pending_frame_or_null()
            if raw_frame is None:
                raise HardwareError("Timed out waiting for ThorCam frame.")
            buf = np.copy(raw_frame.image_buffer)
            if buf.ndim == 1:
                h = int(self._camera.image_height_pixels)
                w = int(self._camera.image_width_pixels)
                buf = buf.reshape((h, w))
            image = buf.astype(np.uint16, copy=False)
            return CameraFrame(
                image=image,
                stage_x_um=stage_x_um,
                stage_y_um=stage_y_um,
                exposure_ms=self._exposure_ms,
                timestamp=time.time(),
                bit_depth=self._bit_depth,
            )
        except HardwareError:
            raise
        except Exception as exc:
            raise HardwareError(f"Failed to capture frame from ThorCam: {exc}") from exc

    def _get_vignette(self, height: int, width: int) -> np.ndarray:
        if self._vignette_shape == (height, width) and self._vignette_map is not None:
            return self._vignette_map

        yy = np.linspace(-1.0, 1.0, height, dtype=np.float64)[:, None]
        xx = np.linspace(-1.0, 1.0, width, dtype=np.float64)[None, :]
        r2 = xx * xx + yy * yy
        vignette = 0.90 + 0.10 * np.exp(-0.5 * r2 / 0.8)
        self._vignette_shape = (height, width)
        self._vignette_map = vignette
        return vignette

    def _get_sim_background(self, height: int, width: int, exposure_scale: float) -> np.ndarray:
        key = (height, width, float(exposure_scale))
        if self._sim_bg_key == key and self._sim_bg_map is not None:
            return self._sim_bg_map
        vignette = self._get_vignette(height, width)
        bg = (
            self.SIM_PEDESTAL_ADU + (self.SIM_BG_ILLUMINATION_ADU * exposure_scale) * vignette
        ).astype(np.float32)
        self._sim_bg_key = key
        self._sim_bg_map = bg
        return bg

    def _capture_simulated_frame(self, stage_x_um: float, stage_y_um: float) -> CameraFrame:
        h = int(self.config.height_px)
        w = int(self.config.width_px)
        exposure_scale = (self._exposure_ms / self.DEFAULT_REF_EXPOSURE_MS) * float(self.config.gain)

        img = self._get_sim_background(h, w, exposure_scale).copy()

        if self.sim_world is not None:
            emitters = self.sim_world.get_emitters_snapshot()
            if emitters:
                m = np.array(self.calibration.pixel_to_stage_matrix, dtype=np.float64)
                m00, m01 = float(m[0, 0]), float(m[0, 1])
                m10, m11 = float(m[1, 0]), float(m[1, 1])
                sv = np.linalg.svd(m, compute_uv=False)
                min_scale = max(float(sv[-1]), 1e-6)

                for em in emitters:
                    if em.scatter_amplitude <= 0.0 or em.scatter_sigma_um <= 0.0:
                        continue
                    u_em, v_em = self.calibration.stage_to_pixel(
                        em.x_um, em.y_um, stage_x_um, stage_y_um
                    )
                    r_px = int(np.ceil(5.0 * em.scatter_sigma_um / min_scale)) + 1
                    x0 = max(0, int(np.floor(u_em)) - r_px)
                    x1 = min(w, int(np.ceil(u_em)) + r_px + 1)
                    y0 = max(0, int(np.floor(v_em)) - r_px)
                    y1 = min(h, int(np.ceil(v_em)) + r_px + 1)
                    if x0 >= x1 or y0 >= y1:
                        continue

                    du = np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(u_em)
                    dv = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(v_em)
                    dx = np.float32(m00) * du + np.float32(m01) * dv
                    dy = np.float32(m10) * du + np.float32(m11) * dv
                    inv_2s2 = np.float32(0.5 / (em.scatter_sigma_um * em.scatter_sigma_um))
                    amp = np.float32(em.scatter_amplitude * exposure_scale)
                    img[y0:y1, x0:x1] += amp * np.exp(-(dx * dx + dy * dy) * inv_2s2)

        if float(np.min(img)) >= 50.0:
            # High-mean regime (pedestal=150 ADU): float32 Gaussian shot+read noise matches Poisson+Normal closely
            read_var = np.float32(self.SIM_READ_NOISE_ADU * self.SIM_READ_NOISE_ADU)
            sigma = np.sqrt(img + read_var, dtype=np.float32)
            noise = self._rng.standard_normal(size=(h, w), dtype=np.float32)
            noise *= sigma
            img += noise
            np.rint(img, out=img)
            np.clip(img, 0.0, 65535.0, out=img)
            frame_u16 = img.astype(np.uint16)
        else:
            shot_noisy = self._rng.poisson(np.maximum(img, 0.0)).astype(np.float32)
            read_noise = self._rng.standard_normal(size=(h, w), dtype=np.float32) * np.float32(
                self.SIM_READ_NOISE_ADU
            )
            shot_noisy += read_noise
            np.rint(shot_noisy, out=shot_noisy)
            np.clip(shot_noisy, 0.0, 65535.0, out=shot_noisy)
            frame_u16 = shot_noisy.astype(np.uint16)

        return CameraFrame(
            image=frame_u16,
            stage_x_um=stage_x_um,
            stage_y_um=stage_y_um,
            exposure_ms=self._exposure_ms,
            timestamp=time.time(),
            bit_depth=16,
        )

    @staticmethod
    def _cleanup_real_handles(camera: Any, sdk: Any) -> None:
        if camera is not None:
            try:
                camera.disarm()
            except Exception:
                pass
            try:
                camera.dispose()
            except Exception:
                pass
        if sdk is not None:
            try:
                sdk.dispose()
            except Exception:
                pass
