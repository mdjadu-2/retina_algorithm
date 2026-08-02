"""
retina.py
---------
Core engine that emulates the outer retina up to the Outer Plexiform Layer (OPL).

Biology -> code map:
    Cones (L, M, S)        -> RGB linearised, then HPE RGB->LMS matrix
    Rods (luminance)       -> the (L + M) achromatic channel
    Photoreceptor response -> log compression + fast temporal low-pass (IIR)
    Horizontal cells       -> wide spatial Gaussian + slow temporal low-pass (IIR)
    OPL junction           -> centre (photoreceptor) minus weighted surround
                              (horizontal) == weighted Difference of Gaussians
    Colour opponency       -> point-wise cone differences with divisive gain control
    ON / OFF bipolar       -> half-wave rectification: max(0, x) and max(0, -x)

The class holds state (self.P, self.H) BETWEEN calls to process(). That persistent
state is what makes a neuron "continuous": it remembers its previous activation.
Setting alpha = 1.0 (static=True) collapses the temporal filter to a pass-through,
so the static Difference of Gaussians is simply the limit of this model as the
membrane time constant -> 0.

BACKENDS
--------
The same algorithm runs on two backends:
    "numpy" : NumPy + OpenCV on the CPU (proven, always available)
    "torch" : PyTorch on a CUDA GPU (same maths, separable conv2d blurs)
backend="auto" (the default) uses the GPU when torch AND CUDA are both available,
and otherwise falls back to NumPy. Note the fallback is NumPy, not torch-on-CPU:
OpenCV's CPU kernels are heavily optimised and generally beat torch on the CPU for
these operations.
"""

import time

import numpy as np
import cv2

# Torch is optional. The module must import and run on machines without it.
try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except Exception:                      # pragma: no cover - depends on environment
    torch = None
    F = None
    _TORCH_AVAILABLE = False


def cuda_available():
    """True only if torch is installed AND a usable CUDA device is present."""
    if not _TORCH_AVAILABLE:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def describe_backend(backend):
    """Human-readable description of the selected backend, for reports."""
    if backend == "torch":
        try:
            return f"torch / CUDA ({torch.cuda.get_device_name(0)})"
        except Exception:
            return "torch / CUDA"
    return "numpy + OpenCV (CPU)"


# ----------------------------------------------------------------------
# Colour space: sRGB -> linear -> LMS (Hunt-Pointer-Estevez)
# ----------------------------------------------------------------------
# sRGB(linear) -> XYZ (D65)
_M_RGB2XYZ = np.array([
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
], dtype=np.float32)

# XYZ -> LMS (Hunt-Pointer-Estevez)
_M_XYZ2LMS = np.array([
    [ 0.4002, 0.7076, -0.0808],
    [-0.2263, 1.1653,  0.0457],
    [ 0.0000, 0.0000,  0.9182],
], dtype=np.float32)

# Precompute the combined RGB(linear) -> LMS matrix once.
_M_RGB2LMS = (_M_XYZ2LMS @ _M_RGB2XYZ).astype(np.float32)


def _srgb_to_linear(c):
    """Undo the sRGB gamma. Input/output in [0, 1] float32."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


# The sRGB gamma curve is a FIXED transduction function and the incoming frame is
# uint8, so there are only 256 possible input values. We precompute the linearised
# value for each of them once at import time and then do a table lookup per pixel
# instead of evaluating a power function per pixel per frame. Numerically identical
# (verified), and measured ~1.8x faster on what used to be the most expensive stage.
_SRGB_LUT = _srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)


def _gaussian_kernel1d(sigma, dtype=np.float32):
    """1-D Gaussian kernel matching OpenCV's default radius rule."""
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    k /= k.sum()
    return k.astype(dtype)


class Retina:
    """
    Stateful retina model. Call process(frame_bgr) once per frame.

    Parameters
    ----------
    sigma_center : float
        Spatial spread of the photoreceptor centre (small, a cone footprint).
    sigma_surround : float
        Spatial spread of the horizontal-cell surround (large). This is the lateral
        pooling that creates the inhibitory surround.
    surround_weight : float
        Strength of the inhibitory surround, below 1.0. Real horizontal-cell feedback
        is strong but incomplete; a weight of exactly 1.0 would force every flat
        interior to zero (a pure edge map), whereas w < 1.0 leaves the residual
        regional response a real retina has.
    alpha_photo : float
        Temporal leak rate of the photoreceptor. Closer to 1.0 = faster.
    alpha_horiz : float
        Temporal leak rate of the horizontal cell. Must be < alpha_photo so the
        surround LAGS the centre -- that lag is what produces ON/OFF transients.
    static : bool
        If True, both leak rates are forced to 1.0, collapsing the temporal filter
        to a pass-through. Use for still-image spatial tests.
    profile : bool
        If True, record per-stage timings in self.timings each frame.
    backend : {"auto", "numpy", "torch"}
        Compute backend. "auto" picks torch+CUDA when available, else numpy.
    """

    def __init__(
        self,
        sigma_center: float = 1.0,
        sigma_surround: float = 4.0,
        surround_weight: float = 0.85,
        alpha_photo: float = 0.6,
        alpha_horiz: float = 0.1,
        static: bool = False,
        profile: bool = False,
        backend: str = "auto",
    ):
        self.sigma_center = sigma_center
        self.sigma_surround = sigma_surround
        self.surround_weight = surround_weight

        if static:
            self.alpha_photo = 1.0
            self.alpha_horiz = 1.0
        else:
            self.alpha_photo = alpha_photo
            self.alpha_horiz = alpha_horiz
        self.static = static

        # ---- backend selection ----
        requested = backend
        if backend == "auto":
            backend = "torch" if cuda_available() else "numpy"
        elif backend == "torch" and not cuda_available():
            # Explicitly asked for torch but no CUDA: fall back rather than crash.
            backend = "numpy"
        self.backend = backend
        self.requested_backend = requested

        if self.backend == "torch":
            self.device = torch.device("cuda")
            # Constants live on the device so they are not re-uploaded each frame.
            self._t_lut = torch.from_numpy(_SRGB_LUT).to(self.device)
            self._t_mat = torch.from_numpy(_M_RGB2LMS).to(self.device)
            self._t_kern = {}          # sigma -> 1-D kernel tensor, built lazily
        else:
            self.device = None

        # Persistent temporal state, initialised lazily on the first frame.
        self.P = None   # photoreceptor state   (H, W, 3) for L, M, S
        self.H = None   # horizontal-cell state (H, W, 3)

        # ---- profiling state ----
        self.profile = profile
        self.timings = {}
        self.timing_totals = {}
        self.timing_frames = 0

    # ------------------------------------------------------------------
    def reset(self):
        """Clear temporal memory (e.g. between two different videos)."""
        self.P = None
        self.H = None

    def average_timings(self):
        """Mean per-stage milliseconds across all profiled frames."""
        if self.timing_frames == 0:
            return {}
        return {k: v / self.timing_frames for k, v in self.timing_totals.items()}

    def reset_timings(self):
        self.timing_totals = {}
        self.timing_frames = 0

    def _sync(self):
        """Make GPU work finish before we read a clock. Without this, CUDA's
        asynchronous execution would produce meaninglessly fast timings."""
        if self.backend == "torch":
            torch.cuda.synchronize()

    # ------------------------------------------------------------------
    # NumPy helpers
    # ------------------------------------------------------------------
    def _to_lms_np(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        lin = _SRGB_LUT[rgb]                       # table lookup, no per-pixel pow()
        h, w, _ = lin.shape
        return (lin.reshape(-1, 3) @ _M_RGB2LMS.T).reshape(h, w, 3)

    @staticmethod
    def _blur_np(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigmaX=sigma)

    # ------------------------------------------------------------------
    # Torch helpers
    # ------------------------------------------------------------------
    def _kernel(self, sigma):
        if sigma not in self._t_kern:
            k = torch.from_numpy(_gaussian_kernel1d(sigma)).to(self.device)
            self._t_kern[sigma] = k
        return self._t_kern[sigma]

    def _to_lms_t(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        idx = torch.from_numpy(rgb.astype(np.int64)).to(self.device)
        lin = self._t_lut[idx]                     # (H, W, 3) linear light
        return lin @ self._t_mat.T                 # (H, W, 3) LMS

    def _blur_t(self, x, sigma):
        """Separable Gaussian blur via two 1-D convolutions -- the same
        decomposition OpenCV uses internally, and the fast way on a GPU."""
        k = self._kernel(sigma)
        r = (k.numel() - 1) // 2
        if x.dim() == 3:                           # (H, W, C) -> (C, 1, H, W)
            t = x.permute(2, 0, 1).unsqueeze(1)
        else:                                      # (H, W) -> (1, 1, H, W)
            t = x.unsqueeze(0).unsqueeze(0)
        kh = k.view(1, 1, 1, -1)
        kv = k.view(1, 1, -1, 1)
        t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="reflect"), kh)
        t = F.conv2d(F.pad(t, (0, 0, r, r), mode="reflect"), kv)
        if x.dim() == 3:
            return t.squeeze(1).permute(1, 2, 0)
        return t.squeeze(0).squeeze(0)

    # ------------------------------------------------------------------
    def process(self, frame_bgr):
        """
        Run one frame through the retina.

        Returns a dict of float32 NumPy images (regardless of backend):
            'lms'          : cone excitations (H, W, 3)
            'photo'        : photoreceptor state after log + temporal filter
            'horizontal'   : horizontal-cell state (blurred, slow)
            'opl_achrom'   : achromatic OPL (luminance centre-surround)
            'opl_rg'       : red-green opponent OPL
            'opl_by'       : blue-yellow opponent OPL
            'rg_solid' / 'by_solid' : opponent signals filling coloured regions
            'rg_edge'  / 'by_edge'  : opponent colour edges (colour lateral inhibition)
            'on_achrom' / 'off_achrom' : ON and OFF bipolar populations

        With profile=True, self.timings holds this frame's per-stage milliseconds.
        """
        if self.backend == "torch":
            return self._process_torch(frame_bgr)
        return self._process_numpy(frame_bgr)

    # ------------------------------------------------------------------
    def _process_numpy(self, frame_bgr):
        prof = self.profile
        _t = time.perf_counter
        if prof:
            t0 = _t()

        lms = self._to_lms_np(frame_bgr)
        if prof:
            t1 = _t()

        # --- Photoreceptor: log compression + fast temporal low-pass ---
        photo_in = np.log1p(lms)
        if self.P is None:
            self.P = photo_in.copy()
        else:
            self.P += self.alpha_photo * (photo_in - self.P)
        if prof:
            t2 = _t()

        # --- Horizontal cell: wide spatial pooling + slow temporal low-pass ---
        H_spatial = self._blur_np(self.P, self.sigma_surround)
        if self.H is None:
            self.H = H_spatial.copy()
        else:
            self.H += self.alpha_horiz * (H_spatial - self.H)
        if prof:
            t3 = _t()

        # --- Photoreceptor centre: small spatial spread (cone footprint) ---
        P_center = self._blur_np(self.P, self.sigma_center)
        if prof:
            t4 = _t()

        PL, PM, PS = P_center[..., 0], P_center[..., 1], P_center[..., 2]
        HL, HM = self.H[..., 0], self.H[..., 1]
        w = self.surround_weight

        # --- Achromatic pathway: weighted centre - surround (DoG) ---
        opl_achrom = (PL + PM) - w * (HL + HM)
        if prof:
            t5 = _t()

        # --- Chromatic pathways ---
        # Point-wise cone differences cancel the ADDITIVE luminance component; the
        # divisive term is retinal GAIN CONTROL, making the response encode the RATIO
        # of cone excitations so the same hue at half the light level gives the same
        # answer. (Measured: response ratio for one hue at two brightness levels went
        # from 4.11x un-normalised to 1.00x normalised, signs preserved.)
        eps = 1e-4
        rg_solid = (PL - PM) / (PL + PM + eps)
        by_solid = (PS - 0.5 * (PL + PM)) / (PL + PM + PS + eps)

        rg_edge = rg_solid - w * self._blur_np(rg_solid, self.sigma_surround)
        by_edge = by_solid - w * self._blur_np(by_solid, self.sigma_surround)
        opl_rg, opl_by = rg_solid, by_solid
        if prof:
            t6 = _t()

        # --- ON / OFF bipolar split (half-wave rectification) ---
        on_achrom = np.maximum(0.0, opl_achrom)
        off_achrom = np.maximum(0.0, -opl_achrom)
        if prof:
            t7 = _t()
            self._record(t0, t1, t2, t3, t4, t5, t6, t7)

        return {
            "lms": lms, "photo": self.P, "horizontal": self.H,
            "opl_achrom": opl_achrom, "opl_rg": opl_rg, "opl_by": opl_by,
            "rg_solid": rg_solid, "by_solid": by_solid,
            "rg_edge": rg_edge, "by_edge": by_edge,
            "on_achrom": on_achrom, "off_achrom": off_achrom,
        }

    # ------------------------------------------------------------------
    def _process_torch(self, frame_bgr):
        prof = self.profile
        _t = time.perf_counter
        if prof:
            self._sync(); t0 = _t()

        lms = self._to_lms_t(frame_bgr)
        if prof:
            self._sync(); t1 = _t()

        photo_in = torch.log1p(lms)
        if self.P is None:
            self.P = photo_in.clone()
        else:
            self.P += self.alpha_photo * (photo_in - self.P)
        if prof:
            self._sync(); t2 = _t()

        H_spatial = self._blur_t(self.P, self.sigma_surround)
        if self.H is None:
            self.H = H_spatial.clone()
        else:
            self.H += self.alpha_horiz * (H_spatial - self.H)
        if prof:
            self._sync(); t3 = _t()

        P_center = self._blur_t(self.P, self.sigma_center)
        if prof:
            self._sync(); t4 = _t()

        PL, PM, PS = P_center[..., 0], P_center[..., 1], P_center[..., 2]
        HL, HM = self.H[..., 0], self.H[..., 1]
        w = self.surround_weight

        opl_achrom = (PL + PM) - w * (HL + HM)
        if prof:
            self._sync(); t5 = _t()

        eps = 1e-4
        rg_solid = (PL - PM) / (PL + PM + eps)
        by_solid = (PS - 0.5 * (PL + PM)) / (PL + PM + PS + eps)
        rg_edge = rg_solid - w * self._blur_t(rg_solid, self.sigma_surround)
        by_edge = by_solid - w * self._blur_t(by_solid, self.sigma_surround)
        opl_rg, opl_by = rg_solid, by_solid
        if prof:
            self._sync(); t6 = _t()

        on_achrom = torch.clamp(opl_achrom, min=0.0)
        off_achrom = torch.clamp(-opl_achrom, min=0.0)
        if prof:
            self._sync(); t7 = _t()

        # Bring results back to the CPU so callers (display, matplotlib) are
        # backend-agnostic. The persistent state P/H stays on the GPU.
        # This transfer is timed as its own stage: on a GPU it is a substantial
        # share of the per-frame cost, and leaving it outside the breakdown would
        # make the per-stage numbers fail to add up to the measured total.
        n = lambda x: x.detach().cpu().numpy()
        result = {
            "lms": n(lms), "photo": n(self.P), "horizontal": n(self.H),
            "opl_achrom": n(opl_achrom), "opl_rg": n(opl_rg), "opl_by": n(opl_by),
            "rg_solid": n(rg_solid), "by_solid": n(by_solid),
            "rg_edge": n(rg_edge), "by_edge": n(by_edge),
            "on_achrom": n(on_achrom), "off_achrom": n(off_achrom),
        }
        if prof:
            self._sync(); t8 = _t()
            self._record(t0, t1, t2, t3, t4, t5, t6, t7, t8)
        return result

    # ------------------------------------------------------------------
    def _record(self, t0, t1, t2, t3, t4, t5, t6, t7, t8=None):
        ms = 1000.0
        end = t8 if t8 is not None else t7
        self.timings = {
            "rgb_to_lms":    (t1 - t0) * ms,
            "photoreceptor": (t2 - t1) * ms,
            "horizontal":    (t3 - t2) * ms,
            "center":        (t4 - t3) * ms,
            "opl_achrom":    (t5 - t4) * ms,
            "opl_chroma":    (t6 - t5) * ms,
            "on_off":        (t7 - t6) * ms,
            "total":         (end - t0) * ms,
        }
        if t8 is not None:
            # GPU -> host copy of the output channels (torch backend only). On a GPU
            # this is a significant share of the frame cost, so it is reported rather
            # than hidden.
            self.timings["device_to_host"] = (t8 - t7) * ms
        for k, v in self.timings.items():
            self.timing_totals[k] = self.timing_totals.get(k, 0.0) + v
        self.timing_frames += 1