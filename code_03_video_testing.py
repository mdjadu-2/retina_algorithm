"""
code_03_video_testing.py
------------------------
Temporal test for the retina model, run on a video file or webcam.

This is where temporal dynamics become meaningful: the input varies in time, so
the photoreceptor / horizontal-cell IIR state produces real transients. When
something moves or the scene changes, the OPL response bursts and then settles as
the slow horizontal cell catches up to the fast photoreceptor.

Modes
-----
Default (display) : 2x3 grid. Top row    -- input, ON bipolar, OFF bipolar.
                              Bottom row -- OPL achromatic, red-green, blue-yellow.
                    Grouped for comparison: the three OPL channels sit together so
                    they can be scanned across, and ON/OFF sit side by side.
Key 't'           : toggle a static-vs-dynamic comparison (two retinas, same
                    input, achromatic OPL side by side). Static reacts instantly
                    and flatly; dynamic shows the temporal transient. This is the
                    visual proof of continuous behaviour.
Key 'q' / ESC     : quit.

Command line
------------
--source          : '0' for webcam, or a path to a video file.
--height          : processing height; receptive fields are defined in pixels, so
                    a fixed processing height keeps them physically consistent.
--backend         : auto | numpy | torch  (auto uses the GPU when available)
--save            : record exactly what is displayed (grid + information panel) to
                    ./outputs/videos/retina_output_<source>.mp4. Recorded at the
                    SOURCE frame rate, because the model's time constants are
                    per-frame: one output frame is one tick of the scene timeline
                    however long it took to compute. Works with --benchmark too,
                    which is the fast way to render a whole video, since the GUI is
                    skipped. The reported ALGORITHM FPS excludes compositing and
                    encoding, so it is the same with or without --save.
--benchmark       : headless timing, no rendering. Shows a progress bar and reports
                    per-stage milliseconds plus the algorithm-only FPS.
--max-frames      : cap the number of frames processed in benchmark mode.
"""

import os
import time
import argparse
import cv2
import numpy as np

from retina import Retina, cuda_available, describe_backend


# Fixed display window. The composed grid is scaled to fit this box, so the window
# is the same size on any monitor and never overflows the screen. Fewer pixels also
# reach the GUI, which lowers display overhead. This is presentation only -- the
# retina always runs at the full --height, so the algorithm and its FPS are
# unaffected by the window size.
WINDOW_NAME = "Retina OPL"
DISPLAY_MAX_W = 1600
DISPLAY_MAX_H = 900

# Panel border. Violet is deliberately chosen: the channels themselves render in
# red, green, blue, yellow, white, black and grey, so violet is the one hue that
# never appears in the content and stays legible against both a bright achromatic
# panel and a near-black OFF panel.
BORDER_BGR = (170, 60, 140)
BORDER_PX = 2

# Profiling in the live view is sampled every Nth frame. On the GPU, timing a stage
# requires a cuda synchronise, which removes the asynchronous overlap between
# stages; sampling keeps that cost to roughly 1/N of frames while still updating
# the bars several times a second. The --benchmark numbers are the clean ones.
PROFILE_EVERY = 10

# Where saved runs are written, and the prefix applied to the source file name.
OUTPUT_VIDEO_DIR = "./outputs/videos"
OUTPUT_PREFIX = "retina_output_"
FALLBACK_SAVE_FPS = 30.0


def open_source(source: str):
    """Return a VideoCapture for a webcam index or a file path."""
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def confirm_webcam_use(source: str) -> bool:
    """Ask for explicit confirmation before starting webcam capture."""
    if not source.isdigit():
        return True
    try:
        ans = input(f"Source '{source}' is a webcam. Start capture? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


def resize_keep_aspect(frame, target_h):
    """Scale to a fixed processing height, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if h <= 0:
        return frame
    scale = target_h / float(h)
    return cv2.resize(frame, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)


def fit_to_window(grid, max_w=DISPLAY_MAX_W, max_h=DISPLAY_MAX_H):
    """Scale a composed grid down to fit the fixed display box (never scales up)."""
    h, w = grid.shape[:2]
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    if scale < 1.0:
        grid = cv2.resize(grid, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)
    return grid


def to_display(img_float, diverging=True):
    """Normalise a float channel to a BGR uint8 image for display (greyscale)."""
    if diverging:
        m = max(abs(float(img_float.min())), abs(float(img_float.max())), 1e-6)
        norm = (img_float / m) * 127.5 + 127.5
    else:
        norm = cv2.normalize(img_float, None, 0, 255, cv2.NORM_MINMAX)
    u8 = np.clip(norm, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def to_opponent_display(img_float, pos_bgr, neg_bgr):
    """
    Map a signed opponent channel to its two opponent colours: positive values
    towards pos_bgr, negative towards neg_bgr, zero to dark grey. This is why the
    chromatic channels render in colour rather than as grey magnitude images.

    Implementation note: the obvious version (allocate float (H, W, 3) buffers and
    broadcast-multiply) measured as ~76% of the whole per-frame compositing cost.
    This version scales once into an int8 range and builds each output channel with
    a single fused operation, which keeps the allocations small.
    """
    m = max(abs(float(img_float.min())), abs(float(img_float.max())), 1e-6)
    t = np.clip(img_float * (1.0 / m), -1.0, 1.0).astype(np.float32)
    pos = np.maximum(t, 0.0)
    neg = np.maximum(-t, 0.0)

    h, w = img_float.shape
    out = np.empty((h, w, 3), np.uint8)
    for ch in range(3):
        base = 32.0
        val = base + pos * (pos_bgr[ch] - base) + neg * (neg_bgr[ch] - base)
        out[..., ch] = np.clip(val, 0, 255).astype(np.uint8)
    return out


def build_output_path(source):
    """./outputs/videos/retina_output_<source name>.mp4"""
    os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
    stem = "webcam" if source.isdigit() else os.path.splitext(os.path.basename(source))[0]
    return os.path.join(OUTPUT_VIDEO_DIR, f"{OUTPUT_PREFIX}{stem}.mp4")


def writer_fps(cap):
    """
    Frame rate to record at.

    The model's time constants (alpha_photo, alpha_horiz) are defined PER FRAME, so
    one output frame is one tick of the scene's timeline no matter how long it took
    to compute. Recording at the SOURCE frame rate therefore reproduces the real
    temporal behaviour on playback; recording at the processing rate would stretch
    or compress it. Webcams and files with a broken FPS header fall back to 30.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1e-3 or fps != fps or fps > 240:
        return FALLBACK_SAVE_FPS
    return float(fps)


def print_progress(n, total, elapsed):
    """Single-line progress for the headless benchmark (no extra dependency)."""
    rate = n / elapsed if elapsed > 0 else 0.0
    if total and total > 0:
        frac = min(n / float(total), 1.0)
        filled = int(30 * frac)
        bar = "#" * filled + "-" * (30 - filled)
        eta = (total - n) / rate if rate > 0 else 0.0
        msg = (f"\r  [{bar}] {n}/{total} ({frac*100:5.1f}%)  "
               f"{rate:5.1f} fps wall  ETA {eta:5.1f}s")
    else:
        msg = f"\r  frames: {n}   {rate:5.1f} fps wall"
    print(msg, end="", flush=True)


def add_border(img):
    """Draw a border around a panel so the six panels stay visually separated."""
    return cv2.copyMakeBorder(img, BORDER_PX, BORDER_PX, BORDER_PX, BORDER_PX,
                              cv2.BORDER_CONSTANT, value=BORDER_BGR)


_INFO_CACHE = {"key": None, "panel": None}


def build_info_panel(width, retina, fps_display, fps_algo, proc_w, proc_h):
    """
    Render the information strip drawn under the grid: backend, processing size,
    model parameters, measured timings, and a per-stage bar chart. This makes a
    single screenshot self-documenting -- it states what was run and how fast.
    """
    # The panel is redrawn only when its contents actually change. The per-stage
    # figures update just once every PROFILE_EVERY frames, and the FPS readouts are
    # rounded to one decimal, so most frames can reuse the previous bitmap. Drawing
    # this panel is a large share of the per-frame compositing cost, so caching it
    # meaningfully speeds up rendering and recording.
    key = (width, retina.timing_frames, round(fps_display, 1), round(fps_algo, 1),
           proc_w, proc_h, retina.backend)
    if _INFO_CACHE["key"] == key and _INFO_CACHE["panel"] is not None:
        return _INFO_CACHE["panel"]

    h = 270
    panel = np.full((h, width, 3), 24, np.uint8)
    ftype = cv2.FONT_HERSHEY_SIMPLEX
    white, grey, accent = (235, 235, 235), (170, 170, 170), (170, 60, 140)

    cv2.line(panel, (0, 0), (width, 0), BORDER_BGR, 4)
    cv2.putText(panel, "RETINA OPL - run information", (16, 30), ftype, 0.6, accent, 1, cv2.LINE_AA)

    lines = [
        f"backend      : {describe_backend(retina.backend)}",
        f"processing   : {proc_w} x {proc_h} px  (window scaling is display only)",
        f"parameters   : sigma_c={retina.sigma_center}  sigma_s={retina.sigma_surround}  "
        f"w={retina.surround_weight}  a_photo={retina.alpha_photo}  a_horiz={retina.alpha_horiz}",
    ]
    y = 58
    for ln in lines:
        cv2.putText(panel, ln, (16, y), ftype, 0.45, white, 1, cv2.LINE_AA)
        y += 22

    stages = retina.average_timings()
    total_ms = stages.get("total", 0.0)
    cv2.putText(panel,
                f"retina       : {total_ms:6.2f} ms/frame   ->  {fps_algo:5.1f} FPS algorithm"
                f"      {fps_display:5.1f} FPS end-to-end (incl. display)",
                (16, y), ftype, 0.45, white, 1, cv2.LINE_AA)

    # --- per-stage bars ---
    if stages and total_ms > 0:
        order = [k for k in ["rgb_to_lms", "photoreceptor", "horizontal", "center",
                             "opl_achrom", "opl_chroma", "on_off"] if k in stages]
        x0, y0, bar_h, gap = 150, y + 22, 12, 5
        bar_max = min(width - x0 - 190, 620)
        peak = max(stages[k] for k in order) or 1e-9
        for i, k in enumerate(order):
            v = stages[k]
            yy = y0 + i * (bar_h + gap)
            cv2.putText(panel, k, (16, yy + bar_h - 2), ftype, 0.40, grey, 1, cv2.LINE_AA)
            bw = int(bar_max * (v / peak))
            cv2.rectangle(panel, (x0, yy), (x0 + max(bw, 1), yy + bar_h), accent, -1)
            cv2.putText(panel, f"{v:6.2f} ms  {v / total_ms * 100:4.1f}%",
                        (x0 + bar_max + 12, yy + bar_h - 2), ftype, 0.40, white, 1, cv2.LINE_AA)

    _INFO_CACHE["key"] = key
    _INFO_CACHE["panel"] = panel
    return panel


def compose_frame(frame, out, retina, fps_display, fps_algo):
    """
    Build the full output image: the 2x3 channel grid plus the information panel.

    Shared by the display loop and by benchmark --save, so recorded video is exactly
    what the live window shows and there is only one layout definition to maintain.

    Layout is grouped for COMPARISON rather than strict pipeline order:
      top row    : input, and the two bipolar output populations side by side
                   (ON and OFF are complementary, so they read well together)
      bottom row : the three OPL channels together, so the achromatic, red-green
                   and blue-yellow pathways can be scanned across and compared --
                   that comparison is the central claim of the model.
    """
    in_disp = label(frame.copy(), f"input  {fps_display:4.1f} fps")
    on = label(to_display(out["on_achrom"], diverging=False), "ON bipolar (achrom)")
    off = label(to_display(out["off_achrom"], diverging=False), "OFF bipolar (achrom)")
    a = label(to_display(out["opl_achrom"]), "OPL achromatic")
    rg = label(to_opponent_display(out["opl_rg"], (0, 0, 224), (0, 192, 0)),
               "OPL red-green")
    by = label(to_opponent_display(out["opl_by"], (255, 80, 16), (0, 208, 208)),
               "OPL blue-yellow")
    panels = [add_border(x) for x in (in_disp, on, off, a, rg, by)]
    grid = fit_to_window(np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]))
    info = build_info_panel(grid.shape[1], retina, fps_display, fps_algo,
                            frame.shape[1], frame.shape[0])
    return np.vstack([grid, info])


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (24, 24, 24), -1)
    cv2.putText(img, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (170, 60, 140), 3, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------
# DISPLAY MODE
# ----------------------------------------------------------------------
def run_display(source, target_h, backend="auto", save=False):
    cap = open_source(source)
    if not cap.isOpened():
        print(f"Cannot open source: {source}")
        return

    retina = Retina(static=False, backend=backend, profile=True)  # the real dynamical system
    retina_static = Retina(static=True, backend=backend)   # for the comparison toggle
    print(f"Backend: {describe_backend(retina.backend)}")
    print("Keys: [t] toggle static-vs-dynamic   [q]/ESC quit")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_MAX_W, DISPLAY_MAX_H)

    # Optional recording of exactly what is displayed (grid + info panel).
    writer = None
    out_path = None
    save_size = None
    save_fps = writer_fps(cap)
    if save:
        out_path = build_output_path(source)
        print(f"Recording to {out_path} at {save_fps:.2f} fps (source rate)")

    compare = False
    prev_t = time.perf_counter()
    fps = 0.0
    frame_i = 0

    while True:
        ok, raw = cap.read()
        if not ok:
            break
        frame = resize_keep_aspect(raw, target_h)

        # Sample the per-stage profile only every Nth frame (see PROFILE_EVERY).
        retina.profile = (frame_i % PROFILE_EVERY == 0)
        out = retina.process(frame)
        frame_i += 1

        now = time.perf_counter()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        stages = retina.average_timings()
        algo_ms = stages.get("total", 0.0)
        fps_algo = (1000.0 / algo_ms) if algo_ms > 0 else 0.0

        if not compare:
            composed = compose_frame(frame, out, retina, fps, fps_algo)
        else:
            out_s = retina_static.process(frame)
            dyn = label(to_display(out["opl_achrom"]), "DYNAMIC (temporal memory)")
            sta = label(to_display(out_s["opl_achrom"]), "STATIC (no memory)")
            grid = fit_to_window(np.hstack([add_border(sta), add_border(dyn)]))
            info = build_info_panel(grid.shape[1], retina, fps, fps_algo,
                                    frame.shape[1], frame.shape[0])
            composed = np.vstack([grid, info])
        cv2.imshow(WINDOW_NAME, composed)

        if save:
            # The 't' toggle changes the grid shape, but a VideoWriter needs a fixed
            # frame size, so we lock the size from the first recorded frame and fit
            # later frames to it.
            if writer is None:
                save_size = (composed.shape[1], composed.shape[0])
                writer = cv2.VideoWriter(out_path,
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         save_fps, save_size)
                if not writer.isOpened():
                    print("Could not open the video writer; recording disabled.")
                    save = False
            if writer is not None and save:
                if (composed.shape[1], composed.shape[0]) != save_size:
                    composed = cv2.resize(composed, save_size,
                                          interpolation=cv2.INTER_AREA)
                writer.write(composed)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("t"):
            compare = not compare
            retina_static.reset()

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved: {out_path}")
    cv2.destroyAllWindows()


# ----------------------------------------------------------------------
# BENCHMARK MODE  (algorithm only, no rendering)
# ----------------------------------------------------------------------
def run_benchmark(source, target_h, max_frames, backend="auto", save=False):
    cap = open_source(source)
    if not cap.isOpened():
        print(f"Cannot open source: {source}")
        return

    retina = Retina(static=False, profile=True, backend=backend)

    totals = {"resize": 0.0, "process": 0.0, "total": 0.0}
    n = 0

    writer = None
    out_path = None
    save_size = None
    save_fps = writer_fps(cap)
    if save:
        out_path = build_output_path(source)
        print(f"Recording to {out_path} at {save_fps:.2f} fps (source rate)")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames > 0:
        total_frames = min(total_frames, max_frames) if total_frames > 0 else max_frames
    print(f"Benchmarking {describe_backend(retina.backend)} ...")
    wall_start = time.perf_counter()

    while True:
        if max_frames > 0 and n >= max_frames:
            break
        ok, raw = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        frame = resize_keep_aspect(raw, target_h)
        t1 = time.perf_counter()
        out = retina.process(frame)
        t2 = time.perf_counter()

        # Only resize + retina are accumulated, so the reported ALGORITHM FPS is the
        # model's own speed and is identical whether or not --save is used. The
        # compositing and encoding below sit OUTSIDE these accumulators.
        totals["resize"] += (t1 - t0)
        totals["process"] += (t2 - t1)
        totals["total"] += (t2 - t0)
        n += 1

        if save:
            stages = retina.average_timings()
            algo_ms = stages.get("total", 0.0)
            fps_algo = (1000.0 / algo_ms) if algo_ms > 0 else 0.0
            composed = compose_frame(frame, out, retina, fps_algo, fps_algo)
            if writer is None:
                save_size = (composed.shape[1], composed.shape[0])
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                         save_fps, save_size)
                if not writer.isOpened():
                    print("\nCould not open the video writer; recording disabled.")
                    save = False
            if writer is not None and save:
                writer.write(composed)

        if n % 5 == 0 or n == total_frames:
            print_progress(n, total_frames, time.perf_counter() - wall_start)

    print_progress(n, total_frames, time.perf_counter() - wall_start)
    print()
    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved: {out_path}")
    if n == 0:
        print("No frames processed.")
        return

    ms = lambda k: (totals[k] / n) * 1000.0
    avg_fps = n / totals["total"] if totals["total"] > 0 else 0.0

    print("\n" + "=" * 60)
    print(f"Source: {source}   frames: {n}   height: {target_h}")
    print(f"Backend: {describe_backend(retina.backend)}")
    print("-" * 60)
    print(f"Resize   avg: {ms('resize'):7.3f} ms")
    print(f"Retina   avg: {ms('process'):7.3f} ms")
    print(f"Total    avg: {ms('total'):7.3f} ms")
    print(f"ALGORITHM FPS (no display): {avg_fps:.2f}")
    print("-" * 60)

    stages = retina.average_timings()
    if stages:
        tot = stages.get("total", 0.0) or 1e-9
        print("Per-stage breakdown (mean ms / % of retina time):")
        for k, v in sorted(stages.items(), key=lambda x: -x[1]):
            if k == "total":
                continue
            print(f"   {k:16s} {v:7.3f} ms   {v / tot * 100:5.1f}%")
        print(f"   {'RETINA TOTAL':16s} {tot:7.3f} ms")
    print("=" * 60)


def main():
    input_video = "./inputs/videos/fruit-and-vegetable-detection.mp4"
    # input_video = "./inputs/videos/bolt-multi-size-detection.mp4"
    # input_video = "./inputs/videos/bottle-detection.mp4"
    # input_video = "./inputs/videos/one-by-one-person-detection.mp4"
    default_source = input_video if os.path.exists(input_video) else "0"

    ap = argparse.ArgumentParser(description="Retina video / webcam test + benchmark")
    ap.add_argument("--source", default=default_source,
                    help="'0' for webcam or a video file path")
    ap.add_argument("--height", type=int, default=480, help="processing height")
    ap.add_argument("--benchmark", action="store_true",
                    help="headless timing, no display")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap frames in benchmark (0 = all)")
    ap.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto",
                    help="compute backend; auto uses the GPU when available")
    ap.add_argument("--save", action="store_true",
                    help=f"record the displayed output to {OUTPUT_VIDEO_DIR}/"
                         f"{OUTPUT_PREFIX}<source>.mp4 at the source frame rate")
    args = ap.parse_args()

    if not confirm_webcam_use(args.source):
        print("Webcam capture cancelled by user.")
        return

    if args.benchmark:
        run_benchmark(args.source, args.height, args.max_frames, args.backend, args.save)
    else:
        run_display(args.source, args.height, args.backend, args.save)


if __name__ == "__main__":
    main()