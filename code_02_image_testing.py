"""
code_02_test_image.py
---------------------
Spatial-correctness test for the retina model, run on still images.

Why static mode: a still image has no time axis, so temporal dynamics carry no
meaningful signal here. We run the Retina with static=True (alpha -> 1.0), which
reduces the model to its pure spatial Difference-of-Gaussians limit. Temporal
behaviour is tested separately on video (code_03), where the input varies in time.

General by design: any image (colour or grayscale) is accepted. A grayscale input
simply produces near-zero opponent channels (L = M = S), which is the correct
biological response, not a bug.
"""

import os
import glob
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from retina import Retina

INPUT_DIR = "./inputs/images"
OUTPUT_DIR = "./outputs/images"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def normalize_8u(img_float):
    return cv2.normalize(img_float, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def process_image(img_path):
    filename = os.path.basename(img_path)
    base_name, _ = os.path.splitext(filename)

    sample_dir = os.path.join(OUTPUT_DIR, base_name)
    os.makedirs(sample_dir, exist_ok=True)

    raw = cv2.imread(img_path, cv2.IMREAD_COLOR)   # always load as 3-channel BGR
    if raw is None:
        print(f"Could not read {img_path}, skipping.")
        return

    # Static retina: pure spatial DoG limit, no temporal memory.
    retina = Retina(static=True)
    out = retina.process(raw)

    achrom = out["opl_achrom"]
    rg = out["opl_rg"]
    by = out["opl_by"]
    on = out["on_achrom"]
    off = out["off_achrom"]

    # Save individual channel images.
    cv2.imwrite(os.path.join(sample_dir, "01_input.png"), raw)
    cv2.imwrite(os.path.join(sample_dir, "02_opl_achrom.png"), normalize_8u(achrom))
    cv2.imwrite(os.path.join(sample_dir, "03_opl_rg.png"), normalize_8u(rg))
    cv2.imwrite(os.path.join(sample_dir, "04_opl_by.png"), normalize_8u(by))
    cv2.imwrite(os.path.join(sample_dir, "05_on_bipolar.png"), normalize_8u(on))
    cv2.imwrite(os.path.join(sample_dir, "06_off_bipolar.png"), normalize_8u(off))

    # Choose the profile row. A uniform background contributes equally to every
    # row, so raw row-energy peaks on a feature's EDGE rather than its centre.
    # Fix: measure each channel's deviation from its own median (kills the uniform
    # background), then smooth with a WIDE kernel so the peak settles in the middle
    # of a feature instead of on its rim.
    activity = (np.abs(achrom - np.median(achrom))
                + np.abs(rg - np.median(rg))
                + np.abs(by - np.median(by)))
    row_energy = activity.sum(axis=1)
    row_energy = row_energy - np.median(row_energy)
    row_energy[row_energy < 0] = 0
    k = max(3, achrom.shape[0] // 8) | 1           # wide, odd smoothing window
    row_energy_s = np.convolve(row_energy, np.ones(k) / k, mode="same")
    if row_energy_s.max() <= 0:
        best_row = achrom.shape[0] // 2
    else:
        best_row = int(np.argmax(row_energy_s))

    gray_in = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    orig_profile = gray_in[best_row, :]
    opl_profile = achrom[best_row, :]

    # ---- Summary grid ----
    fig = plt.figure(figsize=(18, 10), facecolor="#121212")
    fig.suptitle(f"Retina spatial test: {base_name}",
                 fontsize=18, fontweight="bold", color="white", y=0.98)

    from matplotlib.colors import LinearSegmentedColormap
    # Opponent colormaps: sign of the channel maps to the true opponent colours.
    # R-G: positive (L>M) -> red, negative -> green, zero -> dark grey.
    cmap_rg = LinearSegmentedColormap.from_list(
        "rg", ["#00C000", "#202020", "#E00000"])
    # B-Y: positive (S>L+M) -> blue, negative -> yellow, zero -> dark grey.
    cmap_by = LinearSegmentedColormap.from_list(
        "by", ["#D0D000", "#202020", "#1050FF"])

    # Fixed display scale for the diverging (signed) panels. Using a FIXED scale
    # instead of per-image auto-scaling means colour intensity has the SAME meaning
    # across every stimulus: a flat/low-contrast image reads pale, a high-contrast
    # image reads vivid. (Auto-scaling stretched near-flat images like the
    # isoluminant test into a saturated colour, which was misleading.) We also print
    # each panel's TRUE min/max so no signal is hidden by the fixed scale.
    FIXED_SCALE = 0.40

    def ax_img(pos, title, img, cmap="gray", diverging=False):
        ax = fig.add_subplot(2, 4, pos)
        ax.set_title(title, fontsize=11, fontweight="bold", color="white", pad=8)
        ax.axis("off")
        if diverging is not False:
            cm = diverging if isinstance(diverging, str) or hasattr(diverging, "name") else "coolwarm"
            ax.imshow(img, cmap=cm, vmin=-FIXED_SCALE, vmax=FIXED_SCALE)
            # annotate the real data range so the fixed scale hides nothing
            ax.text(0.5, -0.06,
                    f"range [{float(img.min()):+.3f}, {float(img.max()):+.3f}]  (scale \u00b1{FIXED_SCALE})",
                    transform=ax.transAxes, ha="center", va="top",
                    color="#AAAAAA", fontsize=8)
        else:
            ax.imshow(img, cmap=cmap)
        return ax

    ax1 = ax_img(1, "1. Input", cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    ax1.axhline(y=best_row, color="#FF4B4B", linestyle="--", linewidth=1.4, alpha=0.9)
    ax_img(2, "2. OPL achromatic (lum)", achrom, diverging="coolwarm")
    ax_img(3, "3. OPL red-green (red=+, green=-)", rg, diverging=cmap_rg)
    ax_img(4, "4. OPL blue-yellow (blue=+, yellow=-)", by, diverging=cmap_by)
    ax_img(5, "5. ON bipolar", on)
    ax_img(6, "6. OFF bipolar", off)

    # 1-D profile.
    # The input is on a 0-255 scale while the OPL response is ~0.0-0.2, so plotting
    # both on one axis makes the OPL look like a flat line at zero. We give the OPL
    # its own right-hand axis so its shape (the centre-surround overshoot at edges)
    # is actually visible.
    ax7 = fig.add_subplot(2, 4, 7, facecolor="#1E1E1E")
    ax7.set_title(f"7. 1-D profile (row {best_row})", fontsize=11,
                  fontweight="bold", color="white", pad=8)
    xs = np.arange(len(orig_profile))
    l1, = ax7.plot(xs, orig_profile, label="Input (0-255)", color="#888888",
                   linestyle="--", linewidth=1.4)
    ax7.set_xlabel("x", color="white", fontsize=9)
    ax7.set_ylabel("input", color="#AAAAAA", fontsize=8)
    ax7.tick_params(colors="white", labelsize=8)
    ax7.grid(True, color="#333333", linestyle=":", alpha=0.5)
    # Reserve a fixed 30% band at the top of the INPUT axis for the legend box,
    # so the grey input curve can never run underneath it.
    i_lo, i_hi = float(orig_profile.min()), float(orig_profile.max())
    i_span = max(i_hi - i_lo, 1.0)
    ax7.set_ylim(i_lo - 0.08 * i_span, i_hi + 0.42 * i_span)

    ax7b = ax7.twinx()
    l2, = ax7b.plot(xs, opl_profile, label="OPL achrom", color="#FF4B4B", linewidth=1.8)
    ax7b.axhline(0, color="gray", linestyle=":", alpha=0.6)
    # The right-hand axis exists only to make the OPL curve's SHAPE visible against
    # the 0-255 input. Its numeric ticks collided with the next panel, and the exact
    # values are already reported in the range annotations, so we hide the ticks and
    # state the span in the label instead.
    o_lo, o_hi = float(opl_profile.min()), float(opl_profile.max())
    o_span = max(o_hi - o_lo, 1e-6)
    ax7b.set_ylabel(f"OPL response  [{o_lo:+.3f}, {o_hi:+.3f}]",
                    color="#FF7B7B", fontsize=7)
    ax7b.set_yticks([])
    ax7b.set_ylim(o_lo - 0.08 * o_span, o_hi + 0.42 * o_span)

    ax7.legend(handles=[l1, l2], loc="upper right", facecolor="#2A2A2A",
               edgecolor="none", labelcolor="white", fontsize=8, framealpha=1.0)

    # Channel energy summary (shows which opponent channels are active)
    ax8 = fig.add_subplot(2, 4, 8, facecolor="#1E1E1E")
    ax8.set_title("8. Channel activity", fontsize=11, fontweight="bold", color="white", pad=8)
    energies = [
        np.abs(achrom).mean(),
        np.abs(rg).mean(),
        np.abs(by).mean(),
    ]
    ax8.bar(["Achrom", "R-G", "B-Y"], energies,
            color=["#CCCCCC", "#FF4B4B", "#4B7BFF"])
    ax8.tick_params(colors="white", labelsize=9)
    for s in ax8.spines.values():
        s.set_color("#444444")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.subplots_adjust(hspace=0.28, wspace=0.18)
    grid_path = os.path.join(sample_dir, "summary_plot.png")
    plt.savefig(grid_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"Processed {filename} -> {sample_dir}")


def main():
    files = sorted(
        glob.glob(os.path.join(INPUT_DIR, "*.png"))
        + glob.glob(os.path.join(INPUT_DIR, "*.jpg"))
    )
    if not files:
        print(f"No images in {INPUT_DIR}. Run code_01 first.")
        return
    for f in files:
        process_image(f)
    print("Done. Outputs in ./outputs/images")


if __name__ == "__main__":
    main()