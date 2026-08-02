# Retina OPL — a computer vision model of the outer retina

![Six-panel live view](screenshots/six_panel.png)

The eye does not send a picture to the brain. Before any signal leaves the retina it has
already been turned into contrast and colour differences. This is a working model of that
first transformation — photoreceptors, horizontal cells, and ON/OFF bipolar cells —
running in real time on video or a webcam.

**Runs at ~44 FPS on an RTX 2060** (480 px, GPU) and falls back to CPU automatically.

---

## Contents

- [Quick start](#quick-start)
- [What the model does](#what-the-model-does)
- [The key idea: neurons remember](#the-key-idea-neurons-remember)
- [Verification](#verification)
- [Performance](#performance)
- [Files](#files)
- [Full write-up](#full-write-up)

---

## Quick start

```bash
pip install -r requirements.txt

python code_01_generate_inputs.py                      # create the test images
python code_02_image_testing.py                        # spatial tests  -> outputs/images/
python code_03_video_testing.py --source 0             # live webcam
```

Useful flags for `code_03`:

| Flag | Effect |
|---|---|
| `--source <path\|0>` | video file, or `0` for webcam |
| `--benchmark` | headless timing, per-stage breakdown, no window |
| `--save` | record the view to `outputs/videos/` at the source frame rate |
| `--backend auto\|numpy\|torch` | force a backend (default: GPU if present) |

Press `t` in the live view to compare the model with and without temporal memory,
`q` to quit.

---

## What the model does

Three things happen in the outer retina, and the model reproduces all three.

**Light becomes cone signals.** Rods sense brightness; cones come in three types
(L, M, S ≈ red, green, blue). Both compress logarithmically, so vision works in sunlight
and in a dim room.

**Every cell compares itself to its neighbourhood.** Horizontal cells average a wide area
and subtract it, so a cell inside a flat region reports almost nothing while a cell on an
edge reports strongly. The retina sends **contrast**, not brightness.

**Colour is sent as differences.** The retina outputs brightness (L+M), red-vs-green
(L−M) and blue-vs-yellow (S−(L+M)/2) — not R, G, B. Output then splits into **ON** cells
(bright centre) and **OFF** cells (dark centre).

![Biology to computer vision](screenshots/biology_to_cv.png)

| Biology | Code |
|---|---|
| Cones L, M, S | linearise sRGB, then RGB→LMS matrix |
| Photoreceptor compression | `log(1 + x)` |
| Photoreceptor is slow | fast filter: `P += 0.6 · (input − P)` |
| Horizontal cell pools an area | Gaussian blur, `sigma = 4.0` |
| Horizontal cell is slower | slow filter: `H += 0.1 · (blurred − H)` |
| OPL junction | `centre − 0.85 × surround` |
| Colour opponency | cone differences ÷ total activity |
| ON / OFF bipolar cells | `max(0, x)`, `max(0, −x)` |

---

## The key idea: neurons remember

Neurons are slow — they charge and discharge over time. An image filter has no such
behaviour: give it the same frame twice and it answers identically. To behave like a
neuron the model must **keep its previous state**.

A membrane is a leaky bucket, `tau · dV/dt = −V + input`. With one video frame as the
time step this becomes a one-line filter:

```
V[now] = V[before] + alpha · ( input[now] − V[before] )
```

The photoreceptor runs fast (`alpha = 0.6`), the horizontal cell slow (`alpha = 0.1`).
When the scene changes, the fast centre updates at once while the slow surround lags —
so `centre − surround` spikes, then settles. Measured, after a sudden bright input:

| Frame | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Response | 0.761 | 1.002 | **1.041** | 1.005 | 0.944 | 0.878 | 0.814 | 0.755 |

Rises, peaks, decays. With memory switched off the response stays flat at `0.141` every
frame.

---

## Verification

The approach: **test on images whose correct answer is known beforehand**, so agreement
is evidence rather than impression.

![Colour dots on grey](screenshots/color_dots_on_grey.png)

Three dots on grey. Look at the brightness panel: the **red dot has almost vanished**
(`0.0379` against a `0.0360` background) while green is clearly there (`0.1016`). Red
happens to match the background's brightness, so the brightness pathway cannot see it —
but all three dots appear strongly in the colour channels. The same object is invisible
to one pathway and obvious to another, which is direct proof the two pathways are
independent.

![Red-green edge](screenshots/red_green_edge.png)

A red/green edge. The 1-D profile shows the centre-surround overshoot at the boundary,
and the opponent channels separate the two sides. On neutral grey both colour channels
read exactly `0.000`, because grey has `L = M`.

Two measured fixes worth noting:

- An earlier version compared a centre cone against a *blurred* surround cone. Brightness
  leaked back in and the colour channels came out **93% correlated** with the brightness
  channel. Subtracting cone types at the *same point* dropped that to **10–30%**.
- Dividing by total cone activity is gain control. The response ratio for one colour at
  two brightness levels went from **4.11×** to **1.00×**, while red and green kept
  opposite signs.

---

## Performance

![Benchmark output](screenshots/benchmark.png)

**RTX 2060, 480 px, 12,096 frames across four videos.** Model time is stable at
**20.2–20.7 ms** regardless of scene content — cost depends on processing resolution,
not what is in the frame.

| Stage | ms | Share |
|---|---|---|
| Copy results GPU → CPU | 6.68 | **33.0%** |
| Wide Gaussian (surround) | 5.56 | 27.5% |
| RGB → LMS | 4.47 | 22.1% |
| Colour opponency + blurs | 1.63 | 8.0% |
| Small Gaussian (centre) | 1.14 | 5.6% |
| Everything else | 0.77 | 3.8% |

**The biggest single cost is not maths.** A third of the frame budget is copying results
back from the GPU. Without it, compute alone is `13.56 ms` ≈ **74 FPS**. So the next
optimisation is not a faster filter but keeping data on the device.

Two FPS numbers are reported and mean different things: **algorithm FPS (~44)** is the
model alone, **wall FPS (~15–17)** includes drawing six panels and encoding video. The
algorithm figure is identical with or without recording.

---

## Files

| File | What it does |
|---|---|
| `retina.py` | The model. LMS conversion, log compression, two time filters, centre−surround, colour opponency with gain control, ON/OFF split. Keeps state between frames. CPU or GPU automatically. |
| `code_01_generate_inputs.py` | Creates the test images. |
| `code_02_image_testing.py` | Spatial tests on stills → per-image summary grids. |
| `code_03_video_testing.py` | Video and webcam, benchmark mode, optional recording. |

Generated `inputs/` and `outputs/` are not committed — run `code_01` and `code_02` to
recreate them.

---

## Full write-up

[**understanding.md**](understanding.md) — the biology, the maths, every verification result,
the assumptions, and the known limitations.