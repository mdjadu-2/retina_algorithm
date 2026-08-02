# Emulating the Retina's Outer Plexiform Layer

A working model of the outer retina — photoreceptors, horizontal cells, ON/OFF bipolar
cells — as a real-time computer vision pipeline.

---

## The idea

The eye does not send a picture to the brain. Three things happen first, and the model
reproduces all three.

**Light becomes cone signals.** Rods sense brightness; cones come in three types (L, M,
S ≈ red, green, blue). Both compress their response logarithmically, so vision works in
sunlight and in a dim room.

**Every cell compares itself to its neighbourhood.** Horizontal cells average a wide
area and subtract it. A cell inside a flat region reports almost nothing; a cell on an
edge reports strongly. The retina sends **contrast**, not brightness — the same
operation as a Difference of Gaussians.

**Colour is sent as differences.** Horizontal cells also compare *across* cone types.
The retina outputs brightness (L+M), red-vs-green (L−M), and blue-vs-yellow
(S−(L+M)/2) — not R, G, B. The output then splits into **ON** cells (bright centre) and
**OFF** cells (dark centre).

**The part that matters most:** neurons are slow. They charge and discharge over time.
An image filter has no such behaviour — give it the same frame twice and it answers
identically. To behave like a neuron, the model must **remember its previous state**.
Everything temporal follows from that.

---

## 1. Biology to code

![Biology to computer vision](screenshots/biology_to_cv.png)

`retina.py` holds a `Retina` class. One frame in, all channels out. It **keeps state
between frames** — that is what makes it a dynamical system rather than a filter.

| Biology | Code |
|---|---|
| Light on the retina | video / webcam frame |
| Fixed sensor size | resize to fixed height (480 px) |
| Cones L, M, S | linearise sRGB, then RGB→LMS matrix |
| Rod / brightness signal | `L + M` |
| Photoreceptor compression | `log(1 + x)` |
| Photoreceptor is slow | fast filter: `P += 0.6 · (input − P)` |
| Horizontal cell pools an area | Gaussian blur, `sigma = 4.0` |
| Horizontal cell is slower | slow filter: `H += 0.1 · (blurred − H)` |
| OPL junction | `centre − 0.85 × surround` |
| Colour opponency | cone differences ÷ total activity |
| ON / OFF bipolar cells | `max(0, x)`, `max(0, −x)` |

**Why the surround is 0.85, not 1.0.** At exactly 1.0, centre and surround cancel
perfectly inside flat areas, so every region interior becomes zero and only edges
survive. Real inhibition is strong but not total. Measured on three coloured discs: at
1.0 all interiors read `0.000`; at 0.85 they read `0.038 / 0.102 / 0.011` against a
`0.036` background — regions survive, edges still stand out.

**Why colour is a difference divided by a sum.**

```
red-green   = (L − M)       / (L + M + eps)
blue-yellow = (S − (L+M)/2) / (L + M + S + eps)
```

The *subtraction* removes brightness. An earlier version compared a centre cone against
a *blurred* surround cone; brightness leaked back in and the colour channels came out
**93% correlated** with the brightness channel — nearly a copy of it. Subtracting cone
types at the *same point* dropped that to **10–30%**.

The *division* is gain control, the reason a red object still looks red in dim light.
Without it, the same red at half the light gives half the response. Measured: response
ratio for one colour at two brightness levels was **4.11×** before, **1.00×** after —
while red and green kept **opposite signs** (`+0.277`, `−0.067`), so the colour
information survives.

---

## 2. Continuous neurons in discrete frames

A neuron's membrane is a leaky bucket, filling toward its input and draining:

```
tau · dV/dt = −V + input(t)
```

A computer cannot do continuous time. Using one frame as the time step:

```
V[now] = V[before] + alpha · ( input[now] − V[before] )
```

A one-line IIR filter. The important part is `V[before]` — **today's answer depends on
yesterday's**. That is the memory a neuron has and a filter does not.

Two filters run at different speeds: photoreceptor `alpha = 0.6` (fast, follows the
input), horizontal cell `alpha = 0.1` (slow, lags behind).

**That difference is the whole point.** When the scene changes, the fast centre updates
at once while the slow surround is still catching up. The two disagree strongly for a
moment, so `centre − surround` spikes, then settles as the surround catches up.

Measured — settled on dark, then a sudden bright input:

| Frame | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Response | 0.761 | 1.002 | **1.041** | 1.005 | 0.944 | 0.878 | 0.814 | 0.755 |

Rises, peaks at frame 3, decays. On a moving-object clip the variation was **10× larger**
than the same model with memory off (std `0.0022` vs `0.0002`), which stayed flat at
`0.141` every frame.

**Static mode is not separate code.** `alpha = 1.0` gives `V[now] = input[now]` — the
filter forgets everything and the model collapses to a plain Difference of Gaussians.
Static is this same model in the limit of infinitely fast neurons.

**One consequence:** the alphas are per *frame*, so 60 fps video gives effectively faster
neurons than 30 fps at the same settings. This is also why output is recorded at the
*source* frame rate — one output frame is one tick of the scene's clock, however long it
took to compute.

---

## 3. Verification

The principle: **use test images whose correct answer is known beforehand**, so
agreement is evidence rather than impression. `code_01` generates them.

Spatial behaviour is tested on **still images** with memory off. Temporal behaviour is
tested on **video** — a still image has no time axis, so repeating one frame would only
show the filter charging from zero, which proves nothing about the stimulus.

**Brightness:** step edge → response at the boundary only. Spots on a flat field →
strong at the spot, quiet elsewhere. Uniform field → almost nothing. All confirmed.

**Colour:** red spot on green, red/green edge, blue/yellow edge, dots on grey — each
drives one opponent channel. All confirmed. On neutral grey both colour channels read
exactly `0.000`, because grey has `L = M`.

**The strongest test — an isoluminant stimulus.** A red disc on a grey background of
*exactly matching brightness*. The matching grey (114) was calculated in the model's own
colour space, not chosen by eye — the two differ in brightness by under `0.002`.

| Channel | Inside disc | Background | Meaning |
|---|---|---|---|
| Brightness | `0.0462` | `0.0467` | disc is **invisible** here |
| Red–green | `0.2752` | `0.0000` | disc is **clearly visible** here |

The same object is invisible to one pathway and obvious to the other — direct proof the
two pathways are independent and carry different information.

---

## 4. Speed

`code_03` shows six panels: input, ON, OFF on top; brightness, red-green, blue-yellow
below. The three OPL channels share a row for comparison; ON/OFF sit together because
they are opposites.

**RTX 2060, 480 px height, 12,096 frames across four videos.**

| Video | Frames | Source fps | Model ms | Algorithm FPS |
|---|---|---|---|---|
| fruit-and-vegetable | 3633 | 59.94 | 20.54 | 43.97 |
| bolt-multi-size | 5880 | 59.94 | 20.22 | 40.54 |
| bottle | 1189 | 29.83 | 20.71 | 47.17 |
| person | 1394 | 10.00 | 20.35 | 47.87 |

Model time barely moves — **20.2–20.7 ms** across all four. Cost depends on processing
resolution, not scene content. Two numbers are reported: **algorithm FPS (~44)**, the
model alone, and **wall FPS (~15–17)**, including drawing six panels and encoding video.
The algorithm figure is identical with or without recording, because drawing and
encoding sit outside the timed section.

**Where the 20 ms goes:**

| Stage | ms | Share |
|---|---|---|
| Copy results GPU → CPU | 6.68 | **33.0%** |
| Wide Gaussian (surround) | 5.56 | 27.5% |
| RGB → LMS | 4.47 | 22.1% |
| Colour opponency + blurs | 1.63 | 8.0% |
| Small Gaussian (centre) | 1.14 | 5.6% |
| Photoreceptor, centre−surround, ON/OFF | 0.77 | 3.8% |

**The biggest single cost is not maths.** A third of the budget is copying results back
from the GPU. Without it, compute alone is `13.56 ms` ≈ **74 FPS**. Blurs are 41%, so
spatial pooling is the real arithmetic cost. The next optimisation is therefore not a
faster filter but keeping data on the GPU — drawing there and transferring one finished
image instead of twelve arrays.

**Camera settings that change behaviour.** Resolution sets the spatial scale (receptive
fields are in pixels, so frames are resized to a fixed height). Frame rate is the time
step, scaling effective neuron speed. Exposure and gain act as light-level changes,
absorbed by the log compression and colour gain control. White balance shifts cone
ratios and moves the colour channels directly — the setting with the largest effect.

**Optimisations.** A 256-entry lookup table replaces a per-pixel power function for the
sRGB curve (identical output, **1.8×** faster on what had been the slowest stage).
Gaussians are separable, done as two 1-D passes. Time filters are recursive, so memory
of the past costs one value per pixel with no frame history. Two backends —
NumPy/OpenCV and PyTorch/CUDA — are selected automatically and agree to within
`4.75e-04` on every channel, confirming they are the same model.

---

## 5. Limitations

1. Camera RGB stands in for cone response; the camera is not colour-calibrated, so
   RGB→LMS is a reasoned approximation.
2. Rods are approximated by `L + M`, not modelled as a separate slower channel.
3. All cells are identical across the image; the real retina has far finer detail at the
   centre of gaze.
4. Time uses the simplest (Euler) integration, one step per frame, so effective neuron
   speed depends on source frame rate.
5. Parameters were chosen for correct behaviour, not fitted to physiological recordings.
6. Gain control is applied to the colour channels only.
7. ON/OFF is applied to the brightness channel only.
8. The horizontal-cell surround is feed-forward; in the real retina it loops back on
   itself.

Each is a deliberate simplification for modelling the *function* of this layer, and each
could be refined without changing the structure.

---

## 6. Files

| File | What it does |
|---|---|
| `retina.py` | The model. LMS conversion, log compression, two time filters, centre−surround, colour opponency with gain control, ON/OFF split. Keeps state between frames. CPU or GPU automatically. |
| `code_01_generate_inputs.py` | Creates the test images, including the brightness-matched isoluminant one. |
| `code_02_image_testing.py` | Spatial tests on stills. Per-image grid: input, three OPL channels, ON/OFF, 1-D profile, channel activity. |
| `code_03_video_testing.py` | Video and webcam. Six-panel view, memory on/off comparison, benchmark with per-stage timings, optional recording at source frame rate. |