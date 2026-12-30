# gtbench specification

This file is the rule for the code. `math-and-expectations.html` explains the same rules with pictures and worked
examples; if the two disagree, this file wins and the page has a bug.

Version: `gtbench.spec/1`. Any change that alters a generated sample bumps it and the pinned hashes in the tests.

## 1. Pictures

- A picture is `height` rows of `width` pixels of `channels` (1 or 3) 32-bit floats, top row first, channels
  interleaved. 0 is black, 1 is white. Values outside [0, 1] are legal until a `clip` or `quantize` step.
- Pixel `(x, y)` covers the square `[x, x+1) x [y, y+1)`. Its centre is `(x + 0.5, y + 0.5)`. All continuous
  coordinates below use this convention.
- Every picture carries a transfer tag: `linear` (values proportional to light) or `srgb` (IEC 61966-2-1 encoding).
  No operator converts silently. A recipe converts with the explicit steps `to_linear` and `to_srgb`. An operator
  that needs one transfer fails on the other.
- sRGB: `encode(c) = 12.92 c` for `c <= 0.0031308`, else `1.055 c^(1/2.4) - 0.055`. `decode(s) = s / 12.92` for
  `s <= 0.04045`, else `((s + 0.055) / 1.055)^2.4`. Both are extended to negative input by `f(-v) = -f(v)`.
- Arithmetic inside an operator is 64-bit; the result is rounded to 32-bit once, when stored.
- Transcendental functions (`log`, `exp`, `cos`, `sin`, `pow`, `lgamma`) come from the `libm` crate, never the
  system library, so output bytes do not depend on the machine. `sqrt`, `floor` and `abs` are exact in IEEE 754.
- Luma, where a metric needs one channel: `0.2126 R + 0.7152 G + 0.0722 B` on the stored values.

Files:

| Content | Format |
|---|---|
| Exact picture | `.npy`, `<f4`, shape `(height, width, channels)` |
| Viewable picture | PNG, 8 or 16 bits: `floor(clamp(v, 0, 1) * (2^bits - 1) + 0.5)` |
| Motion vectors | `.npy`, `<f4`, shape `(height, width, 2)`, order `(dx, dy)` |
| Masks, layer ids, ages | `.npy`, `|u1`, shape `(height, width)` |

## 2. Random numbers

- Generator: Philox4x32-10. Counter `(x, y, frame, channel << 24 | draw)`, key 64 bits. One call gives four 32-bit
  words `b0..b3`.
- Key of a stream: first 8 bytes of `SHA-256("gtbench-key-v1" 00 seed(8 bytes LE) item_id 00 op_index(4 bytes LE)
  purpose)`, read as two little-endian 32-bit words. `purpose` separates streams inside one operator.
- Uniform in (0, 1): `u = (n + 0.5) / 2^52` with `n` the top 52 bits of a 64-bit word. `u1` uses `b0 << 32 | b1`,
  `u2` uses `b2 << 32 | b3`.
- Standard normal: `z = sqrt(-2 ln u1) cos(2 pi u2)`, draw 0 of the site unless stated.
- Poisson(lambda): `lambda = 0` gives 0. `lambda < 10`: inversion with `u1` of draw 0 (smallest `k` whose cumulative
  probability reaches `u1`). `lambda >= 10`: Hormann's PTRS with `(U, V) = (u1, u2)` of draws 0, 1, 2, ...
- A coordinate left of or above the picture (`-k`) is the site `2^32 - k`.

## 3. Operators

Each operator takes a picture and a context `(seed, item_id, op_index, frame)` and returns the new picture, a
`truth` object (JSON) and optional auxiliary arrays. The manifest stores the operator's parameters, the stream key,
the transfer it ran in and its `truth`.

"Per sample" means independently for every pixel and channel, with `Site(x, y, frame, channel)`.

### 3.1 `to_linear`, `to_srgb`, `clip`

- `to_linear`, `to_srgb`: convert and retag. Fails if the picture already has that transfer.
- `clip {lo, hi}`: `y = min(max(x, lo), hi)`. `truth`: `clipped_fraction` (share of samples changed).

### 3.2 `gaussian_noise {sigma}`

`y = x + sigma * z`, `z` standard normal per sample, purpose `"noise"`. Any transfer.
`truth`: `sigma`, `variance = sigma^2`, `sigma_8bit = 255 sigma`, `expected_psnr_db = -20 log10(sigma)`.

### 3.3 `poisson_noise {peak}` and `poisson_gaussian_noise {peak, read_sigma}`

Needs `linear`. `peak` is the mean count of a white (1.0) sample.

- `y = Poisson(peak * max(x, 0)) / peak`, purpose `"shot"`.
- With read noise: `y = Poisson(peak * max(x, 0)) / peak + read_sigma * z`, `z` from purpose `"read"`.
- Conditional moments: `E[y | x] = x`, `Var[y | x] = a x + b` with `a = 1 / peak`, `b = read_sigma^2`.

`truth`: `peak`, `gain_a = 1 / peak`, `offset_b = read_sigma^2` (0 without read noise).

### 3.4 `impulse_noise {p, kind, salt_fraction, per_channel}`

`kind` is `salt_pepper` or `random_value`. Purpose `"impulse"`, draw 0, `(u, v) = (u1, u2)`.

- A site is replaced when `u < p`. `salt_pepper`: the new value is 1 when `v < salt_fraction`, else 0.
  `random_value`: the new value is `v`.
- `per_channel = false`: one decision per pixel at `Site(x, y, frame, 0)`, written to every channel.
  `per_channel = true`: one decision per sample.

`truth`: `p`, `replaced_count` (decisions that replaced: pixels, or samples when `per_channel` is true),
`replaced_fraction` (that count over the number of decisions). Aux `impulse_mask`: `|u1`, shape `(height, width)`, 1 where any
channel of the pixel was replaced.

### 3.5 `correlated_gaussian_noise {sigma, blur_sigma}`

A white field `n(x, y)` (standard normal per sample, purpose `"noise"`, defined on every integer site, also outside
the picture) is filtered by the separable Gaussian `g` (section 3.10 taps with `blur_sigma`):
`f(x, y) = sum_a sum_b g[a] g[b] n(x - a, y - b)`. Then `y = x + sigma * f / G2`, `G2 = sum_k g[k]^2`.
The noise has standard deviation exactly `sigma` and no boundary effect.

`truth`: `sigma`, `blur_sigma`, `autocorrelation` = `[rho(0), rho(1), ..., rho(2R)]` along one axis with
`rho(d) = sum_k g[k] g[k + d] / G2`. Beyond `2R` the filter windows no longer overlap and the correlation is 0.

### 3.6 `sigma_ramp_noise {sigma_left, sigma_right}`

`sigma(x) = sigma_left + (sigma_right - sigma_left) * (x + 0.5) / width`, `y = x + sigma(x) * z`, purpose `"noise"`.
`truth`: both parameters. Aux `sigma_map`: `<f4`, shape `(height, width)`.

### 3.7 `resize {kernel, out_width, out_height, antialias, phase_x, phase_y, boundary}`

Separable: rows are filtered first (x), then columns (y). Per axis, with input size `N`, output size `M`:

- `s = N / M`. Output sample `i` sits at input coordinate `c_i = (i + 0.5) * s + phase`.
- Stretch `w = max(s, 1)` when `antialias` is true, else `w = 1`.
- Taps: every integer `j` with `-r*w <= j + 0.5 - c_i < r*w`. Raw weight `k((j + 0.5 - c_i) / w)`. The test is
  made on 64-bit floating-point values. Where `j + 0.5 - c_i` falls exactly on a limit and the scale factor is not a
  whole number, rounding decides which side it lands on, the same way on every machine. This matters only for the
  `box` kernel.
- Weights are divided by their sum. Then each tap index is mapped into `[0, N)` by `boundary`, and weights that land
  on the same index add.
- `boundary`: `clamp` (`j -> min(max(j, 0), N - 1)`), `reflect` (`-1 -> 0`, `-2 -> 1`, `N -> N - 1`, repeating),
  `wrap` (`j mod N`).

Kernels `k(t)` and radius `r`:

| `kind` | `k(t)` | `r` |
|---|---|---|
| `box` | 1 for `-0.5 <= t < 0.5`, else 0 | 0.5 |
| `triangle` | `1 - |t|` for `|t| < 1` | 1 |
| `cubic {a}` | `(a+2)|t|^3 - (a+3)|t|^2 + 1` for `|t| <= 1`; `a|t|^3 - 5a|t|^2 + 8a|t| - 4a` for `1 < |t| < 2` | 2 |
| `mitchell` | `B = C = 1/3`: `((12 - 9B - 6C)|t|^3 + (-18 + 12B + 6C)|t|^2 + (6 - 2B)) / 6` for `|t| < 1`; `((-B - 6C)|t|^3 + (6B + 30C)|t|^2 + (-12B - 48C)|t| + (8B + 24C)) / 6` for `1 <= |t| < 2` | 2 |
| `lanczos {lobes}` | `sinc(t) sinc(t / lobes)` for `|t| < lobes`, `sinc(t) = sin(pi t) / (pi t)`, `sinc(0) = 1` | `lobes` |

`cubic` with `a = -0.5` is Catmull-Rom (the usual "bicubic"); `a = -0.75` matches OpenCV. `box` with
`antialias = false` is point sampling, the aliasing generator. With `phase = 0` an odd integer factor puts each
sample on a pixel centre and picks that pixel; an even factor puts it on the border between two pixels and picks the
left (upper) one.

`truth`: `scale_x`, `scale_y`, `stretch_x`, `stretch_y`, `taps_x`, `taps_y` (the largest number of taps any output
sample uses, before the boundary rule merges taps; at fractional scales the count differs between samples).

### 3.8 `jpeg_like {quality, chroma, grid_x, grid_y}`

The lossy part of baseline JPEG, without entropy coding (which is lossless). Needs `srgb`. `quality` is 1 to 100,
`chroma` is `"444"` or `"420"`, `grid_x` and `grid_y` are 0 to 7.

1. `v = 255 * clamp(x, 0, 1)`, not rounded.
2. Colour (3 channels): `Y = 0.299 R + 0.587 G + 0.114 B`, `Cb = 128 - 0.168736 R - 0.331264 G + 0.5 B`,
   `Cr = 128 + 0.5 R - 0.418688 G - 0.081312 B`. One channel: `Y = v`, no chroma planes.
3. Canvas: pad `(8 - grid_x) mod 8` columns on the left and `(8 - grid_y) mod 8` rows on top, then right and bottom
   up to a multiple of 16, all by repeating the edge pixel. Block corners then fall on picture columns
   `x = grid_x (mod 8)`.
4. `420`: each chroma plane is averaged over 2x2 cells of the canvas.
5. Every plane: subtract 128, split into 8x8 blocks, orthonormal DCT-II
   `F(u, v) = (1/4) C(u) C(v) sum_x sum_y f(x, y) cos((2x+1) u pi / 16) cos((2y+1) v pi / 16)`, `C(0) = 1/sqrt(2)`,
   otherwise 1.
6. Quantize: `F'(u, v) = Q(u, v) * round(F(u, v) / Q(u, v))`, halves rounded away from zero.
7. `Q = clamp(floor((T * S + 50) / 100), 1, 255)` with `S = 5000 / quality` (integer division) for `quality < 50`,
   else `S = 200 - 2 * quality`. `T` is the Annex K luminance table for `Y` and the chrominance table for `Cb`, `Cr`.
8. Inverse DCT, add 128. `420`: each chroma sample fills its 2x2 cell. Inverse colour:
   `R = Y + 1.402 (Cr - 128)`, `G = Y - 0.344136 (Cb - 128) - 0.714136 (Cr - 128)`, `B = Y + 1.772 (Cb - 128)`.
9. Crop to the picture, `y = clamp(value, 0, 255) / 255`, not rounded. An 8-bit result needs a `quantize` step.

`truth`: `quality`, `chroma`, `grid_x`, `grid_y`, `luma_table` and `chroma_table` (64 integers each, row order).

### 3.9 `quantize {bits}`

`y = floor(clamp(x, 0, 1) * L + 0.5) / L`, `L = 2^bits - 1`, `bits` 1 to 16. Any transfer.
`truth`: `levels = L + 1`, `step = 1 / L`, `uniform_error_sigma = step / sqrt(12)`.
Aux `band_edges`: `|u1`, shape `(height, width)`, 1 where any channel's level differs from the pixel to the right or
below.

### 3.10 Filters: `gaussian_blur {sigma}`, `unsharp {sigma, amount}`, `sinc_lowpass {cutoff, half_taps, window}`

All are separable (rows, then columns) with the `reflect` boundary, and every tap set is normalized to sum 1.

- Gaussian taps: `R = ceil(4 sigma)`, `g[k] = exp(-k^2 / (2 sigma^2))` for `k = -R..R`, divided by their sum.
- `gaussian_blur`: `y = g * x`.
- `unsharp`: `y = x + amount * (x - g * x)`.
- `sinc_lowpass`: `K = half_taps`, `h[k] = 2 fc sinc(2 fc k) * w[k]` for `k = -K..K`, `fc = cutoff` in cycles per
  pixel (0 < fc <= 0.5), divided by their sum. Windows: `rect` (`w = 1`), `hann`
  (`w[k] = 0.5 + 0.5 cos(pi k / (K + 1))`), `lanczos` (`w[k] = sinc(k / (K + 1))`).

Step response of a 1-D tap set `e`: `S[n] = sum_{k <= n} e[k]`. `overshoot = max_n S[n] - 1`,
`undershoot = -min_n S[n]`, both floored at 0. For `unsharp` the 1-D set is `e = (1 + amount) delta - amount g`.
`truth`: `taps` (the 1-D set), `step_overshoot`, `step_undershoot`. For `rect` the overshoot tends to the Gibbs
value 0.0895 as the cutoff falls and the taps grow (0.0907 at cutoff 0.05 with 256 half taps). At higher cutoffs
the pixel grid samples the ripple off its peak, so the value depends on the cutoff (0.1148 at cutoff 0.25 with 3
half taps). A window changes how far the ripple reaches, not whether a sharp cutoff rings.

### 3.11 `video {matrix, range, bits, chroma, siting}`

What a picture goes through when it is stored as video without compression: colour difference signals with fewer samples,
whole code values, and back. Needs `srgb`: the values are taken as the encoded `R'G'B'` of the video, and no other transfer
curve is applied. `matrix` is `"bt601"`, `"bt709"` or `"bt2020"`, `range` `"limited"` or `"full"`, `bits` 8 or 10, `chroma`
`"444"`, `"422"` or `"420"`. `siting` says where a chroma sample sits; it is required for `422` and `420` and an error for `444`.

1. `v = clamp(x, 0, 1)`.
2. `Y = G + K_R (R - G) + K_B (B - G)`, which is exact for grey, `C_B = (B - Y) / (2 (1 - K_B))`, `C_R = (R - Y) / (2 (1 - K_R))`, with `(K_R, K_B)`
   `(0.299, 0.114)` for `bt601`, `(0.2126, 0.0722)` for `bt709` and `(0.2627, 0.0593)` for `bt2020` (its form with
   non-constant luminance).
3. Fewer chroma samples: `422` halves the width of `C_B` and `C_R`, `420` width and height; `N` samples become `ceil(N / 2)`.
   Along a halved axis chroma sample `k` sits either on luma sample `2k` (on) or midway between `2k` and `2k + 1` (between):

   | `siting` | across | down (`420` only) | used by |
   |---|---|---|---|
   | `left` | on | between | MPEG-2 and most video since; `422` in the ITU texts |
   | `center` | between | between | MPEG-1, JPEG |
   | `top_left` (`420` only) | on | on | BT.2020, BT.2100 |

   On: `c[k] = (C[2k - 1] + 2 C[2k] + C[2k + 1]) / 4`. Between: `c[k] = (C[2k] + C[2k + 1]) / 2`. An index outside the
   picture takes the nearest sample inside. Across first, then down.
4. Code values, with `M = 2^bits - 1` and `q = 2^(bits - 8)`: limited `D_Y = r((219 Y + 16) q)`, `D_C = r((224 C + 128) q)`; full
   `D_Y = r(M Y)`, `D_C = r(M C + 2^(bits - 1))`. `r(z) = min(max(floor(z + 0.5), 0), M)`.
5. Back to numbers: the same formulas solved for `Y` and `C`, without rounding.
6. All chroma samples again: a value between two chroma samples is their straight-line blend. On: `C[2k] = c[k]`,
   `C[2k + 1] = (c[k] + c[k + 1]) / 2`. Between: `C[2k] = (c[k - 1] + 3 c[k]) / 4`, `C[2k + 1] = (3 c[k] + c[k + 1]) / 4`. An
   index outside takes the nearest sample. Down first, then across; the size is that of the picture.
7. `d_R = 2 (1 - K_R) C_R`, `d_B = 2 (1 - K_B) C_B`, `R = Y + d_R`, `B = Y + d_B`, `G = Y - (K_R d_R + K_B d_B) / (1 - K_R - K_B)`. Then
   all three are clamped to [0, 1]. The result is not rounded; an 8-bit picture needs a `quantize` step.

One channel: `Y = v` goes through steps 4 and 5 and the clamp; the parameters are checked in the same way.

The ITU texts fix steps 2 and 4 and the positions. They leave the filters of steps 3 and 6 open, and real encoders and players
differ there; these are the shortest that fit the positions. Decoding with a wrong matrix or range is not covered.

`truth`: `k_r`, `k_b`, `luma_step` and `chroma_step` (the size of one code value in `Y` and `C`: `1 / (219 q)` and `1 / (224 q)`, or
`1 / M` for both), `chroma_width`, `chroma_height`, `offset_x`, `offset_y` (how far chroma sample `k` sits right of or below luma
sample `2k`: 0 or 0.5; 0 along an axis that is not halved), `clipped_fraction` (share of samples that lay outside [0, 1] by
more than `1e-9` before the clamp of step 7; the clamp of step 1 is not counted). For one channel only `luma_step` and `clipped_fraction`.

## 4. Scenes and sequences

A scene has a reference size `(width, height)` in pixels and layers ordered back to front. Layer 0 must have the
shape `plane`. Texture colours are linear light.

### 4.1 Placement

A layer point with local coordinates `u` appears at `p = c(t) + s(t) * Rot(theta(t)) * u`, `t` the frame number.

- `c(t) = center + velocity * t + amplitude * sin(2 pi t / period + phase)` (per axis; no sway without `sway`).
- `theta(t) = angle + spin * t` (degrees in the recipe, converted to radians). `s(t) = scale + zoom * t`, which must
  stay positive.
- Inverse: `u = Rot(-theta(t)) * (p - c(t)) / s(t)`.

### 4.2 Shapes (in local coordinates)

`plane` (everywhere), `disk {radius}` (`|u| < radius`), `rect {half_width, half_height}`
(`|u_x| < half_width` and `|u_y| < half_height`), `text {text, size, stroke}` (section 4.6).

The visible layer at `(p, t)` is the highest layer whose shape contains `u`.

### 4.3 Textures (in local coordinates, values in linear light)

| `kind` | Value |
|---|---|
| `flat {color}` | `color` |
| `checker {period, a, b}` | `a` when `floor(u_x / period) + floor(u_y / period)` is even, else `b` |
| `sine {period, angle, lo, hi}` | `lo + (hi - lo) * (0.5 + 0.5 sin(2 pi (u_x cos(angle) + u_y sin(angle)) / period))` |
| `zone_plate {k, lo, hi}` | `lo + (hi - lo) * (0.5 + 0.5 cos(k (u_x^2 + u_y^2)))`; local frequency `k |u| / pi` cycles per pixel |
| `gradient {angle, length, from, to}` | `from + (to - from) * clamp(0.5 + (u_x cos(angle) + u_y sin(angle)) / length, 0, 1)` |
| `value_noise {cell, seed, lo, hi}` | lattice value `L(i, j)` = `u1` of `Stream(derive_key(seed, "value_noise", 0, "lattice"))` at `Site(i, j, 0, 0)`; with `q = u / cell`, `i = floor(q_x)`, `f = q - floor(q)`, `w(f) = f^2 (3 - 2f)`: bilinear blend of the four corner values with weights `w(f_x)`, `w(f_y)`; result `lo + (hi - lo) * blend` |
| `patches {cols, rows, size, lo, hi}` | a `cols x rows` grid of `size`-pixel squares centred on the local origin; patch `(i, j)` has value `lo + (hi - lo) * (j * cols + i) / (cols * rows - 1)`; `lo` outside the grid |

`lo`, `hi`, `from`, `to`, `a`, `b`, `color` are 3-value colours; a single number means grey. Every `angle` in a
recipe is in degrees.

### 4.4 Rendering

Output size `(w, h)`, `S_x = width / w`, `S_y = height / h` (scene pixels per output pixel).

- Point sample with offset `o` (in output pixels): output pixel `(i, j)` takes the visible layer's texture at
  `p = ((i + 0.5 + o_x) * S_x, (j + 0.5 + o_y) * S_y)`.
- Reference with `n` samples: the mean of point samples at the offsets
  `o_m = ((m + 0.5) / n - 0.5, phi_2(m) - mean_k phi_2(k))`, `m = 0..n-1`, `phi_2` the base-2 radical inverse. This
  is a Hammersley set moved so that its mean is the pixel centre on both axes; the mean of `phi_2` is
  `0.5 - 1 / (2n)` when `n` is a power of two. With `n = 1` the one sample is the pixel centre.
- Jitter for frame `t` with period `P`: `o_t = (H_2(1 + t mod P) - 0.5, H_3(1 + t mod P) - 0.5)`, `H_b` the Halton
  radical inverse in base `b`. The manifest records `o_t` for every frame.

### 4.5 Ground truth per frame (at unjittered pixel centres of the grid named)

For output pixel centre `p` at frame `t`, with visible layer `L` and local point `u`:

- Motion vector: `p_prev = place_L(u, t - 1)`, `mv = ((p_prev - p)_x / S_x, (p_prev - p)_y / S_y)`. Adding `mv` to a
  pixel centre gives where that surface point was one frame earlier, in pixels of this grid. `p` is taken as
  `place_L(u, t)`, the same arithmetic as `p_prev`, so a layer that does not move has vectors of exactly 0.
- Status: 0 history is valid; 1 disoccluded (the visible layer at `(p_prev, t - 1)` is not `L`, which is decided by
  the layers above `L` alone, because the point belongs to `L` in every frame); 2 entered the frame
  (`p_prev` outside `[0, width) x [0, height)`); 3 first frame (`t = 0`).
- Age: the number of consecutive earlier frames `t-1, t-2, ...` in which the same surface point was inside the frame
  and visible, capped at 255 and at `t`.
- Layer id: the index of `L`.
- Edge (reference grid only): 1 when the reference samples of the pixel hit more than one layer.

### 4.6 Letters

The shape `text` is a drawing of letters with a round pen: `u` is inside when its distance to a stroke is below `stroke / 2`. Motion,
occlusion and edges are therefore as exact as for a disk. A point exactly on the border counts as inside or outside by the
last bit of 64-bit arithmetic, the same way on every machine. The letters are our own and drawn for this file: no font file is read.

- `size` is the height of a letter without the pen, in scene pixels at scale 1; one unit is `size / 6`. A letter fills 4 units
  across and 6 down, the next one starts 6 units to the right, and a new line (`\n`) 10 units below. The pen adds `stroke / 2`
  on every side. The tail of the comma goes one unit lower, which changes neither the block nor its centre.
- With `c` characters in the longest line, spaces included, and `l` lines, one more than there are `\n`, the block is
  `6c - 2` units wide and `10l - 4` high. Its centre is the local origin; every line starts at its left edge.
- `text`: 1 to 1000 characters out of the table, the space and `\n`, at least one of them drawn. `size` is above 0, `stroke` above
  0 and at most `size / 3`: then no two letters touch, and a point needs a look at one letter only.

Strokes in units, `x` then `y` for each corner, `y` downwards, `/` between strokes. A stroke of one point is a dot.

| | Strokes | | Strokes |
|---|---|---|---|
| `A` | `06 02 20 42 46 / 04 44` | `W` | `00 16 22 36 40` |
| `B` | `03 33 42 41 30 00 06 36 45 44 33` | `X` | `00 46 / 40 06` |
| `C` | `41 30 10 01 05 16 36 45` | `Y` | `00 23 40 / 23 26` |
| `D` | `00 20 42 44 26 06 00` | `Z` | `00 40 06 46` |
| `E` | `40 00 06 46 / 03 33` | `0` | `10 30 41 45 36 16 05 01 10 / 32 14` |
| `F` | `40 00 06 / 03 33` | `1` | `11 20 26 / 16 36` |
| `G` | `41 30 10 01 05 16 36 45 43 23` | `2` | `01 10 30 41 42 06 46` |
| `H` | `00 06 / 40 46 / 03 43` | `3` | `01 10 30 41 42 33 44 45 36 16 05 / 13 33` |
| `I` | `10 30 / 20 26 / 16 36` | `4` | `36 30 04 44` |
| `J` | `40 45 36 16 05` | `5` | `40 00 03 33 44 45 36 16 05` |
| `K` | `00 06 / 40 03 46` | `6` | `41 30 10 01 05 16 36 45 44 33 03` |
| `L` | `00 06 46` | `7` | `00 40 16` |
| `M` | `06 00 23 40 46` | `8` | `13 02 01 10 30 41 42 33 44 45 36 16 05 04 13 33` |
| `N` | `06 00 46 40` | `9` | `05 16 36 45 41 30 10 01 02 13 43` |
| `O` | `10 30 41 45 36 16 05 01 10` | `.` | `26` |
| `P` | `06 00 30 41 42 33 03` | `!` | `20 24 / 26` |
| `Q` | `10 30 41 45 36 16 05 01 10 / 24 46` | `,` | `26 17` |
| `R` | `06 00 30 41 42 33 03 / 23 46` | `:` | `22 / 25` |
| `S` | `41 30 10 01 02 13 33 44 45 36 16 05` | `-` | `13 33` |
| `T` | `00 40 / 20 26` | `+` | `21 25 / 03 43` |
| `U` | `00 05 16 36 45 40` | `/` | `40 06` |
| `V` | `00 26 40` | `?` | `01 10 30 41 42 23 24 / 26` |

## 5. Temporal metrics

Inputs: output frames `O_t`, optional reference frames `R_t`, backward flow `F_t` and status `V_t` for `t >= 1`.
All metrics run on luma of the stored values. Frames should be display-encoded (`srgb`).

- Warp: `(W_t A)(p) = A(p + F_t(p))`, bilinear between pixel centres. A pixel is valid when `V_t(p) = 0` and the
  sample position lies inside the hull of pixel centres. Sums below run over valid pixels of frames `t >= 1`.
- M1 warp error (no reference): `e_t = O_t - W_t O_{t-1}`, `warp_rms = sqrt(mean(e^2))`.
- Error field: `d_t = O_t - R_t`. `error_rms = sqrt(mean(d_t^2))` over the same pixels.
- M2 temporal residual: `r_t = d_t - W_t d_{t-1}`, `residual_rms = sqrt(mean(r^2))`.
- M2 persistence: `rho_1 = sum(d_t * W_t d_{t-1}) / sqrt(sum(d_t^2) * sum((W_t d_{t-1})^2))`. Near 1 the error
  travels with the content (steady softness). Near 0 it is new every frame (boiling). Below 0 it alternates
  (strobing). Undefined (reported as null) when either sum of squares is 0.
- M3 shimmer over a window of `n` frames ending at `t`: `D_k(p) = d_{t-k}(p + F_{t -> t-k}(p))` with the composed
  flow `F_{t -> t-k}(p) = F_{t -> t-k+1}(p) + F_{t-k+1}(p + F_{t -> t-k+1}(p))` (flow sampled bilinearly, status by
  nearest pixel; a pixel is used when every step is valid). Temporal mean `m = mean_k D_k`; shimmer map
  `sqrt(mean_k (D_k - m)^2)`; `shimmer_rms` its root mean square. Power per temporal frequency `j / n`:
  `P_j = |sum_k D_k exp(-2 pi i j k / n)|^2 / n^2`, pooled as a mean over pixels, `j = 0..n/2`.
- M4 ghosting: regressors `x_k = R_{t-k} - R_t` at the same screen position (not warped), `k = 1..K`. Over pixels
  with `|x_1| > tau` (default 0.02), solve least squares `d_t ~ sum_k h_k x_k`. Report `h_1..h_K` and
  `ghost_weight = sum_k h_k`. An accumulator `O_t = (1 - alpha) R_t + alpha O_{t-1}` gives
  `h_k = (1 - alpha) alpha^k`.
  Softness and sharpening are errors that look partly like an older frame, so a system without any history has weights
  that are not 0 (they add up to 0.32 for `bilinear` on the clip `rotation-x3`). `ghost_separation` says whether the fit can tell the older
  frames apart at all. With `C_ij = sum(x_i x_j) / sqrt(sum(x_i^2) sum(x_j^2))`
  over the same pixels, it is `min_k 1 / (C^-1)_kk`: the smallest share of one regressor that the others cannot
  explain. It is 1 when the regressors are at right angles, and 0 when one is a mix of the others or the fit has no
  solution. It depends on the reference and the settings, never on the output. Under slow motion it is near 0, and
  the weights are then far outside [0, 1] without any ghost.
- M5 disocclusion recovery: `E(a) = sqrt(mean(d_t^2))` for `a = 0..A` over pixels of age `a` in frames `t > a`, and
  `E_inf` (steady state) over all pixels of age above `A`. A pixel of age `t` has been visible since the first frame:
  its error is the start of the sequence, not a recovery, and such pixels would outnumber the uncovered ones. Report the curve, `E(0) / E_inf`, and the smallest `a` with `E(a) <= 1.1 E_inf`.
  `uncovered_pixels` is the number of status 1 pixels over all frames.
- M6 flicker: `g_t = mean(O_t) - mean(R_t)` over all pixels; `flicker_rms = sqrt(mean_t (g_t - g_{t-1})^2)`.

Spatial quality on a frame pair: `psnr_db = -10 log10(mean((O - R)^2))`; SSIM (Wang et al. 2004) with an 11x11
Gaussian window of sigma 1.5, `C1 = 0.01^2`, `C2 = 0.03^2`, on luma, mean over the picture. The window is
reflected at the picture border.

In the report of a sequence both are taken on luma. `psnr_db` comes from the squared error of all frames together,
`-10 log10(sum_t sum_p (O_t - R_t)^2 / (T N))` for `T` frames of `N` pixels, so it is infinite only when every
frame equals its reference (JSON writes that as `null`). `ssim` is the mean of the per-frame values.

## 6. Injectors: known faults for testing the checker

Each takes reference frames (and flow, status and age where named) and returns output frames with one fault of known
size.

| Injector | Output | Expected reading |
|---|---|---|
| `ideal` | `O_t = R_t` | every error metric 0 |
| `blur {sigma}` | `O_t = g * R_t` | `error_rms > 0`, `rho_1` near 1 |
| `flicker {amplitude}` | `O_t = R_t * (1 + amplitude * (-1)^t)` | `flicker_rms = 2 * amplitude * mean(R)` for a steady scene |
| `shimmer {sigma}` | `O_t = R_t + sigma * z` per sample, new every frame | `error_rms = sigma`, `rho_1` near 0, `residual_rms = sigma * sqrt(1 + q)`, `q` the mean sum of squared bilinear weights (1 for whole-pixel motion) |
| `ghost {alpha}` | `O_0 = R_0`, `O_t = (1 - alpha) R_t + alpha O_{t-1}` | `h_k = (1 - alpha) alpha^k` |
| `stale_history {alpha}` | `O_t = (1 - alpha) R_t + alpha W_t O_{t-1}` on every pixel where the warp sample exists, status ignored | error concentrated on status 1 pixels |
| `fresh_pixel_noise {sigma, decay}` | `O_t = R_t + sigma * decay^age * z` | `E(a) = sigma * decay^a` |

The readings that name `sigma` hold for one-channel frames. On three-channel frames the noise is independent per
channel and the metrics run on its luma, which is `sqrt(0.2126^2 + 0.7152^2 + 0.0722^2) = 0.7496` of it.

## 7. Recipes

A recipe is one JSON file, `schema = "gtbench.recipe/1"`. Unknown fields are errors.

- `seed`: a string of `0x` and 1 to 16 hex digits (JSON numbers cannot hold every 64-bit value).
- `stills`: list of `{id, source, ops}`. `sequences`: list of sequence entries. Either may be left out, not both.
  An `id` is 1 to 64 characters from `a-z`, `0-9`, `-` and `_`, unique within the recipe. It is the `item_id` of
  every random stream of that item.
- `purpose`, on a still or a sequence: `"training"` or `"test"`. It may be left out, and an item without it is a test
  item. It changes no sample. Section 8.1 uses it.
- Still `source`, by `kind`:
  - `scene {scene, frame, samples}`: the reference render of section 4.4 at the scene's size. Linear light.
  - `png {path, transfer}`: a PNG file; `path` is relative to the recipe file, and an absolute path is refused.
    8-bit and 16-bit values are divided by 255 and 65535. `transfer` says what the file holds.
  - `npy {path, transfer}`: a `<f4` array of shape `(height, width, channels)`.
- `ops`: the operator list of section 3, run in order with `frame = 0`. `op_index` is the position in the list.
- Sequence entry: `{id, scene, frames, ref_samples, in_width, in_height, jitter_period, input_ops}`. `frames` is 1
  to 10000, because file names hold the frame number in four digits; a still's `frame` is at most 9999.
- Sizes: a scene, an input frame, a PNG source and the target of a `resize` are 1 to 16384 pixels wide and high.
  `samples` and `ref_samples` are 1 to 4096. The `sigma` of a blur (`gaussian_blur`, `unsharp`, `blur_sigma`) is
  0.001 to 256, `half_taps` at most 4096, `lobes` 1 to 16, and `patches` has at most 4096 columns and rows.
- Every frame of a sequence must be finite. A colour or texture setting that makes a 32-bit sample infinite or not
  a number stops `gen` with the frame named.
  - Reference frame `t`: the reference render at the scene's size with `ref_samples` samples. Linear light.
  - Input frame `t`: the point sample at `in_width x in_height` with the jitter offset `o_t` of section 4.4
    (`jitter_period = 0` means no jitter, `o_t = (0, 0)`), then `input_ops` with `frame = t`, so noise is new on
    every frame. Linear light unless `input_ops` change it. `input_ops` must keep the frame size, because the
    motion vectors belong to the input grid.
  - Ground truth of section 4.5 on both grids for every frame, and the edge map on the reference grid.

## 8. Datasets and manifests

`gen` writes a folder:

```
manifest.json
stills/<id>/clean.npy, degraded.npy, clean.png, degraded.png, step<k>_<name>.npy
sequences/<id>/ref/NNNN.npy, ref/NNNN.png, in/NNNN.npy, in/NNNN.png
sequences/<id>/truth_ref/mv_NNNN.npy, status_NNNN.npy, age_NNNN.npy, layer_NNNN.npy, edge_NNNN.npy
sequences/<id>/truth_in/mv_NNNN.npy, status_NNNN.npy, age_NNNN.npy, layer_NNNN.npy
sequences/<id>/aux_in/step<k>_<name>_NNNN.npy
```

`NNNN` is the frame number in four digits. PNG views are 16-bit and always sRGB-encoded (a linear picture is encoded
for its view; the `.npy` is the data). `step<k>_<name>` is auxiliary array `name` of step `k`: of a still's `ops`,
or under `aux_in` of the `input_ops` of input frame `NNNN`.

`manifest.json`, `schema = "gtbench.manifest/1"`:

- `spec` (`"gtbench.spec/1"`), `tool` (`{name, version}`), `seed` (lower case, no leading zeros), `recipe` (the
  recipe as read).
- `stills`: per item `id`, `clean` and `degraded` (file entries), `views` (`{clean, degraded}`, file entries),
  `steps` (the operator records: index, operator with parameters, transfer in and out, stream keys, `truth`, names
  of auxiliary arrays) and `aux` (a list of `{step, name, file}`).
- `sequences`: per item `id`, `frames` (the count), `ref_size` and `in_size` (`[width, height]`), `jitter` (the
  offset `[x, y]` of every frame) and `files`, one entry per frame: `ref` and `input` (file entries), `views`
  (`{ref, input}`), `truth_ref` and `truth_in` (`{mv, status, age, layer}`, and `edge` on the reference grid),
  `steps` (the operator records of the input frame) and `aux` (as for stills).
- File entry: `{path, sha256, dtype, shape, transfer}`; `path` relative to the manifest with `/` separators (a path
  that leaves the dataset folder, in its text or through a link, is refused),
  `dtype` in NumPy's notation (`<f4`, `|u1`, and `>u2` for a PNG view, which stores 16 bits high byte first),
  `shape` as `(height, width, channels)` or `(height, width)`, `transfer` only for pictures.

The manifest holds no time, host name or absolute path, so the same recipe and tool give the same bytes. Object keys
are written in a fixed order, numbers in the shortest form that reads back to the same value, two-space indent, one
final newline.

`verify` recomputes every `sha256`. `verify --regenerate` also runs the stored recipe again in memory and demands
the same manifest bytes and file hashes. Either reports every mismatch and exits 1 if there is one. A dataset does
not hold the original file of a `png` or `npy` still, so `--regenerate` starts such a still from its stored
`clean.npy` and prints a note; a change of the original file is not noticed.

### 8.1 Training exports

A network that was trained on a test clip can repeat it from memory, and its score then says nothing about new
pictures. `export-training DATASET --not-in TEST --out DIR` copies a dataset for training only when it holds nothing
of the test datasets named. `--not-in` is required and may be given several times.

Each item of `DATASET` is compared with every test item of every `TEST`. The first rule that applies refuses the item:

1. `purpose`: the item is not marked `"training"`. When any item fails this rule, the other rules are not tried for any
   item, and the output says so.
2. `scene`: its `layers` equal those of a test item. Name, recipe seed, picture size, frame numbers, samples, jitter
   and operators do not count. Equal means equal values as read: `0.5` and `[0.5, 0.5, 0.5]` are the same colour.
3. `random`: it uses the same random numbers as a test item. That is a `value_noise` texture with the same `seed`,
   whatever its cell size, colours, movement or shape, or an operator with the same stream key (section 2).
4. `picture`: one of its pictures, damaged ones and views included, has the SHA-256 of a picture of a test item.
5. `similar`: one of its clean pictures scores 0.7 or more against one of a test item, by the measure below.

Rule 5 compares the clean picture of a still. Of a sequence of `T` frames in `DATASET` it compares the reference frames
`0`, `floor(T / 2)` and `T - 1`, and of a sequence in a `TEST` every reference frame. Each picture of `DATASET` is compared
in eight ways: as it is, mirrored left to right, upside down and both, and the same four with rows and columns swapped.
Together these are all mirror images and quarter turns, which are often used to multiply training data.
Against the 48 upscaler clips this takes 1 to 3 seconds for each training clip.

- Small copy: luma of the sRGB-encoded picture, resized with the `triangle` kernel, `antialias = true`,
  `boundary = clamp`, so that its longer side has 64 pixels and the other `max(1, floor(64 * short / long + 0.5))`.
- Detail: `d = copy - g * copy`, with `g` the Gaussian of section 3.10 and `sigma = 2`. Its energy is `E = sum d^2`. A
  picture whose mean `d^2` is below `1e-5` has too little detail and is not compared.
- For two details `a` and `b` and every shift by whole pixels, the sums run over the pixels where both exist. A shift
  counts when `sum a^2 >= 0.7 E_a` and `sum b^2 >= 0.7 E_b`. The score is the largest
  `|sum a b| / sqrt(sum a^2 * sum b^2)` over the shifts that count, and 0 when none does. It is 1 for the same picture,
  close to 1 for it at another size, as a negative or in other colours that keep the order of light and dark, and near 0
  for unrelated detail.

A refusal prints one line for each refused item, with the rule, the test item and its dataset, and exits 1. Both a
refusal and a success say how many test items were compared, and how many items of the `TEST` datasets are marked
`"training"` and were left out. A `TEST` without a test item, a file that does not match its hash and a `DIR` that is not
empty are input errors, exit code 2. In all these cases nothing is written.

`DIR` gets every file that the manifest of `DATASET` lists and the `manifest.json` itself, with the same bytes, and last
`training.json`, `schema = "gtbench.training/1"`: `manifest_sha256` (of the exported manifest), `rules`
(`"gtbench.split/2"`; any change to the rules or limits above raises it), `checked_against` (`{manifest_sha256,
test_items}` for each `TEST` in the order given) and `closest` (`{score, item, test_item}` of the highest score of rule 5,
or `null` when no two pictures could be compared).
A folder without `training.json` is not a finished export.

What this does not catch. It guards against mistakes, not against someone who edits files to get around it: the recipe,
the purposes and the stream keys in a manifest are taken as true. `verify --regenerate` proves that the scenes and the
stream keys belong to the files. Nothing proves a purpose, or where an imported picture came from.

Rules 2 and 3 know a scene by its recipe. Where they are silent, only rule 5 is left: for a changed test scene that has
no `value_noise`, and for an imported picture of any test clip, such as a screenshot. Rule 5 misses it when it is

- turned by about 5 degrees or more away from a quarter turn, or stretched along one axis only;
- enlarged by about 10 % or more, cut so that less than 70 % of the detail remains, or shown smaller on a wider canvas;
- changed by an added object or bright light, or by new colours for each layer on its own;
- smooth or faint, such as a copy at a few percent of its contrast. A test picture like that is not protected either.

Also not caught:

- A likeness that shows only in frames of the training sequence other than the three compared.
- A clip of a `TEST` that is marked `"training"`. It protects nothing, and `suite` still scores it. The count of items
  left out shows that there are some; their scores say nothing about a network that was trained on them.
- Two pictures of the same kind, such as two different zone plates. That is meant: kinds may be shared, scenes may not.

Texts are such a kind: seven clips laid out like the text and video clips, with other words, scored at most 0.53 against
them, and recoloured copies of three of them 0.84 to 1.00.

The other way round, very simple pictures do look alike: two smooth ramps or two plain disks can be refused although
they were made apart.

## 9. Harness contract (system under test)

A system under test is a command. The harness calls it as `COMMAND --job JOB.json`.

`JOB.json`, `schema = "gtbench.job/1"`:

- `sequence`, `in_size` and `out_size` (`[width, height]`, each 1 to 16384), `transfer` (of the input frames),
  `out_dir`.
- `frames`: per frame `{index, input, mv, jitter}`. `input` and `mv` are absolute paths to `.npy` files on the input
  grid (`mv` in input pixels, the convention of section 4.5); `jitter` is `[x, y]` in input pixels. Frame 0 has
  `mv = null`. A system under test gets no status, age or reference: a real upscaler would not have them.

The command writes `out_dir/NNNN.npy` for every frame, `<f4` of shape `(out_height, out_width, channels)`, and
`out_dir/result.json` with `schema = "gtbench.result/1"`, `transfer` (of its frames, default `linear`), `frame_ms`
(its own per-frame times, optional) and `notes` (optional). Exit code 0 means success.

`run` writes the job, starts the command, checks that every frame exists with the right shape and finite values,
scores the frames against the reference (section 5 and the spatial scores, on sRGB-encoded luma) and writes
`run.json`, `schema = "gtbench.run/1"`: the job, the command, wall time per repeat, the result file, the checker's
settings, the report and a `label` per group of numbers. A system that breaks the contract (a missing, misshapen
or non-finite frame, a failed command, a bad result file) is a failed check.

- Before the system starts, `run` checks the hash of every input frame and motion file the job will name, that
  the manifest's sizes are 1 to 16384 a side and match the reference frames, and the checker's settings. `--repeats`
  is 1 to 1000.
- `--time-limit SECONDS` (a whole number, 1 to 86400) stops an outside command that is still running after that time; the
  run is then a failed check, and the message names the limit. Without it the harness waits without a limit. Only the
  command itself is stopped, not a program that it started in turn. With a limit the wall time can come out up to about
  2 ms longer. It is a usage error for a built-in system. A run through `pilot` hands the limit to `pilot`, which counts
  from the start of the command and stops everything the command started.
- A command that ends with success but leaves a program running is a failed check too: that program would work beside the
  next run. The harness sees it when it still holds the command's standard output or error one second after the command
  ended. A program that has closed both is not seen, and through `pilot` this is not checked.
- Before each start the harness empties `RUN/out`. When the run folder is no longer where it was made, for example because a
  system put a link in its place, the run is a failed check and nothing is removed.
- With two or more repeats `run.json` has `same_frames`: whether every repeat wrote the same bytes in every frame file. A
  system that is not repeatable is reported and not refused.
- The `RUN` folder must be new or empty. It gets `job.json`, the frames in `out/`, what an outside command printed
  in `system.log`, `run.json`, and heat pictures in `heatmaps/` (`error_NNNN.png`, `residual_NNNN.png`,
  `shimmer.png`) whose brightest colour stands for 0.1 or more, so that two systems can be compared by eye.
- `wall_time` is labelled `MEASURED` with three or more repeats and then carries `count`, `min_ms`, `median_ms`
  and `max_ms`; with fewer it is `SINGLE RUN` with each time listed. `covers` says what the clock ran over: the
  whole command with reading and writing files, and for a card run also the wait for the card lock. Card speeds
  should come from `frame_ms`.
- The report is labelled `COMPUTED` (the same frames give the same numbers) and the result file `REPORTED` (taken
  from the system under test, not checked). With several repeats the frames of the last one are scored.

A system marked `gpu: true` (flag `--gpu`) is started only as section 9.4 says. `card_state` (`{before, after}`) holds the
readings of section 9.4 around a card run, and `"not recorded"` for any other run.

Built-in systems, also reachable as `gtbench sut NAME --job JOB.json` so that the contract is exercised from
outside:

| Name | Output frame |
|---|---|
| `nearest`, `bilinear`, `bicubic`, `lanczos3` | `resize` of the input frame with kernel `box`, `triangle`, `cubic {a: -0.5}`, `lanczos {lobes: 3}`, `antialias = false`, `boundary = clamp` and `phase = -jitter`, which puts each sample back where it was taken |
| `accumulate {alpha, clamp}` | `U_t` = the `bilinear` frame. `O_0 = U_0`. For `t >= 1`: `H = W_t O_{t-1}`, the last output warped with the input motion vectors resized to the output grid (`triangle`, `antialias = false`, `boundary = clamp`) and multiplied by the scale factor per axis; where the warp sample falls outside the picture `H = U_t`. With `clamp`, `H` is limited per channel to the smallest and largest value of `U_t` in the 3 x 3 neighbourhood. `O_t = (1 - alpha) U_t + alpha H` |

### 9.1 Score files

`suite` runs one system on every sequence of a dataset, in the order of the manifest, each as `run` does with one
repeat, into `RUN/<id>/`. When all have passed it writes `RUN/scores.json`, `schema = "gtbench.scores/1"`:

- `manifest_sha256` (of the bytes of the dataset's `manifest.json`), `spec`, `scoring` (`"gtbench.scoring/1"`, the version
  of the rules of section 5; any change that can alter a figure raises it), `system` (as in `run.json`), `checker`
  (the settings) and `sequences`, an object from sequence id to the report of section 5, ordered by id.

It holds no time and no output path, so the same frames give the same bytes. The command of an outside system is stored
as it was given: a folder or user name in `--sut` is in the file, so look before you share one. The first system failure ends the suite
with exit code 1 and the sequence named, and no `scores.json` is written. A command that cannot be started is an input
error, exit code 2, as in `run`. A baseline has to be made anew when the clips or the scoring version change.

### 9.2 Comparing with a baseline

A baseline is a score file that was accepted. `compare SCORES BASELINE` judges each figure of each sequence by this
table and reports every one that is worse by more than its allowance. A figure exactly at its allowance passes.

| Figure | Judged when | Worse is | Allowance |
|---|---|---|---|
| `error_rms`, `residual_rms`, `shimmer_rms`, `flicker_rms` | the baseline has it | higher | 5 % of the baseline, at least 0.0005 |
| `psnr_db` | always (`null` is infinite) | lower | 0.1 dB |
| `ssim` | the baseline has it | lower | 0.002 |
| `age_curve` at ages 0, 1, 2 and 3 | `uncovered_pixels > 0` and the baseline has it | higher | 5 % of the baseline, at least 0.0005 |

- Every field of a report must be in the file; `null` stands for a figure that is not defined. A judged figure that is
  `null` in the new file only is worse, except `psnr_db`, where `null` is infinite and passes. The reverse is strict: against
  a baseline of infinite `psnr_db` every output that is not perfect is worse, however small its error. A score file without sequences is refused.
- The other figures are not judged. The ghost weights react to softness as well as to ghosts (M4), so a sharper or
  softer system without any ghost would fail; a real ghost shows in `error_rms` and in the error of uncovered pixels.
  `fresh_penalty` and `frames_to_recover` are relative to the settled error, so they
  get worse when only the settled error gets better.
- Two files can be compared when `manifest_sha256`, `spec`, `scoring`, `checker`, the sequence ids and each sequence's
  `uncovered_pixels` are equal. Otherwise `compare` exits 2 and names what differs. `system` may
  differ.

### 9.3 Error maps as numbers

`temporal --maps DIR`, `run --maps` and `suite --maps` also write the maps behind the figures of section 5, as `.npy`:
`temporal` into `DIR`, which must be new or empty, `run` into `RUN/maps/` and `suite` into `RUN/<id>/maps/`. `DIR` is
checked before anything is written, and the maps are written before the report or `run.json`, so no new record stands
beside half the maps. A report of an earlier run at the same `--report` path stays as it was when the command fails. A
system under test that writes into `RUN/maps/` itself is an input error. Without the flag nothing changes, and no figure
depends on it. The maps take 9 bytes for each pixel of each frame: 10 MB for one of the 48 upscaler clips, 0.5 GB for all.

| File | Content |
|---|---|
| `error_NNNN.npy` | `d_t = O_t - R_t`, every pixel of every frame |
| `residual_NNNN.npy` | `r_t`, and 0 where `valid` is 0 |
| `valid_NNNN.npy` | 1 for a valid pixel of section 5, else 0; all 0 in frame 0 |
| `shimmer.npy` | the shimmer map of the last window, and 0 where `shimmer_valid` is 0 |
| `shimmer_valid.npy` | 1 where the point could be followed through the window, else 0 |

Values are `<f4` and signed, masks `|u1`, all of shape `(height, width)` on the reference grid, in units of sRGB-encoded luma
(1 is the step from black to white). The two shimmer files are left out when the report has no `shimmer_rms`: the sequence
is shorter than the window, or no point could be followed through it.

The masks are there because the figures leave pixels out. With `n` the number of ones in all `valid` maps, which is
`valid_pixels`:

- `error_rms = sqrt(sum error^2 / n)` and `residual_rms = sqrt(sum residual^2 / n)`, both over the pixels where `valid` is 1;
- `shimmer_rms = sqrt(sum shimmer^2 / m)` over the `m` pixels where `shimmer_valid` is 1;
- `psnr_db = -10 log10(mean error^2)` over every pixel of every frame; when every error is 0 it is infinite, `null` in the
  report.

The maps hold 32-bit numbers, so a root mean square worked out from them agrees with the report to one part in a million.
A plain mean over a residual or shimmer map comes out too low, because the pixels that were left out hold 0.

### 9.4 Runs on a graphics card

A card is shared with other programs, and a run beside another one spoils the times of both. With `--gpu` the outside
command is started only in one of two ways:

- `--gpu` alone: through `pilot run --gpu`, a job gate that waits for the lock of the card and holds it. Without `pilot`
  on the path the harness refuses.
- `--gpu --card-lock FILE`: the harness claims `FILE` itself, before its first reading of the card and until after the
  last. `FILE` is made when it does not exist; a file that is not empty, or not an ordinary file, is refused, so that
  nobody's document is used by mistake. When another program holds it, the harness does not wait: input error, exit code
  2, before anything is written.

The claim is the open file itself, held in a way that the operating system ends with the program: an exclusive `flock` on
Unix, an open (for reading and writing) without sharing on Windows. The started command inherits the open file as its
standard input, which reads as empty. So the claim lasts until the harness and every program that inherited the file have
closed it, also when the harness is killed. Its limits: it works only between programs that use the same `FILE`; `FILE`
must not be deleted while it is in use; a program that the command leaves running keeps the claim, or the card without
the claim if it has closed its standard input.

Because other programs do not know the lock, the harness reads the state of the system before the start and, with
`--card-lock`, refuses (exit code 2) when `load_percent` is above 10 or not available. That is decided once; the reading
after the run is only recorded. Through `pilot` both readings are only recorded, because they are made outside its lock.
One reading, `schema = "gtbench.card/1"`:

| Field | Content |
|---|---|
| `load_percent` | load of the busiest part of the busiest graphics card, 0 to 100 |
| `cards` | per card `name`, `driver` (its version), `clock_mhz`, `memory_clock_mhz`, `temperature_c`, `power_w`, `power_limit_w`, `power_profile` |
| `system` | name and version of the operating system |
| `power_plan` | the power setting of the operating system |
| `source` | `"built-in"` or `"probe"`; written by the harness |

`power_profile` is, on Linux, the performance level and after a comma the active profile, such as `auto, BOOTUP_DEFAULT`;
the second part is missing when the driver has no profiles. A value the system does not give is the string `"not
available"`, never a guess and never 0. Every card is listed, because the harness cannot know which one a command will
use; a busy second card therefore refuses a run on the first.

- The load is the mean over one second, for the busiest engine of the busiest card on Windows and for the whole card on
  Linux. On Linux the reading comes from `/sys/class/drm` and `/proc`, on Windows from the tables and counters of the
  system through its own PowerShell, which give no clock, temperature or power. No card, vendor or driver is named in any
  decision.
- `--card-probe COMMAND` (split as in section 10) replaces it: a command whose last line of output is one reading as JSON, without
  `source`. It serves systems the built-in reading does not know, and tests without a card. A probe or built-in reading
  that fails, takes longer than 30 seconds, or gives anything but one valid reading (`load_percent` 0 to 100) is an input
  error.
- `--card-lock` and `--card-probe` without `--gpu`, and `--gpu` for a built-in system, are usage errors.
- The load is the only gate. A program that fills the memory of the card without computing, or one that rests during the
  second of the reading, is not seen.

### 9.5 Comparing the speed of two systems

`time` runs two systems in turn on one sequence and writes `RUN/timing.json`, `schema = "gtbench.timing/1"`.

- `--a SYSTEM` and `--b SYSTEM`: `builtin:NAME`, or a command (split as in section 10). `--rounds N` (1 to 1000, default 6).
  `timing.json` keeps `sequence`, `a`, `b` and `warm_up`. A built-in system runs inside the harness, so its `wall_ms` lacks the
  start of a process that a command's has: compare two built-in systems or two commands, not one with the other.
- Each round first runs both systems once, listed under `uncounted`: the card has rested during the reading before the round,
  and in the first round the files are cold too. Then come the four runs that count. Rounds 1, 3, 5, ... run A, B and then
  A, B, B, A; rounds 2, 4, 6, ... run B, A and then B, A, A, B. Each command is a new process.
- A slow drift, such as a card that gets warm, adds the same to both when it grows evenly: places 1 and 4 have the same mean
  place as 2 and 3, which is 2.5. A drift that grows unevenly, such as a card that needs a few runs to reach its clock after a
  rest, adds more to one of them; it does so to A in one round and to B in the next, so it can hide a difference but cannot
  name a system by itself.
- Every run must write each frame with the right shape and finite values; the first that does not ends the command as a
  failed check, without a `timing.json`. That is all that is checked: the quality is not scored here, so a system that
  leaves work out can win. `suite` scores it. `frames` says `a_repeatable` and `b_repeatable`, whether all runs of a system,
  the uncounted ones included, wrote the same bytes, and `a_equals_b`, whether the first runs of both wrote the same.
- `runs`: every counted run in the order it was made, none left out: `round`, `system` (`"a"` or `"b"`), `wall_ms`, and
  `frame_ms`, the median of the times the system reports, without the first `--warm-up W` frames (default 0, less than the
  number of frames), or `null` when it reports none. A reported time that is not from 0 to 1e9 is a failed check. Entries of
  `uncounted` have the same fields.
- `wall`: the result over `wall_ms`, which the harness measured; it covers the start of the process and its files. `frame`:
  the result over `frame_ms`, or `null` when a counted run has none; what it covers is up to each system, so it is comparable only
  when both count the same work. Each result has:
  - `label`: for `wall` `MEASURED` with three or more rounds and `SINGLE RUN` with fewer, for `frame` always `REPORTED`;
  - `a`, `b`: `count`, `min_ms`, `median_ms` and `max_ms` over all runs of the system;
  - `difference_ms`: per round the mean of the two B runs minus the mean of the two A runs (above 0: A is faster), in
    `per_round`, and their `min`, `median` and `max`. A difference of at most `1e-9` times the larger mean is rounding and
    counts as 0;
  - `faster`: `"a"` or `"b"` when there are six rounds or more, the differences of all rounds are above 0, or all below 0,
    both systems are repeatable and `disturbed` is empty; else `null`, not decided. Two equal systems get a name by luck
    once in 32 times with six rounds. It says nothing about the size of the difference; `difference_ms` does.
- With `--gpu` (which needs `--card-lock`, because `pilot` cannot hold a claim over several runs, and at least one outside
  command) the claim is held from start to end. The card is read before each round and after the last, so `readings` has
  one more entry than there are rounds. The first one can refuse, as in section 9.4, and also when no card has both a name and
  a driver, or `system` is not available or empty: a time without them cannot be compared with anything. Later readings refuse
  nothing: `disturbed` lists the rounds before or after which the load was above 10 or not available, or `system`,
  `power_plan` or a card's `name`, `driver`, `power_profile` or `power_limit_w` differed from the first reading. A disturbance that starts
  and ends within one round is not seen.
- `claim` is `"card-lock"`, or `"none"` without `--gpu`; `readings` and `disturbed` are then empty, and nothing is known
  about what else ran.
- `RUN/a/` and `RUN/b/` hold `job.json`, the frames of the system's last run in `out/`, and `system.log`.

## 10. Command-line tool

`gtbench` exits 0 on success, 1 when a check fails and 2 on a usage or input error, with one line on standard error
that names the file and the field.

| Command | Does |
|---|---|
| `gen RECIPE --out DIR` | writes the dataset; refuses a `DIR` that exists and is not empty |
| `verify DIR [--regenerate]` | section 8 |
| `export-training DATASET --not-in TEST [--not-in TEST ...] --out DIR` | section 8.1: one line on standard output per refused item, then exit code 1; exit code 0 when everything was copied |
| `temporal --dataset DIR --sequence ID --outputs OUT [--report FILE] [--heatmaps DIR] [--maps DIR]` | scores frames `OUT/NNNN.npy` (transfer from `OUT/result.json`, default `linear`) and writes the report of section 5 as JSON, plus heatmaps of error, residual and shimmer as PNG, and the same maps as numbers (section 9.3) |
| `run --dataset DIR --sequence ID (--builtin NAME \| --sut COMMAND [--gpu]) --out RUN [--repeats N] [--maps] [--time-limit S]` | section 9; `COMMAND` is split as below and gets `--job JOB` added |
| `suite --dataset DIR (--builtin NAME \| --sut COMMAND [--gpu]) --out RUN [--maps] [--time-limit S]` | section 9.1 |
| `time --dataset DIR --sequence ID --a SYSTEM --b SYSTEM --out RUN [--rounds N] [--warm-up W] [--time-limit S] [--gpu]` | section 9.5 |
| `compare SCORES BASELINE` | section 9.2: one line on standard output per figure that is worse, then exit code 1; exit code 0 and the number of figures judged when none is |
| `sut NAME --job JOB` | a built-in system as an outside command |

A `COMMAND` is split at spaces. A part in single or double quotes keeps its spaces and may stand anywhere in a word:
`'C:/My Tools/up.exe' --fast` has two words. Inside it, the same mark written twice stands for one; the other mark and a
backslash are ordinary characters. A part that does not end is a usage error, and so is an empty command.

With `--gpu`, `run`, `suite` and `time` also take `--card-lock FILE` and `--card-probe COMMAND` (section 9.4). `suite` holds
the claim over all sequences.

`temporal`, `run` and `suite` also take the checker's settings: `--window N` (frames in the shimmer window, default 8),
`--ghost-lags K` (default 4), `--ghost-tau X` (default 0.02) and `--max-age A` (default 16). The steady-state
figures of M5 need pixels older than `A`, so a sequence of `T` frames needs `A < T - 1`. The ghost fit needs
`K + 1 < T`; with fewer frames it reports no weights.

## 11. Sources

Every constant, table and method in the crate comes from a public source named here, or is the suite's own
choice. The source files were written from this specification and the references below. Three things come from
a library, and `THIRD-PARTY-NOTICES.md` holds the notice of each:

- The Poisson sampler for `lambda >= 10` (`poisson_ptrs` in `rng.rs`) follows NumPy's implementation of the
  published algorithm step for step and uses the same local names. NumPy is under the BSD 3-Clause licence.
- The quality scaling of section 3.8 (`scaled_table` in `ops/jpeg.rs`) restates as a formula the arithmetic of the
  Independent JPEG Group's library. The JPEG standard gives the tables and no quality setting.
- The three known answers of the Philox test were read from the Random123 library's `kat_vectors` file. Random123
  is under a BSD 3-Clause style licence.

No other function was written from library code. Direct dependencies: `serde` and `serde_json` (MIT or
Apache-2.0), `png` (MIT or Apache-2.0), `libm` (MIT). The lock file names 23 crates in all. 21 of them can be used
under MIT; `zlib-rs` (through `png` and `flate2`) is under the Zlib licence only, and `unicode-ident` (build time
only) adds Unicode-3.0.

| Item | Section, file | Source |
|---|---|---|
| Philox4x32-10: round function, multipliers `0xD2511F53` and `0xCD9E8D57`, key steps `0x9E3779B9` and `0xBB67AE85` | 2, `rng.rs` | Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC 2011. Test vectors from the `kat_vectors` file of the Random123 library |
| SHA-256 | 2, `sha256.rs` | FIPS 180-4, with the NIST test vectors |
| Key string `gtbench-key-v1`, counter layout, uniform mapping `(n + 0.5) / 2^52` | 2 | the suite's own choice |
| Normal numbers from two uniform numbers | 2 | Box and Muller, 1958 |
| Poisson numbers for `lambda >= 10`, with its constants and the switch at 10 | 2, `rng.rs` | Hormann, "The transformed rejection method for generating Poisson random variables", Insurance: Mathematics and Economics 12, 1993, algorithm PTRS. The code has the same steps and local names as NumPy's implementation of that algorithm, `random_poisson_ptrs` (NumPy, BSD 3-Clause) |
| sRGB encoding and its constants | 1, `image.rs` | IEC 61966-2-1:1999 |
| Luma weights `0.2126, 0.7152, 0.0722` | 1 | ITU-R BT.709 |
| `.npy` layout | 1, `npy.rs` | NumPy format version 1.0, as documented in `numpy.lib.format` |
| PNG reading and writing | `pngio.rs` | the PNG specification, through the `png` crate |
| Cubic kernels with parameter `a`; `a = -0.5` | 3.7 | Keys, "Cubic convolution interpolation for digital image processing", 1981 (Catmull-Rom spline) |
| `mitchell`, `B = C = 1/3` | 3.7 | Mitchell and Netravali, "Reconstruction filters in computer graphics", SIGGRAPH 1988 |
| `lanczos` kernel and window, `hann` window, windowed sinc low-pass, Gibbs value | 3.7, 3.10 | textbook signal processing (for example Oppenheim and Schafer, "Discrete-Time Signal Processing") |
| "`a = -0.75` matches OpenCV" | 3.7 | OpenCV's documented bicubic constant |
| Quantization tables | 3.8, `ops/jpeg.rs` | ITU-T T.81 (JPEG), Annex K, tables K.1 and K.2 |
| Quality scaling rule | 3.8 | the rule of the Independent JPEG Group's library (`jpeg_quality_scaling`), restated as a formula |
| Colour conversion to `Y`, `Cb`, `Cr` | 3.8 | JFIF 1.02 (ITU-R BT.601 weights) |
| 8 x 8 cosine transform | 3.8 | ITU-T T.81, section A.3.3 |
| Weights and colour differences of video | 3.11 | ITU-R BT.601-7, BT.709-6 (items 3.2, 3.3), BT.2020-2 (table 4) |
| Code values, limited and full range, rounding and clipping | 3.11 | ITU-R BT.2100-3, table 9 (10 bits; 8 bits by the same formula, as in JFIF for the full range); limited range the same in BT.709-6 and BT.2020-2 |
| Chroma positions `422` and `420` `top_left` | 3.11 | ITU-R BT.601-7, BT.709-6 (4:2:2), BT.2020-2 and BT.2100-3 (first sample co-sited) |
| Chroma positions `left` and `center` | 3.11 | ITU-T H.262 (MPEG-2) and ISO/IEC 11172-2 (MPEG-1), as described by Microsoft, "Recommended 8-Bit YUV Formats for Video Rendering" |
| Letter strokes | 4.6 | drawn for gtbench |
| Gaussian tap radius `ceil(4 sigma)`, unsharp form, step-response truth | 3.10 | the suite's own choice |
| Halton and Hammersley points | 4.4, `render.rs` | Halton, 1960; Hammersley, 1960. Moving the Hammersley set to the pixel centre is the suite's own choice |
| Halton bases 2 and 3 for camera jitter | 4.4 | common practice in temporal antialiasing (Karis, "High Quality Temporal Supersampling", SIGGRAPH 2014 course) |
| Value noise with the blend `f^2 (3 - 2f)`; zone plate | 4.3 | textbook procedural texture; standard test chart |
| Scene model, status and age definitions | 4 | the suite's own definitions |
| `ghost_separation` | 5 | the tolerance of a regressor in textbook least squares, the inverse of its variance inflation factor |
| Metrics M1 to M6 and their defaults (window 8, 4 lags, threshold 0.02, age limit 16, 10 % recovery band) | 5 | the suite's own definitions, built from textbook tools: bilinear sampling, least squares, the discrete Fourier transform |
| PSNR | 5 | standard definition |
| SSIM, its window and constants | 5, `quality.rs` | Wang, Bovik, Sheikh and Simoncelli, "Image quality assessment: from error visibility to structural similarity", IEEE Transactions on Image Processing, 2004 |
| Heat ramp anchors | `heatmap.rs`, and the script of the maths page | eight evenly spaced points of matplotlib's "inferno" colour map (released under CC0) |
| Plot colours of the maths page | `math-and-expectations.html` | four colours (`#0072b2`, `#d55e00`, `#009e73`, `#56b4e9`) from Okabe and Ito, "Color Universal Design", 2008; the rest are the page's own |
| Injectors | 6 | the suite's own definitions |
| Score of rule 5 | 8.1, `split.rs` | normalized cross-correlation, a textbook measure (for example Lewis, "Fast normalized cross-correlation", 1995) |
| Rules of a training export; copy size 64, blur 2, energy share 0.7, detail floor `1e-5`, limit 0.7 | 8.1, `split.rs` | the suite's own choice. On a trial of 385 generated pictures, copies that were moved by up to 20 of 240 pixels, turned by 1 degree, enlarged by 2 %, recoloured, made negative or resized scored 0.80 or more, and unrelated ones 0.54 or less in all eight ways, but for four zone plates whose `k` is within 10 % of the test clip's (0.70 to 0.99). Of 2022 pairs of unrelated desktop pictures the highest score was 0.69 in eight ways (0.63 as they are), but for two pairs that share a drawing. The pairs near the limit are mostly empty pictures with a small drawing |
| `accumulate` reference upscaler: blend with warped history, optional 3 x 3 neighbourhood clamp | 9 | the textbook temporal accumulation described in Karis, 2014, written from that description |
| Recipe, manifest and job file layouts; every limit (`2^53`, `2^31`, id rules, 10000 frames, 16384 pixels, 4096 samples, blur `sigma` 0.001 to 256, 4096 half taps, 16 lobes, 4096 patches a side, 1000 repeats, three repeats for `MEASURED`, heat picture limit 0.1, card load limit 10 %, 30 seconds for a reading, six rounds for a decision); the figures, conditions and allowances of a comparison | 7 to 10 | the suite's own choice |

Nothing in the crate comes from measurements of a graphics card or from any vendor's upscaler.

