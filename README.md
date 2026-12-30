# gtbench

gtbench makes test pictures and short clips whose faults are known exactly, and scores an image upscaler against that
knowledge.

You give it a recipe, a small JSON file. It draws the scenes, adds damage such as noise, blur or JPEG blocks, and
writes down every setting and every per-pixel truth map beside the pictures. For clips it also stores the exact motion
of every pixel. It then runs an upscaler on a clip and measures flicker, shimmer, ghosting, and how long a newly
uncovered area stays wrong.

The same recipe gives the same bytes on every machine tried so far (Linux on AMD, Windows on Intel), so two people can
compare scores without sending each other the pictures.

gtbench is not an upscaler, and it contains no game footage. All of its scenes are drawn from formulas.

## Install

You need [Rust](https://rustup.rs). gtbench is built and tested with Rust 1.98.1 on Linux and Windows. macOS has not
been tried. It needs no graphics card.

```bash
git clone https://github.com/j0nsh1n/gtbench
cd gtbench
cargo install --path . --locked
```

`cargo test` runs the tests. They need no graphics card and no network. The seven tests of the Direct3D
example check nothing, and still count as passed, unless `GTBENCH_CARD_PROGRAM` holds the path of the built example.

## First run

These commands take a few seconds in all:

```bash
gtbench gen examples/recipes/demo.json --out demo
gtbench verify demo --regenerate
gtbench run --dataset demo --sequence disk --builtin bilinear --out run-bilinear
```

`demo` now holds two still pictures and one clip of a moving disk, with PNG copies to look at. `verify --regenerate`
makes the data again and checks that every file has the same hash. `run-bilinear` holds the upscaled frames and a
report with the scores.

The built-in upscalers are simple ones to compare against: `nearest`, `bilinear`, `bicubic`, `lanczos3`,
`accumulate:0.9` and `accumulate:0.9:clamp`. The last two blend in older frames, which is what causes ghosting.

## Testing your own upscaler

Your upscaler can be any command that accepts `--job JOB.json`. It reads the input frames, motion vectors and jitter
offsets that the job file names, and writes its frames and a `result.json`. `docs/SPEC.md`, section 9, describes
both files.

```bash
gtbench run --dataset demo --sequence disk --sut "my-upscaler --fast" --out run-mine
```

Put a path with spaces in quotes: `--sut "'C:/My Tools/up.exe' --fast"`.

If you already have the frames, score them directly:

```bash
gtbench temporal --dataset demo --sequence disk --outputs FRAMES --report report.json --heatmaps HEAT
```

`--maps DIR` also writes the error maps as numbers (`.npy`).

### Did a change make it worse?

Score the upscaler on all 48 upscaler clips, then compare with scores you accepted earlier:

```bash
gtbench gen examples/recipes/upscaler-clips.json --out clips
gtbench suite --dataset clips --sut "my-upscaler" --out run-suite
gtbench compare run-suite/scores.json my-accepted-scores.json
```

`compare` exits with 0 when nothing got worse. Otherwise it exits with 1 and prints one line for each clip and figure
that did.

| Clip set | What is in it | Size | Time to make | Memory |
|---|---|---|---|---|
| `upscaler-clips.json` | 48 clips: eight scenes at scale 1.5, 2 and 3, clean and noisy | 1.7 GB | about 5 minutes | 2.4 GB |
| `text-video-clips.json` | 17 clips: letters, and colour stored the way video stores it | 0.6 GB | about 2 minutes | 0.8 GB |

The times are from one desktop PC. The clips are not in the repository, because you can make them with `gen`. The
SHA-256 of `manifest.json` tells you whether yours are the same:

- `upscaler-clips.json`: `fe659e18f0a76c2826575d4d0d73e4a512fe979cafab70285281aeeb3a65fcdc`
- `text-video-clips.json`: `89e17110d6984cbad6657af09c69a34516c560d330266a1f2acc7f0e0da622ae`

`examples/baselines/` holds the scores of the built-in upscalers on both sets.

### Which of two is faster?

```bash
gtbench time --dataset demo --sequence disk --a "old-upscaler" --b "new-upscaler" --out run-time
```

It runs both in turn for six rounds, or more with `--rounds`, and names a winner only when every round agrees. It does not judge
quality, so an upscaler that skips work can win.

For programs that use a graphics card, add `--gpu --card-lock card.lock`. gtbench then holds that file as a claim on
the card and refuses to start while something else keeps the card busy. Without `--card-lock`, `--gpu` looks for
`pilot`, a job queue from the author's own computers that is not published.

`examples/card/bilinear.cpp` is a small Direct3D 11 upscaler for Windows to try this with. The line at its top builds
it.

### Training a network

A network that has seen the test clips gets scores that say nothing about new pictures. Mark the items of your
training recipe `"purpose": "training"`, and export them against the sets you will test on:

```bash
gtbench gen my-training-recipe.json --out data
gtbench export-training data --not-in clips --out train
```

`train` is written only when nothing in `data` is a test scene. Section 8.1 of the spec says what this check catches
and what it does not.

## Limits

- Scenes are flat layers of simple shapes and letters. They have no transparency, lighting changes, motion blur or
  camera cuts, and a good score on them does not prove that a game looks good.
- Damage is added to each frame separately. Faults that build up from frame to frame, as in compressed video, are not
  modelled yet.
- Real footage is not supported, because gtbench cannot estimate motion by itself.
- `gen` holds a whole dataset in memory, which rules out long clips near 3840 x 2160.
- No finished upscaler has run on a graphics card through it yet. The example program has, once, on a Radeon RX 7900 XT.
- `time` misses a disturbance that starts and ends within one round. On Windows it cannot read the card's clock,
  temperature or power.
- The version is 0.1. File formats and scores may still change, and score files name the version that made them.

## Read more

| File | What it is |
|---|---|
| `docs/math-and-expectations.html` | The maths with pictures and worked examples. Download it and open it in a browser. |
| `docs/SPEC.md` | Every formula, file format and command |
| `docs/DESIGN.md` | How the code is put together and why |

## How it was made

AI agents wrote most of the code, tests and documents here, mainly Anthropic's Claude models. j0nsh1n decided
what to build, chose between the options and set the rules the agents worked under.

Because the same kind of model wrote the code and the tests, the project does not take a passing test as enough:

- The expected values in the tests come from the written spec or from published test vectors, not from the program's own
  output.
- Rules in the code were broken on purpose to check that a test fails.
- Linux and Windows have to produce the same bytes.
- Another AI session that had not written the code reviewed the larger pieces.

Mistakes can still be in here. If a number looks wrong, please open an issue with the recipe and the command.

## Licence

MIT, see `LICENSE`. One function, the Poisson sampler in `src/rng.rs`, follows NumPy's version and also carries NumPy's
BSD 3-Clause licence. `THIRD-PARTY-NOTICES.md` has that text and the other notices.
