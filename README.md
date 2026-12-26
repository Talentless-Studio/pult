# Pult

**Write an audio chain as a command. Check what it does, down to the sample.**

Pult is a Rust audio engine with 19 processing modules, a command-line interface and a DSP test kit. This source edition covers offline processing. The CLI also includes commands for talking to local plugin instances. DAW wrappers and installers are separate.

## Does buffer size change the result?

Put one impulse at sample 479, the last sample of a 10 ms block at 48 kHz. The limiter delays it by 20 samples. What happens when the host starts a new block before the impulse comes out?

Run [the experiment](modules/limiter/examples/boundary.rs) with Rust and Cargo. We tested it on macOS. It uses a synthetic mono signal and writes only text.

```sh
cargo run --locked --release -p pult-limiter --example boundary
```

| Host behavior | Samples different from one continuous pass | First difference (zero-based) |
| --- | ---: | ---: |
| Blocks of 1, 64, 480 or 1024 samples | 0 in every run | — |
| Reset the limiter every 480 samples | 1 | 499 |

The second host is intentionally broken. Resetting the delay line drops the impulse that should arrive at **479 + 20**. The example checks the missing sample against the limiter’s own latency report. Change the impulse position to 459 and predict which assertion will fail.

For a wider range of inputs, run the existing regression test.

```sh
cargo test --locked -p pult-limiter --test standard block_size_does_not_matter
```

The limiter processes the same input in one pass, then in blocks of 1, 64, 480, 4096 and varying sizes. The test compares each output sample for mono and stereo at 48 kHz, across three settings. See [the implementation](testkit/src/lib.rs).

## Inspect and use the engine

```sh
cargo run -p pult -- modules
cargo run -p pult -- help limiter
```

For a WAV you own, choose unused output names in a scratch directory.

```sh
cargo run -p pult -- run 'limiter gain=6 ceiling=-1' input.wav result.wav --json report.json
cargo run -p pult -- measure result.wav
```

### Using a pipe

You can stop reading early, for example with `pult help | head -n 5`. A closed output pipe leaves the command running so a render can finish writing its requested JSON file. Invalid commands and file errors still exit with code 1. [The CLI tests](cli/tests/closed_stdout.rs) close the reader before the first byte to exercise this reliably.

Found a difference between block sizes? Include the module, settings, sample rate, channels and smallest failing block pattern. Please keep session files and private recordings local.

---

[More open source from Talentless Studio](https://github.com/Talentless-Studio)
