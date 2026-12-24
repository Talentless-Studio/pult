# Pult

**Write an audio chain as a command. Check what it does, down to the sample.**

Pult is a Rust audio engine with 19 processing modules, a command-line interface and a DSP test kit. This source edition covers offline processing. The CLI also includes commands for talking to local plugin instances. DAW wrappers and installers are separate.

## Does buffer size change the result?

On macOS with Rust and Cargo, run this test. It uses internal test data and needs no recording.

```sh
cargo test -p pult-limiter --test standard block_size_does_not_matter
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

Found a difference between block sizes? Include the module, settings, sample rate, channels and smallest failing block pattern. Please keep session files and private recordings local.

---

[More open source from Talentless Studio](https://github.com/Talentless-Studio)
