# pult style

    pult style --ref song.wav
    pult style --ref song.wav --mix master.wav [--sections song.txt]
               [--mix-sections master.txt] [--json new-report.json]

Use a finished song as a reference. Compare two masters at their native
levels, or leave out `--mix` for a profile of the reference alone. Inputs
are mono or stereo WAVs. The command reads one song into memory at a time.
It prints JSON and can save an identical copy to a new file. It never
renders audio, changes a chain or generates a microphone EQ curve.

## Compare sections

Mark comparable passages in seconds, in time order, without overlap.
For example, save these lines in song.txt.

    8.5 37.5 verse 1
    47.8 67.2 chorus 1  # leave the pre-chorus out
    67.2 95 rap

Use `--sections song.txt` for one song or two aligned arrangements. When
the mix has a different timeline, also supply `--mix-sections master.txt`.
With two files, use the same unique names in both. Order and duration can
differ. Each interval runs from the first time up to, excluding, the second,
rounded to the nearest sample. Out-of-bounds intervals are errors.

Each row in `sections` has the same measurements as `overall`, plus the
name and each section's integrated LUFS relative to its own song. If the
mix is 3 LU louder overall but only 1 LU louder in the chorus, the chorus
has a `relative_to_song_lu` difference of -2 LU. The whole song always
includes unmarked passages. Each section gets fresh meter state. A cut
through a loud transient can affect the section peak.

## Read the numbers

`mix_minus_ref` is signed. Positive means larger in the mix. Null means
unavailable. Different durations and rates are fine. No time alignment,
source separation or genre classification runs automatically.

* `spectrum_db` gives each group's share of total measured power in dB.
  A gain change cancels out. Pult averages Hann-windowed power across
  frames and channels, preserving out-of-phase content. Keys such as
  `6300-10000` name the first and last nominal third-octave centres in Hz.
  The groups are contiguous. Both files use the complete groups below
  both Nyquist frequencies. Without a complete FFT frame, that span has
  no spectrum. Groups at or below -120 dBFS or -60 dB relative are hidden.
  Deltas require at least -40 dB relative in both.
* `integrated_lufs` uses Pult's gated 400 ms blocks. Mono counts once.
  `lra_lu` measures loudness range from complete 3 s windows. Short passages
  may have too little material for a meaningful range. `plr_db` is true
  peak minus integrated loudness. `true_peak_dbtp` uses the same detector
  as pult check, with 12 taps per phase and 4x interpolation below 50 kHz,
  2x otherwise. Other peak meters can differ by several tenths of a dB.
* `crest_50ms_db` is the median local peak-to-RMS ratio. In each complete
  50 ms frame, compare peak and mean power summed over both channels.
  Keep frames within 20 dB of the strongest frame RMS.
* `lr_correlation` is the normalized L/R dot product. Mid is half the sum,
  side is half the difference. `side_minus_mid_db` needs energy in both.
  `side_energy_pct` is side power as a percentage of mid plus side power.
  Dual mono reads 0%, equal anti-phase reads 100%. Deltas use percentage
  points. Single-channel files have no stereo readings.

## Verify a hint

Each hint names the measured difference, its absolute threshold and a
listening or measurement check. Compare the same section at matched
loudness, change one thing on a copy and repeat the command. Arrangement
and mastering can both explain a difference. Judge a recorded voice
against its dry take with `pult check`.

Hints need at least one second and usable loudness on both sides. They
flag 1 LU in overall or song-relative level, 2 dB in PLR, 1.5 dB in
local crest, or 2 LU in LRA for passages of at least 10 s. Different
channel counts suppress overall loudness and PLR prompts. Stereo checks
start at 5 percentage points of side power, or 1 point with a 3 dB
side-to-mid shift. At most two spectral differences of 2.5 dB or more
are highlighted. These thresholds only prioritize checks.
