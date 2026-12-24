//! WAV in and out. Audio is planar f32.
use std::path::Path;

pub struct Audio {
    pub sr: u32,
    pub ch: Vec<Vec<f32>>,
}

impl Audio {
    pub fn len(&self) -> usize {
        self.ch.first().map_or(0, |c| c.len())
    }

    pub fn seconds(&self) -> f64 {
        self.len() as f64 / self.sr as f64
    }

    /// Mean of the channels.
    pub fn mono(&self) -> Vec<f32> {
        if self.ch.len() == 1 {
            return self.ch[0].clone();
        }
        let k = 1.0 / self.ch.len() as f32;
        (0..self.len()).map(|i| self.ch.iter().map(|c| c[i]).sum::<f32>() * k).collect()
    }

    pub fn peak(&self) -> f32 {
        self.ch.iter().flat_map(|c| c.iter()).fold(0.0, |m, v| m.max(v.abs()))
    }
}

pub fn read(path: &Path) -> Result<Audio, String> {
    let mut r = hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = r.spec();
    let n = spec.channels as usize;
    if n == 0 || n > 2 {
        return Err(format!("{}: {n} channels; Pult takes mono or stereo", path.display()));
    }
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>().map_err(|e| format!("{}: {e}", path.display()))?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>().map_err(|e| format!("{}: {e}", path.display()))?
        }
    };
    let mut ch = vec![Vec::with_capacity(interleaved.len() / n); n];
    for frame in interleaved.chunks_exact(n) {
        for (c, &v) in frame.iter().enumerate() {
            ch[c].push(v);
        }
    }
    Ok(Audio { sr: spec.sample_rate, ch })
}

/// `bits`: 32 = float (the default: it cannot clip), 24 or 16 = integer. An integer file is
/// refused when the audio peaks over 0 dBFS: it would be clipped on the way to disk.
pub fn write(path: &Path, audio: &Audio, bits: u16) -> Result<(), String> {
    if bits != 32 && audio.peak() > 1.0 {
        return Err(format!("the audio peaks at {:+.2} dBFS: it would clip in a {bits}-bit file. Write float (the default) or bring it under 0 dBFS (a limiter at -1)", 20.0 * audio.peak().log10()));
    }
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    encode(file, path, audio, bits)
}

/// Exclusive creation for derived stems: never truncate a source, even through a symlink.
pub fn write_new_float(path: &Path, audio: &Audio) -> Result<(), String> {
    let file = std::fs::File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Err(e) = encode(file, path, audio, 32) {
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(())
}

fn encode(file: std::fs::File, path: &Path, audio: &Audio, bits: u16) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: audio.ch.len() as u16,
        sample_rate: audio.sr,
        bits_per_sample: bits,
        sample_format: if bits == 32 { hound::SampleFormat::Float } else { hound::SampleFormat::Int },
    };
    let mut w = hound::WavWriter::new(std::io::BufWriter::new(file), spec).map_err(|e| format!("{}: {e}", path.display()))?;
    let err = |e: hound::Error| format!("{}: {e}", path.display());
    let full = ((1i64 << (bits - 1)) - 1) as f64;
    for i in 0..audio.len() {
        for c in &audio.ch {
            if bits == 32 {
                w.write_sample(c[i]).map_err(err)?;
            } else {
                w.write_sample((c[i] as f64 * full).round().clamp(-full - 1.0, full) as i32).map_err(err)?;
            }
        }
    }
    w.finalize().map_err(err)
}
