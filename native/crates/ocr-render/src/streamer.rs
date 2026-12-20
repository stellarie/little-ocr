use crate::compositor::{render_glyph_u8, AugmentConfig, GrayBackground};
use fontdue::{Font, FontSettings};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Collection of parsed fonts shared lock-free across Rayon worker threads.
#[derive(Clone)]
pub struct FontBank {
    fonts: Vec<Arc<Font>>,
}

impl FontBank {
    /// Load all `.ttf` and `.otf` fonts from `dir` (sorted deterministically by filename).
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let entries = fs::read_dir(dir)
            .map_err(|e| format!("failed to read font dir {}: {e}", dir.display()))?;
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "ttf" | "otf"))
                        .unwrap_or(false)
            })
            .collect();
        paths.sort();

        let fonts: Vec<Arc<Font>> = paths
            .par_iter()
            .filter_map(|p| {
                let bytes = fs::read(p).ok()?;
                Font::from_bytes(bytes, FontSettings::default())
                    .ok()
                    .map(Arc::new)
            })
            .collect();

        if fonts.is_empty() {
            return Err(format!("no valid .ttf/.otf fonts found in {}", dir.display()));
        }
        Ok(Self { fonts })
    }

    pub fn from_fonts(fonts: Vec<Arc<Font>>) -> Self {
        Self { fonts }
    }

    pub fn len(&self) -> usize {
        self.fonts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }

    pub fn get(&self, idx: usize) -> &Font {
        &self.fonts[idx]
    }

    /// Pick a font deterministically, preferring one that contains `ch`.
    pub fn pick_for_char<R: Rng>(&self, ch: char, rng: &mut R) -> &Font {
        let n = self.fonts.len();
        let start = rng.gen_range(0..n);
        for offset in 0..n.min(8) {
            let f = &self.fonts[(start + offset) % n];
            if f.lookup_glyph_index(ch) != 0 {
                return f;
            }
        }
        &self.fonts[start]
    }
}

/// Collection of pre-decoded grayscale VN/anime backgrounds shared across Rayon threads.
#[derive(Clone, Default)]
pub struct BackgroundBank {
    backgrounds: Vec<Arc<GrayBackground>>,
}

impl BackgroundBank {
    /// Load up to `max_images` `.jpg`/`.jpeg`/`.png` backgrounds from `dir`.
    pub fn from_dir(dir: impl AsRef<Path>, max_images: usize) -> Self {
        let dir = dir.as_ref();
        let Ok(entries) = fs::read_dir(dir) else {
            return Self::default();
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map(|ext| {
                            matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png")
                        })
                        .unwrap_or(false)
            })
            .collect();
        paths.sort();
        paths.truncate(max_images);

        let backgrounds: Vec<Arc<GrayBackground>> = paths
            .par_iter()
            .filter_map(|p| {
                let img = image::open(p).ok()?.to_luma8();
                let (w, h) = img.dimensions();
                let pixels: Vec<f32> = img.into_raw().into_iter().map(|v| v as f32).collect();
                Some(Arc::new(GrayBackground {
                    width: w as usize,
                    height: h as usize,
                    pixels,
                }))
            })
            .collect();

        Self { backgrounds }
    }

    pub fn len(&self) -> usize {
        self.backgrounds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.backgrounds.is_empty()
    }

    pub fn as_slice(&self) -> &[Arc<GrayBackground>] {
        &self.backgrounds
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// On-the-fly parallel glyph batch renderer with zero dataset tensor in RAM.
pub struct BatchStreamer {
    fonts: FontBank,
    backgrounds: BackgroundBank,
    config: AugmentConfig,
}

impl BatchStreamer {
    pub fn new(fonts: FontBank, backgrounds: BackgroundBank, config: AugmentConfig) -> Self {
        Self {
            fonts,
            backgrounds,
            config,
        }
    }

    pub fn config(&self) -> &AugmentConfig {
        &self.config
    }

    /// Render `batch_size` glyphs sampled uniformly from `chars` in parallel using Rayon.
    ///
    /// Returns `(pixels, labels)` where:
    /// - `pixels` has length `batch_size * size * size` with values in `[-1.0, 1.0]`.
    /// - `labels` has length `batch_size` containing class indices in `0..chars.len()`.
    pub fn render_batch(&self, chars: &[char], batch_size: usize, seed: u64) -> (Vec<f32>, Vec<u32>) {
        assert!(!chars.is_empty(), "chars must not be empty");
        assert!(!self.fonts.is_empty(), "FontBank must not be empty");

        let size = self.config.size;
        let pix_per_item = size * size;
        let mut pixels = vec![0.0f32; batch_size * pix_per_item];
        let mut labels = vec![0u32; batch_size];

        pixels
            .par_chunks_mut(pix_per_item)
            .zip(labels.par_iter_mut())
            .enumerate()
            .for_each(|(i, (dst_chunk, dst_label))| {
                let item_seed = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = SmallRng::seed_from_u64(item_seed);
                let class_idx = rng.gen_range(0..chars.len());
                let ch = chars[class_idx];
                let vertical =
                    self.config.vertical_p > 0.0 && rng.gen::<f32>() < self.config.vertical_p;
                let font = self.fonts.pick_for_char(ch, &mut rng);
                let u8_buf = render_glyph_u8(
                    ch,
                    font,
                    &self.config,
                    self.backgrounds.as_slice(),
                    vertical,
                    &mut rng,
                );
                for (dst, &px) in dst_chunk.iter_mut().zip(u8_buf.iter()) {
                    *dst = (px as f32 / 127.5) - 1.0;
                }
                *dst_label = class_idx as u32;
            });

        (pixels, labels)
    }
}
