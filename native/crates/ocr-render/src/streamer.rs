use crate::compositor::{
    render_glyph_u8_with_profile, AugmentConfig, GrayBackground, VnProfile,
};
use ab_glyph::{Font, FontVec};
use rand::rngs::SmallRng;
use rand::seq::IteratorRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Collection of parsed fonts shared lock-free across Rayon worker threads.
#[derive(Clone)]
pub struct FontBank {
    fonts: Vec<Arc<FontVec>>,
}

impl FontBank {
    /// Default maximum number of fonts loaded by `from_dir` (2× expanded from 36).
    pub const DEFAULT_MAX_FONTS: usize = 72;
    /// Default total raw TTF/OTF/TTC byte budget (768 MiB) loaded by `from_dir`.
    pub const DEFAULT_MAX_BYTES: usize = 768 * 1024 * 1024;

    /// Load up to `DEFAULT_MAX_FONTS` diverse fonts within `DEFAULT_MAX_BYTES` from `dir`
    /// plus clean Windows CJK system fonts when present.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::from_dir_limited(dir, Self::DEFAULT_MAX_FONTS, Self::DEFAULT_MAX_BYTES)
    }

    fn is_supported_font_ext(p: &Path) -> bool {
        p.extension()
            .and_then(|s| s.to_str())
            .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "ttf" | "otf" | "ttc"))
            .unwrap_or(false)
    }

    fn is_excluded_cursive(name_lower: &str) -> bool {
        name_lower.contains("zhimangxing")
            || name_lower.contains("longcang")
            || name_lower.contains("liujianmaocao")
            || name_lower.contains("mashanzheng")
    }

    fn is_clean_windows_cjk_font(name_lower: &str) -> bool {
        if Self::is_excluded_cursive(name_lower) {
            return false;
        }
        name_lower.contains("yugoth")
            || name_lower.contains("msgothic")
            || name_lower.contains("msyh")
            || name_lower.contains("msjh")
            || name_lower.contains("simsun")
            || name_lower.contains("mingliu")
            || name_lower.contains("malgun")
    }

    fn font_priority(name: &str) -> usize {
        if name.starts_with("notosansjp-regular") {
            0
        } else if name.starts_with("shipporimincho-regular") {
            1
        } else if name.starts_with("lxgwwenkaitc-regular") {
            2
        } else if name.starts_with("notosanssc-regular") {
            3
        } else if name.starts_with("bizudmincho-regular") {
            4
        } else if name.starts_with("zenmarugothic-regular") {
            5
        } else if name.starts_with("kleeone-regular") {
            6
        } else if name.starts_with("yujisyuku-regular") {
            7
        } else if name == "yugothr.ttc" || name == "yugothm.ttc" {
            8
        } else if name == "msgothic.ttc" {
            9
        } else if name == "msyh.ttc" || name == "msjh.ttc" {
            10
        } else if name.starts_with("simsun.ttc")
            || name.starts_with("mingliub.ttc")
            || name == "malgun.ttf"
        {
            11
        } else if name.starts_with("notoserifjp-regular")
            || name.starts_with("notoserifsc-regular")
            || name.starts_with("notoseriftc-regular")
            || name.starts_with("zenoldmincho-regular")
            || name.starts_with("sawarabimincho-regular")
            || name.starts_with("bizudgothic-regular")
            || name.starts_with("bizudpgothic-regular")
            || name.starts_with("bizudpmincho-regular")
            || name.starts_with("zenkakugothicnew-regular")
            || name.starts_with("kosugi-regular")
            || name.starts_with("kosugimaru-regular")
            || name.starts_with("iansui-regular")
            || name.starts_with("chocolateclassicalsans-regular")
            || name.starts_with("cactusclassicalserif-regular")
        {
            12
        } else if name.contains("bold")
            || name.contains("heavy")
            || name.contains("bd.")
            || name.ends_with("b.ttc")
            || name.ends_with("b.ttf")
            || name.ends_with("l.ttc")
            || name.contains("sl.")
            || name.contains("ext")
        {
            20
        } else {
            15
        }
    }

    /// Load up to `max_fonts` `.ttf`/`.otf`/`.ttc` fonts from `dir` (and clean Windows CJK
    /// system fonts in `C:\Windows\Fonts` when present) within a `max_bytes` raw-file budget.
    /// Prioritizes diverse CJK regular faces over redundant bold/heavy variants and loads
    /// sequentially to keep peak RSS low.
    pub fn from_dir_limited(
        dir: impl AsRef<Path>,
        max_fonts: usize,
        max_bytes: usize,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let entries = fs::read_dir(dir)
            .map_err(|e| format!("failed to read font dir {}: {e}", dir.display()))?;
        let mut candidates: Vec<(usize, u64, PathBuf)> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                if !p.is_file() || !Self::is_supported_font_ext(p) {
                    return false;
                }
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                !Self::is_excluded_cursive(&name)
            })
            .map(|p| {
                let size = fs::metadata(&p).map(|m| m.len()).unwrap_or(u64::MAX);
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                (Self::font_priority(&name), size, p)
            })
            .collect();

        let win_fonts_dir = Path::new(r"C:\Windows\Fonts");
        if win_fonts_dir.is_dir() && dir != win_fonts_dir {
            if let Ok(win_entries) = fs::read_dir(win_fonts_dir) {
                for path in win_entries.filter_map(|e| e.ok().map(|e| e.path())) {
                    if !path.is_file() || !Self::is_supported_font_ext(&path) {
                        continue;
                    }
                    let name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if !Self::is_clean_windows_cjk_font(&name) {
                        continue;
                    }
                    let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(u64::MAX);
                    candidates.push((Self::font_priority(&name), size, path));
                }
            }
        }

        candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut fonts: Vec<Arc<FontVec>> = Vec::new();
        let mut total_bytes: usize = 0;
        let max_fonts = max_fonts.max(1);

        for (_, file_size, path) in candidates {
            if fonts.len() >= max_fonts {
                break;
            }
            let sz = file_size as usize;
            if !fonts.is_empty() && total_bytes.saturating_add(sz) > max_bytes {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let is_ttc = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("ttc"))
                .unwrap_or(false);
            let parsed = if is_ttc {
                FontVec::try_from_vec_and_index(bytes, 0)
            } else {
                FontVec::try_from_vec(bytes)
            };
            if let Ok(font) = parsed {
                total_bytes = total_bytes.saturating_add(sz);
                fonts.push(Arc::new(font));
            }
        }

        if fonts.is_empty() {
            return Err(format!(
                "no valid .ttf/.otf/.ttc fonts found in {}",
                dir.display()
            ));
        }
        Ok(Self { fonts })
    }

    pub fn from_fonts(fonts: Vec<Arc<FontVec>>) -> Self {
        Self { fonts }
    }

    pub fn len(&self) -> usize {
        self.fonts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }

    pub fn get(&self, idx: usize) -> &FontVec {
        &self.fonts[idx]
    }

    /// Return true if at least one loaded font contains a non-`.notdef` glyph for `ch`.
    pub fn has_glyph(&self, ch: char) -> bool {
        self.fonts.iter().any(|f| f.glyph_id(ch).0 != 0)
    }

    /// Pick a font uniformly at random among loaded fonts that contain a non-`.notdef` glyph for `ch`.
    /// Returns `None` if no loaded font supports `ch`.
    pub fn pick_for_char_checked<R: Rng>(&self, ch: char, rng: &mut R) -> Option<&FontVec> {
        self.fonts
            .iter()
            .filter(|f| f.glyph_id(ch).0 != 0)
            .choose(rng)
            .map(|f| f.as_ref())
    }

    /// Pick a font deterministically, preferring one that contains `ch`.
    pub fn pick_for_char<R: Rng>(&self, ch: char, rng: &mut R) -> &FontVec {
        self.pick_for_char_checked(ch, rng)
            .unwrap_or(&self.fonts[0])
    }
}

/// Collection of pre-decoded grayscale VN/anime backgrounds shared across Rayon threads.
#[derive(Clone, Default)]
pub struct BackgroundBank {
    backgrounds: Vec<Arc<GrayBackground>>,
}

impl BackgroundBank {
    /// Default maximum number of background tiles loaded by `from_dir`.
    pub const DEFAULT_MAX_BACKGROUNDS: usize = 2048;

    /// Load up to `max_images` `.jpg`/`.jpeg`/`.png` backgrounds from `dir`.
    /// When `dir` contains more than `max_images` files, evenly stride-samples across
    /// the sorted list so diverse Steam VN titles are preserved.
    pub fn from_dir(dir: impl AsRef<Path>, max_images: usize) -> Self {
        Self::from_dir_filtered(dir, max_images, |_| true)
    }

    pub fn from_dir_filtered(
        dir: impl AsRef<Path>,
        max_images: usize,
        include: impl Fn(&Path) -> bool,
    ) -> Self {
        if max_images == 0 {
            return Self::default();
        }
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
            .filter(|path| include(path))
            .collect();
        paths.sort();
        if paths.len() > max_images {
            let total = paths.len();
            paths = (0..max_images)
                .map(|i| paths[i * total / max_images].clone())
                .collect();
        }

        // Decode sequentially and crop a 128x128 native-resolution grayscale patch from each
        // background (16 KB each; 1,726 patches = 27.0 MiB RAM, zero downscale/upscale blur).
        let mut backgrounds: Vec<Arc<GrayBackground>> = Vec::with_capacity(paths.len());
        for p in &paths {
            let Ok(img) = image::open(p) else {
                continue;
            };
            let gray = img.to_luma8();
            drop(img);
            let (gw, gh) = gray.dimensions();
            let tile = if gw >= 128 && gh >= 128 {
                let x0 = (gw - 128) / 2;
                let y0 = (gh - 128) / 2;
                image::imageops::crop_imm(&gray, x0, y0, 128, 128).to_image()
            } else {
                image::imageops::resize(
                    &gray,
                    128,
                    128,
                    image::imageops::FilterType::Triangle,
                )
            };
            drop(gray);
            backgrounds.push(Arc::new(GrayBackground {
                width: 128,
                height: 128,
                pixels: tile.into_raw(),
            }));
        }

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
        let (pixels, labels, _) = self.render_batch_with_flags(chars, batch_size, seed);
        (pixels, labels)
    }

    /// Render `batch_size` glyphs in parallel, also returning per-sample `is_vn_hard` flags
    /// (`true` for `VnComposite` or lowres/jpeg-degraded samples, `false` for clean/mild).
    pub fn render_batch_with_flags(
        &self,
        chars: &[char],
        batch_size: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<u32>, Vec<bool>) {
        assert!(!chars.is_empty(), "chars must not be empty");
        assert!(!self.fonts.is_empty(), "FontBank must not be empty");

        let supported_indices: Vec<usize> = chars
            .iter()
            .enumerate()
            .filter_map(|(idx, &ch)| self.fonts.has_glyph(ch).then_some(idx))
            .collect();
        assert!(
            !supported_indices.is_empty(),
            "none of the provided chars have a non-.notdef glyph in FontBank"
        );

        let vn_priority_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| idx < 3200 || (chars[idx] as u32) < 0x3100)
                .collect()
        } else {
            Vec::new()
        };
        let vn_confusion_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    matches!(
                        chars[idx],
                        '」' | '』'
                            | '「'
                            | '『'
                            | '《'
                            | '》'
                            | '〈'
                            | '〉'
                            | '【'
                            | '】'
                            | '（'
                            | '）'
                            | '“'
                            | '”'
                            | '‘'
                            | '’'
                            | '！'
                            | '？'
                            | '／'
                            | '＼'
                            | '｜'
                            | '丨'
                            | 'ー'
                            | '－'
                            | '一'
                            | '二'
                            | '―'
                            | '—'
                            | '–'
                            | '〜'
                            | '～'
                            | '…'
                            | '‥'
                            | '、'
                            | '。'
                            | '，'
                            | '．'
                            | '・'
                            | '：'
                            | '；'
                            | '＝'
                            | '0'
                            | '1'
                            | 'I'
                            | 'O'
                            | 'l'
                            | 'S'
                            | '5'
                            | 'り'
                            | 'リ'
                            | 'て'
                            | 'で'
                            | 'と'
                            | 'ど'
                            | 'っ'
                            | 'ぅ'
                            | 'つ'
                            | 'ッ'
                            | 'ゥ'
                            | 'ツ'
                            | 'へ'
                            | 'ヘ'
                            | 'ゃ'
                            | 'や'
                            | 'ゅ'
                            | 'ゆ'
                            | 'ょ'
                            | 'よ'
                            | 'あ'
                            | 'ぁ'
                            | 'い'
                            | 'ぃ'
                            | 'え'
                            | 'ぇ'
                            | 'お'
                            | 'ぉ'
                            | 'そ'
                            | 'ん'
                            | 'ノ'
                            | 'ソ'
                            | 'シ'
                            | 'ミ'
                            | 'ヨ'
                            | 'ヲ'
                            | 'ワ'
                            | '未'
                            | '末'
                            | '土'
                            | '士'
                            | '日'
                            | '曰'
                            | '人'
                            | '入'
                            | '大'
                            | '太'
                            | '犬'
                            | '力'
                            | '刀'
                            | '口'
                            | 'ロ'
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let vn_tricky_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let c = chars[idx];
                    ('\u{3000}'..='\u{30FF}').contains(&c)
                        || matches!(
                            c,
                            '！' | '？' | '…' | '―' | '—' | 'ー' | '一' | '／' | '－' | '“' | '”' | '〜'
                        )
                })
                .collect()
        } else {
            Vec::new()
        };
        let aozora_literary_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let c = chars[idx];
                    matches!(
                        c,
                        '々' | 'ゝ'
                            | 'ゞ'
                            | 'ヽ'
                            | 'ヾ'
                            | 'ゐ'
                            | 'ゑ'
                            | 'ヰ'
                            | 'ヱ'
                            | '「'
                            | '」'
                            | '『'
                            | '』'
                            | '《'
                            | '》'
                            | '〈'
                            | '〉'
                            | '、'
                            | '。'
                            | '…'
                            | '―'
                            | '・'
                    ) || (idx < 5000 && ('\u{4E00}'..='\u{9FFF}').contains(&c))
                })
                .collect()
        } else {
            Vec::new()
        };
        let wiki_mixed_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let c = chars[idx];
                    ('\u{0021}'..='\u{007E}').contains(&c)
                        || ('\u{FF01}'..='\u{FF5E}').contains(&c)
                        || matches!(
                            c,
                            '°' | '％'
                                | '＋'
                                | '－'
                                | '×'
                                | '÷'
                                | '＝'
                                | '≠'
                                | '±'
                                | '§'
                                | '※'
                                | '○'
                                | '●'
                                | '◎'
                                | '△'
                                | '▽'
                                | '□'
                                | '■'
                                | '〉'
                                | '〈'
                                | '・'
                                | '。'
                                | 'ー'
                                | '―'
                                | '一'
                                | 'っ'
                                | 'つ'
                                | 'へ'
                                | 'ヘ'
                                | 'て'
                                | 'で'
                        )
                })
                .collect()
        } else {
            Vec::new()
        };
        let top_confusion_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    matches!(
                        chars[idx],
                        '，' | '・'
                            | '）'
                            | '〉'
                            | 'I'
                            | 'l'
                            | '1'
                            | '0'
                            | 'O'
                            | 'ー'
                            | '－'
                            | '一'
                            | '―'
                            | 'っ'
                            | 'つ'
                            | 'ぃ'
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let hard_confusion_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    matches!(
                        chars[idx],
                        '，' | '。'
                            | '・'
                            | '）'
                            | '（'
                            | '〉'
                            | '〈'
                            | '＝'
                            | '－'
                            | 'ー'
                            | '一'
                            | '―'
                            | '0'
                            | '1'
                            | 'I'
                            | 'O'
                            | 'o'
                            | 'l'
                            | 'S'
                            | 's'
                            | 'X'
                            | 'x'
                            | 'C'
                            | '5'
                            | '6'
                            | '8'
                            | '：'
                            | '；'
                            | '？'
                            | 'っ'
                            | 'つ'
                            | 'へ'
                            | 'ヘ'
                            | '！'
                            | '／'
                            | 'て'
                            | 'で'
                            | 'い'
                            | 'ぃ'
                            | 'く'
                            | 'は'
                            | 'ほ'
                            | 'ば'
                            | 'ぼ'
                            | '日'
                            | '曰'
                            | 'る'
                            | 'ろ'
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let kanken_rare_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let c = chars[idx];
                    (idx >= 3200 && ('\u{4E00}'..='\u{9FFF}').contains(&c))
                        || ('\u{3400}'..='\u{4DBF}').contains(&c)
                        || ('\u{F900}'..='\u{FAFF}').contains(&c)
                })
                .collect()
        } else {
            Vec::new()
        };
        let hanzi_sctc_indices: Vec<usize> = if self.config.vn_heavy {
            supported_indices
                .iter()
                .copied()
                .filter(|&idx| {
                    let c = chars[idx];
                    ('\u{4E00}'..='\u{9FFF}').contains(&c)
                        || matches!(
                            c,
                            '“' | '”'
                                | '‘'
                                | '’'
                                | '，'
                                | '。'
                                | '！'
                                | '？'
                                | '；'
                                | '：'
                                | '（'
                                | '）'
                                | '《'
                                | '》'
                                | '〈'
                                | '〉'
                                | '【'
                                | '】'
                                | '、'
                                | '—'
                                | '…'
                        )
                })
                .collect()
        } else {
            Vec::new()
        };

        let size = self.config.size;
        let pix_per_item = size * size;
        let mut pixels = vec![0.0f32; batch_size * pix_per_item];
        let mut labels = vec![0u32; batch_size];
        let mut is_vn_hard = vec![false; batch_size];

        pixels
            .par_chunks_mut(pix_per_item)
            .zip(labels.par_iter_mut())
            .zip(is_vn_hard.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((dst_chunk, dst_label), dst_hard))| {
                let item_seed = splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = SmallRng::seed_from_u64(item_seed);
                let profile = self.config.profile_probs.sample(&mut rng);
                let pick_from = |pool: &[usize], rng: &mut SmallRng| -> usize {
                    if !pool.is_empty() {
                        pool[rng.gen_range(0..pool.len())]
                    } else {
                        supported_indices[rng.gen_range(0..supported_indices.len())]
                    }
                };
                let class_idx = if self.config.vn_heavy && profile == VnProfile::VnComposite {
                    let u: f32 = rng.gen();
                    if u < 0.04 {
                        pick_from(&top_confusion_indices, &mut rng)
                    } else if u < 0.10 {
                        pick_from(&hard_confusion_indices, &mut rng)
                    } else if u < 0.18 {
                        pick_from(&vn_confusion_indices, &mut rng)
                    } else if u < 0.32 {
                        pick_from(&vn_tricky_indices, &mut rng)
                    } else if u < 0.50 {
                        pick_from(&vn_priority_indices, &mut rng)
                    } else if u < 0.62 {
                        pick_from(&aozora_literary_indices, &mut rng)
                    } else if u < 0.72 {
                        pick_from(&wiki_mixed_indices, &mut rng)
                    } else if u < 0.80 {
                        pick_from(&kanken_rare_indices, &mut rng)
                    } else if u < 0.88 {
                        pick_from(&hanzi_sctc_indices, &mut rng)
                    } else {
                        supported_indices[rng.gen_range(0..supported_indices.len())]
                    }
                } else if self.config.vn_heavy {
                    // Clean/mild profiles balance top/hard confusions, Aozora, Wiki,
                    // Kanken rare, and SC/TC Hanzi alongside 54% uniform sampling.
                    let u: f32 = rng.gen();
                    if u < 0.03 {
                        pick_from(&top_confusion_indices, &mut rng)
                    } else if u < 0.08 {
                        pick_from(&hard_confusion_indices, &mut rng)
                    } else if u < 0.20 {
                        pick_from(&aozora_literary_indices, &mut rng)
                    } else if u < 0.30 {
                        pick_from(&wiki_mixed_indices, &mut rng)
                    } else if u < 0.38 {
                        pick_from(&kanken_rare_indices, &mut rng)
                    } else if u < 0.46 {
                        pick_from(&hanzi_sctc_indices, &mut rng)
                    } else {
                        supported_indices[rng.gen_range(0..supported_indices.len())]
                    }
                } else {
                    supported_indices[rng.gen_range(0..supported_indices.len())]
                };
                let ch = chars[class_idx];
                let vertical =
                    self.config.vertical_p > 0.0 && rng.gen::<f32>() < self.config.vertical_p;
                let font = self
                    .fonts
                    .pick_for_char_checked(ch, &mut rng)
                    .expect("supported char must have a glyph in FontBank");
                let (u8_buf, hard) = render_glyph_u8_with_profile(
                    ch,
                    font,
                    &self.config,
                    self.backgrounds.as_slice(),
                    vertical,
                    profile,
                    &mut rng,
                );
                for (dst, &px) in dst_chunk.iter_mut().zip(u8_buf.iter()) {
                    *dst = (px as f32 / 127.5) - 1.0;
                }
                *dst_label = class_idx as u32;
                *dst_hard = hard;
            });

        (pixels, labels, is_vn_hard)
    }
}
