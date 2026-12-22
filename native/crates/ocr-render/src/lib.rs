pub mod compositor;
pub mod image_ops;
pub mod punct;
pub mod streamer;

pub use compositor::{
    render_em_framed, render_glyph_f32, render_glyph_u8, render_glyph_u8_with_flag, AugmentConfig,
    GrayBackground, StrokeOp, VnProfile, VnProfileProbs,
};
pub use punct::{map_vertical_punct, VERTICAL_PUNCT_MAP};
pub use streamer::{BackgroundBank, BatchStreamer, FontBank};

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use std::time::Instant;

    fn repo_fonts_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("data")
            .join("fonts")
    }

    fn repo_bg_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("runs")
            .join("steam_vn_corpus")
            .join("backgrounds")
    }

    fn shared_fonts() -> &'static FontBank {
        static FONTS: OnceLock<FontBank> = OnceLock::new();
        FONTS.get_or_init(|| FontBank::from_dir(repo_fonts_dir()).expect("load repo fonts"))
    }

    fn shared_bgs() -> &'static BackgroundBank {
        static BGS: OnceLock<BackgroundBank> = OnceLock::new();
        BGS.get_or_init(|| {
            BackgroundBank::from_dir(repo_bg_dir(), BackgroundBank::DEFAULT_MAX_BACKGROUNDS)
        })
    }

    #[test]
    fn test_vertical_punct_mapping() {
        assert_eq!(map_vertical_punct('ー'), '丨');
        assert_eq!(map_vertical_punct('「'), '﹁');
        assert_eq!(map_vertical_punct('」'), '﹂');
        assert_eq!(map_vertical_punct('…'), '⋮');
        assert_eq!(map_vertical_punct('〜'), '︴');
        assert_eq!(map_vertical_punct('あ'), 'あ');
        assert_eq!(map_vertical_punct('漢'), '漢');
        assert_eq!(VERTICAL_PUNCT_MAP.len(), 16);
    }

    #[test]
    fn test_batch_shape_range_and_determinism() {
        let fonts = shared_fonts().clone();
        let bgs = shared_bgs().clone();
        let cfg = AugmentConfig::default();
        let streamer = BatchStreamer::new(fonts, bgs, cfg);

        let chars: Vec<char> = "あいうえお漢字日本語「」ー".chars().collect();
        let (pix1, lab1) = streamer.render_batch(&chars, 64, 42);
        let (pix2, lab2) = streamer.render_batch(&chars, 64, 42);

        assert_eq!(pix1.len(), 64 * 32 * 32);
        assert_eq!(lab1.len(), 64);
        assert_eq!(pix1, pix2, "same seed must produce identical pixels");
        assert_eq!(lab1, lab2, "same seed must produce identical labels");

        for &v in &pix1 {
            assert!(
                (-1.0..=1.0).contains(&v),
                "pixel value out of [-1, 1]: {v}"
            );
        }
        for &l in &lab1 {
            assert!((l as usize) < chars.len());
        }
    }

    #[test]
    fn test_clean_profile_invariance() {
        let fonts = shared_fonts();
        let font = fonts.get(0);

        let bow_cfg = AugmentConfig {
            jitter_px: 0.0,
            profile_probs: VnProfileProbs {
                clean_bow: 1.0,
                clean_wob: 0.0,
                mild_bow: 0.0,
                mild_wob: 0.0,
                vn_composite: 0.0,
            },
            ..Default::default()
        };
        let wob_cfg = AugmentConfig {
            jitter_px: 0.0,
            profile_probs: VnProfileProbs {
                clean_bow: 0.0,
                clean_wob: 1.0,
                mild_bow: 0.0,
                mild_wob: 0.0,
                vn_composite: 0.0,
            },
            ..Default::default()
        };

        let mut rng1 = SmallRng::seed_from_u64(123);
        let mut rng2 = SmallRng::seed_from_u64(123);
        let bow = render_glyph_u8('あ', font, &bow_cfg, &[], false, &mut rng1);
        let wob = render_glyph_u8('あ', font, &wob_cfg, &[], false, &mut rng2);

        assert_eq!(bow.len(), 32 * 32);
        assert_eq!(wob.len(), 32 * 32);
        for (&b, &w) in bow.iter().zip(wob.iter()) {
            assert_eq!(b, 255 - w, "clean_bow must be exact inverse of clean_wob");
        }
        // Clean glyph should have non-trivial ink
        let ink_pixels = wob.iter().filter(|&&v| v > 128).count();
        assert!(ink_pixels > 20, "expected visible glyph ink, got {ink_pixels}");
    }

    #[test]
    fn test_expanded_pools_and_vn_heavy_domains() {
        let fonts = shared_fonts().clone();
        let bgs = shared_bgs().clone();
        println!(
            "[pools] loaded fonts={} | loaded backgrounds={}",
            fonts.len(),
            bgs.len()
        );
        assert!(
            fonts.len() >= 54,
            "expected >=54 loaded fonts (2x expanded from 27), got {}",
            fonts.len()
        );
        if repo_bg_dir().is_dir() {
            assert!(
                bgs.len() >= 1726,
                "expected >=1726 loaded VN backgrounds (2x expanded from 863), got {}",
                bgs.len()
            );
        }

        let cfg = AugmentConfig::vn_heavy();
        let streamer = BatchStreamer::new(fonts, bgs, cfg);
        // Mixed domain sample: VN kana/punct, Aozora literary/iteration, Wiki ASCII/fullwidth,
        // Kanken rare kanji, Simplified/Traditional Hanzi.
        let chars: Vec<char> =
            "「」『』あいうりリてでっつ々ゝゐゑABC123!?／％＝薔薇鬱龍體繁简国學漢字"
                .chars()
                .collect();
        let (pix1, lab1, hard1) = streamer.render_batch_with_flags(&chars, 128, 777);
        let (pix2, lab2, hard2) = streamer.render_batch_with_flags(&chars, 128, 777);
        assert_eq!(pix1.len(), 128 * 32 * 32);
        assert_eq!(lab1.len(), 128);
        assert_eq!(hard1.len(), 128);
        assert_eq!(pix1, pix2);
        assert_eq!(lab1, lab2);
        assert_eq!(hard1, hard2);
        assert!(hard1.iter().any(|&h| h), "expected some vn_hard samples");
        assert!(hard1.iter().any(|&h| !h), "expected some clean/mild samples");
        for &v in &pix1 {
            assert!((-1.0..=1.0).contains(&v), "pixel out of [-1, 1]: {v}");
        }
    }

    #[test]
    fn bench_batch_128_and_10k_glyphs() {
        let fonts = shared_fonts().clone();
        let bgs = shared_bgs().clone();
        let cfg = AugmentConfig::default();
        let streamer = BatchStreamer::new(fonts, bgs, cfg);

        let chars: Vec<char> =
            "あいうえおかきくけこさしすせそたちつてとなにぬねの日本語漢字視覚小説「」ー…"
                .chars()
                .collect();

        // Warmup
        let _ = streamer.render_batch(&chars, 128, 1);

        // Measure 128-glyph batch (average of 10 runs)
        let t0 = Instant::now();
        for step in 0..10u64 {
            let (pix, lab) = streamer.render_batch(&chars, 128, 100 + step);
            assert_eq!(pix.len(), 128 * 32 * 32);
            assert_eq!(lab.len(), 128);
        }
        let batch128_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

        // Measure 10,000 glyphs
        let t1 = Instant::now();
        let (pix10k, lab10k) = streamer.render_batch(&chars, 10_000, 999);
        let total10k_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pix10k.len(), 10_000 * 32 * 32);
        assert_eq!(lab10k.len(), 10_000);

        println!(
            "[bench] batch_128: {:.2} ms/batch ({:.0} glyphs/sec) | 10k glyphs: {:.1} ms ({:.0} glyphs/sec)",
            batch128_ms,
            128_000.0 / batch128_ms,
            total10k_ms,
            10_000_000.0 / total10k_ms,
        );
    }
}
