use ocr_ctc::train::train_ctc;
use ocr_ctc::{CerStats, CtcConfig, CtcRuntime, LctcFile, LineRenderer, TrainConfig};
use ocr_formats::Q8PackFile;
use ocr_render::{BackgroundBank, FontBank};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Deserialize;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(windows)]
fn peak_rss_mb() -> f64 {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            pmc.PeakWorkingSetSize as f64 / (1024.0 * 1024.0)
        } else {
            0.0
        }
    }
}

#[cfg(not(windows))]
fn peak_rss_mb() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()) {
                    return kb / 1024.0;
                }
            }
        }
    }
    0.0
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let model_path = get_arg(args, "--model").ok_or("missing --model <path.lctc>")?;
    let f = LctcFile::load(&model_path)?;
    let model = f.to_fp32_model()?;
    let bytes = fs::metadata(&model_path).map_err(|e| e.to_string())?.len();
    println!(
        "model={model_path} quantized={} bytes={bytes} ({:.2} MiB) encoder_params={} blank_bias={:.3}",
        f.quantized,
        bytes as f64 / (1024.0 * 1024.0),
        model.encoder_param_count(),
        f.blank_bias
    );
    println!("config={:?}", f.config);
    Ok(())
}

fn training_path(path: &Path) -> Result<PathBuf, String> {
    let path = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if path
        .components()
        .any(|p| p.as_os_str().eq_ignore_ascii_case("real_vn_eval"))
    {
        return Err("evaluation files cannot supply training data".into());
    }
    Ok(path)
}

fn background_allowed(path: &Path, excluded: &HashSet<u64>) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let id = stem.rsplit('_').nth(1).and_then(|s| s.parse::<u64>().ok());
    !path.is_symlink() && id.is_none_or(|id| !excluded.contains(&id))
}

fn training_backgrounds(root: &Path, dir: &Path) -> Result<BackgroundBank, String> {
    #[derive(Deserialize)]
    struct Title {
        appid: u64,
    }
    let manifest = root.join("runs/real_vn_eval/manifest.json");
    if !manifest.exists() || !dir.exists() {
        eprintln!("No background directory or exclusion list. Using synthetic panels.");
        return Ok(BackgroundBank::default());
    }
    let titles: Vec<Title> =
        serde_json::from_reader(fs::File::open(manifest).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let excluded = titles.into_iter().map(|t| t.appid).collect();
    Ok(BackgroundBank::from_dir_filtered(
        training_path(dir)?,
        BackgroundBank::DEFAULT_MAX_BACKGROUNDS,
        |path| background_allowed(path, &excluded),
    ))
}

#[test]
fn excludes_title_variants() {
    let excluded = HashSet::from([123]);
    for name in ["123_0.jpg", "v4_123_5.png"] {
        assert!(!background_allowed(Path::new(name), &excluded));
    }
    assert!(background_allowed(Path::new("v4_456_0.jpg"), &excluded));
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let root = repo_root();
    let pack_path = get_arg(args, "--pack")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("runs/v5_vk_r1/pack.q8pack"));
    let out_dir = get_arg(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("runs/v6_ctc_r1"));
    let fonts_dir = get_arg(args, "--fonts")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("data/fonts"));
    let bgs_dir = get_arg(args, "--bgs")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("runs/steam_vn_corpus/backgrounds"));

    let mut tcfg = TrainConfig::default();
    if let Some(v) = get_arg(args, "--steps") {
        tcfg.steps = v.parse().map_err(|e| format!("bad --steps: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--batch-size") {
        tcfg.batch_size = v.parse().map_err(|e| format!("bad --batch-size: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--lr") {
        tcfg.lr = v.parse().map_err(|e| format!("bad --lr: {e}"))?;
    }
    tcfg.train_protos = args.iter().any(|a| a == "--train-protos");
    if args.iter().any(|a| a == "--proto-lr") {
        if !tcfg.train_protos {
            return Err("--proto-lr requires --train-protos".into());
        }
        let lr = get_arg(args, "--proto-lr").ok_or("missing --proto-lr value")?;
        tcfg.proto_lr = Some(lr.parse().map_err(|e| format!("bad --proto-lr: {e}"))?);
    } else if tcfg.train_protos {
        tcfg.proto_lr = Some(0.25 * tcfg.lr);
    }
    if let Some(v) = get_arg(args, "--min-lr") {
        tcfg.min_lr = v.parse().map_err(|e| format!("bad --min-lr: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--seed") {
        tcfg.seed = v.parse().map_err(|e| format!("bad --seed: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--log-every") {
        tcfg.log_every = v.parse().map_err(|e| format!("bad --log-every: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--eval-every") {
        tcfg.eval_every = v.parse().map_err(|e| format!("bad --eval-every: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--eval-samples") {
        tcfg.eval_samples = v.parse().map_err(|e| format!("bad --eval-samples: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--max-len") {
        tcfg.max_line_len = v.parse().map_err(|e| format!("bad --max-len: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--uniform-prob") {
        tcfg.uniform_prob = v.parse().map_err(|e| format!("bad --uniform-prob: {e}"))?;
    }
    if args.iter().any(|a| a == "--no-bucket") {
        tcfg.bucket_lengths = false;
    }
    if let Some(v) = get_arg(args, "--warmup") {
        tcfg.warmup_steps = v.parse().map_err(|e| format!("bad --warmup: {e}"))?;
    }

    let pack = Q8PackFile::load(&pack_path).map_err(|e| e.to_string())?;
    let fonts = FontBank::from_dir(&fonts_dir)?;
    let bgs = training_backgrounds(&root, &bgs_dir)?;
    let mut renderer = LineRenderer::new(fonts, bgs, &pack);
    if args.iter().any(|a| a == "--corpus") {
        let path = get_arg(args, "--corpus").ok_or("missing --corpus path")?;
        let text =
            fs::read_to_string(training_path(Path::new(&path))?).map_err(|e| e.to_string())?;
        if text.trim_start().starts_with(['[', '{']) {
            return Err("expected plain text or script-tagged TSV corpus".into());
        }
        println!("[ctc-train] corpus lines={}", renderer.add_corpus(&text)?);
        tcfg.corpus = Some(path);
    }

    let mut mcfg = CtcConfig::default();
    mcfg.vocab_size = pack.n_prototypes;
    mcfg.embed_dim = pack.embed_dim;
    if let Some(v) = get_arg(args, "--cos-scale") {
        mcfg.cos_scale = v.parse().map_err(|e| format!("bad --cos-scale: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--curriculum-clean") {
        tcfg.curriculum_clean_steps = v.parse().map_err(|e| format!("bad --curriculum-clean: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--aux-weight") {
        tcfg.aux_weight = v.parse().map_err(|e| format!("bad --aux-weight: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--aux-hold") {
        tcfg.aux_hold_steps = v.parse().map_err(|e| format!("bad --aux-hold: {e}"))?;
    }
    if let Some(v) = get_arg(args, "--aux-decay") {
        tcfg.aux_decay_steps = v.parse().map_err(|e| format!("bad --aux-decay: {e}"))?;
    }

    let init_model = if let Some(resume_path) = get_arg(args, "--resume") {
        let f = LctcFile::load(&resume_path)?;
        println!("[ctc-train] resuming from {resume_path}");
        Some(f.to_fp32_model()?)
    } else {
        None
    };

    train_ctc(mcfg, &tcfg, &pack, &renderer, &out_dir, init_model)?;
    println!(
        "[ctc-train] done! Saved to {} | Peak RSS={:.1} MB",
        out_dir.display(),
        peak_rss_mb()
    );
    Ok(())
}

#[derive(Deserialize)]
struct VnManifestEntry {
    id: String,
    category: String,
    subtype: String,
    image_path: String,
    text: String,
    orientation: String,
    char_boxes: Vec<[f32; 4]>,
}

#[derive(Deserialize)]
struct SteamGtEntry {
    id: String,
    crop_path: String,
    lang: String,
    text: String,
}

/// Crop the widest high-edge horizontal text band from a full VN dialogue-box crop.
/// Returns `(gray_pixels, crop_w, crop_h)` if a clean horizontal text band is found.
fn crop_main_text_band(gray: &image::GrayImage) -> Option<(Vec<u8>, usize, usize)> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if w < 32 || h < 20 {
        return None;
    }
    let raw = gray.as_raw();
    // Row horizontal gradient energy to locate dialogue text rows.
    let mut row_e = vec![0.0f32; h];
    for y in 0..h {
        let row = &raw[y * w..(y + 1) * w];
        let mut s = 0.0f32;
        for x in 1..w {
            s += (row[x] as f32 - row[x - 1] as f32).abs();
        }
        row_e[y] = s / w as f32;
    }
    let mean = row_e.iter().sum::<f32>() / h as f32;
    let var = row_e.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
    let max_e = row_e.iter().copied().fold(0.0f32, f32::max);
    let thr = (max_e * 0.35).max(mean + var.sqrt());

    let mut bands: Vec<(usize, usize, f32)> = Vec::new();
    let mut in_band = false;
    let mut s = 0usize;
    let mut last = 0usize;
    for (y, &e) in row_e.iter().enumerate() {
        if e > thr {
            if !in_band {
                in_band = true;
                s = y;
            }
            last = y;
        } else if in_band && y - last > 8 {
            if last - s >= 12 {
                let score: f32 = row_e[s..=last].iter().sum();
                bands.push((s, last, score));
            }
            in_band = false;
        }
    }
    if in_band && last - s >= 12 {
        let score: f32 = row_e[s..=last].iter().sum();
        bands.push((s, last, score));
    }
    let &(y0_raw, y1_raw, _) = bands.iter().max_by(|a, b| a.2.total_cmp(&b.2))?;
    let pad_y = ((y1_raw - y0_raw) as f32 * 0.25).round().max(3.0) as usize;
    let y0 = y0_raw.saturating_sub(pad_y);
    let y1 = (y1_raw + pad_y).min(h - 1);

    // Find horizontal active span within [y0..=y1].
    let mut col_e = vec![0.0f32; w];
    for y in y0..=y1 {
        let row = &raw[y * w..(y + 1) * w];
        for x in 1..w {
            col_e[x] += (row[x] as f32 - row[x - 1] as f32).abs();
        }
    }
    let band_h = (y1 - y0 + 1) as f32;
    let col_max = col_e.iter().copied().fold(0.0f32, f32::max);
    let cthr = (col_max * 0.08).max(band_h * 3.0);
    let x0_raw = col_e.iter().position(|&e| e > cthr)?;
    let x1_raw = col_e.iter().rposition(|&e| e > cthr)?;
    let pad_x = (band_h * 0.35).round().max(4.0) as usize;
    let x0 = x0_raw.saturating_sub(pad_x);
    let x1 = (x1_raw + pad_x).min(w - 1);
    let cw = x1 - x0 + 1;
    let ch = y1 - y0 + 1;
    if cw < 16 || ch < 12 {
        return None;
    }
    let mut out = Vec::with_capacity(cw * ch);
    for y in y0..=y1 {
        let row = &raw[y * w + x0..=y * w + x1];
        out.extend_from_slice(row);
    }
    Some((out, cw, ch))
}

fn percentile_ms(v: &mut [f64], pct: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() - 1) as f64 * pct).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn crop_whole_line(path: &Path, char_boxes: &[[f32; 4]]) -> Result<(Vec<u8>, usize, usize), String> {
    let img = image::open(path).map_err(|e| e.to_string())?.to_luma8();
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    if char_boxes.is_empty() {
        return Ok((img.into_raw(), iw, ih));
    }
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for b in char_boxes {
        x0 = x0.min(b[0]);
        y0 = y0.min(b[1]);
        x1 = x1.max(b[2]);
        y1 = y1.max(b[3]);
    }
    let lh = (y1 - y0).max(8.0);
    let pad_y = (lh * 0.25).max(3.0);
    let pad_x = (lh * 0.25).max(4.0);
    let ix0 = (x0 - pad_x).floor().max(0.0) as usize;
    let iy0 = (y0 - pad_y).floor().max(0.0) as usize;
    let ix1 = (x1 + pad_x).ceil().min(iw as f32) as usize;
    let iy1 = (y1 + pad_y).ceil().min(ih as f32) as usize;
    let cw = ix1.saturating_sub(ix0).max(1);
    let ch = iy1.saturating_sub(iy0).max(1);
    let raw = img.as_raw();
    let mut out = Vec::with_capacity(cw * ch);
    for y in iy0..iy0 + ch {
        out.extend_from_slice(&raw[y * iw + ix0..y * iw + ix0 + cw]);
    }
    Ok((out, cw, ch))
}

fn select_sample_indices(total: usize, sample_n: usize, seed: u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..total).collect();
    if sample_n > 0 && sample_n < total {
        let mut rng = SmallRng::seed_from_u64(seed);
        indices.shuffle(&mut rng);
        indices.truncate(sample_n);
    }
    indices
}

fn bench_manifest(
    rt: &CtcRuntime,
    label: &str,
    manifest_path: &Path,
    sample_n: usize,
    seed: u64,
) -> Result<(), String> {
    let data = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let entries: Vec<VnManifestEntry> =
        serde_json::from_str(&data).map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let selected = select_sample_indices(entries.len(), sample_n, seed);

    let mut overall = CerStats::default();
    let mut by_cat: std::collections::BTreeMap<String, CerStats> = std::collections::BTreeMap::new();
    let mut by_sub: std::collections::BTreeMap<String, CerStats> = std::collections::BTreeMap::new();
    let mut lats = Vec::new();
    let mut skipped_non_horiz = 0usize;
    let mut skipped_vertical = 0usize;
    let mut skipped_tilted = 0usize;
    let mut shown = 0usize;

    for idx in selected {
        let e = &entries[idx];
        if e.orientation != "horizontal" {
            skipped_non_horiz += 1;
            if e.orientation == "vertical" {
                skipped_vertical += 1;
            } else if e.orientation == "tilted" {
                skipped_tilted += 1;
            }
            continue;
        }
        let img_path = base_dir.join(&e.image_path);
        let (gray, w, h) = crop_whole_line(&img_path, &e.char_boxes)?;
        let t0 = Instant::now();
        let pred = rt.recognize_line_u8(&gray, w, h);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        lats.push(ms);
        overall.record(&pred, &e.text);
        by_cat.entry(e.category.clone()).or_default().record(&pred, &e.text);
        by_sub
            .entry(format!("{}/{}", e.category, e.subtype))
            .or_default()
            .record(&pred, &e.text);
        if shown < 4 {
            println!(
                "  [{label} {} ({}/{})] gt=\"{}\" | pred=\"{}\" ({:.1} ms)",
                e.id, e.category, e.subtype, e.text, pred, ms
            );
            shown += 1;
        }
    }

    let mean_ms = lats.iter().sum::<f64>() / lats.len().max(1) as f64;
    let p50_ms = percentile_ms(&mut lats, 0.50);
    println!(
        "[{label}] sampled={} horiz_eval={} skipped_non_horiz={} (vert={} tilted={}) chars={} CER={:.2}% LineExact={:.2}% ({}/{}) mean={:.2}ms/line p50={:.2}ms/line",
        if sample_n > 0 && sample_n < entries.len() { sample_n } else { entries.len() },
        overall.total_lines,
        skipped_non_horiz,
        skipped_vertical,
        skipped_tilted,
        overall.total_ref_chars,
        overall.cer_pct(),
        overall.line_exact_pct(),
        overall.exact_lines,
        overall.total_lines,
        mean_ms,
        p50_ms
    );
    for (cat, st) in &by_cat {
        println!(
            "  [cat={cat}] lines={} chars={} CER={:.2}% LineExact={:.2}% ({}/{})",
            st.total_lines,
            st.total_ref_chars,
            st.cer_pct(),
            st.line_exact_pct(),
            st.exact_lines,
            st.total_lines
        );
    }
    if by_cat.len() == 1 || by_sub.len() <= 16 {
        for (sub, st) in &by_sub {
            println!(
                "    - {sub}: lines={} CER={:.2}% LineExact={:.2}%",
                st.total_lines,
                st.cer_pct(),
                st.line_exact_pct()
            );
        }
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let root = repo_root();
    let model_path = get_arg(args, "--model")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("runs/v6_ctc_r3/model_q8.lctc"));
    let pack_path = get_arg(args, "--pack")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("runs/v5_vk_r1/pack.q8pack"));

    let model_bytes = fs::metadata(&model_path).map_err(|e| e.to_string())?.len();
    let pack_bytes = fs::metadata(&pack_path).map_err(|e| e.to_string())?.len();

    let rt = CtcRuntime::load(&model_path, &pack_path)?;
    let rss_after_load = peak_rss_mb();
    println!(
        "[ctc-bench] model={} ({:.2} MiB) + pack={} ({:.2} MiB) = {:.2} MiB | RSS after load={:.1} MB",
        model_path.display(),
        model_bytes as f64 / (1024.0 * 1024.0),
        pack_path.display(),
        pack_bytes as f64 / (1024.0 * 1024.0),
        (model_bytes + pack_bytes) as f64 / (1024.0 * 1024.0),
        rss_after_load
    );

    if let Some(manifest_arg) = get_arg(args, "--manifest") {
        let manifest_path = PathBuf::from(&manifest_arg);
        let sample_n: usize = get_arg(args, "--sample")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let seed: u64 = get_arg(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(101);
        let label = manifest_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("manifest");
        let label_full = if sample_n > 0 {
            format!("{label}_sample{sample_n}_seed{seed}")
        } else {
            label.to_string()
        };
        bench_manifest(&rt, &label_full, &manifest_path, sample_n, seed)?;
        println!("[ctc-bench] Peak RSS={:.1} MB", peak_rss_mb());
        return Ok(());
    }

    // 1. vn_benchmark/manifest.json -> vn_scenes (whole-line union bbox ONLY, zero char splitting!)
    let manifest_path = root.join("runs/vn_benchmark/manifest.json");
    if manifest_path.is_file() {
        let data = fs::read_to_string(&manifest_path).map_err(|e| e.to_string())?;
        let entries: Vec<VnManifestEntry> = serde_json::from_str(&data).map_err(|e| e.to_string())?;
        let vn: Vec<&VnManifestEntry> = entries
            .iter()
            .filter(|e| e.category == "vn_scenes" && e.orientation == "horizontal")
            .collect();

        let mut overall = CerStats::default();
        let mut by_sub: std::collections::BTreeMap<String, CerStats> = std::collections::BTreeMap::new();
        let mut lats = Vec::with_capacity(vn.len());

        for (idx, e) in vn.iter().enumerate() {
            let img_path = root.join("runs/vn_benchmark").join(&e.image_path);
            let (gray, w, h) = crop_whole_line(&img_path, &e.char_boxes)?;
            let t0 = Instant::now();
            let pred = rt.recognize_line_u8(&gray, w, h);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            lats.push(ms);
            overall.record(&pred, &e.text);
            by_sub.entry(e.subtype.clone()).or_default().record(&pred, &e.text);
            if idx < 4 {
                println!(
                    "  [vn_scenes {}] gt=\"{}\" | pred=\"{}\" ({:.1} ms)",
                    e.id, e.text, pred, ms
                );
            }
        }
        let mean_ms = lats.iter().sum::<f64>() / lats.len().max(1) as f64;
        let p50_ms = percentile_ms(&mut lats, 0.50);
        println!(
            "[vn_scenes] lines={} chars={} CER={:.2}% LineExact={:.2}% mean={:.2}ms/line p50={:.2}ms/line",
            overall.total_lines,
            overall.total_ref_chars,
            overall.cer_pct(),
            overall.line_exact_pct(),
            mean_ms,
            p50_ms
        );
        for (sub, st) in by_sub {
            println!(
                "  - {sub}: lines={} CER={:.2}% LineExact={:.2}%",
                st.total_lines,
                st.cer_pct(),
                st.line_exact_pct()
            );
        }
    }

    // 2. Real Steam VN screenshots (runs/steam_vn_corpus/gt_valid_cjk.json)
    let steam_path = root.join("runs/steam_vn_corpus/gt_valid_cjk.json");
    if steam_path.is_file() {
        let data = fs::read_to_string(&steam_path).map_err(|e| e.to_string())?;
        let entries: Vec<SteamGtEntry> = serde_json::from_str(&data).map_err(|e| e.to_string())?;
        let mut stats = CerStats::default();
        let mut stats_short = CerStats::default();
        let mut lats = Vec::new();
        let mut shown = 0usize;
        for e in &entries {
            if e.text.contains('\n') {
                continue;
            }
            let img_path = root.join(&e.crop_path);
            let Ok(img) = image::open(&img_path) else {
                continue;
            };
            let gray = img.to_luma8();
            let Some((band, w, h)) = crop_main_text_band(&gray) else {
                continue;
            };
            let t0 = Instant::now();
            let pred = rt.recognize_line_u8(&band, w, h);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            lats.push(ms);
            let ref_clean: String = e.text.chars().filter(|c| !c.is_whitespace()).collect();
            stats.record(&pred, &ref_clean);
            if ref_clean.chars().count() <= 24 {
                stats_short.record(&pred, &ref_clean);
            }
            if shown < 5 {
                println!(
                    "  [steam {} ({})] {}x{} gt=\"{}\" | pred=\"{}\" ({:.1} ms)",
                    e.id, e.lang, w, h, ref_clean, pred, ms
                );
                shown += 1;
            }
        }
        let mean_ms = lats.iter().sum::<f64>() / lats.len().max(1) as f64;
        let p50_ms = percentile_ms(&mut lats, 0.50);
        println!(
            "[steam_vn_corpus (all single-line)] lines={} chars={} CER={:.2}% LineExact={:.2}% mean={:.2}ms/line p50={:.2}ms/line",
            stats.total_lines,
            stats.total_ref_chars,
            stats.cer_pct(),
            stats.line_exact_pct(),
            mean_ms,
            p50_ms
        );
        println!(
            "[steam_vn_corpus (len<=24 single-line)] lines={} chars={} CER={:.2}% LineExact={:.2}%",
            stats_short.total_lines,
            stats_short.total_ref_chars,
            stats_short.cer_pct(),
            stats_short.line_exact_pct()
        );
    }

    println!("[ctc-bench] Peak RSS={:.1} MB", peak_rss_mb());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    let res = match cmd {
        "train" => cmd_train(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "info" => cmd_info(&args[2..]),
        _ => {
            println!("Usage:");
            println!("  ctc-tool train [--pack P] [--out DIR] [--steps N] [--batch-size B] [--lr LR] [--resume M]");
            println!("                 [--train-protos] [--proto-lr LR] [--corpus UTF8_TEXT_OR_TSV]");
            println!("  ctc-tool bench [--model M.lctc] [--pack P.q8pack] [--manifest M.json] [--sample N] [--seed S]");
            println!("  ctc-tool info  --model M.lctc");
            Ok(())
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
