mod context_adapter;
mod mixed_bench;
mod mixed_bench_corpus;
mod read;

use image::GrayImage;
use ocr_formats::{LocrFile, Q8PackEntry, Q8PackFile, BLOCK_Q8};
use ocr_infer::StandaloneRecogniser;
use ocr_render::{AugmentConfig, BackgroundBank, BatchStreamer, FontBank};
use ocr_train::{
    active_vk_device_name, peak_rss_mb, preset_config, set_compute_device, ComputeDevice,
    QuantMode, TeacherDistiller, TrainConfig, TrainableModel, Trainer,
};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn usage() {
    eprintln!(
        "little-ocr — native Rust trainer, benchmark & pack exporter\n\n\
         USAGE:\n\
         \tlittle-ocr read <IMAGE> [--det <PATH>] [--lctc <PATH> | --locr <PATH>] [--q8pack <PATH>] [--dialogue-only | --all-boxes] [--context-adapter <PATH>] [--no-context-adapter] [--overlay <PATH>] [--json]\n\
         \tlittle-ocr train [OPTIONS]\n\
         \tlittle-ocr bench --locr <PATH> --q8pack <PATH> [--q8pack <PATH>...] [--manifest <PATH> | --dir <DIR>] [--sample <N>] [--seed <U64>]\n\
         \tlittle-ocr gen-mixed-bench [--out <DIR>] [--q8pack <PATH>] [--fonts <DIR>] [--bgs <DIR>] [--per-category <N>] [--seed <U64>]\n\
         \tlittle-ocr context-ab --locr <PATH> --q8pack <PATH> [--fonts <DIR>] [--bgs <DIR>] [--train-lines <N>] [--epochs <N>] [--lr <F32>] [--save <PATH>]\n\
         \tlittle-ocr export --in-q8pack <PATH> --out-dir <DIR> [--script <ID>]\n\n\
         TRAIN OPTIONS:\n\
         \t--locr <PATH>        Warm-start .locr backbone\n\
         \t--q8pack <PATH>      Warm-start .q8pack prototypes\n\
         \t--preset <NAME>      From-scratch preset: nano | nano_wide (default: nano_wide)\n\
         \t--chars <STR|FILE>   Characters to train on (from-scratch)\n\
         \t--fonts <DIR>        Directory of .ttf/.otf fonts (default: data/fonts)\n\
         \t--bgs <DIR>          Optional background images dir\n\
         \t--steps <N>          Total training steps (default: 500)\n\
         \t--batch-size <B>     Logical batch size (default: 64)\n\
         \t--micro-batch <MB>   Arena micro-batch size (default: 2)\n\
         \t--lr <F32>           Peak learning rate (default: 3e-4)\n\
         \t--margin-end <F32>   Final CosFace margin (default: 0.0 warm-start, 0.15 from-scratch)\n\
         \t--quant <MODE>       STE & export quant mode: fp32 | q8 | t2 (default: q8)\n\
         \t--device <DEV>       Compute device: auto | vk | cpu (default: auto)\n\
         \t--teacher-locr <P>   Optional frozen teacher .locr for distilled QAT\n\
         \t--teacher-pack <P>   Optional frozen teacher .q8pack (defaults to --q8pack)\n\
         \t--kl-temp <F32>      KL distillation temperature (default: 1.2)\n\
         \t--kl-weight <F32>    KL loss weight (default: 0.35 when teacher set, else 0.0)\n\
         \t--cos-weight <F32>   Cosine embedding distillation weight (default: 0.5 when teacher set)\n\
         \t--label-smoothing <F> Label smoothing epsilon (default: 0.0)\n\
         \t--ema-decay <F32>    EMA shadow weight decay (default: 0.0 = disabled)\n\
         \t--freeze-quant-frac <F> Fraction of final steps to freeze quant linears (default: 0.0)\n\
         \t--vn-heavy           50% clean/mild + 50% VN panels (dark + pastel) + elevated lowres/jpeg\n\
         \t--asymmetric-distill Apply teacher KL+cos ONLY on clean/mild samples; pure CE on hard VN\n\
         \t--log-every <N>      Log interval (default: 10)\n\
         \t--out-locr <PATH>    Output .locr path\n\
         \t--out-q8pack <PATH>  Output .q8pack path\n"
    );
}

fn main() {
    let threads = env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(4);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();

    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return;
    }
    let res = match args[0].as_str() {
        "read" => read::cmd_read(&args[1..]),
        "train" => cmd_train(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "context-ab" => context_adapter::cmd_context_ab(&args[1..]),
        "gen-mixed-bench" => mixed_bench::cmd_gen_mixed_bench(&args[1..]),
        "export" => cmd_export(&args[1..]),
        other => Err(format!("Unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        process::exit(1);
    }
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("Missing value for {flag}"))
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut locr_in: Option<PathBuf> = None;
    let mut q8pack_in: Vec<PathBuf> = Vec::new();
    let mut teacher_locr_in: Option<PathBuf> = None;
    let mut teacher_pack_in: Vec<PathBuf> = Vec::new();
    let mut preset = "nano_wide".to_string();
    let mut chars_arg: Option<String> = None;
    let mut fonts_dir = PathBuf::from("data/fonts");
    let mut bgs_dir: Option<PathBuf> = None;
    let mut out_locr: Option<PathBuf> = None;
    let mut out_q8pack: Option<PathBuf> = None;
    let mut log_every = 10usize;
    let mut cfg = TrainConfig::default();
    let mut device = ComputeDevice::Auto;
    let mut margin_end_override: Option<f32> = None;
    let mut kl_weight_override: Option<f32> = None;
    let mut cos_weight_override: Option<f32> = None;
    let mut vn_heavy = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--locr" | "--init-locr" => {
                locr_in = Some(PathBuf::from(next_arg(args, &mut i, "--locr")?))
            }
            "--q8pack" | "--init-pack" => {
                q8pack_in.push(PathBuf::from(next_arg(args, &mut i, "--q8pack")?))
            }
            "--preset" => preset = next_arg(args, &mut i, "--preset")?,
            "--chars" => chars_arg = Some(next_arg(args, &mut i, "--chars")?),
            "--fonts" => fonts_dir = PathBuf::from(next_arg(args, &mut i, "--fonts")?),
            "--bgs" => bgs_dir = Some(PathBuf::from(next_arg(args, &mut i, "--bgs")?)),
            "--steps" => {
                cfg.total_steps = next_arg(args, &mut i, "--steps")?
                    .parse()
                    .map_err(|_| "Invalid --steps")?
            }
            "--batch-size" => {
                cfg.batch_size = next_arg(args, &mut i, "--batch-size")?
                    .parse()
                    .map_err(|_| "Invalid --batch-size")?
            }
            "--micro-batch" => {
                cfg.micro_batch = next_arg(args, &mut i, "--micro-batch")?
                    .parse()
                    .map_err(|_| "Invalid --micro-batch")?
            }
            "--lr" => {
                cfg.lr = next_arg(args, &mut i, "--lr")?
                    .parse()
                    .map_err(|_| "Invalid --lr")?
            }
            "--margin-end" => {
                margin_end_override = Some(
                    next_arg(args, &mut i, "--margin-end")?
                        .parse()
                        .map_err(|_| "Invalid --margin-end")?,
                );
            }
            "--quant" => cfg.quant_mode = QuantMode::from_str_lossy(&next_arg(args, &mut i, "--quant")?),
            "--device" => device = ComputeDevice::parse(&next_arg(args, &mut i, "--device")?)?,
            "--teacher-locr" => {
                teacher_locr_in = Some(PathBuf::from(next_arg(args, &mut i, "--teacher-locr")?))
            }
            "--teacher-pack" | "--teacher-q8pack" => {
                teacher_pack_in.push(PathBuf::from(next_arg(args, &mut i, "--teacher-pack")?))
            }
            "--kl-temp" => {
                cfg.kl_temp = next_arg(args, &mut i, "--kl-temp")?
                    .parse()
                    .map_err(|_| "Invalid --kl-temp")?
            }
            "--kl-weight" | "--kl-alpha" => {
                kl_weight_override = Some(
                    next_arg(args, &mut i, "--kl-weight")?
                        .parse()
                        .map_err(|_| "Invalid --kl-weight")?,
                );
            }
            "--cos-weight" => {
                cos_weight_override = Some(
                    next_arg(args, &mut i, "--cos-weight")?
                        .parse()
                        .map_err(|_| "Invalid --cos-weight")?,
                );
            }
            "--label-smoothing" => {
                cfg.label_smoothing = next_arg(args, &mut i, "--label-smoothing")?
                    .parse()
                    .map_err(|_| "Invalid --label-smoothing")?
            }
            "--ema-decay" => {
                cfg.ema_decay = next_arg(args, &mut i, "--ema-decay")?
                    .parse()
                    .map_err(|_| "Invalid --ema-decay")?
            }
            "--freeze-quant-frac" => {
                cfg.freeze_quant_frac = next_arg(args, &mut i, "--freeze-quant-frac")?
                    .parse()
                    .map_err(|_| "Invalid --freeze-quant-frac")?
            }
            "--vn-heavy" => vn_heavy = true,
            "--asymmetric-distill" => cfg.asymmetric_distill = true,
            "--log-every" => {
                log_every = next_arg(args, &mut i, "--log-every")?
                    .parse()
                    .map_err(|_| "Invalid --log-every")?
            }
            "--out-locr" => out_locr = Some(PathBuf::from(next_arg(args, &mut i, "--out-locr")?)),
            "--out-q8pack" => {
                out_q8pack = Some(PathBuf::from(next_arg(args, &mut i, "--out-q8pack")?))
            }
            "--out" => {
                let dir = PathBuf::from(next_arg(args, &mut i, "--out")?);
                fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                out_locr = Some(dir.join("model.locr"));
                out_q8pack = Some(dir.join("pack.q8pack"));
            }
            other => return Err(format!("Unknown train flag: {other}")),
        }
        i += 1;
    }

    cfg.margin_end = margin_end_override.unwrap_or(if locr_in.is_some() { 0.0 } else { 0.15 });
    if teacher_locr_in.is_some() {
        cfg.kl_alpha = kl_weight_override.unwrap_or(0.35);
        cfg.cos_weight = cos_weight_override.unwrap_or(0.5);
    } else {
        cfg.kl_alpha = kl_weight_override.unwrap_or(0.0);
        cfg.cos_weight = cos_weight_override.unwrap_or(0.0);
    }

    // Load fonts & backgrounds BEFORE Trainer::new so temporary image decode buffers
    // are freed before grads/adam/arena are allocated (keeps Peak RSS minimal).
    let fonts = FontBank::from_dir(&fonts_dir)
        .map_err(|e| format!("Failed to load fonts from {}: {e}", fonts_dir.display()))?;
    let bgs = match bgs_dir {
        Some(dir) => BackgroundBank::from_dir(&dir, BackgroundBank::DEFAULT_MAX_BACKGROUNDS),
        None => BackgroundBank::from_dir(Path::new("__nonexistent_bg_dir__"), 0),
    };
    let aug_cfg = if vn_heavy {
        AugmentConfig::vn_heavy()
    } else {
        AugmentConfig::default()
    };
    let streamer = BatchStreamer::new(fonts, bgs, aug_cfg);

    let (model, entries): (TrainableModel, Vec<Q8PackEntry>) =
        if let Some(locr_path) = locr_in {
            if q8pack_in.is_empty() {
                return Err("--locr warm-start requires at least one --q8pack".into());
            }
            let locr = LocrFile::load(&locr_path).map_err(|e| e.to_string())?;
            let mut packs = Vec::new();
            let mut entries = Vec::new();
            for p in &q8pack_in {
                let pk = Q8PackFile::load(p).map_err(|e| e.to_string())?;
                entries.extend(pk.entries.clone());
                packs.push(pk);
            }
            let m = TrainableModel::from_locr_and_packs(&locr, &packs)?;
            (m, entries)
        } else {
            let char_str = match chars_arg {
                Some(s) if Path::new(&s).is_file() => {
                    fs::read_to_string(&s).map_err(|e| e.to_string())?
                }
                Some(s) => s,
                None => "あいうえおかきくけこさしすせそたちつてとなにぬねの".to_string(),
            };
            let chars: Vec<char> = char_str
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if chars.is_empty() {
                return Err("Character set is empty".into());
            }
            let entries: Vec<Q8PackEntry> = chars
                .iter()
                .enumerate()
                .map(|(idx, &ch)| Q8PackEntry {
                    prototype_id: idx,
                    character_id: idx as i64,
                    ch: ch.to_string(),
                    script_id: "default".to_string(),
                })
                .collect();
            let locr_cfg = preset_config(&preset, cfg.quant_mode);
            let m = TrainableModel::from_random(locr_cfg, entries.len(), cfg.seed);
            (m, entries)
        };

    let chars: Vec<char> = entries
        .iter()
        .filter_map(|e| e.ch.chars().next())
        .collect();
    if chars.len() != entries.len() {
        return Err("Every prototype entry must have a non-empty char".into());
    }

    let t_model_opt: Option<(TrainableModel, PathBuf)> = if let Some(ref t_locr_path) = teacher_locr_in {
        let t_pack_paths = if teacher_pack_in.is_empty() {
            &q8pack_in
        } else {
            &teacher_pack_in
        };
        if t_pack_paths.is_empty() {
            return Err("--teacher-locr requires --teacher-pack (or --q8pack)".into());
        }
        let t_locr = LocrFile::load(t_locr_path).map_err(|e| e.to_string())?;
        let mut t_packs = Vec::new();
        for p in t_pack_paths {
            t_packs.push(Q8PackFile::load(p).map_err(|e| e.to_string())?);
        }
        let t_model = TrainableModel::from_locr_and_packs(&t_locr, &t_packs)?;
        if t_model.n_classes != entries.len() {
            return Err(format!(
                "Teacher class count ({}) != student class count ({})",
                t_model.n_classes,
                entries.len()
            ));
        }
        println!(
            "Distillation: teacher={} (kl_temp={:.2}, kl_weight={:.2}, cos_weight={:.2}, label_smoothing={:.2}, asymmetric={}, vn_heavy={})",
            t_locr_path.display(),
            cfg.kl_temp,
            cfg.kl_alpha,
            cfg.cos_weight,
            cfg.label_smoothing,
            cfg.asymmetric_distill,
            vn_heavy
        );
        Some((t_model, t_locr_path.clone()))
    } else {
        None
    };

    set_compute_device(device);
    let active_vk = active_vk_device_name();
    if device == ComputeDevice::Vk && active_vk.is_none() {
        return Err("Requested --device vk, but liblittle_vk.dll / Vulkan GPU is unavailable".into());
    }
    let device_label = match active_vk {
        Some(ref name) => format!("vk ({name})"),
        None => "cpu (little_gemm AVX2)".to_string(),
    };

    let mut trainer = Trainer::new(model, cfg.clone());
    let mut teacher: Option<TeacherDistiller> = if let Some((t_model, _)) = t_model_opt {
        let explicit_cos = cos_weight_override.unwrap_or(0.0) > 0.0;
        if trainer.is_vk_resident() && !explicit_cos {
            match trainer.attach_vk_teacher(&t_model) {
                Ok(()) => {
                    println!(
                        "VK live teacher: resident on GPU (KL-only via record_cosface_kl_fwbw, zero PCIe roundtrip; vram={:.1}MB)",
                        trainer.vk_vram_bytes() as f64 / (1024.0 * 1024.0)
                    );
                    None
                }
                Err(e) => {
                    println!("VK live teacher attach failed ({e}); falling back to CPU teacher");
                    Some(TeacherDistiller::new(t_model, cfg.micro_batch, QuantMode::Fp32))
                }
            }
        } else {
            if trainer.is_vk_resident() && explicit_cos {
                println!("Explicit --cos-weight > 0 requested; using CPU TeacherDistiller");
            }
            Some(TeacherDistiller::new(t_model, cfg.micro_batch, QuantMode::Fp32))
        }
    } else {
        None
    };
    let (w_mb, g_mb, o_mb, a_mb) = trainer.memory_summary_mb();
    println!(
        "Model: {} classes | params={} | device={} | weights={:.2}MB grads={:.2}MB adam={:.2}MB arena={:.2}MB",
        entries.len(),
        trainer.model.param_count(),
        device_label,
        w_mb,
        g_mb,
        o_mb,
        a_mb
    );
    println!("step   | loss   | acc    | lr       | smp/s  | rss_mb");
    println!("-------+--------+--------+----------+--------+-------");

    for _ in 0..cfg.total_steps {
        let m = trainer.train_step_stream_distilled(&streamer, &chars, teacher.as_mut());
        if m.step == 1 || m.step % log_every.max(1) == 0 || m.step == cfg.total_steps {
            println!(
                "{:>6} | {:>6.4} | {:>5.1}% | {:>8.2e} | {:>6.1} | {:>6.2}",
                m.step,
                m.loss,
                m.acc * 100.0,
                m.lr,
                m.samples_per_sec,
                m.rss_mb
            );
        }
    }

    println!("Peak RSS: {:.2} MB", peak_rss_mb());

    if cfg.ema_decay > 0.0 {
        trainer.apply_ema();
        println!("Applied EMA shadow weights (decay={})", cfg.ema_decay);
    } else {
        trainer.sync_from_vk();
    }

    if let Some(path) = out_locr {
        let locr = trainer.model.export_locr(cfg.quant_mode);
        locr.save(&path).map_err(|e| e.to_string())?;
        println!("Saved .locr -> {}", path.display());
    }
    if let Some(path) = out_q8pack {
        let pack = trainer.model.export_q8pack("trained", entries);
        pack.save(&path).map_err(|e| e.to_string())?;
        println!("Saved .q8pack -> {}", path.display());
    }
    Ok(())
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct BenchItem {
    #[allow(dead_code)]
    id: String,
    category: String,
    #[serde(default)]
    subtype: String,
    image_path: String,
    text: String,
    #[serde(default)]
    orientation: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    font: String,
    char_boxes: Vec<[f32; 4]>,
}

fn fresh_random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let mut z = nanos ^ ((process::id() as u64) << 32) ^ 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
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

fn percentile_f32(values: &[f32], pct: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0) * (n - 1) as f32;
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let frac = pos - lo as f32;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn border_median_u8(crop: &GrayImage) -> u8 {
    let w = crop.width();
    let h = crop.height();
    if w == 0 || h == 0 {
        return 128;
    }
    if h < 2 || w < 2 {
        let mut vals: Vec<u8> = crop.as_raw().clone();
        vals.sort_unstable();
        return vals[vals.len() / 2];
    }
    let mut border = Vec::with_capacity((2 * w + 2 * h) as usize);
    for x in 0..w {
        border.push(crop.get_pixel(x, 0)[0]);
        border.push(crop.get_pixel(x, h - 1)[0]);
    }
    for y in 0..h {
        border.push(crop.get_pixel(0, y)[0]);
        border.push(crop.get_pixel(w - 1, y)[0]);
    }
    border.sort_unstable();
    let mid = border.len() / 2;
    if border.len() % 2 == 1 {
        border[mid]
    } else {
        ((border[mid - 1] as u16 + border[mid] as u16) / 2) as u8
    }
}

/// Crop each char in a line preserving line-relative 26/32 em-box framing and orientation
/// (matches `runs/vn_benchmark/run_benchmark.py:crop_line_chars_to_32x32_u8`).
fn crop_line_chars_to_32x32_u8(
    img: &GrayImage,
    boxes: &[[f32; 4]],
    orientation: &str,
) -> Vec<[u8; 1024]> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let w_img = img.width() as i32;
    let h_img = img.height() as i32;
    let is_vertical = orientation == "vertical";

    let mut out = Vec::with_capacity(boxes.len());

    if !is_vertical {
        let char_hs: Vec<f32> = boxes
            .iter()
            .map(|b| ((b[3] as i32) - (b[1] as i32)).max(1) as f32)
            .collect();
        let y0s: Vec<f32> = boxes.iter().map(|b| (b[1] as i32) as f32).collect();
        let y1s: Vec<f32> = boxes.iter().map(|b| (b[3] as i32) as f32).collect();
        let mut em_side = percentile_f32(&char_hs, 80.0) * (32.0 / 26.0);
        if boxes.len() >= 2 {
            let mut pitches = Vec::with_capacity(boxes.len() - 1);
            for w in boxes.windows(2) {
                let cx0 = 0.5 * (w[0][0] + w[0][2]);
                let cx1 = 0.5 * (w[1][0] + w[1][2]);
                let dx = cx1 - cx0;
                if dx >= em_side * 0.5 && dx <= em_side * 1.4 {
                    pitches.push(dx);
                }
            }
            if pitches.len() >= 2 {
                let med_pitch = percentile_f32(&pitches, 50.0);
                let pitch_em = (med_pitch - 1.0).max(1.0) * (32.0 / 26.0);
                if pitch_em > em_side {
                    em_side = 0.5 * (em_side + pitch_em);
                }
            }
        }
        let band_y0 = percentile_f32(&y0s, 15.0);
        let band_y1 = percentile_f32(&y1s, 85.0);
        let band_cy = 0.5 * (band_y0 + band_y1);
        let side = (em_side.round() as i32).max(8);

        let mut slope = 0.0f32;
        let mut intercept = band_cy;
        if boxes.len() >= 3 {
            let p50_h = percentile_f32(&char_hs, 50.0);
            let mut pts_x = Vec::new();
            let mut pts_y = Vec::new();
            for (b, &h) in boxes.iter().zip(char_hs.iter()) {
                if h >= p50_h * 0.7 {
                    pts_x.push(0.5 * ((b[0] as i32 + b[2] as i32) as f32));
                    pts_y.push(0.5 * ((b[1] as i32 + b[3] as i32) as f32));
                }
            }
            if pts_x.len() >= 2 {
                let min_x = pts_x.iter().copied().fold(f32::INFINITY, f32::min);
                let max_x = pts_x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if (max_x - min_x) > 1.0 {
                    let n = pts_x.len() as f32;
                    let mx = pts_x.iter().sum::<f32>() / n;
                    let my = pts_y.iter().sum::<f32>() / n;
                    let mut num = 0.0f32;
                    let mut den = 0.0f32;
                    for (&x, &y) in pts_x.iter().zip(pts_y.iter()) {
                        let dx = x - mx;
                        num += dx * (y - my);
                        den += dx * dx;
                    }
                    if den > 1e-6 {
                        let s = num / den;
                        if s.abs() > 0.02 {
                            slope = s;
                            intercept = my - s * mx;
                        }
                    }
                }
            }
        }

        for b in boxes {
            let hx0 = ((b[0] as i32) - 1).clamp(0, w_img - 1);
            let hx1 = ((b[2] as i32) + 1).clamp(hx0 + 1, w_img);
            let cw = hx1 - hx0;

            let cx = 0.5 * ((b[0] as i32 + b[2] as i32) as f32);
            let local_cy = if slope != 0.0 {
                slope * cx + intercept
            } else {
                band_cy
            };
            let vy0_ideal = (local_cy - side as f32 / 2.0).round() as i32;
            let vy1_ideal = vy0_ideal + side;
            let mut vy0 = vy0_ideal.max(0);
            let mut vy1 = vy1_ideal.min(h_img);
            if vy1 <= vy0 {
                vy0 = (b[1] as i32).clamp(0, h_img - 1);
                vy1 = (b[3] as i32).clamp(vy0 + 1, h_img);
            }

            let crop = image::imageops::crop_imm(
                img,
                hx0 as u32,
                vy0 as u32,
                (hx1 - hx0) as u32,
                (vy1 - vy0) as u32,
            )
            .to_image();
            let bg = border_median_u8(&crop);

            let canvas_side = side.max(cw) as u32;
            let mut canvas = GrayImage::from_pixel(canvas_side, canvas_side, image::Luma([bg]));
            let paste_x = ((canvas_side as i32 - cw) / 2) as i64;
            let paste_y = ((canvas_side as i32 - side) / 2 + (vy0 - vy0_ideal)) as i64;
            image::imageops::replace(&mut canvas, &crop, paste_x, paste_y);
            let resized = image::imageops::resize(
                &canvas,
                32,
                32,
                image::imageops::FilterType::Lanczos3,
            );
            let mut cell = [0u8; 1024];
            cell.copy_from_slice(resized.as_raw());
            out.push(cell);
        }
    } else {
        let char_ws: Vec<f32> = boxes
            .iter()
            .map(|b| ((b[2] as i32) - (b[0] as i32)).max(1) as f32)
            .collect();
        let x0s: Vec<f32> = boxes.iter().map(|b| (b[0] as i32) as f32).collect();
        let x1s: Vec<f32> = boxes.iter().map(|b| (b[2] as i32) as f32).collect();
        let em_side = percentile_f32(&char_ws, 80.0) * (32.0 / 26.0);
        let band_x0 = percentile_f32(&x0s, 15.0);
        let band_x1 = percentile_f32(&x1s, 85.0);
        let band_cx = 0.5 * (band_x0 + band_x1);
        let side = (em_side.round() as i32).max(8);

        for b in boxes {
            let vy0 = ((b[1] as i32) - 1).clamp(0, h_img - 1);
            let vy1 = ((b[3] as i32) + 1).clamp(vy0 + 1, h_img);
            let ch = vy1 - vy0;

            let hx0_ideal = (band_cx - side as f32 / 2.0).round() as i32;
            let hx1_ideal = hx0_ideal + side;
            let mut hx0 = hx0_ideal.max(0);
            let mut hx1 = hx1_ideal.min(w_img);
            if hx1 <= hx0 {
                hx0 = (b[0] as i32).clamp(0, w_img - 1);
                hx1 = (b[2] as i32).clamp(hx0 + 1, w_img);
            }

            let crop = image::imageops::crop_imm(
                img,
                hx0 as u32,
                vy0 as u32,
                (hx1 - hx0) as u32,
                (vy1 - vy0) as u32,
            )
            .to_image();
            let bg = border_median_u8(&crop);

            let canvas_side = side.max(ch) as u32;
            let mut canvas = GrayImage::from_pixel(canvas_side, canvas_side, image::Luma([bg]));
            let paste_x = ((canvas_side as i32 - side) / 2 + (hx0 - hx0_ideal)) as i64;
            let paste_y = ((canvas_side as i32 - ch) / 2) as i64;
            image::imageops::replace(&mut canvas, &crop, paste_x, paste_y);
            let resized = image::imageops::resize(
                &canvas,
                32,
                32,
                image::imageops::FilterType::Lanczos3,
            );
            let mut cell = [0u8; 1024];
            cell.copy_from_slice(resized.as_raw());
            out.push(cell);
        }
    }

    out
}

pub(crate) fn apply_jp_heuristics(batch_preds: &mut [Vec<ocr_infer::Prediction>]) {
    // Line-level Japanese script context: gently penalize isolated single ASCII letters
    // (e.g. '!' -> 'l', 'り' -> 'O') when surrounded by kana/CJK.
    let jp_count = batch_preds
        .iter()
        .filter(|preds| {
            preds
                .first()
                .and_then(|p| p.ch.chars().next())
                .map(|c| {
                    ('\u{3040}'..='\u{30FF}').contains(&c)
                        || ('\u{4E00}'..='\u{9FFF}').contains(&c)
                })
                .unwrap_or(false)
        })
        .count();
    if jp_count < 2 || batch_preds.len() < 2 {
        return;
    }
    let is_ascii_alnum: Vec<bool> = batch_preds
        .iter()
        .map(|preds| {
            preds
                .first()
                .and_then(|p| p.ch.chars().next())
                .map(|c| c.is_ascii_alphanumeric())
                .unwrap_or(false)
        })
        .collect();
    for idx in 0..batch_preds.len() {
        let left_ascii = idx > 0 && is_ascii_alnum[idx - 1];
        let right_ascii = idx + 1 < batch_preds.len() && is_ascii_alnum[idx + 1];
        if !left_ascii && !right_ascii {
            let top_is_ascii_alpha = batch_preds[idx]
                .first()
                .and_then(|p| p.ch.chars().next())
                .map(|c| c.is_ascii_alphabetic())
                .unwrap_or(false);
            if top_is_ascii_alpha {
                for p in &mut batch_preds[idx] {
                    if p.ch
                        .chars()
                        .next()
                        .map(|c| c.is_ascii_alphabetic())
                        .unwrap_or(false)
                    {
                        p.score -= 0.08;
                    }
                }
                batch_preds[idx].sort_by(|a, b| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }
    }

    // Line-level Japanese typography & script continuity priors:
    // 1. Matched quote brackets: 「...」 and 『...』
    let top1_chars: Vec<Option<char>> = batch_preds
        .iter()
        .map(|preds| preds.first().and_then(|p| p.ch.chars().next()))
        .collect();
    let has_open_single = top1_chars.contains(&Some('「'));
    let has_open_double = top1_chars.contains(&Some('『'));
    let has_close_single = top1_chars.contains(&Some('」'));
    let has_close_double = top1_chars.contains(&Some('』'));

    let is_hira = |c: char| ('\u{3041}'..='\u{3096}').contains(&c);
    let is_kata = |c: char| ('\u{30A1}'..='\u{30FA}').contains(&c);

    for idx in 0..batch_preds.len() {
        let mut changed = false;
        let prev = idx.checked_sub(1).and_then(|i| top1_chars[i]);
        let next = top1_chars.get(idx + 1).copied().flatten();
        let top = top1_chars[idx];

        // Matched quotes
        if has_open_single && !has_open_double && top == Some('』') {
            for p in &mut batch_preds[idx] {
                if p.ch == "」" {
                    p.score += 0.08;
                    changed = true;
                }
            }
        } else if has_open_double && !has_open_single && top == Some('」') {
            for p in &mut batch_preds[idx] {
                if p.ch == "』" {
                    p.score += 0.08;
                    changed = true;
                }
            }
        } else if has_close_single && !has_close_double && top == Some('『') {
            for p in &mut batch_preds[idx] {
                if p.ch == "「" {
                    p.score += 0.08;
                    changed = true;
                }
            }
        } else if has_close_double && !has_close_single && top == Some('「') {
            for p in &mut batch_preds[idx] {
                if p.ch == "『" {
                    p.score += 0.08;
                    changed = true;
                }
            }
        }

        // Prolonged sound mark: 'ー' vs '一' after katakana, after 'ー', or before 'っ'/'！'/'？'/'…'/'ー'
        let prolonged_ctx = prev.map(is_kata).unwrap_or(false)
            || prev == Some('ー')
            || matches!(next, Some('っ' | '！' | '？' | '…' | 'ー'));
        if prolonged_ctx && top == Some('一') {
            for p in &mut batch_preds[idx] {
                if p.ch == "ー" {
                    p.score += 0.08;
                    changed = true;
                }
            }
        }

        // Small 'ぃ' cannot follow kanji, opening/sentence punctuation, or start a line
        let is_kanji = |c: char| ('\u{4E00}'..='\u{9FFF}').contains(&c);
        let after_boundary = prev.is_none()
            || matches!(prev, Some('「' | '『' | '（' | '、' | '。' | '！' | '？' | '…'));
        if top == Some('ぃ') && (after_boundary || prev.map(is_kanji).unwrap_or(false)) {
            for p in &mut batch_preds[idx] {
                if p.ch == "い" {
                    p.score += 0.08;
                    changed = true;
                }
            }
        }

        // Sentence-final '！' vs '／'
        let at_clause_end = next.is_none()
            || matches!(next, Some('」' | '』' | '！' | '？' | '）' | '…'));
        if at_clause_end && top == Some('／') {
            for p in &mut batch_preds[idx] {
                if p.ch == "！" {
                    p.score += 0.10;
                    changed = true;
                }
            }
        }

        // Visually identical/similar hiragana/katakana pairs resolved by local script continuity
        let prev_hira = prev.map(is_hira).unwrap_or(false);
        let next_hira = next.map(is_hira).unwrap_or(false);
        let prev_kata = prev.map(is_kata).unwrap_or(false);
        let next_kata = next.map(is_kata).unwrap_or(false);
        let hira_ctx = (prev_hira || next_hira) && !prev_kata && !next_kata;
        let kata_ctx = (prev_kata || next_kata) && !prev_hira && !next_hira;
        if hira_ctx {
            let target = match top {
                Some('リ') => Some("り"),
                Some('ヘ') => Some("へ"),
                Some('ベ') => Some("べ"),
                Some('ペ') => Some("ぺ"),
                Some('レ') => Some("し"),
                _ => None,
            };
            if let Some(t) = target {
                for p in &mut batch_preds[idx] {
                    if p.ch == t {
                        p.score += 0.06;
                        changed = true;
                    }
                }
            }
        } else if kata_ctx {
            let target = match top {
                Some('り') => Some("リ"),
                Some('へ') => Some("ヘ"),
                Some('べ') => Some("ベ"),
                Some('ぺ') => Some("ペ"),
                _ => None,
            };
            if let Some(t) = target {
                for p in &mut batch_preds[idx] {
                    if p.ch == t {
                        p.score += 0.06;
                        changed = true;
                    }
                }
            }
        }

        if changed {
            batch_preds[idx].sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
    }
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut locr_path: Option<PathBuf> = None;
    let mut q8pack_paths: Vec<PathBuf> = Vec::new();
    let mut manifest_path = PathBuf::from("runs/vn_benchmark/manifest.json");
    let mut sample_n = 0usize;
    let mut seed_opt: Option<u64> = None;
    let mut show_subtypes = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--locr" => locr_path = Some(PathBuf::from(next_arg(args, &mut i, "--locr")?)),
            "--q8pack" => q8pack_paths.push(PathBuf::from(next_arg(args, &mut i, "--q8pack")?)),
            "--manifest" => {
                manifest_path = PathBuf::from(next_arg(args, &mut i, "--manifest")?)
            }
            "--dir" => {
                let d = PathBuf::from(next_arg(args, &mut i, "--dir")?);
                manifest_path = d.join("manifest.json");
            }
            "--sample" => {
                sample_n = next_arg(args, &mut i, "--sample")?
                    .parse()
                    .map_err(|_| "Invalid --sample")?
            }
            "--seed" => {
                seed_opt = Some(
                    next_arg(args, &mut i, "--seed")?
                        .parse()
                        .map_err(|_| "Invalid --seed")?,
                )
            }
            "--subtypes" => show_subtypes = true,
            other => return Err(format!("Unknown bench flag: {other}")),
        }
        i += 1;
    }

    let locr_path = locr_path.ok_or("Missing --locr <PATH>")?;
    if q8pack_paths.is_empty() {
        return Err("Missing at least one --q8pack <PATH>".into());
    }

    let mut rec = StandaloneRecogniser::load(&locr_path, &q8pack_paths)
        .map_err(|e| format!("Failed to load recogniser: {e}"))?;

    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("Failed to read {}: {e}", manifest_path.display()))?;
    let all_items: Vec<BenchItem> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let base_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let is_sampled = sample_n > 0 && sample_n < all_items.len();
    let used_seed = seed_opt.unwrap_or_else(fresh_random_seed);
    let selected = select_sample_indices(all_items.len(), sample_n, used_seed);
    let items: Vec<&BenchItem> = selected.iter().map(|&idx| &all_items[idx]).collect();

    let t0 = Instant::now();
    let mut total_chars = 0usize;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    let mut per_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut vn_subtypes: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut all_subtypes: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut vn_confusions: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut all_confusions: BTreeMap<(String, String), usize> = BTreeMap::new();

    for item in &items {
        let img_path = base_dir.join(&item.image_path);
        let img = image::open(&img_path)
            .map_err(|e| format!("Failed to open {}: {e}", img_path.display()))?
            .to_luma8();

        let cells = crop_line_chars_to_32x32_u8(&img, &item.char_boxes, &item.orientation);
        let gt_chars: Vec<char> = item.text.chars().collect();
        let n = gt_chars.len().min(cells.len());
        let is_vn = item.category == "vn_scenes";
        let entry = per_cat.entry(item.category.clone()).or_insert((0, 0));

        let mut batch_preds = rec.predict_topk_batch(&cells[..n], 5);
        apply_jp_heuristics(&mut batch_preds);
        for (idx, preds) in batch_preds.iter().enumerate() {
            let gt = gt_chars[idx].to_string();
            let pred = preds.first().map(|p| p.ch.as_str()).unwrap_or("");
            total_chars += 1;
            entry.1 += 1;
            let hit = pred == gt.as_str();
            if hit {
                top1_hits += 1;
                entry.0 += 1;
            }
            if !hit {
                *all_confusions.entry((gt.clone(), pred.to_string())).or_insert(0) += 1;
            }
            if show_subtypes && !item.subtype.is_empty() {
                let key = format!("{}/{}", item.category, item.subtype);
                let se = all_subtypes.entry(key).or_insert((0, 0));
                se.1 += 1;
                if hit {
                    se.0 += 1;
                }
            }
            if is_vn {
                if !item.subtype.is_empty() {
                    let sub_e = vn_subtypes.entry(item.subtype.clone()).or_insert((0, 0));
                    sub_e.1 += 1;
                    if hit {
                        sub_e.0 += 1;
                    }
                }
                if !hit {
                    *vn_confusions.entry((gt.clone(), pred.to_string())).or_insert(0) += 1;
                }
            }
            if preds.iter().any(|p| p.ch == gt) {
                top5_hits += 1;
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
    let top1_pct = if total_chars > 0 {
        100.0 * top1_hits as f64 / total_chars as f64
    } else {
        0.0
    };
    let top5_pct = if total_chars > 0 {
        100.0 * top5_hits as f64 / total_chars as f64
    } else {
        0.0
    };

    if is_sampled {
        println!(
            "Benchmark ({} of {} images, seed={}, {} chars): top1={:.2}% ({}/{}) | top5={:.2}% | {:.1} ch/s",
            items.len(),
            all_items.len(),
            used_seed,
            total_chars,
            top1_pct,
            top1_hits,
            total_chars,
            top5_pct,
            total_chars as f64 / elapsed
        );
    } else {
        println!(
            "VN Benchmark ({} images, {} chars): top1={:.2}% ({}/{}) | top5={:.2}% | {:.1} ch/s",
            items.len(),
            total_chars,
            top1_pct,
            top1_hits,
            total_chars,
            top5_pct,
            total_chars as f64 / elapsed
        );
    }
    for (cat, (hits, tot)) in &per_cat {
        let pct = if *tot > 0 {
            100.0 * *hits as f64 / *tot as f64
        } else {
            0.0
        };
        println!("  {:<20} {:>6.2}% ({}/{})", cat, pct, hits, tot);
    }
    if !vn_subtypes.is_empty() {
        println!("vn_scenes subtypes:");
        for (sub, (hits, tot)) in &vn_subtypes {
            let pct = if *tot > 0 {
                100.0 * *hits as f64 / *tot as f64
            } else {
                0.0
            };
            println!("  {:<20} {:>6.2}% ({}/{})", sub, pct, hits, tot);
        }
    }
    if show_subtypes && !all_subtypes.is_empty() {
        println!("All subtypes:");
        for (sub, (hits, tot)) in &all_subtypes {
            let pct = if *tot > 0 {
                100.0 * *hits as f64 / *tot as f64
            } else {
                0.0
            };
            println!("  {:<28} {:>6.2}% ({}/{})", sub, pct, hits, tot);
        }
    }
    if !vn_confusions.is_empty() {
        let mut pairs: Vec<(&(String, String), &usize)> = vn_confusions.iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        println!("Top 10 vn_scenes confusions:");
        for ((gt, pred), count) in pairs.into_iter().take(10) {
            println!("  '{}' -> '{}': {}", gt, pred, count);
        }
    } else if !all_confusions.is_empty() {
        let mut pairs: Vec<(&(String, String), &usize)> = all_confusions.iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        println!("Top 10 confusions:");
        for ((gt, pred), count) in pairs.into_iter().take(10) {
            println!("  '{}' -> '{}': {}", gt, pred, count);
        }
    }
    Ok(())
}

fn cmd_export(args: &[String]) -> Result<(), String> {
    let mut in_pack: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut filter_script: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in-q8pack" => in_pack = Some(PathBuf::from(next_arg(args, &mut i, "--in-q8pack")?)),
            "--out-dir" => out_dir = Some(PathBuf::from(next_arg(args, &mut i, "--out-dir")?)),
            "--script" => filter_script = Some(next_arg(args, &mut i, "--script")?),
            other => return Err(format!("Unknown export flag: {other}")),
        }
        i += 1;
    }

    let in_pack = in_pack.ok_or("Missing --in-q8pack <PATH>")?;
    let out_dir = out_dir.ok_or("Missing --out-dir <DIR>")?;
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let pack = Q8PackFile::load(&in_pack).map_err(|e| e.to_string())?;
    let d = pack.embed_dim;
    let nb = d / BLOCK_Q8;

    let mut by_script: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, e) in pack.entries.iter().enumerate() {
        if let Some(ref want) = filter_script {
            if &e.script_id != want {
                continue;
            }
        }
        by_script.entry(e.script_id.clone()).or_default().push(idx);
    }

    for (script_id, indices) in by_script {
        let mut entries = Vec::with_capacity(indices.len());
        let mut wq = Vec::with_capacity(indices.len() * d);
        let mut ws = Vec::with_capacity(indices.len() * nb);
        for (new_pid, &old_idx) in indices.iter().enumerate() {
            let mut e = pack.entries[old_idx].clone();
            e.prototype_id = new_pid;
            entries.push(e);
            wq.extend_from_slice(&pack.wq[old_idx * d..(old_idx + 1) * d]);
            ws.extend_from_slice(&pack.ws[old_idx * nb..(old_idx + 1) * nb]);
        }
        let sub_pack = Q8PackFile {
            pack_name: format!("{}_{}", pack.pack_name, script_id),
            embed_dim: d,
            n_prototypes: entries.len(),
            cos_scale: pack.cos_scale,
            block_size: pack.block_size,
            entries,
            wq,
            ws,
        };
        let out_path = out_dir.join(format!("{script_id}.q8pack"));
        sub_pack.save(&out_path).map_err(|e| e.to_string())?;
        println!(
            "Exported {} ({} prototypes) -> {}",
            script_id,
            sub_pack.n_prototypes,
            out_path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_selection_deterministic_and_unique() {
        let a = select_sample_indices(1500, 300, 42);
        let b = select_sample_indices(1500, 300, 42);
        let c = select_sample_indices(1500, 300, 43);
        assert_eq!(a.len(), 300);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mut uniq = a.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 300);
        assert!(uniq.iter().all(|&i| i < 1500));
    }

    #[test]
    fn test_sample_selection_full_when_zero_or_ge_len() {
        assert_eq!(select_sample_indices(10, 0, 1), (0..10).collect::<Vec<_>>());
        assert_eq!(select_sample_indices(10, 20, 1), (0..10).collect::<Vec<_>>());
    }
}
