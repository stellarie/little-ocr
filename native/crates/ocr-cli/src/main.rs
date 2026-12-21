use image::GrayImage;
use ocr_formats::{LocrFile, Q8PackEntry, Q8PackFile, BLOCK_Q8};
use ocr_infer::StandaloneRecogniser;
use ocr_render::{AugmentConfig, BackgroundBank, BatchStreamer, FontBank};
use ocr_train::{
    peak_rss_mb, preset_config, QuantMode, TrainConfig, TrainableModel, Trainer,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

fn usage() {
    eprintln!(
        "little-ocr — native Rust trainer, benchmark & pack exporter\n\n\
         USAGE:\n\
         \tlittle-ocr train [OPTIONS]\n\
         \tlittle-ocr bench --locr <PATH> --q8pack <PATH> [--q8pack <PATH>...] [--manifest <PATH>]\n\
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
         \t--micro-batch <MB>   Arena micro-batch size (default: 4)\n\
         \t--lr <F32>           Peak learning rate (default: 3e-4)\n\
         \t--quant <MODE>       STE & export quant mode: fp32 | q8 | t2 (default: q8)\n\
         \t--log-every <N>      Log interval (default: 10)\n\
         \t--out-locr <PATH>    Output .locr path\n\
         \t--out-q8pack <PATH>  Output .q8pack path\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return;
    }
    let res = match args[0].as_str() {
        "train" => cmd_train(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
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
    let mut preset = "nano_wide".to_string();
    let mut chars_arg: Option<String> = None;
    let mut fonts_dir = PathBuf::from("data/fonts");
    let mut bgs_dir: Option<PathBuf> = None;
    let mut out_locr: Option<PathBuf> = None;
    let mut out_q8pack: Option<PathBuf> = None;
    let mut log_every = 10usize;
    let mut cfg = TrainConfig::default();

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
            "--quant" => cfg.quant_mode = QuantMode::from_str_lossy(&next_arg(args, &mut i, "--quant")?),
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

    // Load fonts & backgrounds BEFORE Trainer::new so temporary image decode buffers
    // are freed before grads/adam/arena are allocated (keeps Peak RSS minimal).
    let fonts = FontBank::from_dir(&fonts_dir)
        .map_err(|e| format!("Failed to load fonts from {}: {e}", fonts_dir.display()))?;
    let bgs = match bgs_dir {
        Some(dir) => BackgroundBank::from_dir(&dir, 32),
        None => BackgroundBank::from_dir(Path::new("__nonexistent_bg_dir__"), 0),
    };
    let streamer = BatchStreamer::new(fonts, bgs, AugmentConfig::default());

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

    let mut trainer = Trainer::new(model, cfg.clone());
    let (w_mb, g_mb, o_mb, a_mb) = trainer.memory_summary_mb();
    println!(
        "Model: {} classes | params={} | weights={:.2}MB grads={:.2}MB adam={:.2}MB arena={:.2}MB",
        entries.len(),
        trainer.model.param_count(),
        w_mb,
        g_mb,
        o_mb,
        a_mb
    );
    println!("step   | loss   | acc    | lr       | smp/s  | rss_mb");
    println!("-------+--------+--------+----------+--------+-------");

    for _ in 0..cfg.total_steps {
        let m = trainer.train_step_stream(&streamer, &chars);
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

#[derive(Debug, Deserialize)]
struct BenchItem {
    #[allow(dead_code)]
    id: String,
    category: String,
    image_path: String,
    text: String,
    char_boxes: Vec<[f32; 4]>,
}

/// Crop a single character box using line-relative 26/32 em-box framing into a 32x32 grayscale cell.
fn crop_em_framed(img: &GrayImage, box_xyxy: [f32; 4], em_px: f32) -> [u8; 1024] {
    let [x0, y0, x1, y1] = box_xyxy;
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let em = em_px.max(4.0);
    // 26 pixels of the 32x32 cell correspond to 1.0 em
    let inv_scale = em / 26.0;
    let w = img.width() as i32;
    let h = img.height() as i32;

    let mut cell = [0u8; 1024];
    for r in 0..32 {
        let sy = cy + (r as f32 - 15.5) * inv_scale;
        let y_lo = sy.floor() as i32;
        let fy = sy - y_lo as f32;
        let y_hi = (y_lo + 1).clamp(0, h - 1);
        let y_lo = y_lo.clamp(0, h - 1);

        for c in 0..32 {
            let sx = cx + (c as f32 - 15.5) * inv_scale;
            let x_lo = sx.floor() as i32;
            let fx = sx - x_lo as f32;
            let x_hi = (x_lo + 1).clamp(0, w - 1);
            let x_lo = x_lo.clamp(0, w - 1);

            let p00 = img.get_pixel(x_lo as u32, y_lo as u32)[0] as f32;
            let p10 = img.get_pixel(x_hi as u32, y_lo as u32)[0] as f32;
            let p01 = img.get_pixel(x_lo as u32, y_hi as u32)[0] as f32;
            let p11 = img.get_pixel(x_hi as u32, y_hi as u32)[0] as f32;

            let top = p00 + (p10 - p00) * fx;
            let bot = p01 + (p11 - p01) * fx;
            let val = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            cell[r * 32 + c] = val;
        }
    }
    cell
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut locr_path: Option<PathBuf> = None;
    let mut q8pack_paths: Vec<PathBuf> = Vec::new();
    let mut manifest_path = PathBuf::from("runs/vn_benchmark/manifest.json");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--locr" => locr_path = Some(PathBuf::from(next_arg(args, &mut i, "--locr")?)),
            "--q8pack" => q8pack_paths.push(PathBuf::from(next_arg(args, &mut i, "--q8pack")?)),
            "--manifest" => {
                manifest_path = PathBuf::from(next_arg(args, &mut i, "--manifest")?)
            }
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
    let items: Vec<BenchItem> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let base_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let t0 = Instant::now();
    let mut total_chars = 0usize;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    let mut per_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for item in &items {
        let img_path = base_dir.join(&item.image_path);
        let img = image::open(&img_path)
            .map_err(|e| format!("Failed to open {}: {e}", img_path.display()))?
            .to_luma8();

        // Line-relative em size = median of max(w, h) across char_boxes
        let mut sizes: Vec<f32> = item
            .char_boxes
            .iter()
            .map(|b| (b[2] - b[0]).max(b[3] - b[1]))
            .collect();
        sizes.sort_by(|a, b| a.total_cmp(b));
        let em_px = if sizes.is_empty() {
            26.0
        } else {
            sizes[sizes.len() / 2]
        };

        let gt_chars: Vec<char> = item.text.chars().collect();
        let n = gt_chars.len().min(item.char_boxes.len());
        let entry = per_cat.entry(item.category.clone()).or_insert((0, 0));

        for idx in 0..n {
            let cell = crop_em_framed(&img, item.char_boxes[idx], em_px);
            let preds = rec.predict_topk(&cell, 5);
            let gt = gt_chars[idx].to_string();
            total_chars += 1;
            entry.1 += 1;
            if preds.first().map(|p| p.ch.as_str()) == Some(gt.as_str()) {
                top1_hits += 1;
                entry.0 += 1;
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
    for (cat, (hits, tot)) in &per_cat {
        let pct = if *tot > 0 {
            100.0 * *hits as f64 / *tot as f64
        } else {
            0.0
        };
        println!("  {:<20} {:>6.2}% ({}/{})", cat, pct, hits, tot);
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
