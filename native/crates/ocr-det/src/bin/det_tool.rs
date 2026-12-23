use std::env;
use std::path::PathBuf;

use ocr_det::e2e_bench::run_e2e_benchmark;
use ocr_det::train::{train_det_v4, DetTrainConfig};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: det-tool <bench|train> [options]");
        std::process::exit(1);
    }
    match args[0].as_str() {
        "train" => {
            let mut warm_start = PathBuf::from("runs/det_nano_q8_v3/det_q8.ldet");
            let mut fonts_dir = PathBuf::from("data/fonts");
            let mut bg_dir = PathBuf::from("runs/steam_vn_corpus/backgrounds");
            let mut out_ldet = PathBuf::from("runs/det_nano_q8_v4/det_q8.ldet");
            let mut cfg = DetTrainConfig::default();

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--warm-start" => {
                        i += 1;
                        warm_start = PathBuf::from(&args[i]);
                    }
                    "--fonts" => {
                        i += 1;
                        fonts_dir = PathBuf::from(&args[i]);
                    }
                    "--bgs" => {
                        i += 1;
                        bg_dir = PathBuf::from(&args[i]);
                    }
                    "--out" => {
                        i += 1;
                        out_ldet = PathBuf::from(&args[i]);
                    }
                    "--steps" => {
                        i += 1;
                        cfg.steps = args[i].parse().expect("invalid --steps");
                    }
                    "--batch-size" => {
                        i += 1;
                        cfg.batch_size = args[i].parse().expect("invalid --batch-size");
                    }
                    "--lr" => {
                        i += 1;
                        cfg.lr = args[i].parse().expect("invalid --lr");
                    }
                    "--seed" => {
                        i += 1;
                        cfg.seed = args[i].parse().expect("invalid --seed");
                    }
                    other => {
                        eprintln!("Unknown train arg: {other}");
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            if let Err(e) = train_det_v4(&warm_start, &fonts_dir, &bg_dir, &out_ldet, &cfg) {
                eprintln!("Train error: {e}");
                std::process::exit(1);
            }
        }
        "bench" => {
            let mut det_path = PathBuf::from("runs/det_nano_q8_v3/det_q8.ldet");
            let mut locr_path = PathBuf::from("runs/v5_vk_r1/model.locr");
            let mut q8pack_path = PathBuf::from("runs/v5_vk_r1/pack.q8pack");
            let mut manifest_path = PathBuf::from("runs/vn_benchmark/manifest.json");
            let mut label = "det".to_string();
            let mut limit: Option<usize> = None;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--det" => {
                        i += 1;
                        det_path = PathBuf::from(&args[i]);
                    }
                    "--locr" => {
                        i += 1;
                        locr_path = PathBuf::from(&args[i]);
                    }
                    "--q8pack" => {
                        i += 1;
                        q8pack_path = PathBuf::from(&args[i]);
                    }
                    "--manifest" => {
                        i += 1;
                        manifest_path = PathBuf::from(&args[i]);
                    }
                    "--label" => {
                        i += 1;
                        label = args[i].clone();
                    }
                    "--limit" => {
                        i += 1;
                        limit = Some(args[i].parse().expect("invalid --limit"));
                    }
                    other => {
                        eprintln!("Unknown bench arg: {other}");
                        std::process::exit(1);
                    }
                }
                i += 1;
            }

            match run_e2e_benchmark(&det_path, &locr_path, &q8pack_path, &manifest_path, limit) {
                Ok(rep) => rep.print_summary(&label),
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(1);
        }
    }
}
