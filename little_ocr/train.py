"""Train one arm. Arm A is fp32. Arm B quantises attention and FFN matrices.

Both arms share the recipe, the seed, the init draw, and the data order.
Only ``Config.ternary`` differs.
"""
import argparse
import json
import math
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .classes import CLASSES_SHA256
from .config import ROOT
from .load import N_CLASSES, load_real, load_synthetic, pick_classes
from .model import Config, Recogniser, count_params, normalise, quantised_params

RUNS = ROOT / "runs"


def lr_at(step, total, peak, warmup, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def epoch_order(n, seed, epoch):
    """The batch order depends on the seed and the epoch only, never on the arm."""
    return np.random.RandomState(seed * 1000003 + epoch).permutation(n)


@torch.no_grad()
def predict(model, x_u8, bs=512):
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        xb = normalise(torch.from_numpy(x_u8[i:i + bs]))
        out.append(model(xb).argmax(-1))
    model.train()
    return torch.cat(out).numpy()


def top1(model, x, y, mask=None):
    if mask is not None:
        x, y = x[mask], y[mask]
    if len(y) == 0:
        return float("nan")
    return float((predict(model, x) == y).mean())


def build(arm, classes, seed):
    torch.manual_seed(seed)
    return Recogniser(Config(classes=classes, ternary=(arm == "B")))


def bench(args):
    """Steady-state samples per second on random cells with the full head."""
    model = build(args.arm, N_CLASSES, args.seed)
    opt = torch.optim.AdamW(model.param_groups(args.wd), lr=args.lr, betas=(0.9, 0.95))
    rng = np.random.RandomState(0)
    x = rng.randint(0, 256, (args.batch, 32, 32), dtype=np.uint8)
    y = torch.from_numpy(rng.randint(0, N_CLASSES, args.batch))
    xb = normalise(torch.from_numpy(x))
    times = []
    for _ in range(args.bench + 3):
        t0 = time.perf_counter()
        loss = F.cross_entropy(model(xb), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t0)
    med = float(np.median(times[3:]))
    print(f"bench arm {args.arm} threads {torch.get_num_threads()} batch {args.batch} "
          f"median step {med * 1000:.0f} ms  {args.batch / med:.1f} samples/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--classes", type=int, default=N_CLASSES)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--floor-frac", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="stage1")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0,
                    help="time N steps on random data with the full head, then exit")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.bench:
        return bench(args)

    subset = pick_classes(args.classes)
    n_cls = len(subset)
    xt, yt, _, _, _ = load_synthetic("train", subset)
    xh, yh, invh, _, _ = load_synthetic("heldout", subset)
    xr, yr, _ = load_real(subset)
    xd, yd, _ = load_real(subset, dedup=True)

    model = build(args.arm, n_cls, args.seed)
    total_p, quant_p = count_params(model), quantised_params(model)
    if args.arm == "A":
        quant_p = 0
    opt = torch.optim.AdamW(model.param_groups(args.wd), lr=args.lr, betas=(0.9, 0.95))

    steps_per_epoch = len(yt) // args.batch
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(args.warmup_frac * total))
    floor = args.lr * args.floor_frac
    print(f"arm {args.arm} classes {n_cls} train {len(yt)} heldout {len(yh)} "
          f"real {len(yr)}/{len(yd)} params {total_p:,} quantised {quant_p:,} "
          f"threads {torch.get_num_threads()} steps {total}", flush=True)

    out = RUNS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"arm{args.arm}.pt"
    log = {"args": vars(args), "params": total_p, "quantised": quant_p,
           "threads": torch.get_num_threads(), "epochs": []}
    step = 0
    start_epoch = 0
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["opt"])
        log = state["log"]
        start_epoch = len(log["epochs"])
        step = start_epoch * steps_per_epoch
        print(f"resumed after epoch {start_epoch}", flush=True)

    def save(final):
        log["finished"] = final
        torch.save({"cfg": model.cfg.dict(), "state_dict": model.state_dict(),
                    "opt": opt.state_dict(), "class_subset": subset.tolist(),
                    "classes_sha256": CLASSES_SHA256, "log": log}, ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)
        (out / f"arm{args.arm}.json").write_text(json.dumps(log, indent=1))

    for epoch in range(start_epoch, args.epochs):
        order = epoch_order(len(yt), args.seed, epoch)
        order_crc = zlib.crc32(order[: steps_per_epoch * args.batch].tobytes())
        losses = []
        step_times = []
        t_epoch = time.perf_counter()
        for b in range(steps_per_epoch):
            idx = order[b * args.batch:(b + 1) * args.batch]
            xb = normalise(torch.from_numpy(xt[idx]))
            yb = torch.from_numpy(yt[idx])
            lr = lr_at(step, total, args.lr, warmup, floor)
            for g in opt.param_groups:
                g["lr"] = lr
            t0 = time.perf_counter()
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
            opt.step()
            step_times.append(time.perf_counter() - t0)
            losses.append(loss.item())
            step += 1
            if step % args.log_every == 0:
                print(f"  step {step}/{total} loss {np.mean(losses[-args.log_every:]):.4f} "
                      f"lr {lr:.2e} gnorm {gn:.2f}", flush=True)
        wall = time.perf_counter() - t_epoch
        skip = 3 if len(step_times) > 3 else 0
        ev = {"epoch": epoch + 1, "steps": step, "order_crc32": order_crc,
              "first10_loss": float(np.mean(losses[:10])),
              "train_loss": float(np.mean(losses)),
              "train_loss_last100": float(np.mean(losses[-100:])),
              "heldout_top1": top1(model, xh, yh),
              "heldout_top1_inv": top1(model, xh, yh, invh == 1),
              "heldout_top1_upright": top1(model, xh, yh, invh == 0),
              "real_top1": top1(model, xr, yr),
              "real_dedup_top1": top1(model, xd, yd),
              "epoch_wall_s": wall,
              "samples_per_s_epoch": steps_per_epoch * args.batch / wall,
              "samples_per_s_median_step": args.batch / float(np.median(step_times[skip:]))}
        log["epochs"].append(ev)
        save(final=(epoch + 1 == args.epochs))
        print("  " + json.dumps(ev), flush=True)

    last = log["epochs"][-1]
    print(f"arm {args.arm} done: first10 loss {log['epochs'][0]['first10_loss']:.4f} "
          f"last100 loss {last['train_loss_last100']:.4f} heldout top1 "
          f"{last['heldout_top1']:.4f} {last['samples_per_s_median_step']:.1f} samples/s "
          f"(median step, {torch.get_num_threads()} threads)", flush=True)


if __name__ == "__main__":
    main()
