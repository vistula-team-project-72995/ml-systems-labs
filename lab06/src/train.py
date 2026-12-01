"""YAML-driven training pipeline (Lab 6, task 1).

    python src/train.py --config configs/base.yaml [--set optimizer.lr=0.1 ...] [--out result.json]

One YAML config object controls seed, data, model, optimiser, scheduler, accumulation, checkpointing and
MLflow logging. Every run logs params, per-epoch metrics and artifacts to a local MLflow store.
Checkpoints hold model, optimiser, scheduler, history and all RNG states, so `checkpoint.resume_from=<file>`
continues an interrupted run exactly (task 7).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml

from pipeline import (build_datasets, build_loaders, build_model, build_optimizer, build_scheduler, evaluate,
                      flatten, load_checkpoint, load_config, mlflow_experiment, peak_rss_mb, resolve,
                      save_checkpoint, set_seed, train_one_epoch)


def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train"); ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train"); ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set(title="Accuracy", xlabel="epoch"); ax[1].legend()
    ax[2].plot(ep, [h["lr"] for h in history], marker="o"); ax[2].set(title="Learning rate", xlabel="epoch")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run(cfg, out_path=None):
    set_seed(cfg["seed"])
    device = torch.device(cfg.get("device", "cpu"))
    train_ds, val_ds, test_ds = build_datasets(cfg)
    train_loader, val_loader, test_loader, gen = build_loaders(cfg, train_ds, val_ds, test_ds)
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = build_optimizer(cfg, model.parameters())
    sched = build_scheduler(cfg, opt)
    epochs, accum = cfg["train"]["epochs"], cfg["train"]["accumulation_steps"]
    stop_after = cfg["train"].get("stop_after_epoch")

    ck_dir = resolve(cfg["checkpoint"]["dir"])
    ck_dir.mkdir(parents=True, exist_ok=True)
    history, start_epoch, run_id = [], 0, None
    resume = cfg["checkpoint"].get("resume_from")
    if resume:
        ck = load_checkpoint(resolve(resume), model, opt, sched, gen)
        history, start_epoch, run_id = ck["history"], ck["epoch"], ck["mlflow_run_id"]
        print(f"[resume] continuing from epoch {start_epoch} of {epochs} (checkpoint {resume})")

    mlflow, exp_id = mlflow_experiment(cfg)
    m = cfg["mlflow"]
    if run_id:  # same MLflow run continues -> its curves continue instead of starting a second run
        mlflow.start_run(run_id=run_id)
    else:
        mlflow.start_run(experiment_id=exp_id, run_name=m["run_name"], tags={"study": str(m["study"])})
        params = {k: str(v) for k, v in flatten(cfg).items() if not k.startswith(("mlflow.", "checkpoint."))}
        params.update(model_parameters=sum(p.numel() for p in model.parameters()), torch_version=torch.__version__,
                      effective_batch=cfg["data"]["batch_size"] * accum)
        mlflow.log_params(params)
    run_id = mlflow.active_run().info.run_id
    if resume:
        mlflow.set_tag("resumed_from_epoch", str(start_epoch))

    interrupted = False
    for epoch in range(start_epoch, epochs):
        lr = opt.param_groups[0]["lr"]
        stats = train_one_epoch(model, train_loader, opt, criterion, device, accum)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        if sched is not None:
            sched.step(val_loss) if cfg["scheduler"]["name"] == "plateau" else sched.step()
        rec = dict(epoch=epoch + 1, lr=lr, val_loss=val_loss, val_acc=val_acc, **stats)
        history.append(rec)
        mlflow.log_metrics({k: float(v) for k, v in rec.items() if k != "epoch"}, step=epoch + 1)
        save_checkpoint(ck_dir / "last.pt", model, opt, sched, epoch + 1, history, gen, run_id)
        print(f"epoch {epoch + 1:>2}/{epochs} lr {lr:.5f} | train loss {stats['train_loss']:.4f} acc {stats['train_acc']:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f} | {stats['epoch_time_s']:.1f}s ({stats['throughput']:.0f} samples/s)", flush=True)
        if stop_after and epoch + 1 == stop_after and epoch + 1 < epochs:
            print(f"[interrupt] simulated interruption after epoch {epoch + 1}; checkpoint saved to {ck_dir / 'last.pt'}")
            interrupted = True
            break

    result = dict(config=cfg, history=history, interrupted=interrupted, mlflow_run_id=run_id,
                  checkpoint=str(ck_dir / "last.pt"), peak_rss_mb=peak_rss_mb())
    if not interrupted:
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        timed = [h for h in history if h["epoch"] > start_epoch]
        result.update(test_loss=test_loss, test_acc=test_acc,
                      median_throughput=statistics.median(h["throughput"] for h in timed),
                      median_epoch_time_s=statistics.median(h["epoch_time_s"] for h in timed))
        mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc, "peak_rss_mb": result["peak_rss_mb"],
                            "median_throughput": result["median_throughput"],
                            "final_val_acc": history[-1]["val_acc"]})
        print(f"[done] test accuracy {test_acc:.4f} | peak RSS {result['peak_rss_mb']:.0f} MB | "
              f"median throughput {result['median_throughput']:.0f} samples/s")
    # artifacts: effective config, history, curves (+ final checkpoint)
    (ck_dir / "effective_config.yaml").write_text(yaml.safe_dump(cfg))
    (ck_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, ck_dir / "curves.png")
    for f in ("effective_config.yaml", "history.json", "curves.png"):
        mlflow.log_artifact(str(ck_dir / f), artifact_path="run")
    if m.get("log_checkpoint"):
        mlflow.log_artifact(str(ck_dir / "last.pt"), artifact_path="checkpoint")
    mlflow.end_run(status="KILLED" if interrupted else "FINISHED")

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "base.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides such as data.batch_size=64")
    ap.add_argument("--out", default=None, help="write the run summary as JSON")
    args = ap.parse_args()
    run(load_config(args.config, args.set), args.out)


if __name__ == "__main__":
    main()
