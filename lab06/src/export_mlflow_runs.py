"""Export every MLflow run of the experiment to results/mlflow_runs.csv (evidence of the tracked runs)."""
from pipeline import load_config, mlflow_experiment
from studies_common import CONFIG, RESULTS

cfg = load_config(CONFIG)
mlflow, _ = mlflow_experiment(cfg)
df = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]], output_format="pandas")
keep = [c for c in df.columns if c in ("run_id", "status", "start_time", "end_time") or c.startswith(("tags.study", "tags.mlflow.runName", "tags.resumed"))
        or c.startswith("metrics.test_") or c in ("metrics.final_val_acc", "metrics.peak_rss_mb", "metrics.median_throughput")
        or c.startswith("params.")]
df[keep].sort_values("start_time").to_csv(RESULTS / "mlflow_runs.csv", index=False)
print(f"{len(df)} runs exported to {RESULTS / 'mlflow_runs.csv'}")
