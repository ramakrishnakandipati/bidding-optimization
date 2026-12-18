# VBB evaluation report (time-ordered holdout)

Serving model: **xgboost** (chosen on validation MAE of expected margin)

## Model comparison

| metric | pytorch | xgboost |
|---|---|---|
| auroc_cancel | 0.7368 | 0.7378 |
| brier_cancel | 0.1604 | 0.1605 |
| drift_cancel | 0.9826 | 1.0006 |
| auroc_repeat | 0.7213 | 0.7194 |
| brier_repeat | 0.1306 | 0.1308 |
| drift_repeat | 0.9952 | 0.9743 |
| tweedie_deviance_margin | 7.2796 | 7.1785 |
| margin_drift | 0.9907 | 0.9633 |
| spearman | 0.6919 | 0.6916 |
| top_decile_lift | 5.6417 | 5.6432 |
| bottom_decile_lift | -0.0196 | -0.0195 |
| mae | 125.8716 | 125.6794 |
| calibration_drift | 0.9754 | 0.9443 |
| calibration_drift_raw | 0.9921 | 0.9593 |
| train_seconds | 12.2300 | 1.5000 |

## Gross-revenue bidding vs VBB (fixed-budget simulation)

| metric | gross | VBB |
|---|---|---|
| n_acquired | 5,518.000 | 3,445.000 |
| spend | 193,935.675 | 193,839.028 |
| net_margin | 2,154,446.660 | 2,631,590.360 |
| net_profit | 1,960,510.985 | 2,437,751.332 |
| gross_roas | 31.083 | 28.054 |
| net_margin_roas | 11.109 | 13.576 |
| wasted_share | 0.304 | 0.215 |
| cancel_rate | 0.272 | 0.209 |

Net margin uplift: **22.1%**; net-profit uplift: **24.3%**

tROAS translation: gross 4.0 -> net **1.199** (ratio 0.2997)

## Benchmark

```json
{
  "device": "cuda:0",
  "gpu": {
    "device": "cuda:0",
    "name": "NVIDIA GeForce RTX 3090",
    "allocated_mib": 2.8,
    "reserved_mib": 106.0,
    "total_mib": 24575.5
  },
  "torch_train_seconds": 12.23,
  "xgb_train_seconds": 1.5,
  "torch_epochs_run": 18,
  "torch_cpu_seconds_per_epoch": 2.833710034688314,
  "torch_gpu_seconds_per_epoch": 0.679202119509379,
  "torch_speedup": 4.172116006845269,
  "xgb_cpu_seconds": 1.8863399028778076,
  "xgb_speedup": 1.257238604279251,
  "pytorch_infer_rows_per_sec": 219362.8895644911,
  "xgboost_infer_rows_per_sec": 264497.6988980692
}
```