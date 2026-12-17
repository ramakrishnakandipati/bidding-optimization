"""Collect the numbers the deck needs from output/ into presentation/assets/deck_data.json."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "output"
rj = lambda p: json.loads((O / p).read_text())
sk = pd.read_parquet(O / "features" / "sku_features.parquet")
arch = (sk.groupby("archetype").agg(n=("sku_id", "count"), price=("retail_price", "mean"), gross=("gross_margin_pct", "mean"),
        net=("net_margin_pct", "mean"), ret=("base_return_rate", "mean"), halo=("halo_profit", "mean")).round(4).reset_index().to_dict("records"))
cat = (sk.groupby("category").agg(n=("sku_id", "count"), price=("retail_price", "mean"), net=("net_margin_pct", "mean"), ret=("base_return_rate", "mean"))
       .round(4).reset_index().to_dict("records"))
imp = pd.read_csv(O / "features" / "xgb_feature_importance.csv")
top = {t: imp[imp.task == t].nlargest(8, "importance")[["feature", "importance"]].round(4).to_dict("records") for t in imp.task.unique()}
sim = pd.read_csv(O / "metrics" / "auction_simulation.csv")
by = (sim.groupby(["policy", "archetype"]).agg(wins=("win", "sum"), spend=("spend", "sum"), net=("net_profit", "sum"), margin=("contribution_margin", "sum"))
      .round(2).reset_index().to_dict("records"))
hist = rj("metrics/esmm_training_history.json")
out = {"archetypes": arch, "categories": cat, "xgb_top": top, "sim_by_archetype": by,
       "esmm_epochs": len(hist["train_total"]), "esmm_train_seconds": hist["train_seconds"],
       "esmm_val_loss": hist["val_total"], "esmm_train_loss": hist["train_total"],
       "traps": int(sk.is_revenue_trap.sum()), "rescued": int(((sk.net_sku_margin < 0) & (sk.expected_basket_margin > 0)).sum()),
       "fail_floor": float((sk.net_margin_pct < 0.03).mean()), "trap_price_max": float(sk[sk.archetype == "revenue_trap"].retail_price.max())}
(ROOT / "presentation" / "assets" / "deck_data.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["sim_by_archetype"][:4]), out["traps"], out["rescued"])
