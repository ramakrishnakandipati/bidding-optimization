"""End-to-end flow traces: 4 flows x 2 real holdout examples, with per-stage, per-flow and overall metrics.

Stages: 1 Ingest & features -> 2 Model scoring -> 3 VBB valuation -> 4 Guardrails -> 5 OCI payloads
        -> 6 Post-conversion event (retraction / restatement / realised outcome) -> overall
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..valuation.oci_formatter import _HEX64

FLOWS = [
    ("A", "Kept, high-value booking",
     "A healthy conversion is scored, uploaded at its margin-based value and is never cancelled; the 90-day repeat is the upside."),
    ("B", "High cancellation risk → RETRACTION",
     "A refundable, long-lead, promo-heavy booking is haircut at upload time; when it later cancels, a RETRACTION removes the value."),
    ("C", "Guest upgrade → RESTATEMENT",
     "After upload the guest/customer upgrades tier; the order is re-scored and a RESTATEMENT raises the uploaded value."),
    ("D", "Guardrails: floor & whale cap",
     "Negative-margin conversions are floored to V_min so tROAS keeps them; whale outliers are capped at V_max to protect pacing."),
]


def _pick(df, mask, sort=None, asc=True, k=0):
    d = df[mask]
    if sort:
        d = d.sort_values(sort, ascending=asc)
    return d.iloc[k] if len(d) > k else None


def select_examples(ho: pd.DataFrame, vmin: float, vmax: float) -> dict[str, list[tuple[str, pd.Series]]]:
    g = ho.gclid != ""
    ok = ho.is_cancelled == 0
    H, R = ho.vertical == "Hospitality", ho.vertical == "High-Ticket Retail"
    return {
        "A": [("A1 · Hospitality, Gold/Platinum loyalty", _pick(ho, H & ok & g & ho.loyalty_tier.isin(["Gold", "Platinum"]) & (ho.v_raw > 300) & (ho.v_raw < 1500), "conversion_timestamp")),
              ("A2 · High-ticket retail, Pro/Flagship", _pick(ho, R & ok & g & ho.room_or_sku_tier.isin(["Suite/Pro", "Penthouse/Flagship"]) & (ho.v_raw > 300) & (ho.v_raw < 1500), "conversion_timestamp"))],
        "B": [("B1 · Hospitality, refundable + long lead", _pick(ho, H & (ho.is_cancelled == 1) & g & (ho.is_refundable == 1) & (ho.p_cancel > 0.5) & (ho.gross_value > 300), "conversion_timestamp")),
              ("B2 · Retail, promo-heavy cancel", _pick(ho, R & (ho.is_cancelled == 1) & g & (ho.p_cancel > 0.35) & (ho.gross_value > 300), "conversion_timestamp"))],
        "C": [("C1 · Hospitality Deluxe → Suite", _pick(ho, H & ok & g & (ho.room_or_sku_tier == "Deluxe/Mid") & (ho.gross_value > 400), "conversion_timestamp")),
              ("C2 · Retail Mid → Pro", _pick(ho, R & ok & g & (ho.room_or_sku_tier == "Deluxe/Mid") & (ho.gross_value > 300), "conversion_timestamp"))],
        "D": [("D1 · Floor: negative-margin retail", _pick(ho, R & g & (ho.v_raw < vmin) & (ho.gross_value > 200), "v_raw")),
              ("D2 · Cap: whale Penthouse", _pick(ho, ok & g & (ho.v_raw > vmax), "v_raw"))],
    }


def _payload_checks(google, meta, v_bid) -> dict:
    c = google["conversions"][0]
    e = meta["data"][0]
    checks = {
        "google required keys": all(k in c for k in ("gclid", "conversionAction", "conversionDateTime", "conversionValue", "currencyCode", "orderId")),
        "google datetime format": bool(re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\+00:00", c["conversionDateTime"])),
        "google value == V_bid": abs(c["conversionValue"] - round(float(v_bid), 2)) < 1e-6,
        "identifier is SHA-256": all(_HEX64.match(u["hashedEmail"]) for u in c.get("userIdentifiers", [])) and bool(c.get("userIdentifiers")),
        "meta Purchase + value": e["event_name"] == "Purchase" and abs(e["custom_data"]["value"] - round(float(v_bid), 2)) < 1e-6,
        "meta predicted_ltv present": "predicted_ltv" in e["custom_data"],
    }
    return {"checks": checks, "passed": int(sum(checks.values())), "total": len(checks)}


def _local_rate(ho, col, p, y, exclude_idx, width=0.05):
    m = (ho[col] - p).abs() <= width
    m &= ho.index != exclude_idx
    if col == "p_repeat":
        m &= ho.is_cancelled == 0
    return float(ho.loc[m, y].mean()) if m.sum() >= 20 else float("nan"), int(m.sum())


def holdout_reference(svc, ho: pd.DataFrame, report: dict) -> dict:
    h = report["holdout"][svc.serving]
    v_act, v_bid, g = ho.realized_total_net_margin, ho.v_bid, ho.gross_value
    sim = report["bidding_simulation"]
    return {
        "model": svc.serving, "n_holdout": len(ho), "auroc_cancel": h["auroc_cancel"], "brier_cancel": h["brier_cancel"],
        "drift_cancel": h["drift_cancel"], "auroc_repeat": h["auroc_repeat"], "brier_repeat": h["brier_repeat"],
        "drift_repeat": h["drift_repeat"], "tweedie_deviance": h["tweedie_deviance_margin"],
        "spearman_vbb": float(spearmanr(v_bid, v_act).statistic), "spearman_gross": float(spearmanr(g, v_act).statistic),
        "mae_vbb": float((v_bid - v_act).abs().mean()), "mae_gross_signal": float((g - v_act).abs().mean()),
        "value_drift": float(ho.v_raw.sum() / v_act.sum()),
        "floored_share": float(ho.floored.mean()), "capped_share": float(ho.capped.mean()),
        "top_decile_lift": h["top_decile_lift"],
        "net_margin_uplift_pct": sim["net_margin_uplift_pct"], "net_profit_uplift_pct": sim["net_profit_uplift_pct"],
        "wasted_share_gross": sim["gross"]["wasted_share"], "wasted_share_vbb": sim["vbb"]["wasted_share"],
        "net_margin_roas_gross": sim["gross"]["net_margin_roas"], "net_margin_roas_vbb": sim["vbb"]["net_margin_roas"],
        "net_troas": report["troas"]["net_troas"], "gross_troas": report["troas"]["gross_troas"],
    }


def _upgrade(row: pd.Series) -> pd.DataFrame:
    """Counterfactual upgrade: next tier up -> higher price, margin and fulfillment cost, plus ancillaries."""
    u = row.copy()
    u["gross_value"] = round(row.gross_value * 1.45 + 60, 2)
    u["tier_margin_rate"] = round(min(0.72, row.tier_margin_rate + 0.06), 4)
    u["variable_fulfillment_cost"] = round(row.variable_fulfillment_cost * 1.15, 2)
    tiers = ["Standard/Base", "Deluxe/Mid", "Suite/Pro", "Penthouse/Flagship"]
    u["room_or_sku_tier"] = tiers[min(3, tiers.index(row.room_or_sku_tier) + 1)]
    return pd.DataFrame([u])


def build_flows(svc, ho: pd.DataFrame, report: dict) -> dict:
    ho = ho.reset_index(drop=True)
    ref = holdout_reference(svc, ho, report)
    pr = svc.params
    ex = select_examples(ho, pr.v_min, svc.engine.v_max)
    out_flows, all_rows = [], []
    for fid, title, story in FLOWS:
        examples = []
        for label, row in ex[fid]:
            if row is None:
                continue
            idx = row.name
            one = ho.loc[[idx], [c for c in ho.columns if c in svc.ft.feature_names or c in (
                "conversion_id", "conversion_timestamp", "gclid", "fbclid", "hashed_email", "gross_value", "tier_margin_rate", "variable_fulfillment_cost")]]
            t0 = time.perf_counter()
            s = svc.score(one).iloc[0]
            lat_ms = (time.perf_counter() - t0) * 1000
            G, C = float(s.gross_value), float(s.variable_fulfillment_cost)
            v_act = float(row.realized_total_net_margin)
            stages = []
            # 1 ingest & features
            imm_pre = G * s.tier_margin_rate - C
            stages.append({"stage": "1 · Ingest & features", "summary": f"{row.vertical} · {row.room_or_sku_tier} · {row.channel} · lead {int(row.lead_time_days)}d · promo {row.promo_discount_pct:.0%}",
                           "metrics": {"gross_value $": round(G, 2), "margin rate": round(float(s.tier_margin_rate), 3), "variable cost $": round(C, 2),
                                       "immediate margin before risk $": round(imm_pre, 2), "margin / gross": round(imm_pre / G, 3),
                                       "lead time (d)": int(row.lead_time_days), "refundable": int(row.is_refundable), "promo %": round(row.promo_discount_pct * 100, 1)}})
            # 2 model scoring
            lc, nc = _local_rate(ho, "p_cancel", s.p_cancel, "is_cancelled", idx)
            lr, nr = _local_rate(ho, "p_repeat", s.p_repeat, "has_repeat_90d", idx)
            stages.append({"stage": "2 · Model scoring (GPU)" if svc.device.type == "cuda" else "2 · Model scoring",
                           "summary": f"{svc.serving} hurdle: P(cancel), P(repeat | stay), E[repeat margin]",
                           "metrics": {"P(cancel)": round(float(s.p_cancel), 4), "holdout observed cancel rate @ this P": round(lc, 4),
                                       "P(repeat | stay)": round(float(s.p_repeat), 4), "holdout observed repeat rate @ this P": round(lr, 4),
                                       "E[repeat margin] $": round(float(s.e_margin), 2),
                                       "head AUROC cancel / repeat": f"{ref['auroc_cancel']:.3f} / {ref['auroc_repeat']:.3f}",
                                       "head Brier cancel / repeat": f"{ref['brier_cancel']:.3f} / {ref['brier_repeat']:.3f}",
                                       "calibration drift cancel / repeat": f"{ref['drift_cancel']:.3f} / {ref['drift_repeat']:.3f}",
                                       "inference latency ms": round(lat_ms, 1)}})
            # 3 valuation
            pct = float((ho.v_raw < s.v_raw).mean())
            stages.append({"stage": "3 · VBB valuation", "summary": "V_raw = (G·M − C)(1−Pc) + (1−Pc)·Pr·E[M]·γ",
                           "metrics": {"immediate net margin $": round(float(s.immediate_net_margin), 2), "cancel haircut $": round(float(s.cancel_haircut), 2),
                                       "pLTV uplift (γ=%.2f) $" % pr.gamma: round(float(s.predicted_pltv_net), 2), "V_raw $": round(float(s.v_raw), 2),
                                       "V_raw percentile in holdout": f"{pct*100:.1f}%", "holdout Spearman(V̂, V_actual)": round(ref["spearman_vbb"], 3),
                                       "holdout top-decile lift": round(ref["top_decile_lift"], 2), "holdout value drift ΣV̂/ΣV": round(ref["value_drift"], 3)}})
            # 4 guardrails
            reason = "floor" if s.floored else ("cap" if s.capped else "none")
            stages.append({"stage": "4 · Guardrails", "summary": f"clamp to [${pr.v_min:.2f}, ${svc.engine.v_max:,.0f}] · reason: {reason}",
                           "metrics": {"V_raw $": round(float(s.v_raw), 2), "V_bid $": round(float(s.v_bid), 2), "clamped": bool(s.clamped), "clamp reason": reason,
                                       "clamp adjustment $": round(float(s.v_bid - s.v_raw), 2), "holdout floored share": f"{ref['floored_share']*100:.1f}%",
                                       "holdout capped share": f"{ref['capped_share']*100:.2f}%"}})
            # 5 OCI payloads
            gj = svc.oci.google_upload_request([svc.oci.google_click_conversion(gclid=s.gclid, order_id=s.conversion_id, conversion_time=s.conversion_timestamp,
                                                                              value=s.v_bid, hashed_email=s.hashed_email)])
            mj = svc.oci.meta_request([svc.oci.meta_event(event_id=s.conversion_id, event_time=s.conversion_timestamp, value=s.v_bid,
                                                        predicted_ltv=s.predicted_pltv_net, hashed_email=s.hashed_email, fbclid=(s.fbclid or None))])
            pc = _payload_checks(gj, mj, s.v_bid)
            stages.append({"stage": "5 · OCI payloads", "summary": "Google UploadClickConversions + Meta CAPI Purchase",
                           "metrics": {"schema checks passed": f"{pc['passed']}/{pc['total']}", **{k: ("✓" if v else "✗") for k, v in pc["checks"].items()}},
                           "payload": {"google": gj, "meta": mj}})
            # 6 post-conversion event
            post, restated = {}, None
            if fid == "B" or (row.is_cancelled == 1 and fid in ("A", "D")):
                adj = svc.oci.google_adjustment(order_id=s.conversion_id, adjustment_type="RETRACTION",
                                                adjustment_time=pd.Timestamp(s.conversion_timestamp) + pd.Timedelta(days=int(min(row.lead_time_days, 14)) + 3),
                                                gclid=s.gclid, conversion_time=s.conversion_timestamp)
                post = {"event": "Cancellation → RETRACTION", "value removed (V_bid) $": round(float(s.v_bid), 2),
                        "value a gross-bidding system would retract $": round(G, 2),
                        "over-credit avoided vs gross $": round(G - float(s.v_bid), 2),
                        "residual value after retraction $": 0.0}
                payload = svc.oci.google_adjustment_request([adj])
            elif fid == "C":
                up = _upgrade(row)
                su = svc.score(up[one.columns]).iloc[0]
                restated = float(su.v_bid)
                adj = svc.oci.google_adjustment(order_id=s.conversion_id, adjustment_type="RESTATEMENT",
                                                adjustment_time=pd.Timestamp(s.conversion_timestamp) + pd.Timedelta(days=3), gclid=s.gclid,
                                                conversion_time=s.conversion_timestamp, restatement_value=restated)
                post = {"event": f"Upgrade {row.room_or_sku_tier} → {up.iloc[0].room_or_sku_tier} → RESTATEMENT",
                        "upgraded gross $": round(float(su.gross_value), 2), "upgraded P(cancel)": round(float(su.p_cancel), 4),
                        "original V_bid $": round(float(s.v_bid), 2), "restated V_bid $": round(restated, 2),
                        "Δ value $": round(restated - float(s.v_bid), 2), "Δ value %": f"{(restated / max(float(s.v_bid), 1e-9) - 1) * 100:+.1f}%"}
                payload = svc.oci.google_adjustment_request([adj])
            else:
                post = {"event": "No adjustment (booking kept)", "realised repeat margin 90d $": round(float(row.realized_repeat_margin_90d), 2),
                        "repeat happened": bool(row.has_repeat_90d), "pLTV predicted $": round(float(s.predicted_pltv_net), 2)}
                payload = None
            stages.append({"stage": "6 · Post-conversion event", "summary": post["event"], "metrics": {k: v for k, v in post.items() if k != "event"}, "payload": payload})
            # overall for this example
            err_vbb, err_gross = abs(float(s.v_bid) - v_act), abs(G - v_act)
            overall = {"V_bid $": round(float(s.v_bid), 2), "V_actual $": round(v_act, 2), "gross signal $": round(G, 2),
                       "|V_bid − V_actual| $": round(err_vbb, 2), "|gross − V_actual| $": round(err_gross, 2),
                       "error reduction vs gross": f"{(1 - err_vbb / max(err_gross, 1e-9)) * 100:.1f}%", "V_bid / V_actual": round(float(s.v_bid) / v_act, 3) if v_act > 0 else "n/a (V_actual = 0)",
                       "stage checks passed": f"{pc['passed']}/{pc['total']} payload · {'clamped' if s.clamped else 'unclamped'}", "end-to-end ms": round(lat_ms, 1)}
            examples.append({"label": label, "conversion_id": s.conversion_id, "stages": stages, "overall": overall})
            all_rows.append({"flow": fid, "label": label, "v_bid": float(s.v_bid), "v_actual": v_act, "gross": G, "err_vbb": err_vbb, "err_gross": err_gross,
                             "payload_pass": pc["passed"], "payload_total": pc["total"], "p_cancel": float(s.p_cancel), "cancelled": int(row.is_cancelled)})
        rows = [r for r in all_rows if r["flow"] == fid]
        fo = {"examples": len(rows), "Σ V_bid $": round(sum(r["v_bid"] for r in rows), 2), "Σ V_actual $": round(sum(r["v_actual"] for r in rows), 2),
              "MAE VBB $": round(float(np.mean([r["err_vbb"] for r in rows])), 2) if rows else None,
              "MAE gross signal $": round(float(np.mean([r["err_gross"] for r in rows])), 2) if rows else None,
              "payload checks": f"{sum(r['payload_pass'] for r in rows)}/{sum(r['payload_total'] for r in rows)}"}
        out_flows.append({"id": fid, "title": title, "story": story, "examples": examples, "overall": fo})
    df = pd.DataFrame(all_rows)
    overall = {"examples": len(df), "MAE VBB $": round(float(df.err_vbb.mean()), 2), "MAE gross signal $": round(float(df.err_gross.mean()), 2),
               "error reduction vs gross": f"{(1 - df.err_vbb.mean() / df.err_gross.mean()) * 100:.1f}%",
               "payload schema checks": f"{int(df.payload_pass.sum())}/{int(df.payload_total.sum())}",
               "mean P(cancel) of examples": round(float(df.p_cancel.mean()), 3), "actual cancel share of examples": round(float(df.cancelled.mean()), 3)}
    return {"flows": out_flows, "overall_examples": overall, "holdout": ref}
