"""Google Ads OCI / ConversionAdjustment and Meta CAPI payload builders."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

import pandas as pd


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    """Google rule: trim + lowercase; gmail/googlemail drop dots and +suffix in the local part."""
    e = email.strip().lower()
    if "@" in e:
        local, domain = e.split("@", 1)
        if domain in ("gmail.com", "googlemail.com"):
            local = local.split("+")[0].replace(".", "")
            domain = "gmail.com"
        e = f"{local}@{domain}"
    return e


def hash_email(email: str) -> str:
    return sha256_hex(normalize_email(email))


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _ts(ts, fmt):
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime(fmt)


def _epoch(ts) -> int:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.timestamp())


class OCIFormatter:
    def __init__(self, cfg: dict):
        self.g = cfg["oci"]["google"]
        self.m = cfg["oci"]["meta"]
        self.currency = self.g["currency_code"]

    # ---- Google Ads: UploadClickConversions
    def google_click_conversion(self, *, gclid: str, order_id: str, conversion_time, value: float,
                                hashed_email: str | None = None, email: str | None = None) -> dict:
        c = {"gclid": gclid, "conversionAction": self.g["conversion_action"],
             "conversionDateTime": _ts(conversion_time, self.g["datetime_format"]),
             "conversionValue": round(float(value), 2), "currencyCode": self.currency, "orderId": order_id}
        h = hashed_email or (hash_email(email) if email else None)
        if h:
            assert _HEX64.match(h), "hashed_email must be a lowercase SHA-256 hex digest"
            c["userIdentifiers"] = [{"hashedEmail": h}]
        return c

    def google_upload_request(self, conversions: list[dict]) -> dict:
        return {"customerId": self.g["customer_id"], "conversions": conversions,
                "partialFailure": True, "validateOnly": False}

    # ---- Google Ads: UploadConversionAdjustments
    def google_adjustment(self, *, order_id: str, adjustment_type: str, adjustment_time,
                          gclid: str | None = None, conversion_time=None, restatement_value: float | None = None) -> dict:
        t = adjustment_type.upper()
        if t not in ("RETRACTION", "RESTATEMENT"):
            raise ValueError("adjustment_type must be RETRACTION or RESTATEMENT")
        a = {"conversionAction": self.g["conversion_action"], "adjustmentType": t,
             "adjustmentDateTime": _ts(adjustment_time, self.g["datetime_format"]), "orderId": order_id}
        if gclid and conversion_time is not None:
            a["gclidDateTimePair"] = {"gclid": gclid, "conversionDateTime": _ts(conversion_time, self.g["datetime_format"])}
        if t == "RESTATEMENT":
            if restatement_value is None:
                raise ValueError("restatement_value is required for RESTATEMENT")
            a["restatementValue"] = {"adjustedValue": round(float(restatement_value), 2), "currencyCode": self.currency}
        return a

    def google_adjustment_request(self, adjustments: list[dict]) -> dict:
        return {"customerId": self.g["customer_id"], "conversionAdjustments": adjustments, "partialFailure": True}

    # ---- Meta CAPI
    def meta_event(self, *, event_id: str, event_time, value: float, predicted_ltv: float,
                   hashed_email: str | None = None, email: str | None = None, fbclid: str | None = None,
                   fbp: str | None = None, source_url: str = "https://www.example.com/checkout") -> dict:
        ud: dict = {}
        h = hashed_email or (hash_email(email) if email else None)
        if h:
            ud["em"] = [h]
        t = _epoch(event_time)
        if fbclid:
            ud["fbc"] = f"fb.1.{t * 1000}.{fbclid}"
        if fbp:
            ud["fbp"] = fbp
        return {"event_name": self.m["event_name"], "event_time": t, "event_id": event_id,
                "action_source": self.m["action_source"], "event_source_url": source_url, "user_data": ud,
                "custom_data": {"value": round(float(value), 2), "currency": self.currency,
                                "predicted_ltv": round(float(predicted_ltv), 2), "order_id": event_id}}

    def meta_request(self, events: list[dict]) -> dict:
        return {"data": events, "pixel_id": self.m["pixel_id"]}

    # ---- batch helper over a scored dataframe
    def from_scored_frame(self, df: pd.DataFrame, n: int = 5) -> dict:
        s = df.head(n)
        g, m, a = [], [], []
        for r in s.itertuples():
            if getattr(r, "gclid", ""):
                g.append(self.google_click_conversion(gclid=r.gclid, order_id=r.conversion_id,
                                                      conversion_time=r.conversion_timestamp, value=r.v_bid,
                                                      hashed_email=r.hashed_email))
            m.append(self.meta_event(event_id=r.conversion_id, event_time=r.conversion_timestamp, value=r.v_bid,
                                     predicted_ltv=r.predicted_pltv_net, hashed_email=r.hashed_email,
                                     fbclid=getattr(r, "fbclid", "") or None))
        return {"google_upload_click_conversions": self.google_upload_request(g),
                "meta_capi": self.meta_request(m)}
