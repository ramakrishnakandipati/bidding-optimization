"""One-click demo scenarios (typical profiles of each behavioural quadrant)."""
PRESETS = {
    "High-Intent Cart Abandoner (Sure Thing)": {
        "days_since_last_visit": 1.3, "cart_abandonment_value": 104.0, "prior_orders_90d": 4, "loyalty_tier": 2,
        "is_branded_search_user": 1, "organic_pageviews_7d": 14, "ad_impressions_7d": 2, "ad_clicks_30d": 1,
        "hours_since_last_ad": 20.0, "device_type": 0, "publisher_quality_score": 0.63, "hour_of_day": 11,
        "geo_tier": 2, "market_clearing_cpm": 7.3, "predicted_margin_rate": 0.38},
    "Lapsed Window Shopper (Persuadable)": {
        "days_since_last_visit": 13.0, "cart_abandonment_value": 11.0, "prior_orders_90d": 1, "loyalty_tier": 1,
        "is_branded_search_user": 0, "organic_pageviews_7d": 6, "ad_impressions_7d": 2, "ad_clicks_30d": 0,
        "hours_since_last_ad": 34.0, "device_type": 0, "publisher_quality_score": 0.63, "hour_of_day": 11,
        "geo_tier": 2, "market_clearing_cpm": 5.1, "predicted_margin_rate": 0.37},
    "Over-Exposed Fatigued User (Sleeping Dog)": {
        "days_since_last_visit": 8.5, "cart_abandonment_value": 0.0, "prior_orders_90d": 1, "loyalty_tier": 1,
        "is_branded_search_user": 0, "organic_pageviews_7d": 5, "ad_impressions_7d": 10, "ad_clicks_30d": 0,
        "hours_since_last_ad": 3.1, "device_type": 0, "publisher_quality_score": 0.6, "hour_of_day": 14,
        "geo_tier": 2, "market_clearing_cpm": 5.0, "predicted_margin_rate": 0.38},
    "Cold Low-Intent Visitor (Lost Cause)": {
        "days_since_last_visit": 37.6, "cart_abandonment_value": 0.0, "prior_orders_90d": 0, "loyalty_tier": 0,
        "is_branded_search_user": 0, "organic_pageviews_7d": 2, "ad_impressions_7d": 1, "ad_clicks_30d": 0,
        "hours_since_last_ad": 70.0, "device_type": 0, "publisher_quality_score": 0.63, "hour_of_day": 12,
        "geo_tier": 2, "market_clearing_cpm": 5.2, "predicted_margin_rate": 0.37},
}
EXPECTED = ["SUPPRESS_SURE_THING", "BID", "BLOCK_SLEEPING_DOG", "NO_BID"]
