"""Deterministic preparation helpers; no fitted transforms or estimators.

OpenAI Codex generated these functions for the author's staged ADA project.
Field semantics: data/README.md; coordinate scale chosen by the author.
"""

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
FEATURE_GROUPS = {
    "D": ["courier_to_sender_km", "sender_to_recipient_km"],
    "C": [
        "courier_to_sender_km",
        "sender_to_recipient_km",
        "grab_time_sin",
        "grab_time_cos",
        "area_id",
        "order_age_minutes",
    ],
    "H": [
        "courier_to_sender_km",
        "sender_to_recipient_km",
        "grab_time_sin",
        "grab_time_cos",
        "area_id",
        "order_age_minutes",
        "had_prior_dispatch",
    ],
}


def local_time(seconds):
    numeric = pd.to_numeric(seconds, errors="coerce")
    valid = numeric.gt(0) & numeric.mod(1).eq(0)
    return pd.to_datetime(
        numeric.where(valid), unit="s", utc=True, errors="coerce"
    ).dt.tz_convert("Asia/Shanghai")


def duration_minutes(start, end):
    return (end - start) / 60.0


def haversine_km(lat1, lng1, lat2, lng2):
    """Degree inputs; mathematical zeros allowed; output in kilometers."""
    lat1, lng1, lat2, lng2 = [
        np.deg2rad(np.asarray(x, dtype=float)) for x in (lat1, lng1, lat2, lng2)
    ]
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def coordinate_degrees(raw_lat, raw_lng):
    lat = pd.to_numeric(raw_lat, errors="coerce") / 1e6
    lng = pd.to_numeric(raw_lng, errors="coerce") / 1e6
    valid = (
        np.isfinite(lat)
        & np.isfinite(lng)
        & raw_lat.ne(0)
        & raw_lng.ne(0)
        & lat.between(-90, 90)
        & lng.between(-180, 180)
    )
    return lat.where(valid), lng.where(valid)


def prior_dispatch(events, queries):
    """Existence of a strictly earlier OTHER waybill event of the same order.

    Neither accepted/rejected status nor future outcomes are consulted. Only the
    two earliest valid events are needed to exclude the query's own waybill.
    Unknown OTHER event times yield NA if no earlier event can be established.
    """
    if events.waybill_id.duplicated().any():
        raise ValueError(
            "History requires unique waybill IDs; inspect conflicting records."
        )
    valid_time = local_time(events.dispatch_time).notna()
    valid = events.loc[
        valid_time, ["order_id", "waybill_id", "dispatch_time"]
    ].sort_values(["order_id", "dispatch_time", "waybill_id"], kind="stable")
    ranks = valid.groupby("order_id").cumcount()
    first = valid.loc[ranks.eq(0)].set_index("order_id")
    second = valid.loc[ranks.eq(1)].set_index("order_id")
    own_is_first = queries.waybill_id.eq(queries.order_id.map(first.waybill_id))
    earliest = queries.order_id.map(first.dispatch_time).where(
        ~own_is_first, queries.order_id.map(second.dispatch_time)
    )
    found = earliest.lt(queries.grab_time) & local_time(queries.grab_time).notna()
    unknown_counts = events.loc[~valid_time].groupby("order_id").size()
    own_invalid_ids = set(events.loc[~valid_time, "waybill_id"])
    unknown_others = queries.order_id.map(unknown_counts).fillna(
        0
    ) - queries.waybill_id.isin(own_invalid_ids).astype(int)
    flag = found.astype("Int8").mask(~found & unknown_others.gt(0))
    return flag


def assign_split(grab_local):
    split = pd.Series("outside_window", index=grab_local.index, dtype="string")
    for name, start, end in [
        ("train", "2022-10-17", "2022-10-21"),
        ("validation", "2022-10-21", "2022-10-23"),
        ("test", "2022-10-23", "2022-10-25"),
    ]:
        mask = grab_local.ge(pd.Timestamp(start, tz="Asia/Shanghai")) & grab_local.lt(
            pd.Timestamp(end, tz="Asia/Shanghai")
        )
        split.loc[mask] = name
    return split
