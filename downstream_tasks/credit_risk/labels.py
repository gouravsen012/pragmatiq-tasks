"""Point-in-time default labels from the raw ``product_snapshot`` table.

Definition (one row per customer per cut date):

    eval_ts : the cut date. Model inputs may only use data strictly before it.
    label   : 1 if any of the customer's products *enters default* in
              [eval_ts, eval_ts + horizon), else 0.

A product enters default on the first of:
    * the day it crosses ``dpd_threshold`` days past due. Because
      ``snapshot_date - delinquency_start_date == days_delinquent`` in this data,
      the exact crossing day is ``delinquency_start_date + dpd_threshold`` even
      when snapshots are sparse;
    * the first snapshot where ``product_status == CHARGED_OFF``.

Population at each cut:
    * relationship opened before the cut and not closed before it;
    * at least one product snapshot strictly before the cut;
    * no default event before the cut (already-defaulted customers are not
      scored; ``prior_default`` is kept for inspection when the filter is off).

The label window must fit inside the observed data, otherwise late defaults are
silently counted as 0s; ``build_labels`` refuses cut dates that violate this.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.dataset as pds

_PS_COLS = ["customer_id", "product_id", "snapshot_date", "product_type", "product_status",
            "days_delinquent", "delinquency_start_date"]


def load_product_snapshots(raw_dir: str | Path) -> pd.DataFrame:
    """Read the columns of ``product_snapshot`` needed for labels."""
    df = pds.dataset(str(Path(raw_dir) / "product_snapshot"), format="parquet") \
        .to_table(columns=_PS_COLS).to_pandas()
    for c in ("snapshot_date", "delinquency_start_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def load_customer_profile(raw_dir: str | Path) -> pd.DataFrame:
    """Read relationship open/close dates from ``customer_profile``."""
    df = pds.dataset(str(Path(raw_dir) / "customer_profile"), format="parquet") \
        .to_table(columns=["customer_id", "relationship_open_date",
                           "relationship_close_date"]).to_pandas()
    for c in ("relationship_open_date", "relationship_close_date"):
        df[c] = pd.to_datetime(df[c])
    return df.drop_duplicates("customer_id", keep="last")


def default_events(ps: pd.DataFrame, dpd_threshold: int = 90) -> pd.DataFrame:
    """Every default episode: ``customer_id, product_id, default_date, reason``.

    A delinquency episode is identified by (product, delinquency_start_date); a
    product that cures and re-defaults yields multiple episodes.
    """
    dpd = ps[ps.days_delinquent >= dpd_threshold].copy()
    dpd["default_date"] = (dpd.delinquency_start_date + pd.Timedelta(days=dpd_threshold))
    # Guard against a missing / inconsistent start date: never later than the
    # snapshot that first proves the threshold was reached.
    dpd["default_date"] = dpd[["default_date", "snapshot_date"]].min(axis=1)
    dpd = (dpd.groupby(["customer_id", "product_id", "delinquency_start_date"], dropna=False)
              .default_date.min().reset_index())
    dpd["reason"] = f"dpd{dpd_threshold}"

    co = ps[ps.product_status == "CHARGED_OFF"]
    co = co.groupby(["customer_id", "product_id"]).snapshot_date.min().reset_index() \
        .rename(columns={"snapshot_date": "default_date"})
    co["reason"] = "charged_off"

    ev = pd.concat([dpd[["customer_id", "product_id", "default_date", "reason"]],
                    co[["customer_id", "product_id", "default_date", "reason"]]])
    return ev.sort_values(["customer_id", "default_date"]).reset_index(drop=True)


def _dpd_at_cut(ps: pd.DataFrame, cut: pd.Timestamp) -> pd.Series:
    """Max days past due across products on each product's last snapshot before ``cut``."""
    before = ps[ps.snapshot_date < cut]
    last = before.sort_values("snapshot_date").groupby("product_id").tail(1)
    return last.groupby("customer_id").days_delinquent.max()


def build_labels(
    raw_dir: str | Path,
    cut_dates: list[str] | list[pd.Timestamp],
    horizon_months: int = 12,
    dpd_threshold: int = 90,
    exclude_prior_default: bool = True,
) -> pd.DataFrame:
    """Build the label table for one or more cut dates.

    Returns columns: ``user_id, eval_ts, cut_date, label, default_date,
    default_reason, prior_default, dpd_at_cut``. A customer may appear once
    per cut date; split by ``user_id`` downstream so a customer never lands in
    both train and test.
    """
    ps = load_product_snapshots(raw_dir)
    prof = load_customer_profile(raw_dir).set_index("customer_id")
    ev = default_events(ps, dpd_threshold)
    data_end = ps.snapshot_date.max()

    rows = []
    for cut in map(pd.Timestamp, cut_dates):
        window_end = cut + pd.DateOffset(months=horizon_months)
        if window_end > data_end + pd.Timedelta(days=1):
            raise ValueError(f"cut {cut.date()} + {horizon_months}m ends {window_end.date()}, "
                             f"after the last snapshot {data_end.date()}: labels would be "
                             "right-censored")

        seen = ps.loc[ps.snapshot_date < cut, "customer_id"].unique()
        pop = pd.DataFrame({"user_id": seen})
        p = prof.reindex(pop.user_id)
        open_ok = (p.relationship_open_date < cut).to_numpy()
        not_closed = (p.relationship_close_date.isna() | (p.relationship_close_date >= cut)).to_numpy()
        pop = pop[open_ok & not_closed]

        prior = ev[ev.default_date < cut].groupby("customer_id").default_date.min()
        in_win = ev[(ev.default_date >= cut) & (ev.default_date < window_end)] \
            .sort_values("default_date").groupby("customer_id").first()

        pop["eval_ts"] = cut
        pop["cut_date"] = cut.strftime("%Y-%m-%d")
        pop["prior_default"] = pop.user_id.isin(prior.index)
        pop["label"] = pop.user_id.isin(in_win.index).astype("int8")
        pop["default_date"] = pop.user_id.map(in_win.default_date)
        pop["default_reason"] = pop.user_id.map(in_win.reason)
        pop["dpd_at_cut"] = pop.user_id.map(_dpd_at_cut(ps, cut)).fillna(0).astype("int32")
        if exclude_prior_default:
            pop = pop[~pop.prior_default]
        rows.append(pop)

    out = pd.concat(rows, ignore_index=True)
    out["eval_ts"] = out.eval_ts.astype("datetime64[us]")
    return out[["user_id", "eval_ts", "cut_date", "label", "default_date", "default_reason",
                "prior_default", "dpd_at_cut"]]


def summarize(labels: pd.DataFrame) -> pd.DataFrame:
    """Per-cut counts and default rate."""
    return labels.groupby("cut_date").agg(customers=("user_id", "size"),
                                          defaulters=("label", "sum"),
                                          default_rate=("label", "mean"),
                                          already_delinquent_at_cut=("dpd_at_cut",
                                                                     lambda s: int((s > 0).sum())))
