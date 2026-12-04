"""
Daily serving run for one zone: fetch → forecast a rolling window of days → freeze-merge into
the committed store.

Forecasts a band of days [last_complete - (window-1) .. last_complete + horizon]:
  - the trailing `horizon` days reach past the data — the genuine day-ahead forecast, no metered
    yet;
  - the earlier days already happened, so re-forecasting them reproduces the day-ahead forecast
    that WAS made for them (forecast weather is archived; the store freezes the first value
    anyway), and their metered fills in as it verifies.
The store then keeps only the most recent `keep_days`.
"""

import numpy as np
import pandas as pd

from src.config import CRAWLER_CONFIG
from src.serving import table
from src.serving.fetch import fetch_recent
from src.serving.predict import forecast_day, available_models

HORIZON_DAYS = 2      # forecast reaches this many days past the last complete day of data

# How many recent days to (re)forecast each run. This is the SCORED window: the Real-Time
# panel's metrics are computed over it, so its length is what decides whether the page's
# ranking is a measurement or a coin flip. Measured on the dom/bge test sets, the gap between
# two adjacent models over a sliding 7-day window has sd 0.48-0.60 pp against a true gap of
# 0.11 -- at eight days the order on the page was mostly noise. Ninety brings that sd to about
# 0.17.
#
# THE CEILING. Scoring is only honest on days the models never touched: not train (fitted),
# not val (early stopping, model selection and every offline metric). So the window must start
# on or after the zone's test_start (config.SPLIT_DATES); run_zone checks this on every run and
# refuses rather than quietly scoring days the models were selected on.
WINDOW_DAYS = 90

# Retained in the store. Larger than WINDOW_DAYS on purpose: the window is re-forecast every
# run, and everything older than it is kept as it was, so the scored history grows by a day a
# day instead of being capped at the re-forecast depth.
KEEP_DAYS = 150

# Tail handed back by fetch_recent. Needs the window PLUS the 21-day macro lookback and a
# margin for the heat-streak features, or the earliest target day in the window has no
# features to build from.
FETCH_DAYS = WINDOW_DAYS + 30

# Only the residual models are served. The direct ones lost to their residual twins on every
# WHAT IS SERVED, AND WHY THERE IS NO ARM SUFFIX ANY MORE
# The store used to carry sixteen columns: eight residual models times two congestion arms,
# named {model}_{cong|nocong}_pred. That A/B is settled -- _cong wins on every model and every
# metric -- so the daily job runs ONE arm and the suffix carried no information.
#
# What it carries instead is the direct/residual pair: the same six architectures predicting
# the load itself and predicting the deviation from a same-hour-last-week baseline. Twelve
# columns per zone, named {model}_pred, where the model name already ends in _residual when it
# is the residual variant. src.config.SERVING_MODELS is the list; see the note there for what
# was dropped.
#
# One process per zone now, not per (zone, arm).


def _complete_days(df):
    """EPT dates that have a row reaching hour 23 (a full day; DST-safe — see the DST fix)."""
    ept = pd.to_datetime(df['Datetime_EPT'])
    last_hour = ept.groupby(ept.dt.date).max().dt.hour
    return sorted(last_hour.index[last_hour == 23])


def _extend_future(df, future_days, tz):
    """Append calendar-only rows for days past the data so build_*_sample can read their
    calendar. Only the calendar columns are filled; load/weather stay NaN (the lookback ends at
    the day before, and the forecast weather comes from forecast.csv)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    add = []
    for d in future_days:
        local = pd.date_range(pd.Timestamp(d), periods=24, freq='h', tz=tz)   # DST-aware hours
        utc = local.tz_convert('UTC')
        e = local.tz_localize(None)
        hol = USFederalHolidayCalendar().holidays(start=e.min(), end=e.max())
        add.append(pd.DataFrame({
            'Datetime_EPT': e.astype('datetime64[ns]'),
            'month_sin': np.sin(2 * np.pi * e.month / 12), 'month_cos': np.cos(2 * np.pi * e.month / 12),
            'dayofweek': e.dayofweek, 'is_weekend': (e.dayofweek >= 5).astype(int),
            'is_holiday': e.normalize().isin(hol).astype(int),
        }, index=utc.tz_convert('UTC')))
    out = pd.concat([df] + add)
    return out[~out.index.duplicated(keep='first')].sort_index()


def _day_hours(df, target_day):
    """(datetime_local_str, datetime_utc, real_hour) for each hour the target day actually has."""
    ept = pd.to_datetime(df['Datetime_EPT'])
    sub = df[ept.dt.date.values == target_day].sort_index()
    e = pd.to_datetime(sub['Datetime_EPT'])
    return list(zip(e.dt.strftime('%Y-%m-%d %H:%M:%S'), sub.index, e.dt.hour.values))


def _serving_models(cfg):
    """The configured list, direct and residual, restricted to what actually has weights.

    Missing weights are reported and skipped rather than raised -- one untrained model should
    cost one line on the chart, not the whole daily run.
    """
    have = set(available_models())
    want, missing = [], []
    for m in cfg.SERVING_MODELS:
        for name in (m, f'{m}_residual'):
            (want if name in have else missing).append(name)
    if missing:
        print(f"  no weights, skipped: {', '.join(missing)}")
    return want


def run_zone(zone, keep_days=KEEP_DAYS):
    import src.config as cfg
    frame, metered = fetch_recent(zone, days=FETCH_DAYS)   # metered = best-available (incl. unverified), for scoring
    models = _serving_models(cfg)
    if not models:
        raise SystemExit(f"No serving weights under models/{zone}/ for split "
                         f"{cfg.split_tag()!r}. Train them first.")
    # Read the trend up front: inside the per-day loop below a missing trend file would be
    # caught as one model's failure per day, not stop the run.
    from src import trend
    trend.load_params()
    print(f"  {len(models)} model(s) — "
          f"{sum(1 for m in models if m.endswith('_residual'))} residual, "
          f"{sum(1 for m in models if not m.endswith('_residual'))} direct")

    complete = _complete_days(frame)
    if not complete:
        raise SystemExit(f"{zone}: no complete day in the fetched window.")
    last = complete[-1]
    future = [ (pd.Timestamp(last) + pd.Timedelta(days=k)).date() for k in range(1, HORIZON_DAYS + 1) ]
    frame = _extend_future(frame, future, CRAWLER_CONFIG['timezone'])

    targets = [d for d in complete[-WINDOW_DAYS:]] + future
    test_start = pd.Timestamp(cfg.split_dates()['test_start']).date()
    if targets[0] < test_start:
        raise SystemExit(f"{zone}: the scored window starts {targets[0]}, before test_start "
                         f"{test_start} -- it would score val days the models were selected on. "
                         f"Lower WINDOW_DAYS or move SPLIT_DATES.")

    rows = []
    for d in targets:
        try:
            preds = forecast_day(frame, d, models=models)
        except Exception as e:
            # Retry without the model that failed, so a single stale weight file costs one
            # column rather than the whole day. Before this, any load error killed the run.
            print(f"  {zone} {d}: {type(e).__name__}: {e}")
            preds = {}
            for one in models:
                try:
                    preds.update(forecast_day(frame, d, models=[one]))
                except Exception as e1:
                    print(f"    dropped {one}: {type(e1).__name__}: {str(e1).splitlines()[0][:70]}")
            if not preds:
                continue
        for local_s, utc, h in _day_hours(frame, d):
            r = {'datetime_utc': utc, 'datetime': local_s,
                 'metered': (float(metered[utc]) if utc in metered.index
                             and pd.notna(metered[utc]) else np.nan)}
            for m, p in preds.items():
                r[f'{m}_pred'] = round(float(p[h]), 1)
            rows.append(r)

    fresh = pd.DataFrame(rows).set_index('datetime_utc').sort_index()
    return table.update(zone, fresh, keep_days=keep_days)


def main(keep_days=KEEP_DAYS):
    # One zone per process: config (MATRIX_DIR / MODEL_ROOT / FORECAST_PATH) is fixed from
    # PJM_DATASET at import, so the workflow invokes this once per zone.
    import src.config as cfg
    print(f"\n=== serving run: {cfg.DATASET} ===")
    run_zone(cfg.DATASET, keep_days=keep_days)


if __name__ == '__main__':
    main()
