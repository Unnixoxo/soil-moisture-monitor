"""
토양수분 데이터 처리 모듈
- 계절성 보정 백분위 / Z-score 스코어링
- 시점별 직접회귀(direct-horizon regression) 기반 예측 + 28일 백테스트 검증

이 로직은 claude.ai 프로토타입에서 검증한 것과 동일합니다.
(단순 AR(1) 반복감쇠보다 정확한 것으로 확인된 방식)
"""

import numpy as np
import pandas as pd

N_DAYS = 366          # 윤년 포함 최대 day-of-year
CLIM_WINDOW = 7        # 계절 기후값 계산 시 ±N일 순환 평균
HORIZON = 28            # 예측/백테스트 기간(일)


def load_merged_csv(path: str) -> pd.DataFrame:
    """여러 시점에 걸쳐 받은 CSV를 하나로 합칠 때 사용.
    이미 병합된 단일 CSV라면 그대로 read_csv 해도 됨."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["일자"])
    if "__src" in df.columns:
        df = df.drop(columns=["__src"])
    df["일자"] = pd.to_datetime(df["일자"])
    df["doy"] = df["일자"].dt.dayofyear.astype(int)
    return df


def circular_climatology(doy_arr: np.ndarray, val_arr: np.ndarray) -> np.ndarray:
    """day-of-year 기준 ±CLIM_WINDOW일 순환 평균 (계절 기후값)."""
    clim = np.full(N_DAYS + 1, np.nan)
    for target in range(1, N_DAYS + 1):
        diff = np.abs(doy_arr - target)
        diff = np.minimum(diff, N_DAYS - diff)
        mask = diff <= CLIM_WINDOW
        if mask.sum() > 0:
            clim[target] = val_arr[mask].mean()
    return clim


def fit_direct_horizons(train_df: pd.DataFrame, col: str, horizon: int = HORIZON):
    """시점별(h=1..horizon) 직접회귀 계수 phi_h 를 각각 추정.
    anomaly(t+h) ~= phi_h * anomaly(t) 형태로, 반복 AR(1)보다
    다중 시점 예측에서 더 정확한 것으로 백테스트 검증됨."""
    tr = train_df[["일자", "doy", col]].dropna()
    if len(tr) < 90:
        return None

    doy_arr = tr["doy"].values.astype(int)
    val_arr = tr[col].values.astype(float)
    clim = circular_climatology(doy_arr, val_arr)

    full_doy = train_df["doy"].values.astype(int)
    full_val = train_df[col].values.astype(float)
    anom = full_val - clim[full_doy]

    phis, sigmas = {}, {}
    for h in range(1, horizon + 1):
        if len(anom) <= h:
            continue
        x, y = anom[:-h], anom[h:]
        valid = ~np.isnan(x) & ~np.isnan(y)
        if valid.sum() < 20:
            phis[h], sigmas[h] = 0.0, np.nan
            continue
        xv, yv = x[valid], y[valid]
        denom = np.sum(xv * xv)
        phi_h = float(np.sum(xv * yv) / denom) if denom > 0 else 0.0
        resid = yv - phi_h * xv
        phis[h] = phi_h
        sigmas[h] = float(resid.std())

    valid_anom = anom[~np.isnan(anom)]
    anomaly_now = float(valid_anom[-1]) if len(valid_anom) > 0 else 0.0
    return clim, phis, sigmas, anomaly_now


def _predict_window(clim, phis, sigmas, anomaly_now, target_dates, horizon=HORIZON):
    doy_list = [min(int(d.dayofyear), N_DAYS) for d in target_dates]
    mean_vals, lo_vals, hi_vals = [], [], []
    for h in range(1, horizon + 1):
        phi_h = phis.get(h, 0.0)
        sig_h = sigmas.get(h, np.nan)
        base = clim[doy_list[h - 1]]
        if np.isnan(base):
            base = np.nanmean(clim)
        mv = base + phi_h * anomaly_now
        se = sig_h if not np.isnan(sig_h) else 0.0
        mean_vals.append(float(np.clip(mv, 0, 0.6)))
        lo_vals.append(float(np.clip(mv - 1.28 * se, 0, 0.6)))
        hi_vals.append(float(np.clip(mv + 1.28 * se, 0, 0.6)))
    return mean_vals, lo_vals, hi_vals


def compute_all_stats(df: pd.DataFrame, cols: list[str], month: int | None = None) -> pd.DataFrame:
    """유역별 최신값 / 계절성 보정 백분위 / Z-score / 최근 28일 추세."""
    latest_date = df["일자"].max()
    month = month or latest_date.month
    rows = []
    for col in cols:
        s = df[["일자", col]].dropna().rename(columns={col: "v"})
        if len(s) < 30:
            continue
        latest_val = s["v"].iloc[-1]
        same_month = s[s["일자"].dt.month == month]
        mean_m, std_m = same_month["v"].mean(), same_month["v"].std()
        z = (latest_val - mean_m) / std_m if std_m > 0 else 0.0
        pct = (same_month["v"] < latest_val).mean() * 100
        last28 = s.tail(28)
        trend = np.polyfit(range(len(last28)), last28["v"], 1)[0] if len(last28) >= 2 else 0.0

        region, rest = (col.split("_", 1) + [""])[:2]
        name = rest.split("(")[0] if "(" in rest else rest
        code = rest.split("(")[1].rstrip(")") if "(" in rest else ""

        rows.append({
            "col": col, "region": region, "name": name, "code": code,
            "latest": round(float(latest_val), 4),
            "z": round(float(z), 2),
            "pct": round(float(pct), 1),
            "trend": round(float(trend), 5),
        })
    return pd.DataFrame(rows)


def backtest_basin(df: pd.DataFrame, col: str, horizon: int = HORIZON):
    """최근 horizon일을 학습에서 제외하고 예측 → 실제값과 비교."""
    last_date = df["일자"].max()
    cutoff = last_date - pd.Timedelta(days=horizon)
    train = df[df["일자"] <= cutoff]
    holdout = df[(df["일자"] > cutoff) & (df["일자"] <= last_date)]

    fit = fit_direct_horizons(train, col, horizon)
    if fit is None:
        return None
    clim, phis, sigmas, anomaly_now = fit
    target_dates = list(holdout["일자"])
    mean_vals, lo_vals, hi_vals = _predict_window(clim, phis, sigmas, anomaly_now, target_dates, horizon)

    actual = holdout[col].values.astype(float)
    valid = ~np.isnan(actual)
    mae = float(np.mean(np.abs(np.array(mean_vals)[valid] - actual[valid]))) if valid.sum() > 0 else None

    return {
        "dates": [d.strftime("%Y-%m-%d") for d in target_dates],
        "actual": [None if np.isnan(v) else round(float(v), 4) for v in actual],
        "mean": [round(v, 4) for v in mean_vals],
        "lo": [round(v, 4) for v in lo_vals],
        "hi": [round(v, 4) for v in hi_vals],
        "mae": round(mae, 4) if mae is not None else None,
    }


def forward_forecast_basin(df: pd.DataFrame, col: str, horizon: int = HORIZON):
    """데이터 최신일 기준 향후 horizon일 추정 (참고용 — 데이터가 최신이어야 실질적 의미가 있음)."""
    last_date = df["일자"].max()
    fit = fit_direct_horizons(df, col, horizon)
    if fit is None:
        return None
    clim, phis, sigmas, anomaly_now = fit
    target_dates = [last_date + pd.Timedelta(days=h) for h in range(1, horizon + 1)]
    mean_vals, lo_vals, hi_vals = _predict_window(clim, phis, sigmas, anomaly_now, target_dates, horizon)
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in target_dates],
        "mean": [round(v, 4) for v in mean_vals],
        "lo": [round(v, 4) for v in lo_vals],
        "hi": [round(v, 4) for v in hi_vals],
    }
