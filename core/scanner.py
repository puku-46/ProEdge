import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PRIME_POOL = [
    "7203.T", "7267.T", "6758.T", "6501.T", "6503.T", "6701.T", "6702.T", "6857.T", "8035.T", "6146.T",
    "6920.T", "7735.T", "4063.T", "6981.T", "6594.T", "8306.T", "8316.T", "8411.T", "8766.T", "8725.T",
    "8058.T", "8001.T", "8031.T", "8002.T", "8053.T", "9984.T", "9983.T", "9432.T", "9433.T", "9434.T",
    "7011.T", "7012.T", "7013.T", "5401.T", "5411.T", "1605.T", "5020.T", "4502.T", "4568.T", "4519.T",
    "6098.T", "4661.T", "7974.T", "6367.T", "6301.T", "6273.T", "9101.T", "9104.T", "2914.T", "3382.T",
]

GROWTH_POOL = [
    "2158.T", "2160.T", "247A.T", "2936.T", "2983.T", "3133.T", "3496.T", "3692.T", "3778.T", "3905.T",
    "3911.T", "3962.T", "3994.T", "4011.T", "4051.T", "4053.T", "4058.T", "4068.T", "4071.T", "4165.T",
    "4168.T", "4176.T", "4180.T", "4259.T", "4263.T", "4373.T", "4375.T", "4418.T", "4431.T", "4436.T",
    "4443.T", "4475.T", "4478.T", "4480.T", "4592.T", "4880.T", "4894.T", "5026.T", "5032.T", "5132.T",
    "5243.T", "5253.T", "5574.T", "5889.T", "6027.T", "6573.T", "7063.T", "7078.T", "7352.T", "9166.T",
]


def _extract_ticker_df(raw_df, ticker: str, tickers_count: int) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    if isinstance(raw_df.columns, pd.MultiIndex):
        lvl0 = raw_df.columns.get_level_values(0)
        lvl1 = raw_df.columns.get_level_values(1)
        if ticker in lvl0:
            return raw_df[ticker].copy()
        if ticker in lvl1:
            return raw_df.xs(ticker, axis=1, level=1).copy()
        return pd.DataFrame()
    return raw_df.copy() if tickers_count == 1 else pd.DataFrame()


def _safe_dev25(series_like) -> tuple[float, float]:
    if series_like is None:
        return np.nan, np.nan
    s = pd.to_numeric(series_like, errors="coerce").ffill().dropna()
    if len(s) < 25:
        return (float(s.iloc[-1]) if len(s) else np.nan), np.nan
    ma25 = s.rolling(25).mean().iloc[-1]
    return float(s.iloc[-1]), float((s.iloc[-1] / ma25 - 1) * 100)


def _analyze_past_waves(close_s: pd.Series, sma25_s: pd.Series):
    above = (close_s > sma25_s).to_numpy()
    prices = close_s.to_numpy()
    durations, gains = [], []
    in_wave, start_idx = False, 0

    for i in range(1, len(above) - 1):
        if above[i] and not in_wave:
            in_wave, start_idx = True, i
        elif not above[i] and in_wave:
            in_wave = False
            dur = i - start_idx
            if dur >= 3:
                durations.append(dur)
                gains.append((np.max(prices[start_idx:i]) / prices[start_idx] - 1) * 100)

    curr_days = 0
    for i in range(len(above) - 1, -1, -1):
        if above[i]:
            curr_days += 1
        else:
            break

    med_dur = float(np.median(durations)) if durations else 10.0
    med_gain = float(np.median(gains)) if gains else 5.0
    return len(durations), med_dur, med_gain, curr_days


def fetch_market_regime() -> dict:
    mkt_raw = yf.download(["^N225", "2516.T", "^VIX"], period="1y", progress=False, auto_adjust=True)
    mkt_close = mkt_raw["Close"] if isinstance(mkt_raw.columns, pd.MultiIndex) else mkt_raw

    _, n225_dev = _safe_dev25(mkt_close["^N225"] if "^N225" in mkt_close else None)
    _, grw_dev = _safe_dev25(mkt_close["2516.T"] if "2516.T" in mkt_close else None)
    vix_now, _ = _safe_dev25(mkt_close["^VIX"] if "^VIX" in mkt_close else None)

    caution = (np.isfinite(grw_dev) and grw_dev < -2.0) or (np.isfinite(vix_now) and vix_now > 25.0)
    return {
        "n225_dev": n225_dev,
        "grw_dev": grw_dev,
        "vix": vix_now,
        "caution": caution,
    }


def run_scan(custom_tickers: list[str], min_turnover: float = 1e8) -> pd.DataFrame:
    all_tickers = sorted(set(PRIME_POOL + GROWTH_POOL + list(custom_tickers)))
    raw = yf.download(
        all_tickers, period="2y", group_by="ticker", progress=False, auto_adjust=True, threads=True
    )

    regime = fetch_market_regime()
    market_caution = regime["caution"]
    records = []

    for t in all_tickers:
        try:
            df = _extract_ticker_df(raw, t, len(all_tickers))
            req_cols = ["Open", "High", "Low", "Close", "Volume"]
            if df.empty or not all(c in df.columns for c in req_cols):
                continue
            df = df[req_cols].apply(pd.to_numeric, errors="coerce").dropna()
            if len(df) < 120:
                continue

            open_p, high_p, low_p, close, vol = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
            sma25 = close.rolling(25).mean()
            sma75 = close.rolling(75).mean()
            high_52w = close.rolling(252, min_periods=100).max()

            tr = pd.concat(
                [high_p - low_p, (high_p - close.shift(1)).abs(), (low_p - close.shift(1)).abs()],
                axis=1,
            ).max(axis=1)
            atr14 = float(tr.rolling(14).mean().iloc[-1])

            daily_vol = float(close.pct_change(1).rolling(60).std().iloc[-1])
            if not np.isfinite(daily_vol) or daily_vol <= 0:
                daily_vol = 0.02

            c_now = float(close.iloc[-1])
            s25_now = float(sma25.iloc[-1])
            s75_now = float(sma75.iloc[-1])
            s25_rising = s25_now > float(sma25.iloc[-5])
            dist_52w = (c_now / float(high_52w.iloc[-1])) - 1
            turnover_20d = float((close * vol).rolling(20).mean().iloc[-1])

            ret_5d = float(close.pct_change(5).iloc[-1])
            heat_z = ret_5d / (daily_vol * np.sqrt(5))
            dev25 = (c_now / s25_now) - 1
            dev25_z = dev25 / (daily_vol * np.sqrt(10))

            candle_range = (float(high_p.iloc[-1]) - float(low_p.iloc[-1])) + 1e-9
            shadow_absorb = ((c_now - float(open_p.iloc[-1])) - (float(high_p.iloc[-1]) - c_now) * 0.5) / candle_range
            vol_ratio_20 = float(vol.iloc[-1]) / (float(vol.rolling(20).mean().iloc[-1]) + 1e-9)

            _, med_dur, med_gain, curr_days = _analyze_past_waves(close, sma25)
            rem_days = max(0, int(round(med_dur - curr_days)))

            if heat_z >= 2.0:
                short_status, short_score = "PASS(過熱警戒)", -2
            elif (c_now > s25_now) and (-0.5 <= dev25_z <= 0.7) and (heat_z < 0.6) and (shadow_absorb > 0.05):
                short_status, short_score = "BUY(押し目反発)", 3
            elif (c_now > s25_now) and (0.0 <= dev25_z <= 1.4) and (heat_z < 1.6) and (vol_ratio_20 >= 1.2):
                short_status, short_score = "BUY(初動・勢い)", 2
            elif (dev25_z <= -1.8) and (shadow_absorb > 0.25):
                short_status, short_score = "TRY(自律反発)", 1
            elif (c_now > s25_now) and (dev25_z > 1.4):
                short_status, short_score = "WAIT(押し目待ち)", 0
            else:
                short_status, short_score = "PASS(見送り)", -1

            mid_up = (c_now > s75_now) and (s25_now > s75_now) and s25_rising
            if mid_up and (curr_days == 0):
                mid_status, mid_score = "WAIT(25日線回復待ち)", 2
            elif mid_up and (dist_52w >= -0.20) and (-0.6 <= dev25_z <= 1.2) and (heat_z < 1.8):
                mid_status, mid_score = "BUY(上昇好機)", 3
            elif mid_up and (dist_52w < -0.20):
                mid_status, mid_score = "WATCH(戻り局面)", 1
            elif mid_up and (dev25_z > 1.2):
                mid_status, mid_score = "WAIT(押し目待ち)", 2
            elif (c_now > s25_now) and (c_now > s75_now) and (dist_52w >= -0.15):
                mid_status, mid_score = "WATCH(転換準備)", 1
            else:
                mid_status, mid_score = "PASS(下降・停滞)", -1

            score = 50.0
            score += {3: 20, 2: 12, 1: 5, -1: -15}.get(mid_score, 0)
            score += 5 if dist_52w >= -0.10 else (-8 if dist_52w < -0.25 else 0)
            score += {3: 18, 2: 14, 1: 6, 0: 0, -1: -8, -2: -18}.get(short_score, 0)
            score += 4 if -0.3 <= dev25_z <= 0.8 else 0
            score += 8 if rem_days >= 5 else (4 if rem_days >= 2 else (-6 if curr_days > med_dur * 1.3 else 0))
            if market_caution and dev25_z > 1.0:
                score -= 6

            total_score = int(np.clip(round(score), 0, 100))

            short_buy = int(round(min(c_now, max(s25_now, c_now - atr14 * 0.5)))) if short_score >= 1 else None
            short_stop = int(round(min(s25_now - atr14 * 0.8, c_now - atr14 * 1.5))) if short_score >= 1 else None
            mid_buy = int(round(min(c_now, max(s75_now, s25_now - atr14 * 0.5)))) if mid_score >= 1 else None
            mid_stop = int(round(min(s75_now - atr14 * 1.0, c_now - atr14 * 3.0))) if mid_score >= 1 else None

            if mid_score >= 3 and short_score >= 2:
                style = "◎ 短期・中長期とも好機"
            elif mid_score >= 3:
                style = "○ 中長期押し目向き"
            elif mid_score == 2 and curr_days == 0:
                style = "△ 25日線回復待ち"
            elif short_score >= 2:
                style = "△ 短期反発・勢い向き"
            else:
                style = "－ 様子見"

            market_type = "プライム" if t in PRIME_POOL else ("グロース" if t in GROWTH_POOL else "指定")

            records.append({
                "ticker": t,
                "market": market_type,
                "close": c_now,
                "score": total_score,
                "style": style,
                "dist_52w_pct": round(dist_52w * 100, 1),
                "turnover": turnover_20d,
                "liquid": turnover_20d >= min_turnover,
                "short_status": short_status,
                "short_score": short_score,
                "mid_status": mid_status,
                "mid_score": mid_score,
                "med_dur": round(med_dur, 1),
                "med_gain": round(med_gain, 1),
                "curr_days": curr_days,
                "rem_days": rem_days,
                "short_buy": short_buy,
                "short_stop": short_stop,
                "mid_buy": mid_buy,
                "mid_stop": mid_stop,
            })
        except Exception:
            continue

    return pd.DataFrame(records)


def attach_names(df_sub: pd.DataFrame) -> pd.DataFrame:
    if df_sub.empty:
        return df_sub.copy()
    names = []
    for t in df_sub["ticker"]:
        try:
            info = yf.Ticker(t).info or {}
            names.append(str(info.get("shortName") or t)[:18])
        except Exception:
            names.append(t)
    out = df_sub.copy()
    if "name" not in out.columns:
        out.insert(1, "name", names)
    return out
