import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

from core.scanner import attach_names, fetch_market_regime, run_scan
from core.yutai_loader import load_yutai_candidates, normalize_jp_ticker

st.set_page_config(page_title="proedge", layout="wide")

WATCH_PATH = Path("data/watchlist.json")
LOG_DIR = Path("logs")


def load_watchlist() -> list[str]:
    if not WATCH_PATH.exists():
        return []
    try:
        data = json.loads(WATCH_PATH.read_text(encoding="utf-8"))
        return [t for t in (normalize_jp_ticker(x) for x in data.get("tickers", [])) if t]
    except Exception:
        return []


def save_watchlist(tickers: list[str]) -> None:
    WATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCH_PATH.write_text(json.dumps({"tickers": tickers}, ensure_ascii=False, indent=2), encoding="utf-8")


def fmt_yen(v) -> str:
    return f"{int(v):,}円" if pd.notna(v) else "-"


st.title("proedge — 銘柄発掘＆カルテ診断")
st.caption("基準未達時は0件（見送り）を許容。優待管理データ（watch / holdings）の日本株を自動合流します。")

# サイドバー：設定
with st.sidebar:
    st.header("診断設定")
    min_score = st.slider("厳選ピック最低スコア", min_value=70, max_value=95, value=85, step=1)
    require_aligned = st.checkbox("短期・中長期の整合を必須にする", value=True)
    min_turnover_oku = st.number_input("最低売買代金（億円）", min_value=0.5, max_value=20.0, value=1.0, step=0.5)
    xlsx_path = st.text_input("優待管理Excelパス（任意）", value="優待管理.xlsx")

yutai_info = load_yutai_candidates(xlsx_path)
saved_watch = load_watchlist()

# 希望銘柄入力欄
st.subheader("希望銘柄の入力・合流")
default_input = ", ".join(list(dict.fromkeys(saved_watch + yutai_info["tickers"])))
raw_input = st.text_input("個別診断したい銘柄コード（カンマ区切り・例: 7203.T, 6501.T）", value=default_input)

col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
run_clicked = col_btn1.button("診断を実行", type="primary")
save_clicked = col_btn2.button("入力をwatchlistに保存")

parsed_custom = []
for token in raw_input.replace("、", ",").split(","):
    t = normalize_jp_ticker(token)
    if t and t not in parsed_custom:
        parsed_custom.append(t)

if save_clicked:
    save_watchlist(parsed_custom)
    st.success(f"watchlist.json に {len(parsed_custom)} 銘柄を保存しました。")

if "scan_df" not in st.session_state or run_clicked:
    with st.spinner("市場地合いと全銘柄を解析中..."):
        st.session_state["regime"] = fetch_market_regime()
        st.session_state["scan_df"] = run_scan(parsed_custom, min_turnover=min_turnover_oku * 1e8)
        st.session_state["scanned_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

regime = st.session_state.get("regime", {})
df_all = st.session_state.get("scan_df", pd.DataFrame())

# 地合いバー
m1, m2, m3, m4 = st.columns(4)
m1.metric("日経225 25日乖離", f"{regime.get('n225_dev', float('nan')):+.2f}%")
m2.metric("グロース250 25日乖離", f"{regime.get('grw_dev', float('nan')):+.2f}%")
m3.metric("VIX", f"{regime.get('vix', float('nan')):.1f}")
m4.metric("地合い判定", "警戒（押し目待ち）" if regime.get("caution") else "良好")

if df_all.empty:
    st.warning("銘柄データを取得できませんでした。")
    st.stop()

# 厳選ピック（0件許容）
liq_df = df_all[df_all["liquid"]].copy()
cond = liq_df["score"] >= min_score
if require_aligned:
    cond &= (liq_df["mid_score"] >= 3) & (liq_df["short_score"] >= 2)

picks = (
    liq_df[cond]
    .sort_values(["score", "mid_score", "short_score", "rem_days", "dist_52w_pct"], ascending=False)
    .head(10)
)
picks_named = attach_names(picks)

st.subheader(f"本日の厳選ピック（{len(picks_named)}件 / 基準 {min_score}点以上）")
if picks_named.empty:
    st.info("本日は基準を満たす銘柄がありません（見送り・キャッシュ温存）。下の希望銘柄カルテをご確認ください。")
else:
    # 最低購入代金（100株単元 × 現在値）を計算
    picks_view = picks_named.copy()
    picks_view["min_lot_price"] = (picks_view["close"] * 100).round(0)

    # 表示する列と順番
    view_cols = [
        "ticker",
        "name",
        "score",
        "close",
        "min_lot_price",
        "style",
        "rem_days",
        "dist_52w_pct",
        "mid_buy",
        "mid_stop",
    ]

    # 列名を日本語へ変換
    rename_map = {
        "ticker": "コード",
        "name": "銘柄名",
        "score": "スコア",
        "close": "現在値",
        "min_lot_price": "最低購入代金(100株)",
        "style": "判定スタイル",
        "rem_days": "残目安(日)",
        "dist_52w_pct": "52週高値比(%)",
        "mid_buy": "買い目安",
        "mid_stop": "損切り目安",
    }

    st.dataframe(
        picks_view[view_cols].rename(columns=rename_map),
        use_container_width=True,
        hide_index=True,
        column_config={
            "現在値": st.column_config.NumberColumn(format="%.1f円"),
            "最低購入代金(100株)": st.column_config.NumberColumn(format="%d円"),
            "52週高値比(%)": st.column_config.NumberColumn(format="%+.1f%%"),
            "買い目安": st.column_config.NumberColumn(format="%d円"),
            "損切り目安": st.column_config.NumberColumn(format="%d円"),
        },
    )


# ログ保存（ローカル検証用）
if st.button("本日の判定結果を logs/ にCSV保存"):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_file = LOG_DIR / f"{datetime.now().strftime('%Y-%m-%d')}.csv"
    df_all.to_csv(out_file, index=False, encoding="utf-8-sig")
    st.success(f"保存しました: {out_file}")

# 個別カルテ
karte_tickers = list(dict.fromkeys(list(picks_named["ticker"]) + parsed_custom))
karte_df = attach_names(df_all[df_all["ticker"].isin(karte_tickers)])

st.subheader("詳細カルテ（厳選ピック ＋ 希望銘柄）")
for _, r in karte_df.iterrows():
    months = ", ".join(yutai_info["record_months"].get(r["ticker"], []))
    target = yutai_info["watch_targets"].get(r["ticker"])
    extra = []
    if months:
        extra.append(f"権利月: {months}")
    if target:
        extra.append(f"優待watch目標: {int(target):,}円")
    extra_str = f" | {' / '.join(extra)}" if extra else ""

    with st.expander(f"{r['ticker']} {r['name']} — {r['score']}点（{r['style']}）", expanded=r["ticker"] in parsed_custom[:3]):
        st.write(
            f"現在値: **{r['close']:.1f}円**（52週高値比: {r['dist_52w_pct']:+.1f}%） | "
            f"波動: 25日超え {r['curr_days']}日目（過去中央値 {r['med_dur']}日 / 残目安 {r['rem_days']}日 / +{r['med_gain']}%）{extra_str}"
        )
        c_s, c_m = st.columns(2)
        c_s.write(f"**短期**: {r['short_status']} / 買い目安 `{fmt_yen(r['short_buy'])}` / 損切り `{fmt_yen(r['short_stop'])}`")
        c_m.write(f"**中長期**: {r['mid_status']} / 買い目安 `{fmt_yen(r['mid_buy'])}` / 損切り `{fmt_yen(r['mid_stop'])}`")
