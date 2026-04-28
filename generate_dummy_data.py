"""
generate_dummy_data.py
======================
JQuants API の利用規約に基づき、実データの代わりにダミーデータを生成します。
実行すると data/dummy/ 以下に以下のファイルが作成されます：

  Window データ（OHLCV 時系列）:
    event_dataset_t5_t10.csv          : 急騰イベント (t-5 ～ t+10)
    event_dataset_t10_t5.csv          : 急騰イベント (t-10 ～ t+5)

  特徴量データ（機械学習用・1イベント1行）:
    event_dataset_t5_t10_features_raw.csv      : 外れ値クリップなし
    event_dataset_t5_t10_features_clipped.csv  : 外れ値クリップ済（学習用）
    event_dataset_t5_t10_with_features.csv     : Window + 特徴量 結合版
    event_dataset_t10_t5_features_raw.csv
    event_dataset_t10_t5_features_clipped.csv

注意：
  - 全データは合成乱数で生成された架空のデータです。
  - 実在する銘柄・実際の株価・実研究の分析結果とは一切関係ありません。
  - 銘柄コード (例: 10010, 20020) は架空の5桁コードで、
    実在のTSE4桁コードとは異なります。

使い方:
  python generate_dummy_data.py
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dummy")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MARKETS = ["prime", "standard", "growth"]
N_EVENTS_PER_MARKET = 300

# 架空の銘柄コード（5桁 — 実在のTSEコード4桁とは意図的に異なる形式）
STOCK_CODES = {
    "prime":    [f"1{i:03d}0" for i in range(1, 101)],
    "standard": [f"2{i:03d}0" for i in range(1, 81)],
    "growth":   [f"3{i:03d}0" for i in range(1, 61)],
}

BASE_DATE = datetime(2021, 1, 4)
DATE_RANGE_DAYS = 1000

FEATURE_COLS = [
    "feat_ret_1d", "feat_ret_3d", "feat_ret_5d",
    "feat_sma5_dev", "feat_sma20_dev", "feat_sma60_dev",
    "feat_ema9_dev", "feat_ema26_dev",
    "feat_atr14", "feat_volatility_5d", "feat_volatility_20d",
    "feat_vol_ratio_5d", "feat_vol_ratio_20d",
    "feat_rsi14", "feat_macd", "feat_macd_signal", "feat_macd_hist",
    "feat_vwap_dev", "feat_bb_pos", "feat_illiq_20d",
    "feat_zero_ret_rate", "feat_surge_ret", "feat_surge_vol_ratio",
]


def make_window_data(window_pre: int, window_post: int, seed_offset: int = 0) -> pd.DataFrame:
    """急騰イベントのOHLCVウィンドウデータを生成"""
    np.random.seed(42 + seed_offset)
    rows = []
    event_id = 1
    for market in MARKETS:
        codes = STOCK_CODES[market]
        for _ in range(N_EVENTS_PER_MARKET):
            code = np.random.choice(codes)
            ev_offset = np.random.randint(20, DATE_RANGE_DAYS - window_post - 5)
            ev_date = BASE_DATE + timedelta(days=ev_offset)
            base_price = np.random.uniform(500, 5000)
            for rel_day in range(-window_pre, window_post + 1):
                day_date = ev_date + timedelta(days=rel_day)
                if rel_day == 0:
                    daily_ret = np.random.uniform(0.05, 0.30)
                elif rel_day < 0:
                    daily_ret = np.random.normal(0.002, 0.02)
                else:
                    daily_ret = np.random.normal(-0.005, 0.025)
                o = base_price * (1 + np.random.uniform(-0.01, 0.01))
                c = o * (1 + daily_ret)
                h = max(o, c) * (1 + np.random.uniform(0, 0.03))
                l = min(o, c) * (1 - np.random.uniform(0, 0.02))
                vol = int(np.random.lognormal(12, 1.5))
                rows.append({
                    "event_id": event_id, "market": market, "code": code,
                    "date": day_date.strftime("%Y-%m-%d"), "relative_day": rel_day,
                    "adjustment_open": round(o, 2), "adjustment_high": round(h, 2),
                    "adjustment_low": round(l, 2), "adjustment_close": round(c, 2),
                    "volume": vol, "turnoverValue": round(vol * (o + c) / 2, 2),
                })
                base_price = c
            event_id += 1
    return pd.DataFrame(rows)


def make_feature_data(df_window: pd.DataFrame, seed_offset: int = 0) -> pd.DataFrame:
    """イベントごとに1行の特徴量データを生成（t=0より前の情報のみ使用）"""
    np.random.seed(99 + seed_offset)
    records = []
    for eid in df_window["event_id"].unique():
        ev = df_window[df_window["event_id"] == eid]
        market = ev["market"].iloc[0]
        code = ev["code"].iloc[0]
        date = ev[ev["relative_day"] == 0]["date"].iloc[0]
        row = {"event_id": eid, "market": market, "code": code, "date": date}
        row["feat_ret_1d"]          = float(np.random.normal(0.003, 0.02))
        row["feat_ret_3d"]          = float(np.random.normal(0.008, 0.035))
        row["feat_ret_5d"]          = float(np.random.normal(0.010, 0.045))
        row["feat_sma5_dev"]        = float(np.random.normal(0.01, 0.03))
        row["feat_sma20_dev"]       = float(np.random.normal(0.02, 0.05))
        row["feat_sma60_dev"]       = float(np.random.normal(0.03, 0.07))
        row["feat_ema9_dev"]        = float(np.random.normal(0.01, 0.03))
        row["feat_ema26_dev"]       = float(np.random.normal(0.02, 0.05))
        row["feat_atr14"]           = float(np.random.lognormal(-3.5, 0.5))
        row["feat_volatility_5d"]   = float(np.abs(np.random.normal(0.015, 0.008)))
        row["feat_volatility_20d"]  = float(np.abs(np.random.normal(0.018, 0.008)))
        row["feat_vol_ratio_5d"]    = float(np.random.lognormal(0, 0.5))
        row["feat_vol_ratio_20d"]   = float(np.random.lognormal(0, 0.5))
        row["feat_rsi14"]           = float(np.clip(np.random.normal(55, 15), 10, 90))
        row["feat_macd"]            = float(np.random.normal(0, 20))
        row["feat_macd_signal"]     = float(np.random.normal(0, 18))
        row["feat_macd_hist"]       = float(np.random.normal(0, 5))
        row["feat_vwap_dev"]        = float(np.random.normal(0.005, 0.02))
        row["feat_bb_pos"]          = float(np.clip(np.random.normal(0.5, 0.25), 0, 1))
        row["feat_illiq_20d"]       = float(np.abs(np.random.lognormal(-10, 1.5)))
        row["feat_zero_ret_rate"]   = float(np.clip(np.random.beta(1, 9), 0, 1))
        row["feat_surge_ret"]       = float(np.random.uniform(0.05, 0.30))
        row["feat_surge_vol_ratio"] = float(np.random.lognormal(1.5, 0.8))
        records.append(row)
    return pd.DataFrame(records)


def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """特徴量の外れ値を1%〜99%点でクリッピング"""
    df = df.copy()
    for col in FEATURE_COLS:
        if col in df.columns:
            q_lo = df[col].quantile(0.01)
            q_hi = df[col].quantile(0.99)
            df[col] = df[col].clip(q_lo, q_hi)
    return df


if __name__ == "__main__":
    print("=" * 50)
    print("  ダミーデータ生成スクリプト")
    print("  ※ 全データは架空の合成データです")
    print("=" * 50)

    # --- t5_t10 系列 ---
    print("\n[1/2] t-5 ～ t+10 ウィンドウデータを生成中...")
    df_win_510 = make_window_data(window_pre=5, window_post=10, seed_offset=0)
    df_win_510.to_csv(f"{OUTPUT_DIR}/event_dataset_t5_t10.csv", index=False)
    print(f"  → event_dataset_t5_t10.csv  ({len(df_win_510):,} 行)")

    df_feat_510 = make_feature_data(df_win_510, seed_offset=0)
    df_feat_510.to_csv(f"{OUTPUT_DIR}/event_dataset_t5_t10_features_raw.csv", index=False)
    print(f"  → event_dataset_t5_t10_features_raw.csv  ({len(df_feat_510):,} 行)")

    df_clipped_510 = clip_outliers(df_feat_510)
    df_clipped_510.to_csv(f"{OUTPUT_DIR}/event_dataset_t5_t10_features_clipped.csv", index=False)
    print(f"  → event_dataset_t5_t10_features_clipped.csv  ({len(df_clipped_510):,} 行)")

    df_with = df_win_510[df_win_510['relative_day'] == 0].merge(
        df_clipped_510, on=['event_id', 'market', 'code', 'date'], how='left'
    )
    df_with.to_csv(f"{OUTPUT_DIR}/event_dataset_t5_t10_with_features.csv", index=False)
    print(f"  → event_dataset_t5_t10_with_features.csv  ({len(df_with):,} 行)")

    # --- t10_t5 系列 ---
    print("\n[2/2] t-10 ～ t+5 ウィンドウデータを生成中...")
    df_win_105 = make_window_data(window_pre=10, window_post=5, seed_offset=10)
    df_win_105.to_csv(f"{OUTPUT_DIR}/event_dataset_t10_t5.csv", index=False)
    print(f"  → event_dataset_t10_t5.csv  ({len(df_win_105):,} 行)")

    df_feat_105 = make_feature_data(df_win_105, seed_offset=10)
    df_feat_105.to_csv(f"{OUTPUT_DIR}/event_dataset_t10_t5_features_raw.csv", index=False)
    print(f"  → event_dataset_t10_t5_features_raw.csv  ({len(df_feat_105):,} 行)")

    df_clipped_105 = clip_outliers(df_feat_105)
    df_clipped_105.to_csv(f"{OUTPUT_DIR}/event_dataset_t10_t5_features_clipped.csv", index=False)
    print(f"  → event_dataset_t10_t5_features_clipped.csv  ({len(df_clipped_105):,} 行)")

    print("\n" + "=" * 50)
    print("  完了！ data/dummy/ を確認してください。")
    print("  ※ これらはすべて架空のダミーデータです。")
    print("    実在する銘柄・実際の株価とは無関係です。")
    print("=" * 50)
