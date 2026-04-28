# 東証急騰株の価格形成分析 — LightGBM × SHAP による事後分類モデル

**Structural Analysis of Price Formation Following Price Surges: A Non-linear Approach Using LightGBM and SHAP**

> 卒業研究（2025年度）

---

## ⚠ 重要: データ・免責について

> **このリポジトリには実株価データは一切含まれていません。**  
> JQuants API の利用規約により、実データは非公開としています。  
> `data/dummy/` に含まれるデータは**完全に合成された架空のデータ**であり、  
> 実在する銘柄・実際の株価・実研究の分析結果とは一切関係ありません。  
> ダミーデータを用いた実行結果は「**処理フローの動作確認用**」であり、  
> 論文中の分析結果・数値を再現するものではありません。

> **免責事項**: 本リポジトリは学術研究の実装を公開する目的のみであり、投資助言・売買推奨を行うものではありません。実際の投資判断には使用しないでください。J-Quants API および JPX（日本取引所グループ）は本リポジトリと無関係です。

---

## Project Overview / 研究概要

東京証券取引所（TSE）に上場する株式の**急騰イベント後の価格形成パターン**を、機械学習（LightGBM）で分類・予測する研究です。

**急騰イベント**とは、前日比で一定以上（例：+5%以上）の株価上昇が観測された日を指します。急騰翌日以降の相場を「即日失速」「続伸」などのクラスに分類し、どのテクニカル指標が予測に有効かを **SHAP 分析**によって定量的に明らかにします。

### 主な問い

- 急騰後の株価は翌日（t+1）にピークを迎えるか、翌々日（t+2）以降も続伸するか？
- Prime・Standard・Growth 各市場で予測難易度は異なるか？
- 予測に寄与する特徴量（テクニカル指標）は何か？

### 技術スタック

`Python` · `LightGBM` · `SHAP` · `scikit-learn` · `pandas` · `MySQL` · `JQuants API`

---

## Background / 研究背景

急騰株は短期間に大きなリターンをもたらす一方、即日反落（いわゆる「イナゴタワー」）のリスクも高く、適切な売買タイミングの判断が困難です。本研究では「急騰後の値動きを事前に予測できるか」という問いに対し、非線形機械学習モデル（LightGBM）と説明可能 AI 手法（SHAP）を組み合わせてアプローチしています。

---

## Repository Structure / フォルダ構成

```
.
├── notebooks/
│   ├── 01_data_collection.ipynb      # [参考実装] JQuants API でデータ取得・MySQL 保存
│   ├── 02_schema_check.ipynb         # [参考実装] DB スキーマ・データ品質確認
│   ├── 03_indicator_calc.ipynb       # [参考実装] テクニカル指標計算（EMA9, VWAP, RSI 等）
│   └── 04_lightgbm_model.ipynb       # [★メイン] LightGBM 学習・評価・SHAP 分析
├── data/
│   └── dummy/                        # 架空の合成ダミーデータ（実データの代替）
│       ├── event_dataset_t5_t10.csv
│       ├── event_dataset_t5_t10_features_raw.csv
│       ├── event_dataset_t5_t10_features_clipped.csv
│       ├── event_dataset_t5_t10_with_features.csv
│       ├── event_dataset_t10_t5.csv
│       ├── event_dataset_t10_t5_features_raw.csv
│       └── event_dataset_t10_t5_features_clipped.csv
├── generate_dummy_data.py            # ダミーデータ生成スクリプト
├── requirements.txt
└── LICENSE
```

> `notebooks/01〜03` は実 MySQL データベースおよび JQuants API への接続を必要とする**参考実装**です。  
> **ダミーデータのみで動作するメインノートブックは `04_lightgbm_model.ipynb`** です。

---

## Dataset Policy / データポリシー

| 項目 | 方針 |
|------|------|
| 実株価データ | **非公開**（JQuants API 利用規約による） |
| 実在銘柄コード | **非公開** |
| ダミーデータ | `data/dummy/` に収録（完全合成・乱数生成） |
| ダミー銘柄コード | 5桁の架空コード（例: `10010`）— 実在のTSE4桁コードとは意図的に異なる |

---

## Setup / 環境構築

```bash
# 1. リポジトリをクローン
git clone https://github.com/YOUR_USERNAME/japan-stock-surge-prediction-lightgbm.git
cd japan-stock-surge-prediction-lightgbm

# 2. 依存パッケージのインストール
pip install -r requirements.txt

# 3. ダミーデータの生成
python generate_dummy_data.py
```

### 実データを使う場合（オプション）

`.env` ファイル