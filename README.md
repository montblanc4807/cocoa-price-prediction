# ココア価格予測プロジェクト

このプロジェクトは、ココア価格の予測を目的とした包括的なデータ分析と機械学習パイプラインです。

## 概要

- **目的**: ココア価格の将来予測
- **データソース**: Yahoo Finance、CFTC、気象データ
- **手法**: 機械学習（Random Forest、XGBoost、LightGBM等）
- **特徴量**: 価格データ、COTデータ、気象データ

## プロジェクト構造

```
cocoa/
├── sample.ipynb                    # メインの分析ノートブック
├── cocoa_ml_modeling.py           # 機械学習パイプライン
├── requirements.txt                # 依存関係
├── README.md                      # このファイル
└── .gitignore                     # Git除外設定
```

## セットアップ

### 1. リポジトリのクローン
```bash
git clone <repository-url>
cd cocoa
```

### 2. 仮想環境の作成とアクティベート
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. 依存関係のインストール
```bash
pip install -r requirements.txt
```

## 使用方法

### 1. データ分析の実行
Jupyter Notebookを起動して`sample.ipynb`を実行：
```bash
jupyter notebook sample.ipynb
```

### 2. 機械学習パイプラインの実行
```python
import cocoa_ml_modeling as ml

# データ準備
ml_df, X, y, feature_columns = ml.create_ml_dataset(merged_df)

# データ分割
split_date = ml_df.index[int(len(ml_df) * 0.8)]
X_train = X[ml_df.index <= split_date]
X_test = X[ml_df.index > split_date]
y_train = y[ml_df.index <= split_date]
y_test = y[ml_df.index > split_date]

# モデル訓練と評価
results, scaler = ml.train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_columns)

# 結果分析
best_model, best_model_name, results, residuals, feature_importance = ml.analyze_results(
    results, y_test, feature_columns, scaler
)
```

## データソース

### 1. 価格データ（Yahoo Finance）
- ココア価格（CC=F）
- 金価格（GC=F）
- 銀価格（SI=F）
- 原油価格（CL=F）
- オレンジジュース価格（OJ=F）
- 生牛価格（LE=F）
- 為替レート（EURUSD=X）

### 2. CFTCデータ
- ココア先物の建玉データ
- 投機筋・商業筋のポジション情報
- オープンインタレスト

### 3. 気象データ
- コートジボワール（アビジャン）の気温・降水量
- ガーナ（アクラ）の気温・降水量

## 特徴量エンジニアリング

### 価格関連特徴量
- 価格変動率（1ヶ月、3ヶ月、6ヶ月、12ヶ月）
- 移動平均（3ヶ月、6ヶ月、12ヶ月）
- ボラティリティ指標
- 季節性特徴量

### COT関連特徴量
- ネットポジション（投機筋、商業筋）
- ポジション比率
- 建玉比率
- 移動平均とトレンド

### 気象関連特徴量
- 気温・降水量のアノマリー
- 移動平均
- 累積降水量
- 標準化降水指数

## 機械学習モデル

以下のモデルを比較・評価：
- Random Forest
- XGBoost
- LightGBM
- Gradient Boosting
- Ridge Regression
- Lasso Regression
- Elastic Net
- SVR
- KNN
- Decision Tree

## 評価指標

- RMSE（平均二乗誤差の平方根）
- R²（決定係数）
- MAE（平均絶対誤差）
- 方向性予測精度

## 結果

モデルの性能と予測結果は以下のファイルに保存されます：
- `best_cocoa_model.pkl`: 最良モデル
- `cocoa_scaler.pkl`: スケーラー
- `model_results_summary.json`: 結果サマリー

## ライセンス

このプロジェクトはMITライセンスの下で公開されています。

## 貢献

プルリクエストやイシューの報告を歓迎します。

## 連絡先

質問や提案がある場合は、イシューを作成してください。 