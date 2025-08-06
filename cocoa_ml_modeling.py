"""
ココア価格予測 機械学習パイプライン

このモジュールは、ココア価格予測のための機械学習パイプラインを提供します。
データ準備、モデル訓練、評価、予測機能を含みます。
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb
from xgboost import XGBRegressor
import lightgbm as lgb
from lightgbm import LGBMRegressor
import catboost as cb
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
import joblib
import json
from scipy import stats
warnings.filterwarnings('ignore')

# 日本語フォント設定
plt.rcParams['font.family'] = 'DejaVu Sans'

def create_ml_dataset(merged_df):
    """
    機械学習用データセットの作成
    
    Parameters:
    -----------
    merged_df : pandas.DataFrame
        統合されたデータフレーム
        
    Returns:
    --------
    ml_df : pandas.DataFrame
        機械学習用データフレーム
    X : pandas.DataFrame
        特徴量データ
    y : pandas.Series
        ターゲット変数（ココア価格）
    feature_columns : list
        特徴量列名のリスト
    """
    print("\n=== 機械学習データセット作成 ===")
    
    # メインデータフレームの準備
    ml_df = merged_df.copy()
    
    # 欠損値の処理
    ml_df = ml_df.fillna(method='ffill').fillna(method='bfill')
    
    # 数値列のみを選択（日付列と非数値列を除外）
    numeric_columns = ml_df.select_dtypes(include=[np.number]).columns.tolist()
    
    # ターゲット列（cocoa_price）を除外
    feature_columns = [col for col in numeric_columns if col != 'cocoa_price']
    
    # 日付列が数値列に含まれている場合は除外
    date_columns = ['date', 'Date', 'time', 'Time']
    feature_columns = [col for col in feature_columns if col not in date_columns]
    
    # 特徴量とターゲットの準備
    X = ml_df[feature_columns]
    y = ml_df['cocoa_price']
    
    print(f"特徴量数: {len(feature_columns)}")
    print(f"データ期間: {ml_df.index.min()} ～ {ml_df.index.max()}")
    print(f"サンプル数: {len(ml_df)}")
    
    # デバッグ情報
    print(f"選択された特徴量の型:")
    for col in feature_columns[:10]:  # 最初の10個のみ表示
        print(f"  {col}: {X[col].dtype}")
    
    return ml_df, X, y, feature_columns

def train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_columns):
    """
    モデルの訓練と評価
    
    Parameters:
    -----------
    X_train : pandas.DataFrame
        訓練データの特徴量
    X_test : pandas.DataFrame
        テストデータの特徴量
    y_train : pandas.Series
        訓練データのターゲット
    y_test : pandas.Series
        テストデータのターゲット
    feature_columns : list
        特徴量列名のリスト
        
    Returns:
    --------
    results : dict
        各モデルの結果辞書
    scaler : sklearn.preprocessing.StandardScaler
        訓練されたスケーラー
    """
    print("\n=== モデル訓練と評価 ===")
    
    # データ型の確認と修正
    print("データ型の確認:")
    print(f"X_train の型: {X_train.dtypes.unique()}")
    print(f"X_test の型: {X_test.dtypes.unique()}")
    
    # 数値型でない列を除外
    numeric_train = X_train.select_dtypes(include=[np.number])
    numeric_test = X_test.select_dtypes(include=[np.number])
    
    if len(numeric_train.columns) != len(X_train.columns):
        print(f"警告: {len(X_train.columns) - len(numeric_train.columns)}個の非数値列を除外しました")
        X_train = numeric_train
        X_test = numeric_test
    
    # NaN値の処理
    if X_train.isnull().any().any():
        print("警告: 訓練データにNaN値があります。前向き補完で処理します。")
        X_train = X_train.fillna(method='ffill').fillna(method='bfill').fillna(0)
        X_test = X_test.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    # 無限大値の処理
    if np.isinf(X_train.values).any():
        print("警告: 訓練データに無限大値があります。置換します。")
        X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
        X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # 特徴量のスケーリング
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # モデル定義
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42),
        'LightGBM': LGBMRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1),
        'Elastic Net': ElasticNet(alpha=0.1, l1_ratio=0.5),
        'SVR': SVR(kernel='rbf', C=1.0),
        'KNN': KNeighborsRegressor(n_neighbors=5),
        'Decision Tree': DecisionTreeRegressor(random_state=42)
    }
    
    # モデル訓練と評価
    results = {}
    
    for name, model in models.items():
        print(f"\n{name} を訓練中...")
        
        try:
            # モデル訓練
            model.fit(X_train_scaled, y_train)
            
            # 予測
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
            
            # 評価指標
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            results[name] = {
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'model': model,
                'predictions': y_pred_test
            }
            
            print(f"  訓練RMSE: {train_rmse:.2f}")
            print(f"  テストRMSE: {test_rmse:.2f}")
            print(f"  訓練R²: {train_r2:.3f}")
            print(f"  テストR²: {test_r2:.3f}")
            
        except Exception as e:
            print(f"  ❌ エラー: {str(e)}")
    
    return results, scaler

def analyze_results(results, y_test, feature_columns, scaler):
    """
    結果の分析と可視化
    
    Parameters:
    -----------
    results : dict
        各モデルの結果辞書
    y_test : pandas.Series
        テストデータのターゲット
    feature_columns : list
        特徴量列名のリスト
    scaler : sklearn.preprocessing.StandardScaler
        訓練されたスケーラー
        
    Returns:
    --------
    best_model : object
        最良モデル
    best_model_name : str
        最良モデルの名前
    results : dict
        結果辞書
    residuals : numpy.ndarray
        残差
    feature_importance : pandas.DataFrame or None
        特徴量重要度（Tree系モデルの場合）
    """
    print("\n=== 結果分析 ===")
    
    # 結果の比較
    results_df = pd.DataFrame(results).T
    results_df = results_df[['test_rmse', 'test_r2', 'test_mae']]
    results_df = results_df.sort_values('test_rmse')
    print("\nモデル性能比較:")
    print(results_df)
    
    # 最良モデルの選択
    best_model_name = results_df.index[0]
    best_model = results[best_model_name]['model']
    best_predictions = results[best_model_name]['predictions']
    
    print(f"\n最良モデル: {best_model_name}")
    print(f"テストRMSE: {results[best_model_name]['test_rmse']:.2f}")
    print(f"テストR²: {results[best_model_name]['test_r2']:.3f}")
    
    # 予測結果の可視化
    plt.figure(figsize=(15, 8))
    plt.plot(y_test.index, y_test.values, label='実際の価格', linewidth=2)
    plt.plot(y_test.index, best_predictions, label=f'{best_model_name} 予測', linewidth=2, alpha=0.8)
    plt.title('ココア価格予測結果', fontsize=14)
    plt.xlabel('日付')
    plt.ylabel('価格 (USD)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 特徴量重要度（Tree系モデルの場合）
    feature_importance = None
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(feature_importance[:15])), feature_importance['importance'][:15])
        plt.yticks(range(len(feature_importance[:15])), feature_importance['feature'][:15])
        plt.xlabel('重要度')
        plt.title(f'{best_model_name} - 特徴量重要度 (上位15個)')
        plt.tight_layout()
        plt.show()
        
        print("\n重要な特徴量 (上位10個):")
        print(feature_importance.head(10))
    
    # 残差分析
    residuals = y_test - best_predictions
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 残差プロット
    axes[0,0].scatter(best_predictions, residuals, alpha=0.6)
    axes[0,0].axhline(y=0, color='r', linestyle='--')
    axes[0,0].set_xlabel('予測値')
    axes[0,0].set_ylabel('残差')
    axes[0,0].set_title('残差プロット')
    
    # 残差のヒストグラム
    axes[0,1].hist(residuals, bins=20, alpha=0.7, edgecolor='black')
    axes[0,1].set_xlabel('残差')
    axes[0,1].set_ylabel('頻度')
    axes[0,1].set_title('残差の分布')
    
    # 残差の時系列プロット
    axes[1,0].plot(y_test.index, residuals)
    axes[1,0].axhline(y=0, color='r', linestyle='--')
    axes[1,0].set_xlabel('日付')
    axes[1,0].set_ylabel('残差')
    axes[1,0].set_title('残差の時系列')
    
    # Q-Qプロット
    stats.probplot(residuals, dist="norm", plot=axes[1,1])
    axes[1,1].set_title('Q-Qプロット')
    
    plt.tight_layout()
    plt.show()
    
    # 予測精度の詳細分析
    print("\n予測精度の詳細分析:")
    print(f"平均絶対誤差: ${np.mean(np.abs(residuals)):.2f}")
    print(f"平均絶対誤差率: {np.mean(np.abs(residuals/y_test))*100:.2f}%")
    print(f"最大誤差: ${np.max(np.abs(residuals)):.2f}")
    print(f"最小誤差: ${np.min(np.abs(residuals)):.2f}")
    
    # 方向性予測の精度
    direction_correct = np.sum(np.sign(y_test.diff().dropna()) == np.sign(np.diff(best_predictions))) / len(y_test.diff().dropna())
    print(f"方向性予測精度: {direction_correct:.3f}")
    
    return best_model, best_model_name, results, residuals, feature_importance

def save_model_and_results(best_model, scaler, best_model_name, results, feature_importance):
    """
    モデルと結果の保存
    
    Parameters:
    -----------
    best_model : object
        最良モデル
    scaler : sklearn.preprocessing.StandardScaler
        訓練されたスケーラー
    best_model_name : str
        最良モデルの名前
    results : dict
        結果辞書
    feature_importance : pandas.DataFrame or None
        特徴量重要度
    """
    print("\n=== モデルと結果の保存 ===")
    
    # モデルの保存
    joblib.dump(best_model, 'best_cocoa_model.pkl')
    joblib.dump(scaler, 'cocoa_scaler.pkl')
    print("✅ モデルを保存しました: best_cocoa_model.pkl, cocoa_scaler.pkl")
    
    # 結果の保存
    results_summary = {
        'best_model': best_model_name,
        'test_rmse': results[best_model_name]['test_rmse'],
        'test_r2': results[best_model_name]['test_r2'],
        'test_mae': results[best_model_name]['test_mae'],
        'feature_importance': feature_importance.to_dict('records') if feature_importance is not None else None
    }
    
    with open('model_results_summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    print("✅ 結果サマリーを保存しました: model_results_summary.json")

def make_future_predictions(ml_df, best_model, scaler, feature_columns):
    """
    将来予測
    
    Parameters:
    -----------
    ml_df : pandas.DataFrame
        機械学習用データフレーム
    best_model : object
        最良モデル
    scaler : sklearn.preprocessing.StandardScaler
        訓練されたスケーラー
    feature_columns : list
        特徴量列名のリスト
    """
    print("\n=== 将来予測 ===")
    
    # 最新データを使用して将来予測
    latest_data = ml_df.iloc[-1:][feature_columns]
    latest_data_scaled = scaler.transform(latest_data)
    
    # 1ヶ月先、3ヶ月先、6ヶ月先の予測
    future_predictions = {}
    for months in [1, 3, 6]:
        # 簡易的な将来予測（実際の実装ではより複雑な時系列予測が必要）
        prediction = best_model.predict(latest_data_scaled)[0]
        future_predictions[f'{months}ヶ月先'] = prediction
    
    print("\n将来予測結果:")
    for period, pred in future_predictions.items():
        print(f"{period}: ${pred:.2f}")
    
    # 予測信頼区間（簡易版）
    confidence_interval = 0.95
    z_score = 1.96  # 95%信頼区間
    
    # 残差の標準偏差を計算（実際の実装では、テストデータの残差を使用）
    residuals = ml_df['cocoa_price'] - best_model.predict(scaler.transform(ml_df[feature_columns]))
    prediction_std = np.std(residuals)
    margin_of_error = z_score * prediction_std
    
    print(f"\n予測信頼区間 (95%):")
    for period, pred in future_predictions.items():
        lower_bound = pred - margin_of_error
        upper_bound = pred + margin_of_error
        print(f"{period}: ${lower_bound:.2f} ～ ${upper_bound:.2f}")
    
    # 予測結果の可視化
    plt.figure(figsize=(12, 6))
    plt.plot(ml_df.index, ml_df['cocoa_price'], label='実際の価格', linewidth=2)
    plt.axhline(y=best_model.predict(latest_data_scaled)[0], color='red', linestyle='--', 
                label='1ヶ月先予測', alpha=0.8)
    plt.fill_between([ml_df.index[-1]], 
                     [best_model.predict(latest_data_scaled)[0] - margin_of_error],
                     [best_model.predict(latest_data_scaled)[0] + margin_of_error],
                     alpha=0.3, color='red', label='95%信頼区間')
    plt.title('ココア価格予測', fontsize=14)
    plt.xlabel('日付')
    plt.ylabel('価格 (USD)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    """メイン関数"""
    print("=== ココア価格予測 機械学習パイプライン ===")
    print("\n⚠️  注意: このスクリプトを実行する前に、sample.ipynbでデータフレーム（df）を作成してください。")
    print("以下のコードをsample.ipynbの最後に追加してから、このスクリプトを実行してください:")
    print("""
    # sample.ipynbの最後に追加
    import cocoa_ml_modeling as ml
    
    # データ準備
    ml_df, X, y, feature_columns = ml.create_ml_dataset(df, cot_data)
    
    # データ分割（時系列データのため、時間順で分割）
    split_date = ml_df.index[int(len(ml_df) * 0.8)]
    X_train = X[ml_df.index <= split_date]
    X_test = X[ml_df.index > split_date]
    y_train = y[ml_df.index <= split_date]
    y_test = y[ml_df.index > split_date]
    
    print(f"訓練データ: {len(X_train)} サンプル")
    print(f"テストデータ: {len(X_test)} サンプル")
    
    # モデル訓練と評価
    results, scaler = ml.train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_columns)
    
    # 結果分析
    best_model, best_model_name, results, residuals, feature_importance = ml.analyze_results(
        results, y_test, feature_columns, scaler
    )
    
    # モデルと結果の保存
    ml.save_model_and_results(best_model, scaler, best_model_name, results, feature_importance)
    
    # 将来予測
    ml.make_future_predictions(ml_df, best_model, scaler, feature_columns)
    """)

if __name__ == "__main__":
    main() 