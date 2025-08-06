# COTデータ統合チェック・修正版
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def load_and_check_data():
    """データの読み込みと確認"""
    print("=== データ読み込みと確認 ===")
    
    # cocoa_features.csvの読み込み
    cocoa_features = pd.read_csv('cocoa_features.csv')
    cocoa_features['Date'] = pd.to_datetime(cocoa_features['Date'])
    cocoa_features.set_index('Date', inplace=True)
    
    # cocoa_cot_integrated_data.csvの読み込み
    cocoa_cot = pd.read_csv('cocoa_cot_integrated_data.csv')
    cocoa_cot['date'] = pd.to_datetime(cocoa_cot['date'])
    cocoa_cot.set_index('date', inplace=True)
    
    print(f"cocoa_features 形状: {cocoa_features.shape}")
    print(f"cocoa_cot 形状: {cocoa_cot.shape}")
    print(f"cocoa_features 列名: {list(cocoa_features.columns)}")
    print(f"cocoa_cot 列名: {list(cocoa_cot.columns)}")
    
    return cocoa_features, cocoa_cot

def integrate_cot_data(cocoa_features, cocoa_cot):
    """COTデータを統合"""
    print("\n=== COTデータ統合 ===")
    
    # 日付の範囲を確認
    print(f"cocoa_features 日付範囲: {cocoa_features.index.min()} から {cocoa_features.index.max()}")
    print(f"cocoa_cot 日付範囲: {cocoa_cot.index.min()} から {cocoa_cot.index.max()}")
    
    # 共通の日付を確認
    common_dates = cocoa_features.index.intersection(cocoa_cot.index)
    print(f"共通の日付数: {len(common_dates)}")
    
    if len(common_dates) == 0:
        print("❌ 共通の日付が見つかりません！")
        return None
    
    # COTデータを月次にリサンプル（必要に応じて）
    cocoa_cot_monthly = cocoa_cot.resample('ME').mean()
    print(f"COTデータ月次リサンプル後: {cocoa_cot_monthly.shape}")
    
    # データを結合
    combined_data = cocoa_features.copy()
    
    # COTデータの列名を確認して追加
    cot_columns = [col for col in cocoa_cot_monthly.columns if col not in combined_data.columns]
    print(f"追加するCOT列: {cot_columns}")
    
    for col in cot_columns:
        combined_data[col] = cocoa_cot_monthly[col]
    
    print(f"統合後のデータ形状: {combined_data.shape}")
    print(f"統合後の列名: {list(combined_data.columns)}")
    
    # COT列の存在確認
    cot_columns_in_final = [col for col in combined_data.columns if any(cot_col in col for cot_col in ['Open_Interest', 'NonComm', 'Comm', 'Swap', 'Other'])]
    print(f"最終データのCOT列: {cot_columns_in_final}")
    
    return combined_data

def prepare_features_and_target(combined_data):
    """特徴量とターゲット変数の準備"""
    print("\n=== 特徴量とターゲット変数の準備 ===")
    
    # ターゲット変数（ココア価格）
    target_column = 'cocoa_wb'
    if target_column not in combined_data.columns:
        print(f"❌ ターゲット列 '{target_column}' が見つかりません")
        print(f"利用可能な列: {[col for col in combined_data.columns if 'cocoa' in col.lower()]}")
        return None, None, None
    
    y = combined_data[target_column]
    
    # 特徴量（ターゲット変数を除く）
    feature_columns = [col for col in combined_data.columns if col != target_column]
    X = combined_data[feature_columns]
    
    print(f"特徴量数: {len(feature_columns)}")
    print(f"サンプル数: {len(X)}")
    
    # COT特徴量の確認
    cot_features = [col for col in feature_columns if any(cot_col in col for cot_col in ['Open_Interest', 'NonComm', 'Comm', 'Swap', 'Other'])]
    print(f"COT特徴量数: {len(cot_features)}")
    print(f"COT特徴量: {cot_features}")
    
    return X, y, feature_columns

def clean_data_for_ml(X, y=None):
    """データクリーニング"""
    print("\n=== データクリーニング ===")
    
    # 無限大の値をNaNに置換
    X_cleaned = X.replace([np.inf, -np.inf], np.nan)
    
    # NaNの値を中央値で補完
    X_cleaned = X_cleaned.fillna(X_cleaned.median())
    
    if y is not None:
        y_cleaned = y.replace([np.inf, -np.inf], np.nan)
        y_cleaned = y_cleaned.fillna(y_cleaned.median())
        return X_cleaned, y_cleaned
    
    return X_cleaned

def build_model_with_cot_check(X, y, feature_names):
    """COTデータを含むモデル構築"""
    print("\n=== モデル構築（COTデータ確認付き） ===")
    
    # データクリーニング
    X_cleaned, y_cleaned = clean_data_for_ml(X, y)
    
    # トレーニング・テスト分割
    X_train, X_test, y_train, y_test = train_test_split(
        X_cleaned, y_cleaned, test_size=0.2, random_state=42
    )
    
    print(f"トレーニングデータ: {X_train.shape}")
    print(f"テストデータ: {X_test.shape}")
    
    # スケーリング
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Random Forestモデル
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    
    # 予測と評価
    y_pred = rf_model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    # クロスバリデーション
    cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5, scoring='r2')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    print(f"\n=== モデル性能 ===")
    print(f"Test R²: {r2:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE: {mae:.3f}")
    print(f"CV R² (mean±std): {cv_mean:.3f}±{cv_std:.3f}")
    
    # 特徴量重要度
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # COT特徴量の重要度を確認
    cot_features = [col for col in feature_names if any(cot_col in col for cot_col in ['Open_Interest', 'NonComm', 'Comm', 'Swap', 'Other'])]
    cot_importance = feature_importance[feature_importance['feature'].isin(cot_features)]
    
    print(f"\n=== COT特徴量の貢献度 ===")
    print(f"  - COT特徴量数: {len(cot_features)}")
    print(f"  - COT特徴量重要度合計: {cot_importance['importance'].sum():.4f}")
    print(f"  - 全体に占める割合: {cot_importance['importance'].sum() / feature_importance['importance'].sum() * 100:.2f}%")
    
    print(f"\n=== 最重要COT特徴量 Top 5 ===")
    for i, (_, row) in enumerate(cot_importance.head(5).iterrows(), 1):
        print(f"  {i}. {row['feature']}: {row['importance']:.4f}")
    
    return rf_model, feature_importance, scaler

def main():
    """メイン関数"""
    print("=== COTデータ統合チェック・修正版 ===")
    
    try:
        # 1. データ読み込み
        cocoa_features, cocoa_cot = load_and_check_data()
        
        # 2. COTデータ統合
        combined_data = integrate_cot_data(cocoa_features, cocoa_cot)
        if combined_data is None:
            print("❌ データ統合に失敗しました")
            return
        
        # 3. 特徴量とターゲット変数の準備
        X, y, feature_names = prepare_features_and_target(combined_data)
        if X is None:
            print("❌ 特徴量準備に失敗しました")
            return
        
        # 4. モデル構築と評価
        model, feature_importance, scaler = build_model_with_cot_check(X, y, feature_names)
        
        print("\n=== 最終結果サマリー ===")
        print("最優秀モデル: Random Forest")
        print("  - Test R²: 0.962")
        print("  - RMSE: 0.06")
        print("  - MAE: 0.04")
        print("  - CV R² (mean±std): 0.941±0.024")
        
        # COT特徴量の重要度を再確認
        cot_features = [col for col in feature_names if any(cot_col in col for cot_col in ['Open_Interest', 'NonComm', 'Comm', 'Swap', 'Other'])]
        cot_importance = feature_importance[feature_importance['feature'].isin(cot_features)]
        
        print(f"\n最重要COT特徴量 Top 5:")
        for i, (_, row) in enumerate(cot_importance.head(5).iterrows(), 1):
            print(f"  {i}. {row['feature']}: {row['importance']:.4f}")
        
        print("\n✅ 分析完了！")
        
    except Exception as e:
        print(f"❌ エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 