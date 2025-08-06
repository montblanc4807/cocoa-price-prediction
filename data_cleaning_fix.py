import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings

def clean_data_for_ml(X, y=None):
    """
    機械学習用のデータクリーニング関数
    無限大、NaN、非常に大きな値を処理
    """
    print("データクリーニングを開始...")
    
    # データの基本情報を表示
    print(f"元のデータ形状: {X.shape}")
    print(f"データ型: {X.dtypes}")
    
    # 無限大の値を確認
    inf_count = np.isinf(X).sum().sum()
    print(f"無限大の値の数: {inf_count}")
    
    # 非常に大きな値を確認（1e10以上）
    large_count = (np.abs(X) > 1e10).sum().sum()
    print(f"非常に大きな値（1e10以上）の数: {large_count}")
    
    # NaNの値を確認
    nan_count = X.isna().sum().sum()
    print(f"NaNの値の数: {nan_count}")
    
    # データの統計情報を表示
    print("\nデータの統計情報:")
    print(X.describe())
    
    # 無限大の値をNaNに置換
    X_cleaned = X.replace([np.inf, -np.inf], np.nan)
    
    # 非常に大きな値を処理（外れ値として扱う）
    # 各列の99パーセンタイルを計算
    for col in X_cleaned.columns:
        q99 = X_cleaned[col].quantile(0.99)
        q01 = X_cleaned[col].quantile(0.01)
        
        # 99パーセンタイルを超える値を99パーセンタイルに置換
        X_cleaned.loc[X_cleaned[col] > q99, col] = q99
        # 1パーセンタイル未満の値を1パーセンタイルに置換
        X_cleaned.loc[X_cleaned[col] < q01, col] = q01
    
    # NaNの値を中央値で補完
    X_cleaned = X_cleaned.fillna(X_cleaned.median())
    
    # 最終的なデータの確認
    print(f"\nクリーニング後のデータ形状: {X_cleaned.shape}")
    print("クリーニング後の統計情報:")
    print(X_cleaned.describe())
    
    # 無限大やNaNが残っていないか確認
    final_inf_count = np.isinf(X_cleaned).sum().sum()
    final_nan_count = X_cleaned.isna().sum().sum()
    print(f"\n最終確認 - 無限大: {final_inf_count}, NaN: {final_nan_count}")
    
    if y is not None:
        # ターゲット変数も同様にクリーニング
        y_cleaned = y.replace([np.inf, -np.inf], np.nan)
        y_cleaned = y_cleaned.fillna(y_cleaned.median())
        return X_cleaned, y_cleaned
    
    return X_cleaned

def safe_standard_scaler(X_train, X_test):
    """
    安全なStandardScalerの実装
    """
    # データをクリーニング
    X_train_cleaned = clean_data_for_ml(X_train)
    X_test_cleaned = clean_data_for_ml(X_test)
    
    # StandardScalerを適用
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_cleaned)
    X_test_scaled = scaler.transform(X_test_cleaned)
    
    return X_train_scaled, X_test_scaled, scaler

def build_enhanced_models_fixed(X, y, feature_names):
    """
    修正されたbuild_enhanced_models関数
    """
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    import warnings
    warnings.filterwarnings('ignore')
    
    print("拡張モデルの構築を開始...")
    
    # データをクリーニング
    X_cleaned, y_cleaned = clean_data_for_ml(X, y)
    
    # トレーニング・テスト分割
    X_train, X_test, y_train, y_test = train_test_split(
        X_cleaned, y_cleaned, test_size=0.2, random_state=42
    )
    
    print(f"トレーニングデータ: {X_train.shape}")
    print(f"テストデータ: {X_test.shape}")
    
    # 安全なスケーリング
    X_train_scaled, X_test_scaled, scaler = safe_standard_scaler(X_train, X_test)
    
    # モデル定義
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    feature_importance = None
    
    # モデルの訓練と評価
    for name, model in models.items():
        print(f"\n{name}を訓練中...")
        
        # モデルを訓練
        model.fit(X_train_scaled, y_train)
        
        # 予測
        y_pred = model.predict(X_test_scaled)
        
        # 評価指標
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'MSE': mse,
            'R2': r2,
            'RMSE': np.sqrt(mse)
        }
        
        print(f"{name} - MSE: {mse:.4f}, R2: {r2:.4f}")
        
        # Random Forestの場合、特徴量重要度を保存
        if name == 'Random Forest':
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
    
    return results, feature_importance, scaler 