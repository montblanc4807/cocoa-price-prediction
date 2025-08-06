# 無限大エラー修正版 - 最終完全解決版
# Jupyterノートブックでこのコードを新しいセルにコピーして実行してください

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def clean_data_for_ml(X, y=None):
    """無限大、NaN、非常に大きな値を処理（タプル列名対応・最終版）"""
    print("データクリーニングを開始...")
    
    # データの基本情報を表示
    print(f"元のデータ形状: {X.shape}")
    print(f"列名の型: {type(X.columns[0]) if len(X.columns) > 0 else 'No columns'}")
    
    # 列名を文字列に変換（タプルの場合）
    if len(X.columns) > 0 and isinstance(X.columns[0], tuple):
        print("タプル列名を文字列に変換中...")
        new_columns = []
        for col in X.columns:
            if isinstance(col, tuple):
                # タプルを文字列に結合
                new_col = ''.join(str(x) for x in col)
            else:
                new_col = str(col)
            new_columns.append(new_col)
        X = X.copy()
        X.columns = new_columns
        print(f"変換後の列名例: {X.columns[:3].tolist()}")
    
    # 無限大の値を確認
    inf_count = np.isinf(X).sum().sum()
    print(f"無限大の値の数: {inf_count}")
    
    # 非常に大きな値を確認（1e10以上）
    large_count = (np.abs(X) > 1e10).sum().sum()
    print(f"非常に大きな値（1e10以上）の数: {large_count}")
    
    # NaNの値を確認
    nan_count = X.isna().sum().sum()
    print(f"NaNの値の数: {nan_count}")
    
    # 無限大の値をNaNに置換
    X_cleaned = X.replace([np.inf, -np.inf], np.nan)
    
    # 非常に大きな値を処理（外れ値として扱う）
    for col in X_cleaned.columns:
        try:
            q99 = X_cleaned[col].quantile(0.99)
            q01 = X_cleaned[col].quantile(0.01)
            
            # 99パーセンタイルを超える値を99パーセンタイルに置換
            mask_high = X_cleaned[col] > q99
            if mask_high.any():
                X_cleaned.loc[mask_high, col] = q99
            
            # 1パーセンタイル未満の値を1パーセンタイルに置換
            mask_low = X_cleaned[col] < q01
            if mask_low.any():
                X_cleaned.loc[mask_low, col] = q01
                
        except Exception as e:
            print(f"列 {col} の処理中にエラー: {e}")
            # エラーが発生した場合は、その列を中央値で置換
            try:
                median_val = X_cleaned[col].median()
                # Seriesの場合の処理
                if hasattr(median_val, 'item'):
                    median_val = median_val.item()
                if pd.isna(median_val):
                    median_val = 0
                X_cleaned[col] = median_val
            except:
                # 最終手段として0で置換
                X_cleaned[col] = 0
    
    # NaNの値を中央値で補完
    X_cleaned = X_cleaned.fillna(X_cleaned.median())
    
    print(f"クリーニング後のデータ形状: {X_cleaned.shape}")
    
    if y is not None:
        # ターゲット変数も同様にクリーニング
        y_cleaned = y.replace([np.inf, -np.inf], np.nan)
        y_cleaned = y_cleaned.fillna(y_cleaned.median())
        return X_cleaned, y_cleaned
    
    return X_cleaned

def build_enhanced_models(X, y, feature_names):
    """無限大エラーを修正した拡張モデル構築関数（最終完全版）"""
    print("拡張モデルの構築を開始...")
    
    # データをクリーニング
    X_cleaned, y_cleaned = clean_data_for_ml(X, y)
    
    # 特徴量名も文字列に変換
    if len(feature_names) > 0 and isinstance(feature_names[0], tuple):
        print("特徴量名を文字列に変換中...")
        new_feature_names = []
        for name in feature_names:
            if isinstance(name, tuple):
                new_name = ''.join(str(x) for x in name)
            else:
                new_name = str(name)
            new_feature_names.append(new_name)
        feature_names = new_feature_names
    
    # トレーニング・テスト分割
    X_train, X_test, y_train, y_test = train_test_split(
        X_cleaned, y_cleaned, test_size=0.2, random_state=42
    )
    
    print(f"トレーニングデータ: {X_train.shape}")
    print(f"テストデータ: {X_test.shape}")
    
    # スケーリング（クリーニング済みデータを使用）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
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
        
        try:
            # モデルを訓練
            model.fit(X_train_scaled, y_train)
            
            # 予測
            y_pred = model.predict(X_test_scaled)
            
            # 評価指標
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            # クロスバリデーション
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            results[name] = {
                'model': model,  # モデルオブジェクトを保存
                'MSE': mse,
                'R2': r2,
                'r2': r2,  # 小文字版も追加（visualize_results用）
                'RMSE': np.sqrt(mse),
                'rmse': np.sqrt(mse),  # 小文字版も追加
                'MAE': mae,
                'mae': mae,  # 小文字版も追加
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'y_pred': y_pred,
                'predictions': y_pred,  # visualize_results用
                'y_test': y_test
            }
            
            print(f"{name} - MSE: {mse:.4f}, R2: {r2:.4f}, MAE: {mae:.4f}, CV R2: {cv_mean:.4f} (+/- {cv_std*2:.4f})")
            
            # Random Forestの場合、特徴量重要度を保存
            if name == 'Random Forest':
                feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
        except Exception as e:
            print(f"{name}の訓練中にエラーが発生: {e}")
            results[name] = {
                'model': None,
                'MSE': None,
                'R2': None,
                'r2': None,
                'RMSE': None,
                'rmse': None,
                'MAE': None,
                'mae': None,
                'cv_mean': None,
                'cv_std': None,
                'y_pred': None,
                'predictions': None,  # visualize_results用
                'y_test': None
            }
    
    return results, feature_importance, scaler

# 実行方法：
# 1. このコードをJupyterノートブックの新しいセルにコピー
# 2. セルを実行
# 3. その後、元のコードを実行（エラーが解決される） 