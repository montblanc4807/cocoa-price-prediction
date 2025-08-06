# データクリーニングと修正されたモデル構築のためのコードセル

# 必要なライブラリのインポート
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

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

def build_enhanced_models_fixed(X, y, feature_names):
    """
    修正されたbuild_enhanced_models関数
    """
    print("拡張モデルの構築を開始...")
    
    # データをクリーニング
    X_cleaned, y_cleaned = clean_data_for_ml(X, y)
    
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

# メイン実行部分（既存のmain関数を修正）
def main_fixed():
    """
    修正されたメイン関数
    """
    # 既存のデータ読み込みと前処理コードはそのまま使用
    # ただし、build_enhanced_modelsの呼び出しを修正
    
    # ここで既存のデータ準備コードを実行
    # ...
    
    # 修正された関数を使用
    results, feature_importance, scaler = build_enhanced_models_fixed(X, y, X.columns.tolist())
    
    return merged_df, results, feature_importance

# 実行例
if __name__ == "__main__":
    merged_df, results, feature_importance = main_fixed() 

# 修正版の統合関数
def integrate_cot_with_existing_data_fixed(main_df, result_df):
    """
    COTデータとメインデータを統合する関数（修正版）
    Noneを返さないように修正
    """
    try:
        print("=== データ統合開始 ===")
        
        # 入力データの確認
        if main_df is None:
            print("エラー: main_dfがNoneです")
            return pd.DataFrame()  # 空のDataFrameを返す
        
        if result_df is None:
            print("エラー: result_dfがNoneです")
            return main_df.copy()  # main_dfのコピーを返す
        
        print(f"main_df shape: {main_df.shape}")
        print(f"result_df shape: {result_df.shape}")
        
        # main_dfのコピーを作成
        merged_df = main_df.copy()
        
        # 日付列の確認と処理
        main_date_col = None
        for col in merged_df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                main_date_col = col
                break
        
        if main_date_col is None:
            print("警告: 日付列が見つかりません。最初の列を使用します。")
            main_date_col = merged_df.columns[0]
        
        print(f"使用する日付列: {main_date_col}")
        
        # 日付をdatetime型に変換
        merged_df[main_date_col] = pd.to_datetime(merged_df[main_date_col], errors='coerce')
        
        # 無効な日付を削除
        merged_df = merged_df.dropna(subset=[main_date_col])
        
        if len(merged_df) == 0:
            print("エラー: 有効な日付データがありません")
            return pd.DataFrame()
        
        print(f"統合前メインデータ期間: {merged_df[main_date_col].min()} ～ {merged_df[main_date_col].max()}")
        
        # result_dfの日付列を確認
        cot_date_col = None
        for col in result_df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                cot_date_col = col
                break
        
        if cot_date_col is None:
            print("警告: result_dfに日付列が見つかりません。最初の列を使用します。")
            cot_date_col = result_df.columns[0]
        
        print(f"result_dfの日付列: {cot_date_col}")
        
        # result_dfの日付をdatetime型に変換
        result_df[cot_date_col] = pd.to_datetime(result_df[cot_date_col], errors='coerce')
        result_df = result_df.dropna(subset=[cot_date_col])
        
        if len(result_df) == 0:
            print("警告: result_dfに有効な日付データがありません。main_dfのみを返します。")
            return merged_df
        
        print(f"result_df期間: {result_df[cot_date_col].min()} ～ {result_df[cot_date_col].max()}")
        
        # 統合用の日付列を作成
        merged_df['date'] = pd.to_datetime(merged_df[main_date_col])
        result_df['date'] = pd.to_datetime(result_df[cot_date_col])
        
        # 月次データに変換（必要に応じて）
        if len(merged_df) > 0 and len(result_df) > 0:
            # 月の最終日付に統一
            merged_df['date'] = merged_df['date'] + pd.offsets.MonthEnd(0)
            result_df['date'] = result_df['date'] + pd.offsets.MonthEnd(0)
            
            # 重複を削除
            merged_df = merged_df.drop_duplicates(subset=['date'])
            result_df = result_df.drop_duplicates(subset=['date'])
            
            # 統合
            merged_df = pd.merge(merged_df, result_df, on='date', how='left')
            
            print(f"統合後のデータ期間: {merged_df['date'].min()} ～ {merged_df['date'].max()}")
            print(f"統合後のデータ形状: {merged_df.shape}")
            
            # 欠損データの確認
            cot_columns = [col for col in result_df.columns if col != 'date']
            if cot_columns:
                missing_data = merged_df[cot_columns].isnull().sum()
                print("欠損データ:")
                for col, missing in missing_data.items():
                    if missing > 0:
                        print(f"  {col}: {missing}行 ({missing/len(merged_df)*100:.1f}%)")
            
            # 有効なCOTデータがある行を確認
            if 'Open_Interest' in merged_df.columns:
                non_null_rows = merged_df[merged_df['Open_Interest'].notna()]
                print(f"有効なCOTデータがある行数: {len(non_null_rows)}")
        
        print("=== データ統合完了 ===")
        return merged_df
        
    except Exception as e:
        print(f"統合中にエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        # エラーが発生した場合はmain_dfのコピーを返す
        return main_df.copy() if main_df is not None else pd.DataFrame()

# 修正版のmerged_dfを作成
print("=== 修正版の統合を実行 ===")
merged_df = integrate_cot_with_existing_data_fixed(main_df, result_df)

# 結果を確認
print(f"\n=== 結果確認 ===")
print(f"merged_df type: {type(merged_df)}")
if merged_df is not None and not merged_df.empty:
    print(f"merged_df shape: {merged_df.shape}")
    print(f"merged_df columns: {list(merged_df.columns)}")
    print(f"merged_df head:")
    print(merged_df.head())
else:
    print("merged_dfが空またはNoneです")

# プロット用のデータが利用可能かチェック
if merged_df is not None and not merged_df.empty and 'cocoa_price' in merged_df.columns:
    print(f"\ncocoa_price列が利用可能です。データ数: {len(merged_df)}")
    print(f"cocoa_priceの範囲: {merged_df['cocoa_price'].min():.2f} ～ {merged_df['cocoa_price'].max():.2f}")
else:
    print("\n警告: cocoa_price列が利用できません")
    if merged_df is not None and not merged_df.empty:
        print(f"利用可能な列: {list(merged_df.columns)}") 