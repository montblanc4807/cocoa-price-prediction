import pandas as pd
import numpy as np
from datetime import datetime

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

def analyze_cot_correlation(merged_df):
    """
    COTデータとココア価格の相関分析
    
    Args:
        merged_df: 統合されたデータフレーム
    
    Returns:
        correlations: 相関分析結果
    """
    print("=== COTデータ相関分析 ===")
    
    # 相関分析対象の列
    price_cols = ['cocoa_wb', 'cocoa_pct_change']
    cot_cols = ['Open_Interest', 'NonComm_Long', 'NonComm_Short', 'Comm_Long', 'Comm_Short']
    
    # 相関行列を計算
    correlation_data = merged_df[price_cols + cot_cols].corr()
    
    # ココア価格とCOTデータの相関を抽出
    price_cot_corr = correlation_data.loc[price_cols, cot_cols]
    
    print("ココア価格とCOTデータの相関:")
    print(price_cot_corr)
    
    return price_cot_corr

def main():
    """
    メイン関数
    """
    try:
        # 1. メインデータの読み込み
        print("メインデータを読み込み中...")
        main_df = pd.read_csv('cocoa_features.csv')
        print(f"メインデータ形状: {main_df.shape}")
        print(f"メインデータ列: {list(main_df.columns)}")
        
        # 2. COTデータの読み込み
        print("COTデータを読み込み中...")
        cot_df = pd.read_csv('cocoa_cot_integrated_data.csv')
        print(f"COTデータ形状: {cot_df.shape}")
        print(f"COTデータ列: {list(cot_df.columns)}")
        
        # 3. データセットの統合
        merged_df = integrate_cot_with_existing_data_fixed(main_df, cot_df)
        
        if merged_df.empty:
            print("❌ データ統合に失敗しました")
            return None, None, None
        
        # 4. COTデータの相関分析
        correlations = analyze_cot_correlation(merged_df)
        
        # 5. 結果の保存
        merged_df.to_csv('merged_cocoa_cot_data.csv', index=False)
        print("✅ 統合データを 'merged_cocoa_cot_data.csv' に保存しました")
        
        return merged_df, correlations, None
        
    except Exception as e:
        print(f"❌ エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None

if __name__ == "__main__":
    merged_df, results, feature_importance = main() 