import pandas as pd
import numpy as np
from datetime import datetime

def integrate_cot_with_existing_data(main_df, result_df):
    """
    COTデータを既存のメインデータと統合する関数（修正版）
    
    Args:
        main_df: メインデータ（cocoa_features.csvから読み込まれたデータ）
        result_df: COTデータ（cocoa_cot_integrated_data.csvから読み込まれたデータ）
    
    Returns:
        merged_df: 統合されたデータフレーム
    """
    print("=== データ統合プロセス開始（修正版） ===")
    
    # メインデータの日付列名を確認
    main_date_col = None
    if 'Date' in main_df.columns:
        main_date_col = 'Date'
    elif 'date' in main_df.columns:
        main_date_col = 'date'
    else:
        print("❌ エラー: メインデータに日付列が見つかりません")
        print(f"利用可能な列: {list(main_df.columns)}")
        return None
    
    # COTデータの日付列名を確認
    cot_date_col = None
    if 'date' in result_df.columns:
        cot_date_col = 'date'
    elif 'Date' in result_df.columns:
        cot_date_col = 'Date'
    else:
        print("❌ エラー: COTデータに日付列が見つかりません")
        print(f"利用可能な列: {list(result_df.columns)}")
        return None
    
    print(f"メインデータの日付列: {main_date_col}")
    print(f"COTデータの日付列: {cot_date_col}")
    
    # メインデータのコピーを作成
    merged_df = main_df.copy()
    
    # 日付列を確実にdatetime型に変換
    merged_df[main_date_col] = pd.to_datetime(merged_df[main_date_col])
    result_df[cot_date_col] = pd.to_datetime(result_df[cot_date_col])
    
    # メインデータの日付範囲をデバッグ表示
    print(f"統合前メインデータ期間: {merged_df[main_date_col].min()} ～ {merged_df[main_date_col].max()}")
    print(f"統合前COTデータ期間: {result_df[cot_date_col].min()} ～ {result_df[cot_date_col].max()}")
    
    # メインデータの日付を月次に調整（月末に統一）
    merged_df['date'] = pd.to_datetime(merged_df[main_date_col])
    
    # COTデータの日付を月次に調整（月末に統一）
    result_df['date'] = pd.to_datetime(result_df[cot_date_col])
    
    # COTデータを月次で集約（月末に統一）
    monthly_cot = result_df.groupby(result_df['date'].dt.to_period('M')).agg({
        'Open_Interest': 'mean',
        'NonComm_Long': 'mean',
        'NonComm_Short': 'mean',
        'Comm_Long': 'mean',
        'Comm_Short': 'mean',
        'NonReportable_Long': 'mean',
        'NonReportable_Short': 'mean',
        'Swap_Long': 'mean',
        'Swap_Short': 'mean',
        'Swap_Spread': 'mean',
        'Other_Long': 'mean',
        'Other_Short': 'mean',
        'Other_Spread': 'mean'
    }).reset_index()
    
    # Periodをdatetimeに変換し、月末に統一
    monthly_cot['date'] = monthly_cot['date'].dt.to_timestamp() + pd.offsets.MonthEnd(0)
    
    print(f"月次集約後のCOTデータ期間: {monthly_cot['date'].min()} ～ {monthly_cot['date'].max()}")
    
    # データを統合
    merged_df = pd.merge(merged_df, monthly_cot, on='date', how='left')
    
    print(f"統合後のデータ期間: {merged_df['date'].min()} ～ {merged_df['date'].max()}")
    print(f"統合後のデータ形状: {merged_df.shape}")
    
    # 欠損値の確認
    cot_columns = ['Open_Interest', 'NonComm_Long', 'NonComm_Short', 'Comm_Long', 'Comm_Short']
    missing_data = merged_df[cot_columns].isnull().sum()
    print(f"COTデータの欠損値: {missing_data.to_dict()}")
    
    # 非欠損値の行を確認
    non_null_rows = merged_df[merged_df['Open_Interest'].notna()]
    print(f"非欠損値の行数: {len(non_null_rows)}")
    
    if len(non_null_rows) > 0:
        print("非欠損値の行のサンプル:")
        print(non_null_rows[['date', 'Open_Interest', 'NonComm_Long']].head())
    
    return monthly_cot, merged_df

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
        merged_df = integrate_cot_with_existing_data(main_df, cot_df)
        
        if merged_df is None:
            print("❌ データ統合に失敗しました")
            return None, None, None
        
        # 4. COTデータの相関分析
        correlations = analyze_cot_correlation(merged_df)
        
        # 5. 結果の保存
        merged_df.to_csv('merged_cocoa_cot_data_corrected.csv', index=False)
        print("✅ 統合データを 'merged_cocoa_cot_data_corrected.csv' に保存しました")
        
        return merged_df, correlations, None
        
    except Exception as e:
        print(f"❌ エラーが発生しました: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None

if __name__ == "__main__":
    merged_df, results, feature_importance = main() 