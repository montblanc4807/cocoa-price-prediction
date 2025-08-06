import pandas as pd
import numpy as np
from datetime import datetime

def debug_integration_issue():
    """
    COTデータ統合の問題を詳しく調査する関数
    """
    print("=== COTデータ統合問題の詳細調査 ===")
    
    # 1. データの読み込み
    main_df = pd.read_csv('cocoa_features.csv')
    cot_df = pd.read_csv('cocoa_cot_integrated_data.csv')
    
    print(f"メインデータ形状: {main_df.shape}")
    print(f"COTデータ形状: {cot_df.shape}")
    
    # 2. 日付列の確認
    print("\n=== 日付列の確認 ===")
    print(f"メインデータの日付列: {main_df.columns[0]}")
    print(f"COTデータの日付列: {cot_df.columns[0]}")
    
    # 3. 日付の範囲と形式を確認
    main_df['Date'] = pd.to_datetime(main_df['Date'])
    cot_df['date'] = pd.to_datetime(cot_df['date'])
    
    print(f"\nメインデータ期間: {main_df['Date'].min()} ～ {main_df['Date'].max()}")
    print(f"COTデータ期間: {cot_df['date'].min()} ～ {cot_df['date'].max()}")
    
    # 4. 月次集約前のCOTデータのサンプルを確認
    print("\n=== COTデータのサンプル ===")
    print(cot_df.head(10))
    
    # 5. 月次集約処理を詳しく確認
    print("\n=== 月次集約処理の確認 ===")
    
    # 日付を月末に統一
    cot_df['date'] = pd.to_datetime(cot_df['date']) + pd.offsets.MonthEnd(0)
    
    # COTデータを月次で集約
    monthly_cot = cot_df.groupby(cot_df['date'].dt.to_period('M')).agg({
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
    
    # Periodをdatetimeに変換
    monthly_cot['date'] = monthly_cot['date'].dt.to_timestamp()
    
    print(f"月次集約後のCOTデータ形状: {monthly_cot.shape}")
    print(f"月次集約後のCOTデータ期間: {monthly_cot['date'].min()} ～ {monthly_cot['date'].max()}")
    print("\n月次集約後のCOTデータサンプル:")
    print(monthly_cot.head(10))
    
    # 6. メインデータの日付処理を確認
    print("\n=== メインデータの日付処理確認 ===")
    merged_df = main_df.copy()
    merged_df['date'] = pd.to_datetime(merged_df['Date']) + pd.offsets.MonthEnd(0)
    
    print(f"メインデータの日付サンプル:")
    print(merged_df[['Date', 'date']].head(10))
    
    # 7. マージ処理の詳細確認
    print("\n=== マージ処理の詳細確認 ===")
    
    # マージ前の日付の重複確認
    print(f"メインデータのユニーク日付数: {merged_df['date'].nunique()}")
    print(f"COTデータのユニーク日付数: {monthly_cot['date'].nunique()}")
    
    # 共通の日付を確認
    main_dates = set(merged_df['date'])
    cot_dates = set(monthly_cot['date'])
    common_dates = main_dates.intersection(cot_dates)
    
    print(f"共通の日付数: {len(common_dates)}")
    print(f"メインデータのみの日付数: {len(main_dates - cot_dates)}")
    print(f"COTデータのみの日付数: {len(cot_dates - main_dates)}")
    
    if len(common_dates) > 0:
        print(f"共通の日付サンプル: {sorted(list(common_dates))[:5]}")
    
    # 8. 実際のマージを実行して結果を確認
    print("\n=== 実際のマージ結果確認 ===")
    final_merged = pd.merge(merged_df, monthly_cot, on='date', how='left')
    
    print(f"マージ後のデータ形状: {final_merged.shape}")
    
    # COTデータの欠損値を確認
    cot_columns = ['Open_Interest', 'NonComm_Long', 'NonComm_Short', 'Comm_Long', 'Comm_Short']
    missing_data = final_merged[cot_columns].isnull().sum()
    print(f"COTデータの欠損値: {missing_data.to_dict()}")
    
    # 非欠損値の行を確認
    non_null_rows = final_merged[final_merged['Open_Interest'].notna()]
    print(f"非欠損値の行数: {len(non_null_rows)}")
    
    if len(non_null_rows) > 0:
        print("非欠損値の行のサンプル:")
        print(non_null_rows[['date', 'Open_Interest', 'NonComm_Long']].head())
    
    return final_merged, monthly_cot

if __name__ == "__main__":
    final_merged, monthly_cot = debug_integration_issue() 