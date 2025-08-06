import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_and_clean_data():
    """
    データを読み込み、クリーニングを行う
    """
    print("=== データ読み込みとクリーニング ===")
    
    # メインデータの読み込み
    try:
        main_df = pd.read_csv('cocoa_features.csv')
        print(f"✅ メインデータ読み込み成功: {main_df.shape}")
    except FileNotFoundError:
        print("❌ cocoa_features.csv が見つかりません")
        return None
    
    # COTデータの読み込み
    try:
        cot_df = pd.read_csv('cocoa_cot_integrated_data.csv')
        print(f"✅ COTデータ読み込み成功: {cot_df.shape}")
    except FileNotFoundError:
        print("❌ cocoa_cot_integrated_data.csv が見つかりません")
        return None
    
    # 日付列の処理
    if 'date' in main_df.columns:
        main_df['date'] = pd.to_datetime(main_df['date'])
    elif 'Unnamed: 0' in main_df.columns:
        main_df.rename(columns={'Unnamed: 0': 'date'}, inplace=True)
        main_df['date'] = pd.to_datetime(main_df['date'])
    
    if 'date' in cot_df.columns:
        cot_df['date'] = pd.to_datetime(cot_df['date'])
    
    # データの基本情報
    print(f"\n📊 メインデータ情報:")
    print(f"  期間: {main_df['date'].min()} 〜 {main_df['date'].max()}")
    print(f"  行数: {len(main_df)}")
    print(f"  カラム数: {len(main_df.columns)}")
    
    print(f"\n📊 COTデータ情報:")
    print(f"  期間: {cot_df['date'].min()} 〜 {cot_df['date'].max()}")
    print(f"  行数: {len(cot_df)}")
    print(f"  カラム数: {len(cot_df.columns)}")
    
    return main_df, cot_df

def merge_data_accurately(main_df, cot_df):
    """
    データを正確にマージする
    """
    print("\n=== データマージ ===")
    
    # 日付でマージ
    merged_df = pd.merge(main_df, cot_df, on='date', how='inner')
    
    print(f"✅ マージ後のデータ: {merged_df.shape}")
    print(f"  期間: {merged_df['date'].min()} 〜 {merged_df['date'].max()}")
    print(f"  共通期間の行数: {len(merged_df)}")
    
    # 欠損値の確認
    missing_data = merged_df.isnull().sum()
    print(f"\n📊 欠損値の確認:")
    for col, missing in missing_data[missing_data > 0].items():
        print(f"  {col}: {missing} 件 ({missing/len(merged_df)*100:.1f}%)")
    
    return merged_df

def calculate_accurate_correlations(merged_df):
    """
    正確な相関計算を行う
    """
    print("\n=== 相関計算 ===")
    
    # 数値列のみを選択
    numeric_columns = merged_df.select_dtypes(include=[np.number]).columns
    print(f"📊 数値列数: {len(numeric_columns)}")
    
    # 相関行列の計算
    correlation_matrix = merged_df[numeric_columns].corr()
    
    # cocoa_priceとの相関を取得
    if 'cocoa_price' in correlation_matrix.columns:
        cocoa_correlations = correlation_matrix['cocoa_price'].sort_values(ascending=False)
        
        print(f"\n📊 cocoa_priceとの相関（上位10件）:")
        for i, (col, corr) in enumerate(cocoa_correlations.head(10).items()):
            print(f"  {i+1:2d}. {col:25s}: {corr:8.4f}")
        
        print(f"\n📊 cocoa_priceとの相関（下位10件）:")
        for i, (col, corr) in enumerate(cocoa_correlations.tail(10).items()):
            print(f"  {i+1:2d}. {col:25s}: {corr:8.4f}")
        
        # Other_Longの相関を特別に確認
        if 'Other_Long' in cocoa_correlations.index:
            other_long_corr = cocoa_correlations['Other_Long']
            print(f"\n🎯 Other_Longとの相関: {other_long_corr:.6f}")
        
        if 'net_other' in cocoa_correlations.index:
            net_other_corr = cocoa_correlations['net_other']
            print(f"🎯 net_otherとの相関: {net_other_corr:.6f}")
        
        return correlation_matrix, cocoa_correlations
    
    return correlation_matrix, None

def analyze_other_long_relationship(merged_df):
    """
    Other_Longと価格の関係を詳細分析
    """
    print("\n=== Other_Long詳細分析 ===")
    
    if 'Other_Long' not in merged_df.columns or 'cocoa_price' not in merged_df.columns:
        print("❌ Other_Longまたはcocoa_price列が見つかりません")
        return
    
    # 基本統計
    print(f"📊 Other_Long基本統計:")
    print(f"  最小値: {merged_df['Other_Long'].min():,}")
    print(f"  最大値: {merged_df['Other_Long'].max():,}")
    print(f"  平均値: {merged_df['Other_Long'].mean():,.0f}")
    print(f"  標準偏差: {merged_df['Other_Long'].std():,.0f}")
    
    # 価格との散布図データ
    correlation = merged_df['Other_Long'].corr(merged_df['cocoa_price'])
    print(f"\n📈 Other_Longとcocoa_priceの相関: {correlation:.6f}")
    
    # 時系列での変化
    print(f"\n📅 時系列分析:")
    print(f"  最初の日付: {merged_df['date'].min()}")
    print(f"  最後の日付: {merged_df['date'].max()}")
    
    # 価格上昇期とOther_Longの関係
    price_changes = merged_df['cocoa_price'].pct_change()
    other_long_changes = merged_df['Other_Long'].pct_change()
    
    # 価格上昇期（前月比+5%以上）でのOther_Long変化
    price_up_periods = price_changes > 0.05
    if price_up_periods.sum() > 0:
        avg_other_long_change_in_price_up = other_long_changes[price_up_periods].mean()
        print(f"  価格上昇期（+5%以上）でのOther_Long平均変化率: {avg_other_long_change_in_price_up:.4f}")
    
    # 価格下落期（前月比-5%以下）でのOther_Long変化
    price_down_periods = price_changes < -0.05
    if price_down_periods.sum() > 0:
        avg_other_long_change_in_price_down = other_long_changes[price_down_periods].mean()
        print(f"  価格下落期（-5%以下）でのOther_Long平均変化率: {avg_other_long_change_in_price_down:.4f}")

def create_visualization(merged_df):
    """
    可視化を作成
    """
    print("\n=== 可視化作成 ===")
    
    # プロット設定
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 価格とOther_Longの時系列
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    
    ax1.plot(merged_df['date'], merged_df['cocoa_price'], color='blue', label='Cocoa Price')
    ax1_twin.plot(merged_df['date'], merged_df['Other_Long'], color='red', label='Other_Long')
    
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Cocoa Price', color='blue')
    ax1_twin.set_ylabel('Other_Long', color='red')
    ax1.set_title('Cocoa Price vs Other_Long (Time Series)')
    
    # 2. 散布図
    ax2 = axes[0, 1]
    ax2.scatter(merged_df['Other_Long'], merged_df['cocoa_price'], alpha=0.6)
    ax2.set_xlabel('Other_Long')
    ax2.set_ylabel('Cocoa Price')
    ax2.set_title('Scatter Plot: Other_Long vs Cocoa Price')
    
    # 3. 価格変化率とOther_Long変化率
    ax3 = axes[1, 0]
    price_changes = merged_df['cocoa_price'].pct_change()
    other_long_changes = merged_df['Other_Long'].pct_change()
    ax3.scatter(other_long_changes, price_changes, alpha=0.6)
    ax3.set_xlabel('Other_Long Change Rate')
    ax3.set_ylabel('Cocoa Price Change Rate')
    ax3.set_title('Change Rate Correlation')
    
    # 4. 相関ヒートマップ（主要変数）
    ax4 = axes[1, 1]
    key_vars = ['cocoa_price', 'Other_Long', 'net_other', 'NonComm_Long', 'NonComm_Short']
    available_vars = [var for var in key_vars if var in merged_df.columns]
    
    if len(available_vars) > 1:
        corr_subset = merged_df[available_vars].corr()
        sns.heatmap(corr_subset, annot=True, cmap='coolwarm', center=0, ax=ax4)
        ax4.set_title('Correlation Heatmap')
    
    plt.tight_layout()
    plt.savefig('accurate_correlation_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ 可視化を保存: accurate_correlation_analysis.png")

def main():
    """
    メイン関数
    """
    print("🔍 正確な相関分析を開始")
    
    # 1. データ読み込み
    data = load_and_clean_data()
    if data is None:
        return
    
    main_df, cot_df = data
    
    # 2. データマージ
    merged_df = merge_data_accurately(main_df, cot_df)
    
    # 3. 相関計算
    correlation_matrix, cocoa_correlations = calculate_accurate_correlations(merged_df)
    
    # 4. Other_Long詳細分析
    analyze_other_long_relationship(merged_df)
    
    # 5. 可視化
    create_visualization(merged_df)
    
    print("\n✅ 分析完了")
    print("📊 結果ファイル:")
    print("  - accurate_correlation_analysis.png")

if __name__ == "__main__":
    main() 