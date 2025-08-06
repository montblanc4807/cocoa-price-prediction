# 修正されたグラフ化コード
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime
import pandas as pd

# 開始日と終了日を設定
start = datetime(2020, 1, 1)
end = datetime(2025, 7, 1)

# データ取得対象のシンボルとカラム名の定義
symbols = {
    'GC=F': 'gold_price',
    'SI=F': 'silver_price', 
    'CL=F': 'oil_price',
    'CC=F': 'cocoa_price',
    'EURUSD=X': 'usd_eur_price',
    'OJ=F': 'orange_juice_price',
    'LE=F': 'live_cattle_price'
}

# 月次データを格納するリスト
monthly_series_list = []

for symbol, column_name in symbols.items():
    print(f"Downloading {symbol}...")
    data = yf.download(symbol, start=start, end=end)
    if data.empty or 'Close' not in data.columns:
        print(f"{symbol} のデータが取得できませんでした")
        continue
    monthly_series = data['Close'].resample('ME').mean()
    monthly_series.name = column_name  # 修正: rename()ではなく.nameを使用
    monthly_series_list.append(monthly_series)

monthly_df = pd.concat(monthly_series_list, axis=1)
print(monthly_df.columns)

# インデックス名を'date'に変更
monthly_df.index.name = 'date'

# 個別の変数も作成（既存のコードとの互換性のため）
monthly_gold = monthly_df['gold_price']
monthly_silver = monthly_df['silver_price']
monthly_oil = monthly_df['oil_price']
monthly_cocoa = monthly_df['cocoa_price']
monthly_usd_eur = monthly_df['usd_eur_price']
monthly_orange_juice = monthly_df['orange_juice_price']
monthly_live_cattle = monthly_df['live_cattle_price']

# データ表示
print("\nMonthly Financial Data:")
print(monthly_df.head())
print("\nIndex name:", monthly_df.index.name)


def plot_ghana_weather_data(weather_df_Ghana):
    """
    Ghanaの気象データを正しくプロットする関数
    """
    fig, ax1 = plt.subplots(figsize=(9, 6))

    # Plot temperature on the left y-axis
    color = 'tab:red'
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Mean Temperature (°C)', fontsize=12, color=color)
    ax1.plot(weather_df_Ghana.index, weather_df_Ghana['temp_mean_Ghana'], color=color, label='Mean Temperature')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)

    # Plot temperature anomaly on the right y-axis
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Temperature Anomaly (°C)', fontsize=12, color=color)
    ax2.plot(weather_df_Ghana.index, weather_df_Ghana['temp_anomaly_Ghana'], color=color, label='Temperature Anomaly')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Monthly Weather Data in Ghana', fontsize=14)
    fig.tight_layout() # Adjust layout to prevent labels overlapping
    plt.show()

# 使用方法:
# plot_ghana_weather_data(weather_df_Ghana) 

# 修正版のプロットコード
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def create_fixed_plots(merged_df):
    """
    修正版のプロット関数
    merged_dfがNoneまたは空の場合のエラーハンドリング付き
    """
    # データの確認
    if merged_df is None:
        print("エラー: merged_dfがNoneです")
        return
    
    if merged_df.empty:
        print("エラー: merged_dfが空です")
        return
    
    if 'cocoa_price' not in merged_df.columns:
        print("エラー: cocoa_price列が存在しません")
        print(f"利用可能な列: {list(merged_df.columns)}")
        return
    
    # インデックスが日付型かチェック
    if not isinstance(merged_df.index, pd.DatetimeIndex):
        print("警告: インデックスが日付型ではありません。日付列をインデックスに設定します。")
        if 'date' in merged_df.columns:
            merged_df = merged_df.set_index('date')
        elif 'Date' in merged_df.columns:
            merged_df = merged_df.set_index('Date')
        else:
            print("エラー: 日付列が見つかりません")
            return
    
    print(f"プロット用データ準備完了: {merged_df.shape}")
    print(f"データ期間: {merged_df.index.min()} ～ {merged_df.index.max()}")
    
    # プロットの作成
    fig, axes = plt.subplots(4, 2, figsize=(15, 20))
    fig.suptitle('Cocoa Price Analysis with COT Data', fontsize=16, fontweight='bold')
    
    # 1. Cocoa Price
    ax1 = axes[0, 0]
    color = 'tab:red'
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('cocoa_price', fontsize=12, color=color)
    ax1.plot(merged_df.index, merged_df['cocoa_price'], color=color, label='cocoa_price')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_title('Cocoa Price Over Time')
    
    # 2. NonComm Short
    ax2 = axes[0, 1]
    if 'NonComm_Short' in merged_df.columns:
        color = 'tab:blue'
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('NonComm_Short', fontsize=12, color=color)
        ax2.plot(merged_df.index, merged_df['NonComm_Short'], color=color, label='NonComm_Short')
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.set_title('Non-Commercial Short Positions')
    else:
        ax2.text(0.5, 0.5, 'NonComm_Short data not available', 
                ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Non-Commercial Short Positions (No Data)')
    
    # 3. Cocoa Price vs NonComm Long
    ax3 = axes[1, 0]
    color = 'tab:green'
    ax3.set_xlabel('Date', fontsize=12)
    ax3.set_ylabel('cocoa_price', fontsize=12, color=color)
    ax3.plot(merged_df.index, merged_df['cocoa_price'], color=color, label='cocoa_price')
    ax3.tick_params(axis='y', labelcolor=color)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_title('Cocoa Price vs NonComm Long')
    
    # 4. NonComm Long
    ax4 = axes[1, 1]
    if 'NonComm_Long' in merged_df.columns:
        color = 'tab:orange'
        ax4.set_xlabel('Date', fontsize=12)
        ax4.set_ylabel('NonComm_Long', fontsize=12, color=color)
        ax4.plot(merged_df.index, merged_df['NonComm_Long'], color=color, label='NonComm_Long')
        ax4.tick_params(axis='y', labelcolor=color)
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        ax4.set_title('Non-Commercial Long Positions')
    else:
        ax4.text(0.5, 0.5, 'NonComm_Long data not available', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Non-Commercial Long Positions (No Data)')
    
    # 5. Cocoa Price vs NonComm Ratio
    ax5 = axes[2, 0]
    color = 'tab:purple'
    ax5.set_xlabel('Date', fontsize=12)
    ax5.set_ylabel('cocoa_price', fontsize=12, color=color)
    ax5.plot(merged_df.index, merged_df['cocoa_price'], color=color, label='cocoa_price')
    ax5.tick_params(axis='y', labelcolor=color)
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    ax5.set_title('Cocoa Price vs NonComm Ratio')
    
    # 6. NonComm Ratio
    ax6 = axes[2, 1]
    if 'noncomm_ratio' in merged_df.columns:
        color = 'tab:brown'
        ax6.set_xlabel('Date', fontsize=12)
        ax6.set_ylabel('noncomm_ratio', fontsize=12, color=color)
        ax6.plot(merged_df.index, merged_df['noncomm_ratio'], color=color, label='noncomm_ratio')
        ax6.tick_params(axis='y', labelcolor=color)
        ax6.grid(True, alpha=0.3)
        ax6.legend()
        ax6.set_title('Non-Commercial Ratio')
    else:
        ax6.text(0.5, 0.5, 'noncomm_ratio data not available', 
                ha='center', va='center', transform=ax6.transAxes)
        ax6.set_title('Non-Commercial Ratio (No Data)')
    
    # 7. Cocoa Price vs Comm Ratio
    ax7 = axes[3, 0]
    color = 'tab:pink'
    ax7.set_xlabel('Date', fontsize=12)
    ax7.set_ylabel('cocoa_price', fontsize=12, color=color)
    ax7.plot(merged_df.index, merged_df['cocoa_price'], color=color, label='cocoa_price')
    ax7.tick_params(axis='y', labelcolor=color)
    ax7.grid(True, alpha=0.3)
    ax7.legend()
    ax7.set_title('Cocoa Price vs Comm Ratio')
    
    # 8. Comm Ratio
    ax8 = axes[3, 1]
    if 'comm_ratio' in merged_df.columns:
        color = 'tab:gray'
        ax8.set_xlabel('Date', fontsize=12)
        ax8.set_ylabel('comm_ratio', fontsize=12, color=color)
        ax8.plot(merged_df.index, merged_df['comm_ratio'], color=color, label='comm_ratio')
        ax8.tick_params(axis='y', labelcolor=color)
        ax8.grid(True, alpha=0.3)
        ax8.legend()
        ax8.set_title('Commercial Ratio')
    else:
        ax8.text(0.5, 0.5, 'comm_ratio data not available', 
                ha='center', va='center', transform=ax8.transAxes)
        ax8.set_title('Commercial Ratio (No Data)')
    
    plt.tight_layout()
    plt.show()
    
    print("プロット作成完了")

# 実行例
if __name__ == "__main__":
    # サンプルデータを作成（テスト用）
    dates = pd.date_range('2020-01-01', '2024-12-31', freq='M')
    sample_df = pd.DataFrame({
        'cocoa_price': np.random.randn(len(dates)).cumsum() + 100,
        'NonComm_Long': np.random.randint(100, 1000, len(dates)),
        'NonComm_Short': np.random.randint(100, 1000, len(dates)),
        'noncomm_ratio': np.random.rand(len(dates)),
        'comm_ratio': np.random.rand(len(dates))
    }, index=dates)
    
    print("サンプルデータでテスト実行")
    create_fixed_plots(sample_df) 