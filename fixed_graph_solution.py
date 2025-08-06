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
    monthly_series.name = column_name
    monthly_series_list.append(monthly_series)

monthly_df = pd.concat(monthly_series_list, axis=1)

# カラム名を正しく設定
monthly_df.columns = [symbols[col] for col in monthly_df.columns]

print("修正後のカラム名:")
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