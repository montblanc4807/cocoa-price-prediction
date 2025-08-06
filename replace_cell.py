import json

# 置き換えたい新しいコード（1行ずつリストで記述）
new_code = [
    "import yfinance as yf\n",
    "from datetime import datetime\n",
    "import pandas as pd\n",
    "\n",
    "# 開始日と終了日を設定\n",
    "start = datetime(2020, 1, 1)\n",
    "end = datetime(2025, 7, 1)\n",
    "\n",
    "# データ取得対象のシンボルとカラム名の定義\n",
    "symbols = {\n",
    "    'GC=F': 'gold_price',\n",
    "    'SI=F': 'silver_price', \n",
    "    'CL=F': 'oil_price',\n",
    "    'CC=F': 'cocoa_price',\n",
    "    'EURUSD=X': 'usd_eur_price',\n",
    "    'OJ=F': 'orange_juice_price',\n",
    "    'LE=F': 'live_cattle_price'\n",
    "}\n",
    "\n",
    "# 月次データを格納する辞書\n",
    "monthly_data = {}\n",
    "\n",
    "# for文でデータ取得と月平均集約を実行\n",
    "for symbol, column_name in symbols.items():\n",
    "    print(f\"Downloading {symbol}...\")\n",
    "    data = yf.download(symbol, start=start, end=end)\n",
    "    monthly_series = data['Close'].resample('ME').mean()\n",
    "    monthly_series.name = column_name\n",
    "    monthly_data[column_name] = monthly_series\n",
    "\n",
    "# 全てのデータをDataFrameに結合\n",
    "monthly_df = pd.DataFrame(monthly_data)\n",
    "\n",
    "# 個別の変数も作成（既存のコードとの互換性のため）\n",
    "monthly_gold = monthly_df['gold_price']\n",
    "monthly_silver = monthly_df['silver_price']\n",
    "monthly_oil = monthly_df['oil_price']\n",
    "monthly_cocoa = monthly_df['cocoa_price']\n",
    "monthly_usd_eur = monthly_df['usd_eur_price']\n",
    "monthly_orange_juice = monthly_df['orange_juice_price']\n",
    "monthly_live_cattle = monthly_df['live_cattle_price']\n",
    "\n",
    "# データ表示\n",
    "print(\"\\nMonthly Financial Data:\")\n",
    "print(monthly_df.head())\n"
]

with open("sample.ipynb", encoding="utf-8") as f:
    nb = f.read()

# セルの区切りが "Cell 1:" で始まる場合は、正規表現で分割して編集する必要があります
# ただし、一般的な.ipynbは "cells": [...] の配列になっているので、下記のように編集します

# 1. JSONとして読み込む
with open("sample.ipynb", encoding="utf-8") as f:
    data = json.load(f)

# 2. 最初のコードセル（Cell 1）を探して置換
for cell in data.get("cells", []):
    if cell.get("cell_type") == "code":
        # ここで条件を追加して、最初のコードセルだけを置換
        cell["source"] = new_code
        break

# 3. 上書き保存
with open("sample.ipynb", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=1)

print("Cell 1の内容をfor文でまとめたコードに自動で置換しました。")