# Jupyterノートブック用：出力をすべて表示する設定
# このセルを実行してから他のセルを実行してください

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# pandasの表示設定
pd.set_option('display.max_rows', None)  # すべての行を表示
pd.set_option('display.max_columns', None)  # すべての列を表示
pd.set_option('display.width', None)  # 表示幅の制限を解除
pd.set_option('display.max_colwidth', None)  # 列の幅制限を解除
pd.set_option('display.expand_frame_repr', False)  # フレームの折り返しを無効化

# numpyの表示設定
np.set_printoptions(threshold=np.inf)  # 配列の表示制限を解除
np.set_printoptions(linewidth=np.inf)  # 行幅制限を解除

# matplotlibの設定
plt.rcParams['figure.figsize'] = (12, 8)  # デフォルトの図のサイズを大きく
plt.rcParams['font.size'] = 12  # フォントサイズを大きく

# 日本語フォントの設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']

print("✅ 表示設定が完了しました！")
print("以下の設定が適用されました：")
print("• pandas: すべての行・列を表示")
print("• numpy: 配列の表示制限を解除") 
print("• matplotlib: 図のサイズとフォントサイズを調整")
print("• 日本語フォントを設定")

# 設定確認用のサンプルデータ
print("\n📊 設定確認用サンプルデータ:")
sample_df = pd.DataFrame({
    '列A': range(1, 11),
    '列B': [f'データ{i}' for i in range(1, 11)],
    '列C': np.random.randn(10)
})
print(sample_df)
print(f"\nデータフレームの形状: {sample_df.shape}")
print(f"表示設定 - max_rows: {pd.get_option('display.max_rows')}")
print(f"表示設定 - max_columns: {pd.get_option('display.max_columns')}") 