# Jupyterノートブック完全セットアップ：出力をすべて表示
# このスクリプトを最初のセルで実行してください

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ===== pandasの表示設定 =====
pd.set_option('display.max_rows', None)  # すべての行を表示
pd.set_option('display.max_columns', None)  # すべての列を表示
pd.set_option('display.width', None)  # 表示幅の制限を解除
pd.set_option('display.max_colwidth', None)  # 列の幅制限を解除
pd.set_option('display.expand_frame_repr', False)  # フレームの折り返しを無効化
pd.set_option('display.precision', 6)  # 小数点以下の表示桁数

# ===== numpyの表示設定 =====
np.set_printoptions(threshold=np.inf)  # 配列の表示制限を解除
np.set_printoptions(linewidth=np.inf)  # 行幅制限を解除
np.set_printoptions(precision=6)  # 小数点以下の表示桁数

# ===== matplotlibの設定 =====
plt.rcParams['figure.figsize'] = (12, 8)  # デフォルトの図のサイズを大きく
plt.rcParams['font.size'] = 12  # フォントサイズを大きく
plt.rcParams['axes.grid'] = True  # グリッドを表示
plt.rcParams['grid.alpha'] = 0.3  # グリッドの透明度

# ===== 日本語フォントの設定 =====
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']

# ===== seabornの設定 =====
sns.set_style("whitegrid")
sns.set_palette("husl")

# ===== 便利な表示関数 =====
def show_all_data(df, title="データフレームの内容"):
    """データフレームのすべての内容を表示"""
    print(f"📊 {title}")
    print("=" * 50)
    print(f"データフレームの形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"データ型:\n{df.dtypes}")
    print("\n最初の10行:")
    print(df.head(10))
    print("\n最後の10行:")
    print(df.tail(10))
    print("\n基本統計情報:")
    print(df.describe())
    print("\n欠損値の確認:")
    print(df.isnull().sum())

def show_dataframe_info(df, name="データフレーム"):
    """データフレームの詳細情報を表示"""
    print(f"🔍 {name}の詳細情報")
    print("=" * 40)
    print(f"形状: {df.shape}")
    print(f"メモリ使用量: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"列数: {len(df.columns)}")
    print(f"行数: {len(df)}")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    print(f"\n数値列 ({len(numeric_cols)}): {list(numeric_cols)}")
    print(f"カテゴリ列 ({len(categorical_cols)}): {list(categorical_cols)}")
    
    print("\n各列のユニーク値数:")
    for col in df.columns:
        unique_count = df[col].nunique()
        print(f"  {col}: {unique_count}")

def display_large_dataframe(df, max_rows=50):
    """大きなデータフレームを段階的に表示"""
    total_rows = len(df)
    print(f"📋 データフレームの総行数: {total_rows}")
    
    if total_rows <= max_rows:
        print("すべてのデータを表示します:")
        print(df)
    else:
        print(f"データが大きいため、{max_rows}行ずつ表示します:")
        
        for i in range(0, total_rows, max_rows):
            end_idx = min(i + max_rows, total_rows)
            print(f"\n--- {i+1}行目から{end_idx}行目 ---")
            print(df.iloc[i:end_idx])
            
            if end_idx < total_rows:
                user_input = input(f"\n続きを表示しますか？ (y/n): ")
                if user_input.lower() != 'y':
                    break

# ===== 設定完了メッセージ =====
print("✅ Jupyterノートブックの表示設定が完了しました！")
print("\n📋 適用された設定:")
print("• pandas: すべての行・列を表示")
print("• numpy: 配列の表示制限を解除")
print("• matplotlib: 図のサイズとフォントサイズを調整")
print("• seaborn: スタイルとパレットを設定")
print("• 日本語フォントを設定")
print("\n🔧 使用可能な関数:")
print("• show_all_data(df, title): データフレームの全内容を表示")
print("• show_dataframe_info(df, name): データフレームの詳細情報を表示")
print("• display_large_dataframe(df, max_rows): 大きなデータフレームを段階的に表示")

# ===== 設定確認用のサンプルデータ =====
print("\n📊 設定確認用サンプルデータ:")
sample_df = pd.DataFrame({
    '列A': range(1, 11),
    '列B': [f'データ{i}' for i in range(1, 11)],
    '列C': np.random.randn(10),
    '列D': np.random.choice(['A', 'B', 'C'], 10)
})
print(sample_df)
print(f"\nデータフレームの形状: {sample_df.shape}")
print(f"表示設定 - max_rows: {pd.get_option('display.max_rows')}")
print(f"表示設定 - max_columns: {pd.get_option('display.max_columns')}")

print("\n🎉 これで、すべての出力が表示されるようになりました！") 