# Jupyterノートブック用の便利な表示関数

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def show_all_data(df, title="データフレームの内容"):
    """
    データフレームのすべての内容を表示する関数
    
    Parameters:
    df: pandas.DataFrame - 表示するデータフレーム
    title: str - タイトル
    """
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
    """
    データフレームの詳細情報を表示
    
    Parameters:
    df: pandas.DataFrame - 表示するデータフレーム
    name: str - データフレームの名前
    """
    print(f"🔍 {name}の詳細情報")
    print("=" * 40)
    print(f"形状: {df.shape}")
    print(f"メモリ使用量: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"列数: {len(df.columns)}")
    print(f"行数: {len(df)}")
    
    # 数値列とカテゴリ列の分類
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    print(f"\n数値列 ({len(numeric_cols)}): {list(numeric_cols)}")
    print(f"カテゴリ列 ({len(categorical_cols)}): {list(categorical_cols)}")
    
    # 各列のユニーク値数
    print("\n各列のユニーク値数:")
    for col in df.columns:
        unique_count = df[col].nunique()
        print(f"  {col}: {unique_count}")

def plot_dataframe_overview(df, title="データフレームの概要"):
    """
    データフレームの概要を可視化
    
    Parameters:
    df: pandas.DataFrame - 可視化するデータフレーム
    title: str - グラフのタイトル
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # 1. 欠損値の可視化
    missing_data = df.isnull().sum()
    axes[0, 0].bar(range(len(missing_data)), missing_data.values)
    axes[0, 0].set_title('欠損値の数')
    axes[0, 0].set_xticks(range(len(missing_data)))
    axes[0, 0].set_xticklabels(missing_data.index, rotation=45)
    
    # 2. データ型の分布
    dtype_counts = df.dtypes.value_counts()
    axes[0, 1].pie(dtype_counts.values, labels=dtype_counts.index, autopct='%1.1f%%')
    axes[0, 1].set_title('データ型の分布')
    
    # 3. 数値列の相関（数値列がある場合）
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 1:
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=axes[1, 0])
        axes[1, 0].set_title('数値列の相関')
    else:
        axes[1, 0].text(0.5, 0.5, '数値列が不足しています', ha='center', va='center')
        axes[1, 0].set_title('数値列の相関')
    
    # 4. 各列のユニーク値数
    unique_counts = df.nunique()
    axes[1, 1].bar(range(len(unique_counts)), unique_counts.values)
    axes[1, 1].set_title('各列のユニーク値数')
    axes[1, 1].set_xticks(range(len(unique_counts)))
    axes[1, 1].set_xticklabels(unique_counts.index, rotation=45)
    
    plt.tight_layout()
    plt.show()

def display_large_dataframe(df, max_rows=50):
    """
    大きなデータフレームを段階的に表示
    
    Parameters:
    df: pandas.DataFrame - 表示するデータフレーム
    max_rows: int - 一度に表示する行数
    """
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

# 使用例
if __name__ == "__main__":
    print("Jupyterノートブック用の表示ヘルパー関数が読み込まれました。")
    print("使用可能な関数:")
    print("- show_all_data(df, title): データフレームの全内容を表示")
    print("- show_dataframe_info(df, name): データフレームの詳細情報を表示")
    print("- plot_dataframe_overview(df, title): データフレームの概要を可視化")
    print("- display_large_dataframe(df, max_rows): 大きなデータフレームを段階的に表示") 