# 全てのデータを一度にグラフ化
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np

# 日本語フォントの設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']

def load_data():
    """データの読み込み"""
    print("データを読み込み中...")
    
    # cocoa_features.csvの読み込み
    cocoa_features = pd.read_csv('cocoa_features.csv')
    cocoa_features['Date'] = pd.to_datetime(cocoa_features['Date'])
    cocoa_features.set_index('Date', inplace=True)
    
    # cocoa_cot_integrated_data.csvの読み込み
    cocoa_cot = pd.read_csv('cocoa_cot_integrated_data.csv')
    cocoa_cot['date'] = pd.to_datetime(cocoa_cot['date'])
    cocoa_cot.set_index('date', inplace=True)
    
    print(f"cocoa_features: {cocoa_features.shape}")
    print(f"cocoa_cot: {cocoa_cot.shape}")
    
    return cocoa_features, cocoa_cot

def create_comprehensive_visualization(cocoa_features, cocoa_cot):
    """包括的なデータ可視化"""
    
    # グラフの設定
    plt.style.use('seaborn-v0_8')
    fig = plt.figure(figsize=(20, 24))
    
    # 1. ココア価格の推移
    ax1 = plt.subplot(6, 2, 1)
    ax1.plot(cocoa_features.index, cocoa_features['cocoa_wb'], linewidth=2, color='brown', label='ココア価格')
    ax1.set_title('ココア価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('価格 (USD)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 金価格の推移
    ax2 = plt.subplot(6, 2, 2)
    ax2.plot(cocoa_features.index, cocoa_features['Gold_wb'], linewidth=2, color='gold', label='金価格')
    ax2.set_title('金価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('価格 (USD)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. 銀価格の推移
    ax3 = plt.subplot(6, 2, 3)
    ax3.plot(cocoa_features.index, cocoa_features['Silver_wb'], linewidth=2, color='silver', label='銀価格')
    ax3.set_title('銀価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax3.set_ylabel('価格 (USD)', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 4. コーヒー価格の推移
    ax4 = plt.subplot(6, 2, 4)
    ax4.plot(cocoa_features.index, cocoa_features['CoffeeArabica_wb'], linewidth=2, color='saddlebrown', label='コーヒー価格')
    ax4.set_title('コーヒー価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax4.set_ylabel('価格 (USD)', fontsize=12)
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # 5. オレンジ価格の推移
    ax5 = plt.subplot(6, 2, 5)
    ax5.plot(cocoa_features.index, cocoa_features['Orange_wb'], linewidth=2, color='orange', label='オレンジ価格')
    ax5.set_title('オレンジ価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax5.set_ylabel('価格 (USD)', fontsize=12)
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    
    # 6. 牛肉価格の推移
    ax6 = plt.subplot(6, 2, 6)
    ax6.plot(cocoa_features.index, cocoa_features['Beef_wb'], linewidth=2, color='red', label='牛肉価格')
    ax6.set_title('牛肉価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax6.set_ylabel('価格 (USD)', fontsize=12)
    ax6.grid(True, alpha=0.3)
    ax6.legend()
    
    # 7. 錫価格の推移
    ax7 = plt.subplot(6, 2, 7)
    ax7.plot(cocoa_features.index, cocoa_features['Tin_wb'], linewidth=2, color='gray', label='錫価格')
    ax7.set_title('錫価格の推移 (2020-2025)', fontsize=14, fontweight='bold')
    ax7.set_ylabel('価格 (USD)', fontsize=12)
    ax7.grid(True, alpha=0.3)
    ax7.legend()
    
    # 8. ココア価格の変化率
    ax8 = plt.subplot(6, 2, 8)
    ax8.plot(cocoa_features.index, cocoa_features['cocoa_pct_change'] * 100, linewidth=2, color='purple', label='ココア価格変化率')
    ax8.set_title('ココア価格の月次変化率 (2020-2025)', fontsize=14, fontweight='bold')
    ax8.set_ylabel('変化率 (%)', fontsize=12)
    ax8.grid(True, alpha=0.3)
    ax8.legend()
    
    # 9. オープンインタレストの推移
    ax9 = plt.subplot(6, 2, 9)
    ax9.plot(cocoa_cot.index, cocoa_cot['Open_Interest'], linewidth=2, color='blue', label='オープンインタレスト')
    ax9.set_title('ココア先物オープンインタレスト (2020-2025)', fontsize=14, fontweight='bold')
    ax9.set_ylabel('契約数', fontsize=12)
    ax9.grid(True, alpha=0.3)
    ax9.legend()
    
    # 10. 非商業取引者のポジション
    ax10 = plt.subplot(6, 2, 10)
    ax10.plot(cocoa_cot.index, cocoa_cot['NonComm_Long'], linewidth=2, color='green', label='非商業ロング')
    ax10.plot(cocoa_cot.index, cocoa_cot['NonComm_Short'], linewidth=2, color='red', label='非商業ショート')
    ax10.set_title('非商業取引者のポジション (2020-2025)', fontsize=14, fontweight='bold')
    ax10.set_ylabel('契約数', fontsize=12)
    ax10.grid(True, alpha=0.3)
    ax10.legend()
    
    # 11. 商業取引者のポジション
    ax11 = plt.subplot(6, 2, 11)
    ax11.plot(cocoa_cot.index, cocoa_cot['Comm_Long'], linewidth=2, color='darkgreen', label='商業ロング')
    ax11.plot(cocoa_cot.index, cocoa_cot['Comm_Short'], linewidth=2, color='darkred', label='商業ショート')
    ax11.set_title('商業取引者のポジション (2020-2025)', fontsize=14, fontweight='bold')
    ax11.set_ylabel('契約数', fontsize=12)
    ax11.grid(True, alpha=0.3)
    ax11.legend()
    
    # 12. 季節性インデックス
    ax12 = plt.subplot(6, 2, 12)
    ax12.plot(cocoa_features.index, cocoa_features['seasonal_index'], linewidth=2, color='teal', label='季節性インデックス')
    ax12.set_title('ココアの季節性インデックス (2020-2025)', fontsize=14, fontweight='bold')
    ax12.set_ylabel('インデックス値', fontsize=12)
    ax12.grid(True, alpha=0.3)
    ax12.legend()
    
    # レイアウトの調整
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.4)
    
    # グラフの保存
    plt.savefig('all_data_comprehensive_visualization.png', dpi=300, bbox_inches='tight')
    
    # グラフの表示
    plt.show()

def create_correlation_heatmap(cocoa_features):
    """相関ヒートマップの作成"""
    # 価格データのみを選択
    price_columns = ['cocoa_wb', 'Gold_wb', 'Silver_wb', 'CoffeeArabica_wb', 'Orange_wb', 'Beef_wb', 'Tin_wb']
    price_data = cocoa_features[price_columns].dropna()
    
    # 相関行列の計算
    correlation_matrix = price_data.corr()
    
    # ヒートマップの作成
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('商品価格の相関ヒートマップ (2020-2025)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('price_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_volatility_analysis(cocoa_features):
    """ボラティリティ分析"""
    # ココア価格のボラティリティ計算
    cocoa_features['cocoa_volatility'] = cocoa_features['cocoa_pct_change'].rolling(window=12).std() * np.sqrt(12)
    
    plt.figure(figsize=(15, 10))
    
    # サブプロット1: 価格とボラティリティ
    ax1 = plt.subplot(2, 1, 1)
    ax1_twin = ax1.twinx()
    
    line1 = ax1.plot(cocoa_features.index, cocoa_features['cocoa_wb'], color='brown', linewidth=2, label='ココア価格')
    line2 = ax1_twin.plot(cocoa_features.index, cocoa_features['cocoa_volatility'] * 100, color='red', linewidth=2, label='ボラティリティ')
    
    ax1.set_ylabel('価格 (USD)', color='brown', fontsize=12)
    ax1_twin.set_ylabel('ボラティリティ (%)', color='red', fontsize=12)
    ax1.set_title('ココア価格とボラティリティの推移', fontsize=14, fontweight='bold')
    
    # 凡例の統合
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')
    
    # サブプロット2: 価格変化率の分布
    ax2 = plt.subplot(2, 1, 2)
    ax2.hist(cocoa_features['cocoa_pct_change'].dropna() * 100, bins=30, alpha=0.7, color='brown', edgecolor='black')
    ax2.set_xlabel('価格変化率 (%)', fontsize=12)
    ax2.set_ylabel('頻度', fontsize=12)
    ax2.set_title('ココア価格変化率の分布', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cocoa_volatility_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """メイン関数"""
    try:
        # データの読み込み
        cocoa_features, cocoa_cot = load_data()
        
        # 包括的な可視化
        print("包括的なデータ可視化を作成中...")
        create_comprehensive_visualization(cocoa_features, cocoa_cot)
        
        # 相関ヒートマップ
        print("相関ヒートマップを作成中...")
        create_correlation_heatmap(cocoa_features)
        
        # ボラティリティ分析
        print("ボラティリティ分析を作成中...")
        create_volatility_analysis(cocoa_features)
        
        print("全てのデータのグラフ化が完了しました！")
        print("生成されたファイル:")
        print("- all_data_comprehensive_visualization.png")
        print("- price_correlation_heatmap.png")
        print("- cocoa_volatility_analysis.png")
        
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")
        print("データファイルが存在することを確認してください。")

if __name__ == "__main__":
    main() 