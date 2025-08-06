def prepare_features_for_modeling_fixed(df):
    """
    モデリング用の特徴量を準備する関数（修正版）
    weather_featuresが空になる問題を修正
    """
    # 元の特徴量（日付とcocoa_price以外）
    original_features = [col for col in df.columns if col not in ['date', 'cocoa_price'] and not col.startswith('Unnamed')]
    
    # COT特徴量
    cot_features = [col for col in df.columns if any(keyword in col.lower() for keyword in
                   ['open_interest', 'noncomm', 'comm', 'swap', 'other', 'ratio', 'net'])]
    
    # 天気特徴量（実際の列名パターンに対応）
    weather_keywords = ['temp', 'precip', 'anomaly', 'abidian', 'abidjan', 'ghana']
    weather_features = [col for col in df.columns if any(w in col.lower() for w in weather_keywords)]
    
    # すべての特徴量を結合
    all_features = original_features + cot_features + weather_features
    
    # 有効な特徴量を選択
    valid_features = []
    for col in all_features:
        if col not in ['date', 'cocoa_price'] and not col.startswith('Unnamed'):
            valid_features.append(col)
    
    if not valid_features:
        print("警告: 有効な特徴量が見つかりませんでした")
        return [], {}
    
    print(f"利用可能特徴量数: {len(valid_features)}")
    print(f"  - 既存特徴量: {len([f for f in valid_features if f in original_features])}")
    print(f"  - COT特徴量: {len([f for f in valid_features if f in cot_features])}")
    print(f"  - 天気特徴量: {len([f for f in valid_features if f in weather_features])}")
    
    # デバッグ用：天気特徴量の詳細を表示
    if weather_features:
        print(f"  天気特徴量の詳細: {weather_features}")
    else:
        print("  天気特徴量が見つかりませんでした")
        # merged_dfの列名を確認
        print(f"  merged_dfの列名（最初の20個）: {list(df.columns[:20])}")
        # 天気関連の列を探す
        weather_related_cols = [col for col in df.columns if any(w in col.lower() for w in ['temp', 'precip', 'anomaly', 'weather'])]
        print(f"  天気関連の列: {weather_related_cols}")
    
    # 特徴量をカテゴリ別に分類
    feature_categories = {
        'price_features': [f for f in valid_features if 'price' in f.lower() and f != 'cocoa_price'],
        'weather_features': [f for f in valid_features if any(w in f.lower() for w in ['temp', 'precip', 'anomaly', 'abidian', 'abidjan', 'ghana'])],
        'cot_features': [f for f in valid_features if f in cot_features],
        'seasonal_features': [f for f in valid_features if any(s in f.lower() for s in ['month', 'quarter', 'harvest', 'christmas', 'valentine'])],
        'technical_features': [f for f in valid_features if any(t in f.lower() for t in ['ma', 'pct_change', 'volatility', 'zscore'])]
    }
    
    # 各カテゴリの特徴量数を表示
    for category, features in feature_categories.items():
        print(f"  - {category}: {len(features)}")
    
    return valid_features, feature_categories

def create_merged_df_with_weather():
    """
    天気データを含むmerged_dfを作成する関数
    """
    # 天気データを含むintegrated_dfを作成
    # 注意: この関数は既存のデータフレームを使用する必要があります
    print("天気データを含むmerged_dfを作成するには、以下の手順が必要です：")
    print("1. weather_df_Abidjanとweather_df_Ghanaが利用可能であることを確認")
    print("2. integrated_df = pd.concat([..., weather_df_Abidjan, weather_df_Ghana], axis=1)")
    print("3. merged_df = integrated_df.copy()")
    print("4. または、integrate_cot_with_existing_data関数を修正して天気データを含める")
    
    return None

# 問題の原因と解決策の説明
print("=== weather_featuresが空になる問題の原因と解決策 ===")
print()
print("【問題の原因】")
print("1. 元のprepare_features_for_modeling関数では、all_features = original_features + cot_features")
print("   として、天気特徴量（weather_features）が含まれていませんでした。")
print("2. 天気特徴量の列名にタイポ（'Abidian'）が含まれているため、検出されていませんでした。")
print("3. merged_dfに天気データが実際に含まれていません。")
print("   - integrate_cot_with_existing_data関数は天気データを含んでいません")
print("   - 天気データはintegrated_dfに含まれていますが、merged_dfには含まれていません")
print()
print("【解決策】")
print("1. all_featuresにweather_featuresも追加する")
print("2. 天気関連の特徴量の検出キーワードを拡張（'abidian', 'abidjan', 'ghana'を含む）")
print("3. merged_dfに天気データを含める")
print("   - integrated_dfを使用する")
print("   - または、integrate_cot_with_existing_data関数を修正する")
print()
print("【修正内容】")
print("- all_features = original_features + cot_features + weather_features")
print("- weather_featuresの検出ロジックを拡張")
print("- デバッグ用の出力を追加して、各カテゴリの特徴量数を確認可能に")
print("- 天気関連の列名の詳細表示を追加")
print("- merged_dfに天気データを含める方法を提供") 