import urllib.request
import json
from datetime import datetime

def test_cftc_api():
    """Test the CFTC API and show all available columns for COCOA"""

    # CFTC API endpoint
    base_url = "https://publicreporting.cftc.gov/resource/kh3c-gbw2.json"
    cocoa_code = "073732"

    # Build query for recent data
    query = f"cftc_contract_market_code='{cocoa_code}'"
    query_encoded = query.replace("'", "%27").replace("=", "%3D")
    url = f"{base_url}?$where={query_encoded}&$limit=5&$order=report_date_as_yyyy_mm_dd%20DESC"

    print("=== CFTC COCOA データ API テスト ===")
    print(f"URL: {url}")

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode())

        print(f"\n✅ 成功: {len(data)} 件のレコードを取得")

        if data:
            sample_record = data[0]

            print(f"\n=== 利用可能な全データ列 ===")
            position_columns = {}
            other_columns = []

            for key, value in sorted(sample_record.items()):
                if 'position' in key.lower() or 'long' in key.lower() or 'short' in key.lower():
                    position_columns[key] = value
                else:
                    other_columns.append((key, value))

            print(f"\n📊 ポジション関連列 ({len(position_columns)}個):")
            for col, val in position_columns.items():
                print(f"  {col}: {val}")

            print(f"\n📈 重要な列の詳細:")
            important_cols = {
                'open_interest_all': 'オープンインタレスト（全体）',
                'm_money_positions_long_all': '大口投機筋（ロング）',
                'm_money_positions_short_all': '大口投機筋（ショート）',
                'prod_merc_positions_long': '実需筋（ロング）',
                'prod_merc_positions_short': '実需筋（ショート）',
                'nonrept_positions_long_all': '小口投機筋（ロング）',
                'nonrept_positions_short_all': '小口投機筋（ショート）',
                'swap_positions_long_all': 'スワップディーラー（ロング）',
                'swap__positions_short_all': 'スワップディーラー（ショート）',
                'other_rept_positions_long': 'その他報告義務者（ロング）',
                'other_rept_positions_short': 'その他報告義務者（ショート）'
            }

            print(f"\n🎯 修正されたマッピング結果:")
            for api_col, description in important_cols.items():
                if api_col in sample_record:
                    val = sample_record[api_col]
                    print(f"  ✅ {api_col}: {val} ({description})")
                else:
                    print(f"  ❌ {api_col}: 見つかりません")

            # Show latest few records
            print(f"\n📅 最新データ（3件）:")
            for i, record in enumerate(data[:3]):
                date = record.get('report_date_as_yyyy_mm_dd', 'N/A')
                oi = record.get('open_interest_all', 0)
                print(f"  {i+1}. {date}: OI={oi}")

        return True

    except Exception as e:
        print(f"❌ エラー: {str(e)}")
        return False

if __name__ == "__main__":
    test_cftc_api() 