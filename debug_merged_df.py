import pandas as pd
import numpy as np

# デバッグ用の関数
def debug_merged_df_issue():
    """
    merged_dfがNoneになっている問題を診断する関数
    """
    print("=== merged_df デバッグ開始 ===")
    
    # 1. グローバル変数を確認
    try:
        print("1. グローバル変数の確認:")
        print(f"main_df exists: {'main_df' in globals()}")
        if 'main_df' in globals():
            print(f"main_df shape: {main_df.shape}")
            print(f"main_df columns: {list(main_df.columns)}")
        
        print(f"result_df exists: {'result_df' in globals()}")
        if 'result_df' in globals():
            print(f"result_df shape: {result_df.shape}")
            print(f"result_df columns: {list(result_df.columns)}")
        
        print(f"merged_df exists: {'merged_df' in globals()}")
        if 'merged_df' in globals():
            print(f"merged_df type: {type(merged_df)}")
            if merged_df is not None:
                print(f"merged_df shape: {merged_df.shape}")
                print(f"merged_df columns: {list(merged_df.columns)}")
            else:
                print("merged_df is None!")
        
    except Exception as e:
        print(f"エラーが発生しました: {e}")
    
    # 2. integrate_cot_with_existing_data関数をテスト
    try:
        print("\n2. integrate_cot_with_existing_data関数のテスト:")
        if 'main_df' in globals() and 'result_df' in globals():
            print("関数を実行中...")
            test_result = integrate_cot_with_existing_data(main_df, result_df)
            print(f"関数の戻り値の型: {type(test_result)}")
            if test_result is not None:
                print(f"戻り値の形状: {test_result.shape}")
                print(f"戻り値の列: {list(test_result.columns)}")
            else:
                print("関数がNoneを返しました！")
        else:
            print("main_dfまたはresult_dfが存在しません")
    
    except Exception as e:
        print(f"関数実行中にエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== デバッグ終了 ===")

# 実行
if __name__ == "__main__":
    debug_merged_df_issue() 