import polars as pl
import numpy as np
from datetime import datetime
import os

def preprocess_pipeline(csv_path="data/real_sales.csv", is_real_data=True):
    """
    Polars LazyFrame を使用して、本物またはダミーデータを高速に前処理する。
    """
    print(f"🚀 Starting Polars preprocessing for: {csv_path}")
    
    if not os.path.exists(csv_path):
        print(f"❌ Error: {csv_path} が見つかりません。")
        return

    # 1. LazyFrameとして読み込み
    lf = pl.scan_csv(csv_path)
    
    # 2. カラム名の標準化（本物データとモデル用名称の橋渡し）
    if is_real_data:
        # Kaggleデータのカラム名を、モデルが期待する名称にリネーム
        lf = lf.rename({
            "Date": "date",
            "Units Sold": "demand",
            "Product ID": "item_id"
        })
        # 日付型への変換
        lf = lf.with_columns(pl.col("date").str.to_datetime("%Y-%m-%d"))
    else:
        # ダミーデータ用
        lf = lf.with_columns(pl.col("date").str.to_datetime())

    # 3. 異常値のクリッピング (0〜500の範囲に収める)
    lf = lf.with_columns(
        pl.col("demand").clip(lower_bound=0, upper_bound=500)
    )

    # 4. 特徴量エンジニアリング (移動平均 & ラグ)
    # item_id ごとにグループ化して計算
    lf = lf.sort(["item_id", "date"])
    
    lf = lf.with_columns([
        # ラグ特徴量 (1日前, 7日前)
        pl.col("demand").shift(1).over("item_id").alias("lag_1d"),
        pl.col("demand").shift(7).over("item_id").alias("lag_7d"),
        
        # 移動平均 (7日, 30日)
        pl.col("demand").rolling_mean(window_size=7).over("item_id").alias("rolling_mean_7d"),
        pl.col("demand").rolling_mean(window_size=30).over("item_id").alias("rolling_mean_30d"),
    ])
    
    # 5. 欠損値を 0 で埋める（ラグの初日など）
    lf = lf.fill_null(0)
    
    # 最後に計算を実行 (collect)
    df_processed = lf.collect()
    
    # 保存先を data/ フォルダに変更して統一感を出す
    os.makedirs("data", exist_ok=True)
    output_path = "data/processed_sales.csv"
    df_processed.write_csv(output_path)
    
    print(f"✅ Success! Preprocessed data saved to {output_path}")
    print(f"📊 Final Shape: {df_processed.shape}")
    return df_processed

if __name__ == "__main__":
    # 【本番設定】Kaggleの本物データを処理する
    # data/real_sales.csv が存在することを確認して実行
    preprocess_pipeline(csv_path="data/real_sales.csv", is_real_data=True)