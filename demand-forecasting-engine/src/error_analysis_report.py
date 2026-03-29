import torch
import numpy as np
import polars as pl
from train_model import load_and_prepare_data, TFTWrapper
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import RMSE
from pytorch_forecasting.data import GroupNormalizer

def run_error_analysis_report(top_n=20):
    # 1. データとモデルの読み込み
    CSV_PATH = "processed_store_sales.csv"
    # load_and_prepare_data は Pandas を返す可能性がある（train_model.pyの実装に依存）
    data_pd = load_and_prepare_data(CSV_PATH)
    data = pl.from_pandas(data_pd) if not isinstance(data_pd, pl.DataFrame) else data_pd
    
    max_prediction_length = 7
    max_encoder_length = 30
    training_cutoff = data["time_idx"].max() - max_prediction_length
    
    training = TimeSeriesDataSet(
        data_pd, # TimeSeriesDataSet は内部で Pandas を好む
        time_idx="time_idx", target="demand", group_ids=["item_id"],
        min_encoder_length=max_encoder_length // 2, max_encoder_length=max_encoder_length,
        min_prediction_length=1, max_prediction_length=max_prediction_length,
        static_categoricals=["item_id"],
        time_varying_known_reals=["time_idx", "Supply_Disruption_Index"],
        time_varying_unknown_reals=["demand", "rolling_mean_7d", "rolling_mean_30d", "lag_1d", "lag_7d"],
        target_normalizer=GroupNormalizer(groups=["item_id"], transformation="softplus"),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )
    
    dataloader = training.to_dataloader(train=False, batch_size=256, num_workers=0)
    
    # モデルの構築 (パラメータを正確に再現)
    tft_wrapper = TFTWrapper(
        training,
        hidden_size=16,
        attention_head_size=1,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=1,
        loss=RMSE()
    )
    tft_wrapper.model.load_state_dict(torch.load("tft_model.pth", weights_only=True))
    tft_wrapper.model.eval()
    
    # 2. 予測の実行
    print("Capturing top errors and analyzing factors...")
    with torch.no_grad():
        output = tft_wrapper.model.predict(dataloader, return_x=True)
        # アンパック
        predictions = output[0].cpu().numpy().flatten()
        actuals = output[1]["decoder_target"].cpu().numpy().flatten()
        
        # アイテムIDの抽出 (x_cat または decoder_cat)
        x_dict = output[1]
        n_decoder_steps = x_dict["decoder_target"].shape[1]
        
        # モデルバージョンによってキーが異なるため、x_cat または decoder_cat から抽出
        cat_key = next((k for k in ["static_categoricals", "x_cat", "decoder_cat"] if k in x_dict), None)
        if cat_key:
            # 最初のカラムが item_id であると想定（static_categoricals の定義に準拠）
            item_ids_encoded = x_dict[cat_key][:, 0].cpu().numpy()
        else:
            item_ids_encoded = np.zeros(x_dict["decoder_target"].shape[0])

        item_ids_latened = np.repeat(item_ids_encoded, n_decoder_steps)
        # 時刻インデックスの直接抽出 (正規化されていない生の値をデコーダーから取得)
        time_indices = x_dict["decoder_time_idx"].cpu().numpy().flatten()
        
        # リスク指数 (こちらは正規化されたままでも傾向は見れるが、できれば生がいいがデコーダーから抽出)
        risk_indices = x_dict["decoder_cont"][:, :, 1].cpu().numpy().flatten()
        
    # 3. 誤差リストの作成
    results_df = pl.DataFrame({
        "time_idx": time_indices.astype(int),
        "item_idx_encoded": item_ids_latened.astype(int),
        "actual": actuals,
        "prediction": predictions,
        "risk_index": risk_indices
    }).with_columns([
        (pl.col("actual") - pl.col("prediction")).abs().alias("abs_error")
    ])
    
    # カテゴリマッピングの作成 (安全な方法)
    try:
        if training.categorical_encoders and "item_id" in training.categorical_encoders:
            item_map = {i: name for i, name in enumerate(training.categorical_encoders["item_id"].classes_)}
        else:
            # フォールバック: 元データのユニークなソート済みリストを使用（エンコーダの挙動と一致させる）
            unique_items = sorted(data["item_id"].unique().to_list())
            item_map = {i: name for i, name in enumerate(unique_items)}
    except Exception as e:
        print(f"Warning: Could not build item map: {e}")
        item_map = {}
    
    # 紐付け処理 (item_id列を作成して結合可能にする)
    item_map_df = pl.DataFrame({
        "item_idx_encoded": [int(k) for k in item_map.keys()],
        "item_id": list(item_map.values())
    })
    results_df = results_df.join(item_map_df, on="item_idx_encoded", how="left")
    
    # 元データから日付を紐付け (item_id と time_idx のセットで一意に)
    # 比較対象を直近30日間に広げる
    analysis_start_idx = data["time_idx"].max() - 30
    
    meta_df = data.select(["item_id", "time_idx", "date"]).unique()
    
    # 結合前のインデックス範囲を確認 (デバッグ)
    print(f"DEBUG: results_df time_idx range: {results_df['time_idx'].min()} to {results_df['time_idx'].max()}")
    print(f"DEBUG: meta_df time_idx range: {meta_df['time_idx'].min()} to {meta_df['time_idx'].max()}")
    print(f"DEBUG: Filtering with time_idx >= {analysis_start_idx}")

    # Joinして日付列を解決
    n_total = len(results_df)
    n_valid = len(results_df.filter(pl.col("abs_error").is_not_nan()))
    print(f"Total prediction samples: {n_total}")
    print(f"Valid (Non-NaN) error samples: {n_valid}")
    
    # 緩和されたフィルタ（まず100件見てみる）
    error_report_pre = results_df.join(meta_df, on=["item_id", "time_idx"], how="left")

    error_report = error_report_pre \
        .filter(pl.col("time_idx") >= analysis_start_idx) \
        .with_columns([
            pl.col("date").dt.weekday().alias("weekday") 
        ]) \
        .sort("abs_error", descending=True, nulls_last=True) \
        .head(top_n)
    
    print(f"Final samples for report: {len(error_report)}")
    if len(error_report) > 0:
        print("Sample Metadata (First Row):", error_report.head(1).to_dicts())
    
    # 4. レポート表示
    print("\n" + "=" * 80)
    print(f" ERROR ANALYSIS REPORT: TOP {top_n} LARGEST MISMATCHES")
    print("=" * 80)
    
    # 日本語曜日のマッピング
    wd_map = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    
    print(f"{'Date':<12} | {'Item':<10} | {'Act':>5} | {'Pred':>5} | {'Error':>5} | {'Risk':>5} | {'Wday'}")
    print("-" * 80)
    
    for row in error_report.iter_rows(named=True):
        date_str = str(row["date"]).split(" ")[0]
        weekday_name = wd_map.get(row["weekday"], "???")
        item = row["item_id"] if row["item_id"] else "Global"
        
        # NaNへの対応（デバッグ版）
        pred_val = f"{row['prediction']:>5.1f}" if not np.isnan(row['prediction']) else "  NaN"
        err_val = f"{row['abs_error']:>5.1f}" if not np.isnan(row['abs_error']) else "  NaN"
        
        print(f"{date_str:<12} | {item:<10} | {row['actual']:>5.1f} | {pred_val} | {err_val} | {row['risk_index']:>5.2f} | {weekday_name}")

    print("=" * 80)
    print("Advice: If high errors match high risk, check lagging effects or supply chains stability.")
    
    # 保存
    error_report.write_csv("error_debug_report.csv")
    print("\nReport saved to error_debug_report.csv")

if __name__ == "__main__":
    run_error_analysis_report()
