import torch
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from train_model import load_and_prepare_data, TFTWrapper
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import RMSE

from pytorch_forecasting.data import GroupNormalizer

def run_business_impact_analysis():
    # 1. パラメータ設定 (ビジネス・ドメインを想定)
    STOCKOUT_UNIT_COST = 500  # 欠品1件あたりの損失 (円/個)
    INVENTORY_UNIT_COST = 50  # 在庫1件あたりの保管コスト (円/個)
    
    # 2. データのロードと予測
    CSV_PATH = "processed_store_sales.csv"
    data = load_and_prepare_data(CSV_PATH)
    
    max_prediction_length = 7
    max_encoder_length = 30
    training_cutoff = data["time_idx"].max() - max_prediction_length
    
    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="demand",
        group_ids=["item_id"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["item_id"],
        time_varying_known_reals=["time_idx", "Supply_Disruption_Index"],
        time_varying_unknown_reals=[
            "demand", "rolling_mean_7d", "rolling_mean_30d", "lag_1d", "lag_7d"
        ],
        target_normalizer=GroupNormalizer(
            groups=["item_id"], transformation="softplus"
        ),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    
    dataloader = training.to_dataloader(train=False, batch_size=256, num_workers=0)
    
    tft_wrapper = TFTWrapper(training, learning_rate=0.03, hidden_size=16, attention_head_size=1, 
                             dropout=0.1, hidden_continuous_size=8, output_size=1, loss=RMSE())
    tft_wrapper.model.load_state_dict(torch.load("tft_model.pth", weights_only=True))
    tft_wrapper.model.eval()
    
    with torch.no_grad():
        # 予測実行
        output = tft_wrapper.model.predict(dataloader, return_x=True)
        # 予測結果の取得 (NamedTuple か Tuple のためインデックスで取得)
        predictions = output[0].cpu().numpy()
        actuals = output[1]["decoder_target"].cpu().numpy()
        
        # デバッグ: 統計情報の出力
        print(f"DEBUG - Predictions Stats: mean={np.nanmean(predictions):.2f}, nan_count={np.isnan(predictions).sum()}")
        print(f"DEBUG - Actuals Stats:     mean={np.nanmean(actuals):.2f}, nan_count={np.isnan(actuals).sum()}")
        
        # NaNへの対処
        predictions = np.nan_to_num(predictions, nan=0.0)
        
    # 3. ビジネス指標への変換
    # 予測誤差 (Actual - Predicted)
    errors = actuals - predictions
    
    # 欠品と在庫過多の算出
    stockouts = np.maximum(0, errors)      # 実際需要 > 予測需要
    overstock = np.maximum(0, -errors)     # 実際需要 < 予測需要
    
    # 損失額の算出
    total_stockout_loss = np.sum(stockouts) * STOCKOUT_UNIT_COST
    total_inventory_cost = np.sum(overstock) * INVENTORY_UNIT_COST
    total_impact = total_stockout_loss + total_inventory_cost
    
    # 4. ベースライン（前日踏襲：Naive Forecast）との比較分析
    # AI無しの場合の基準値として、単純な前日の需要をそのまま予測とした場合
    baseline_pred = np.zeros_like(actuals)
    baseline_pred[:, 1:] = actuals[:, :-1]
    baseline_pred[:, 0] = actuals[:, 0] # 最初の1日は簡易的に埋める
    
    baseline_errors = actuals - baseline_pred
    baseline_stockout = np.sum(np.maximum(0, baseline_errors)) * STOCKOUT_UNIT_COST
    baseline_inventory = np.sum(np.maximum(0, -baseline_errors)) * INVENTORY_UNIT_COST
    baseline_total = baseline_stockout + baseline_inventory
    
    # 5. レポート出力
    savings = baseline_total - total_impact
    savings_rate = (savings / baseline_total) * 100 if baseline_total > 0 else 0
    
    print("=" * 40)
    print(" BUSINESS IMPACT ANALYSIS (PROTOTYPE)")
    print("=" * 40)
    print(f"Total AI Prediction Loss:  ¥{total_impact:,.0f}")
    print(f"Total Baseline Loss:       ¥{baseline_total:,.0f}")
    print("-" * 40)
    print(f"POTENTIAL SAVINGS:         ¥{savings:,.0f}")
    print(f"EFFICIENCY IMPROVEMENT:    {savings_rate:.1f}%")
    print("-" * 40)
    print(f"Stockout Loss:   ¥{total_stockout_loss:,.0f}")
    print(f"Inventory Cost:  ¥{total_inventory_cost:,.0f}")
    print("=" * 40)
    
    # グラフ化
    labels = ["Baseline (Moving Avg)", "AI (TFT)"]
    stockout_costs = [baseline_stockout, total_stockout_loss]
    inv_costs = [baseline_inventory, total_inventory_cost]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(labels, stockout_costs, label="Stockout Loss (¥)")
    ax.bar(labels, inv_costs, bottom=stockout_costs, label="Inventory Cost (¥)")
    ax.set_title("Financial Impact Analysis: AI vs Baseline")
    ax.set_ylabel("Total Cost (Yen)")
    ax.legend()
    
    plt.tight_layout()
    output_img = "business_impact_comparison.png"
    plt.savefig(output_img)
    print(f"Analysis chart saved to {output_img}")
    plt.show()

if __name__ == "__main__":
    run_business_impact_analysis()
