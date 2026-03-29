import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from train_model import load_and_prepare_data, TFTWrapper
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.data import GroupNormalizer

def visualize_tft_quantiles():
    # 1. データの準備
    CSV_PATH = "processed_store_sales.csv"
    data = load_and_prepare_data(CSV_PATH)
    
    max_prediction_length = 7
    max_encoder_length = 30
    training_cutoff = data["time_idx"].max() - max_prediction_length
    
    # 学習時と同じ正規化・設定でDatasetを再構成
    training = TimeSeriesDataSet(
        data[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx", target="demand", group_ids=["item_id"],
        min_encoder_length=max_encoder_length // 2, max_encoder_length=max_encoder_length,
        min_prediction_length=1, max_prediction_length=max_prediction_length,
        static_categoricals=["item_id"],
        time_varying_known_reals=["time_idx", "Supply_Disruption_Index"],
        time_varying_unknown_reals=["demand", "rolling_mean_7d", "rolling_mean_30d", "lag_1d", "lag_7d"],
        target_normalizer=GroupNormalizer(groups=["item_id"], transformation="softplus"),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )
    
    # 予測用データ
    dataloader = training.to_dataloader(train=False, batch_size=128, num_workers=0)
    
    # 2. モデルの再構築
    print("Loading Quantile TFT model...")
    tft_wrapper = TFTWrapper(
        training,
        hidden_size=16,
        attention_head_size=1,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=7, # 分位数
        loss=QuantileLoss()
    )
    tft_wrapper.model.load_state_dict(torch.load("tft_model.pth", weights_only=True))
    tft_wrapper.model.eval()
    
    # 3. 予測実行
    with torch.no_grad():
        output = tft_wrapper.model.predict(dataloader, return_x=True)
        # rawモードでなくても、quantilesが入っているはず。mode="raw"を推奨
        raw_output = tft_wrapper.model.predict(dataloader, mode="raw", return_x=True)
        
        # predictions shape: (batch_size, n_prediction_steps, n_quantiles)
        predictions = raw_output.output.prediction.cpu().numpy()
        x = raw_output.x
        
    # 4. 可視化 (アイテム0の1つの予測ウィンドウを選択)
    item_idx = 0
    actual = x["decoder_target"][item_idx].cpu().numpy()
    
    # 分位数の抽出 (Default: [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
    q10 = predictions[item_idx, :, 1] # 10% quantile
    q50 = predictions[item_idx, :, 3] # 50% (median)
    q90 = predictions[item_idx, :, 5] # 90% quantile
    
    risk_data = x["decoder_cont"][item_idx, :, 1].cpu().numpy() # 供給リスク
    
    # グラフ描画
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    steps = range(1, 8)
    ax1.plot(steps, actual, 'o-', label="Actual Demand", color="blue", linewidth=2)
    ax1.plot(steps, q50, 'x--', label="AI Median Prediction (50%)", color="red", alpha=0.8)
    
    # 予測区間 (80% 信頼区間相当: 10% to 90%)
    ax1.fill_between(steps, q10, q90, color="red", alpha=0.15, label="80% Prediction Interval")
    
    ax1.set_xlabel("Days Ahead (Horizon)")
    ax1.set_ylabel("Demand (Units)")
    ax1.legend(loc="upper left")
    
    # 右軸: 供給リスク
    ax2 = ax1.twinx()
    ax2.fill_between(steps, risk_data, color="orange", alpha=0.1, label="Supply Risk Context")
    ax2.set_ylabel("Risk Index (2026 Simulation)")
    ax2.set_ylim(0, 1.0)
    
    plt.title("Advanced Demand Forecast with Uncertainty (Quantile Regression)")
    fig.tight_layout()
    plt.savefig("quantile_forecast_result.png")
    print("Saved quantile prediction plot to quantile_forecast_result.png")
    plt.show()

if __name__ == "__main__":
    visualize_tft_quantiles()
