import torch
import numpy as np
import matplotlib.pyplot as plt
from train_model import load_and_prepare_data, TFTWrapper
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import RMSE
from pytorch_forecasting.data import GroupNormalizer

def run_interpretability_analysis():
    # 1. データのロードと予測
    CSV_PATH = "processed_store_sales.csv"
    data = load_and_prepare_data(CSV_PATH)
    
    # パラメータ設定 (train_model.py と一致させる)
    max_prediction_length = 7
    max_encoder_length = 30
    training_cutoff = data.time_idx.max() - max_prediction_length
    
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
    
    dataloader = training.to_dataloader(train=False, batch_size=64, num_workers=0)
    
    # モデルの再構築 (パラメータを正確に再現)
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
    
    # 2. 予測の実行 (mode="raw" で重みを取得)
    print("Generating attention weights and variable importance...")
    with torch.no_grad():
        output = tft_wrapper.model.predict(dataloader, mode="raw", return_x=True)
    
    # 3. pytorch-forecasting の標準解釈プロット
    # interpretation 変数重要度やアテンションの統合ビュー
    interpretation = tft_wrapper.model.interpret_output(output[0], reduction="sum")
    
    # --- 可視化 1: 変数重要度 (Variable Importance) ---
    figures = tft_wrapper.model.plot_interpretation(interpretation)
    
    # 保存 (存在するすべての図を保存)
    for key, fig in figures.items():
        fig.savefig(f"tft_importance_{key.lower()}.png")
        print(f"Saved interpretation plot: tft_importance_{key.lower()}.png")
    
    print("Standard interpretation plots saved (Attention, Static, Encoder, Decoder).")
    
    # 5. 可視化 (標準プロットで十分強力なため、手動抽出は省略)
    print("Interpretation plots generated: ")
    for key in figures.keys():
        print(f" - tft_importance_{key.lower()}.png")
    
    print("All interpretability analysis charts completed.")

if __name__ == "__main__":
    run_interpretability_analysis()
