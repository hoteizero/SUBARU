import torch
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from lightning.pytorch import Trainer
from train_model import load_and_prepare_data, TFTWrapper
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import MAE, RMSE
from pytorch_forecasting.data import GroupNormalizer

def run_cross_validation(folds=3):
    CSV_PATH = "processed_store_sales.csv"
    data = load_and_prepare_data(CSV_PATH)
    
    # 期間の分割
    max_time = data["time_idx"].max()
    test_size = 30 # 各Foldでのテスト期間（30日）
    
    # 交差検証のカットオフポイントを設定
    cutoffs = [max_time - (i + 1) * test_size for i in range(folds)]
    cutoffs.reverse() # 古い順に並べる
    
    fold_results = []
    
    print(f"Starting TimeSeries Cross-Validation with {folds} folds...")
    
    for i, cutoff in enumerate(cutoffs):
        print(f"\n--- FOLD {i+1} (Cutoff: Day {cutoff}) ---")
        
        # 1. Dataset準備
        max_prediction_length = 7
        max_encoder_length = 30
        
        training = TimeSeriesDataSet(
            data[lambda x: x.time_idx <= cutoff],
            time_idx="time_idx", target="demand", group_ids=["item_id"],
            min_encoder_length=max_encoder_length // 2, max_encoder_length=max_encoder_length,
            min_prediction_length=1, max_prediction_length=max_prediction_length,
            static_categoricals=["item_id"],
            time_varying_known_reals=["time_idx", "Supply_Disruption_Index"],
            time_varying_unknown_reals=["demand", "rolling_mean_7d", "rolling_mean_30d", "lag_1d", "lag_7d"],
            target_normalizer=GroupNormalizer(groups=["item_id"], transformation="softplus"),
            add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        )
        
        # 検証データの作成 (元の設定を引き継ぐ)
        test_data = data[lambda x: (x.time_idx > cutoff - max_encoder_length) & (x.time_idx <= cutoff + test_size)]
        test_dataset = TimeSeriesDataSet.from_dataset(training, test_data, stop_randomization=True)
        test_dataloader = test_dataset.to_dataloader(train=False, batch_size=64, num_workers=0)
        
        # 2. モデルの学習 (デモ用にエポック数を制限)
        tft_wrapper = TFTWrapper(training, learning_rate=0.01, hidden_size=16, output_size=1, loss=RMSE())
        trainer = Trainer(max_epochs=2, accelerator="auto", logger=False, enable_checkpointing=False)
        
        train_dataloader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
        trainer.fit(tft_wrapper, train_dataloaders=train_dataloader)
        
        # 3. 評価
        tft_wrapper.model.eval()
        with torch.no_grad():
            # 予測
            predictions = tft_wrapper.model.predict(test_dataloader, return_x=False)
            actuals = torch.cat([y[0] for x, y in iter(test_dataloader)], dim=0)
            
            # 誤差計算 (MAE / RMSE)
            fold_mae = MAE()(predictions, actuals).item()
            fold_rmse = RMSE()(predictions, actuals).item()
            
            print(f"Fold {i+1} Results -> MAE: {fold_mae:.2f}, RMSE: {fold_rmse:.2f}")
            fold_results.append(fold_mae)

    # 4. 最終結果の集計
    avg_mae = np.mean(fold_results)
    std_mae = np.std(fold_results)
    
    print("\n" + "="*40)
    print(" CROSS-VALIDATION SUMMARY")
    print("="*40)
    print(f"Average MAE over {folds} folds: {avg_mae:.4f} (±{std_mae:.4f})")
    print("="*40)

if __name__ == "__main__":
    run_cross_validation()
