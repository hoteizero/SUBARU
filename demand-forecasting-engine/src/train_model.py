import polars as pl
import pandas as pd
import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss, SMAPE
from pytorch_forecasting.data import GroupNormalizer
from datetime import datetime

# ==========================================
# 1. Lightning 2.x 対応のラッパークラス (QuantileLoss対応)
# ==========================================
class TFTWrapper(pl.LightningModule):
    def __init__(self, training_dataset, **kwargs):
        super().__init__()
        # デフォルト値を設定
        params = {
            "loss": QuantileLoss(),
            "output_size": 7
        }
        params.update(kwargs) # kwargs があれば優先
        
        self.model = TemporalFusionTransformer.from_dataset(
            training_dataset,
            **params
        )
        self.save_hyperparameters(ignore=["training_dataset"])

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        out = self.model(x)
        pred = out.prediction if hasattr(out, "prediction") else out
        loss = self.model.loss(pred, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        out = self.model(x)
        pred = out.prediction if hasattr(out, "prediction") else out
        loss = self.model.loss(pred, y)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return self.model.configure_optimizers()

# ==========================================
# 2. データ準備
# ==========================================
def load_and_prepare_data(filepath):
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["item_id", "date"])
    df["time_idx"] = df.groupby("item_id").cumcount()
    
    # 全てのカテゴリ変数を確実に文字列型に変換
    cat_cols = ["item_id", "Store ID", "Weather Condition", "Promotion", "Seasonality", "Epidemic", "Category", "Region"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
            
    # 全ての数値変数を確実にfloat型に変換 (欠損値対策含む)
    num_cols = ["demand", "Price", "Discount", "Competitor Pricing", "lag_1d", "lag_7d", "rolling_mean_7d", "rolling_mean_30d"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
            
    return df

# ==========================================
# 3. 学習実行
# ==========================================
def train_tft():
    data = load_and_prepare_data("data/processed_sales.csv")
    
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
        static_categoricals=["item_id", "Store ID"],
        time_varying_known_categoricals=["Weather Condition", "Promotion", "Seasonality", "Epidemic", "Category", "Region"],
        time_varying_known_reals=["time_idx", "Price", "Discount", "Competitor Pricing"],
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
    
    validation = TimeSeriesDataSet.from_dataset(training, data, predict=True, stop_randomization=True)
    
    batch_size = 128
    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)
    
    # モデルの初期化
    tft_wrapper = TFTWrapper(
        training,
        loss=QuantileLoss(quantiles=[0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]),
        learning_rate=0.01,
        hidden_size=32,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=8,
        log_interval=10
    )
    
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="auto",
        enable_model_summary=True,
        gradient_clip_val=0.1,
        callbacks=[
            EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=10, verbose=False, mode="min"),
            LearningRateMonitor(logging_interval="step"),
            ModelCheckpoint(filename="best_tft", monitor="val_loss", mode="min", save_top_k=1),
        ],
    )
    
    trainer.fit(
        tft_wrapper,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )
    
    best_tft = tft_wrapper.model
    torch.save(best_tft.state_dict(), "tft_model.pth")
    print("Training with QuantileLoss completed.")
    return best_tft, val_dataloader

if __name__ == "__main__":
    train_tft()
