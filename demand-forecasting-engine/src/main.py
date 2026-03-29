import polars as pl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta

# ==========================================
# 1. データの高速生成 (Polars)
# ==========================================
def generate_mega_data(n_items=1000, n_days=1000):
    print(f"Generating {n_items * n_days:,} rows of data...")
    start_date = datetime(2024, 1, 1)
    
    # アイテムIDと日付の組み合わせを作成
    item_ids = np.arange(n_items)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]
    
    # Polarsで一気に構築
    df = pl.DataFrame({
        "item_id": np.repeat(item_ids, n_days),
        "date": dates * n_items
    })
    
    # 需要とリスク指数の生成 (ベクトル演算)
    n_rows = n_items * n_days
    demand = np.random.gamma(shape=2.0, scale=20.0, size=n_rows)
    # 2026年以降(約730日後)にリスクが高まる設定
    risk_index = np.random.uniform(0, 0.3, size=n_rows)
    
    df = df.with_columns([
        pl.lit(demand).alias("demand"),
        pl.lit(risk_index).alias("risk_index")
    ])
    
    # 2026年シナリオ: 特定の期間にリスクが急上昇
    df = df.with_columns([
        pl.when(pl.col("date") >= datetime(2026, 1, 1))
        .then(pl.col("risk_index") + np.random.uniform(0.3, 0.6))
        .otherwise(pl.col("risk_index"))
        .alias("risk_index")
    ])
    
    # リスクが高いと需要が減る相関
    df = df.with_columns([
        (pl.col("demand") * (1 - pl.col("risk_index") * 0.25)).alias("demand")
    ])
    
    return df

# ==========================================
# 2. Polarsによる特徴量作成 (LazyFrame)
# ==========================================
def engineer_features(df):
    print("Engineering features with Polars LazyFrame...")
    lf = df.lazy()
    
    # 曜日・月の抽出
    lf = lf.with_columns([
        pl.col("date").dt.weekday().alias("weekday"),
        pl.col("date").dt.month().alias("month")
    ])
    
    # 過去7日間のラグ特徴量
    lf = lf.sort(["item_id", "date"])
    for i in range(1, 8):
        lf = lf.with_columns([
            pl.col("demand").shift(i).over("item_id").alias(f"lag_{i}d")
        ])
    
    # 欠損値処理
    lf = lf.drop_nulls()
    
    return lf.collect()

# ==========================================
# 3. PyTorchデータセットとモデル
# ==========================================
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

class DemandLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ==========================================
# 4. メイン処理
# ==========================================
def main():
    # データ生成と処理
    raw_df = generate_mega_data()
    df = engineer_features(raw_df)
    
    # 特徴量選択
    feature_cols = ["risk_index", "weekday", "month"] + [f"lag_{i}d" for i in range(1, 8)]
    target_col = "demand"
    
    # スケーリング
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df.select(feature_cols).to_numpy())
    y_scaled = (df[target_col].to_numpy() - df[target_col].mean()) / df[target_col].std()
    
    # シーケンス化 (簡易版: 1点予測)
    # 本来はスライディングウィンドウだが、100万行なのでメモリ配慮して直近の状態を次元として扱う
    X_reshaped = X_scaled.reshape(X_scaled.shape[0], 1, X_scaled.shape[1])
    
    # 学習・テスト分割
    train_size = int(len(X_reshaped) * 0.8)
    train_x, test_x = X_reshaped[:train_size], X_reshaped[train_size:]
    train_y, test_y = y_scaled[:train_size], y_scaled[train_size:]
    
    train_loader = DataLoader(TimeSeriesDataset(train_x, train_y), batch_size=1024, shuffle=True)
    
    # モデル
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DemandLSTM(input_dim=len(feature_cols)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.MSELoss()
    
    # 学習
    print(f"Training LSTM on {device}...")
    model.train()
    for epoch in range(5): # プロトタイプなので5エポック
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
        
    # 可視化 (2026年シナリオ影響分析)
    model.eval()
    with torch.no_grad():
        # テストデータの最後の方から1つのアイテムをピックアップ
        sample_size = 30
        actual = df[target_col].to_numpy()[-sample_size:]
        risk = df["risk_index"].to_numpy()[-sample_size:]
        
        # 予測
        test_inputs = torch.FloatTensor(X_reshaped[-sample_size:]).to(device)
        preds = model(test_inputs).cpu().numpy()
        
        # 逆スケーリング (簡易)
        preds_rescaled = preds * df[target_col].std() + df[target_col].mean()
        
        plt.figure(figsize=(12, 6))
        plt.subplot(2, 1, 1)
        plt.plot(actual, label="Actual Demand", color="blue", alpha=0.6)
        plt.plot(preds_rescaled, label="Predicted Demand", color="red", linestyle="--")
        plt.title("Next Generation Demand Forecast (1M Rows Simulation)")
        plt.legend()
        
        plt.subplot(2, 1, 2)
        plt.fill_between(range(sample_size), risk, color="orange", alpha=0.3, label="Supply Risk Index")
        plt.ylabel("Risk Index")
        plt.legend()
        
        plt.tight_layout()
        plt.savefig("main_forecast_analysis.png")
        print("Analysis completed. Graph saved as 'main_forecast_analysis.png'")

if __name__ == "__main__":
    main()
