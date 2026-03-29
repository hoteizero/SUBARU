import polars as pl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# 1. データセットの定義
class DemandDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

# 2. LSTMモデルの定義
class DemandLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim):
        super(DemandLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
    def forward(self, x):
        h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def prepare_sequences(filepath, seq_length=30, pred_length=7):
    # Polarsでデータ読み込み
    df = pl.read_csv(filepath)
    
    # 供給リスクが高い時期の視覚化用に2026年前後を抽出
    # 特徴量: ['demand', 'Supply_Disruption_Index', 'rolling_mean_7d', 'rolling_mean_30d', 'lag_1d', 'lag_7d']
    features = ['demand', 'Supply_Disruption_Index', 'rolling_mean_7d', 'rolling_mean_30d']
    
    # スケーリング (StandardScaler)
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df.select(features).to_numpy())
    
    sequences = []
    targets = []
    
    # 時系列データのスライディングウィンドウ作成
    for i in range(len(data_scaled) - seq_length - pred_length):
        seq = data_scaled[i : i + seq_length]
        target = data_scaled[i + seq_length : i + seq_length + pred_length, 0] # 0 = demand
        sequences.append(seq)
        targets.append(target)
        
    return np.array(sequences), np.array(targets), scaler, features

def train_lstm():
    # データ準備
    FILE_PATH = "processed_store_sales.csv"
    SEQ_LEN = 30
    PRED_LEN = 7
    
    X, y, scaler, features = prepare_sequences(FILE_PATH, SEQ_LEN, PRED_LEN)
    
    # 学習・テスト分割 (最後の方をテストへ)
    split = int(len(X) * 0.9)
    train_x, test_x = X[:split], X[split:]
    train_y, test_y = y[:split], y[split:]
    
    train_dataset = DemandDataset(train_x, train_y)
    test_dataset = DemandDataset(test_x, test_y)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # モデル初期化
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DemandLSTM(input_dim=len(features), hidden_dim=64, layer_dim=2, output_dim=PRED_LEN).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 学習ループ
    print(f"Starting LSTM training on {device}...")
    epochs = 20
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for seq, target in train_loader:
            seq, target = seq.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(seq)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {train_loss/len(train_loader):.4f}")
            
    # 予測と可視化
    model.eval()
    with torch.no_grad():
        sample_x, sample_y = test_dataset[0]
        sample_x = sample_x.unsqueeze(0).to(device)
        prediction = model(sample_x).cpu().numpy()
        
        # 逆スケーリング (一部)
        # demandのみ逆変換するには、scalerの平均/分散から逆算
        mu = scaler.mean_[0]
        std = scaler.scale_[0]
        
        pred_actual = prediction * std + mu
        true_actual = sample_y.numpy() * std + mu
        
        # 簡易プロット
        plt.figure(figsize=(10, 5))
        plt.plot(range(PRED_LEN), true_actual, label="Actual Demand", marker='o')
        plt.plot(range(PRED_LEN), pred_actual[0], label="Predicted Demand", marker='x', linestyle='--')
        plt.title("Next 7 Days Demand Forecast (2026 Scenario)")
        plt.xlabel("Days Ahead")
        plt.ylabel("Demand")
        plt.legend()
        plt.grid(True)
        plt.savefig("demand_forecast_result.png")
        print("Forecast plot saved as 'demand_forecast_result.png'")

    torch.save(model.state_dict(), "lstm_demand_model.pth")
    print("Model training completed and saved.")

if __name__ == "__main__":
    train_lstm()
