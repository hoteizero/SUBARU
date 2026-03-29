import torch
import torch.nn as nn
import numpy as np
import polars as pl
from train_lstm import DemandLSTM, prepare_sequences
import matplotlib.pyplot as plt

def run_scenario_analysis():
    # 1. 保存されたモデルとスケーラーのロード
    FILE_PATH = "processed_store_sales.csv"
    X, y, scaler, features = prepare_sequences(FILE_PATH)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DemandLSTM(input_dim=len(features), hidden_dim=64, layer_dim=2, output_dim=7).to(device)
    model.load_state_dict(torch.load("lstm_demand_model.pth", weights_only=True))
    model.eval()
    
    # 2. シナリオ作成 (ある一定期間のデータを基に供給リスクだけを変える)
    # 元のサンプルデータ (1件抽出)
    base_seq = X[-5:] # 最新のシーケンス
    
    # シナリオ①: リスクなし (Supply_Disruption_Index = 0.0)
    # INDEX 1 (Supply_Disruption_Index) を 0.0 にセット
    normal_seq = base_seq.copy()
    normal_seq[:, :, 1] = -1.0 # StandardScaledされた 0.0 に相当（適当な負値）
    
    # シナリオ②: 高リスク (Supply_Disruption_Index = 1.0)
    # INDEX 1 を 1.0 にセット
    disruption_seq = base_seq.copy()
    disruption_seq[:, :, 1] = 2.0 # 高い値
    
    # 3. 予測
    with torch.no_grad():
        norm_pred = model(torch.FloatTensor(normal_seq).to(device)).cpu().numpy()
        disrupt_pred = model(torch.FloatTensor(disruption_seq).to(device)).cpu().numpy()
        
    # 4. 逆スケーリング (demand)
    mu = scaler.mean_[0]
    std = scaler.scale_[0]
    
    norm_actual = norm_pred[0] * std + mu
    disrupt_actual = disrupt_pred[0] * std + mu
    
    # 5. 可視化
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 8), norm_actual, label="Scenario: Business as Usual", marker='o', color='blue')
    plt.plot(range(1, 8), disrupt_actual, label="Scenario: Supply Disruption (2026 Risk)", marker='x', color='red', linestyle='--')
    plt.title("Impact of Geopolitical Risk on Demand Forecast (2026 Model)")
    plt.xlabel("Days Ahead")
    plt.ylabel("Demand (Units)")
    plt.legend()
    plt.grid(True)
    plt.savefig("scenario_impact_analysis.png")
    print("Scenario analysis chart saved as 'scenario_impact_analysis.png'")

if __name__ == "__main__":
    run_scenario_analysis()
