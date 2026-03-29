import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

# --- 【最重要】インポートパスの修正 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
# ------------------------------------

try:
    from src.train_model import load_and_prepare_data, TFTWrapper
except ImportError:
    st.error("❌ 'src' フォルダが見つからないか、エラーが発生しています。")
    st.stop()

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.data import GroupNormalizer

# デザイン設定
st.set_page_config(page_title="Demand AI Forecast", layout="wide")
st.title("🏹 需要予測 AI エンジン (Real Data Ver.)")
st.markdown("""
本物の小売データ（約7.6万行）から学習した Temporal Fusion Transformer (TFT) を用いた、向こう7日間の需要予測シミュレーターです。
""")

# 定数設定 (学習時と一致させる)
MAX_PREDICTION_LENGTH = 7
MAX_ENCODER_LENGTH = 30
CSV_PATH = "data/processed_sales.csv"
MODEL_PATH = "tft_model.pth"

@st.cache_resource
def get_model_and_data():
    if not os.path.exists(CSV_PATH):
        st.error(f"❌ {CSV_PATH} が存在しません。前処理を実行してください。")
        st.stop()

    data = load_and_prepare_data(CSV_PATH)
    
    # 訓練用データセットのメタデータ構築 (データの型を推論するために必要)
    # 学習時と同じ cutoff を使用
    training_cutoff = data["time_idx"].max() - MAX_PREDICTION_LENGTH
    
    training = TimeSeriesDataSet(
        data[data.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="demand",
        group_ids=["item_id"],
        min_encoder_length=MAX_ENCODER_LENGTH // 2,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=1,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        static_categoricals=["item_id", "Store ID"],
        time_varying_known_categoricals=["Weather Condition", "Promotion", "Seasonality", "Epidemic", "Category", "Region"],
        time_varying_known_reals=["time_idx", "Price", "Discount", "Competitor Pricing"],
        time_varying_unknown_reals=["demand", "rolling_mean_7d", "rolling_mean_30d", "lag_1d", "lag_7d"],
        target_normalizer=GroupNormalizer(groups=["item_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    
    # TFTの初期化
    tft_wrapper = TFTWrapper(
        training, 
        hidden_size=32, 
        attention_head_size=2, 
        output_size=7, 
        loss=QuantileLoss(quantiles=[0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
    )
    
    if os.path.exists(MODEL_PATH):
        tft_wrapper.model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        tft_wrapper.model.eval()
    else:
        st.warning("⚠️ 'tft_model.pth' がまだ生成されていません。学習完了を待ってください。")
        
    return tft_wrapper, training, data

wrapper, training, data = get_model_and_data()

# サイドバーで Store ID と Product ID を選択
st.sidebar.header("🔍 条件選択")
store_list = sorted(data["Store ID"].unique())
selected_store = st.sidebar.selectbox("対象の店舗 (Store ID)", store_list)

# 選択した店舗に関連する商品のみを表示
filtered_items = sorted(data[data["Store ID"] == selected_store]["item_id"].unique())
selected_item = st.sidebar.selectbox("対象の商品 (Product ID)", filtered_items)

# シミュレーター表示
try:
    # 2. 推論用データの抽出
    # 予測対象となる最後のウィンドウを取得 (Encoder + Decoder 期間分)
    item_store_data = data[(data["item_id"] == selected_item) & (data["Store ID"] == selected_store)]
    
    if len(item_store_data) < MAX_ENCODER_LENGTH:
        st.error("データ不足です。選択したアイテムには予測に必要な過去データが集計されていません。")
        st.stop()
        
    # 最新の MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH 分を抽出
    last_idx = item_store_data["time_idx"].max()
    test_data = item_store_data[item_store_data.time_idx > last_idx - (MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH)]
    
    # 将来の予測を実行
    test_dataset = TimeSeriesDataSet.from_dataset(training, test_data, stop_randomization=True)
    dataloader = test_dataset.to_dataloader(train=False, batch_size=1)
    
    with torch.no_grad():
        raw_output = wrapper.model.predict(dataloader, mode="raw", return_x=True)
        # Quantile予測結果の抽出 [batch, prediction_length, n_quantiles]
        predictions = raw_output.output.prediction[0].cpu().numpy()
        # 実際の実績値 (Decoderターゲット)
        actuals = raw_output.x["decoder_target"][0].cpu().numpy()
        
    st.subheader(f"📊 {selected_store} / {selected_item} の需要予測")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    steps = np.arange(1, MAX_PREDICTION_LENGTH + 1)
    
    # 予測値の描画 (Median: index 3)
    ax.plot(steps, predictions[:, 3], 'o-', label="AI予測 (中央値: 50%)", color="#E63946", linewidth=2)
    # 信頼区間の描画 (P10 - P90)
    ax.fill_between(steps, predictions[:, 1], predictions[:, 5], color="#E63946", alpha=0.1, label="信頼区間 (P10 - P90)")
    # P25 - P75
    ax.fill_between(steps, predictions[:, 2], predictions[:, 4], color="#E63946", alpha=0.2, label="信頼区間 (P25 - P75)")
    
    # 実績値の描画
    ax.plot(steps, actuals, 'x--', label="実際の実績値", color="#457B9D", markersize=8)
    
    ax.set_ylim(0, max(predictions.max(), actuals.max()) * 1.5)
    ax.set_title(f"Next {MAX_PREDICTION_LENGTH} Days Demand Forecast")
    ax.set_xlabel("Predicted Steps (Days)")
    ax.set_ylabel("Demand (Units)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    
    st.pyplot(fig)
    
    # 数値によるサマリー
    cols = st.columns(3)
    cols[0].metric("予測平均需要", f"{predictions[:, 3].mean():.1f}")
    cols[1].metric("最大需要リスク (P90)", f"{predictions[:, 5].max():.1f}")
    cols[2].metric("実績平均", f"{actuals.mean():.1f}")

    st.info("💡 グラフの赤いエリアは強気・弱気の予測範囲を示しています。実績値がこの範囲内に収まっているか確認してください。")

except Exception as e:
    st.error(f"シミュレーション中にエラーが発生しました: {e}")