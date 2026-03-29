# AI-Driven Next-Gen Demand Forecasting Engine (2026 Strategy)

2026年の不安定なグローバルサプライチェーン・リスクに対応した、PolarsとPyTorch (TFT) による次世代需要予測エンジンのプロトタイプです。
技術的な「精度」を経営的な「利益」に変換し、予測の「根拠」を可視化することで、意思決定の質を向上させます。

## 🗺️ アーキテクチャ・フロー (Architecture Flow)

```mermaid
graph TD
    A[生データ 100万行] -->|Polars: 高速処理| B(堅牢な前処理)
    B -->|異常値Clip / F-Fill| C{学習用データ}
    C -->|TFT Wrapper| D[深層学習 PyTorch]
    D -->|学習済みモデル| E{多角的な検証}
    
    E -->|1. 根拠可視化| F[Attention Analysis]
    E -->|2. 経営インパクト| G[Money Impact: 削減額可視化]
    E -->|3. 過去検証| H[Backtest: 実績との突き合わせ]
    E -->|4. 弱点特定| I[Error Analysis Report]
    
    I -->|フィードバック| B
```

## 📂 プロジェクト構成

- **`src/`**: コアロジック (Python)
    - `main.py`: エントリポイント
    - `data_preprocessing.py`: Polarsによる高速・堅牢な前処理
    - `train_model.py`: Temporal Fusion Transformer (TFT) の学習パイプライン
    - `visualize_results.py`: 予測結果とリスク指数の可視化
    - `business_impact_analysis.py`: 誤差を「金額（欠品・在庫コスト）」に変換
    - `backtest_model.py`: 過去1.5年で学習し直近半年で実力を試す
    - `error_analysis_report.py`: 大外しした「魔の特定日」をデバッグ
    - `tft_interpretability_analysis.py`: アテンション・ウェイトによる根拠の抽出
    - `timeseries_cross_validation.py`: 時系列交差検証による汎化性能の担保
- **`outputs/`**: 生成物
    - `.png`: すべての可視化グラフ
    - `.csv`: 前処理済みデータとデバッグレポート
- **`docs/`**: ドキュメント

## 🚀 今後のロードマップ (Future Roadmap)

### Phase 1: 実データへの「毒見」 (1-2週間)
ダックス社の実務用CSV（部品点数、リードタイム、過去10年の実績）を流し込み、`error_analysis_report.py` を用いて、AIが既存のロジックではパニックを起こす「予測困難な急所」を特定する。

### Phase 2: 特徴量の「肉付け」 (2-4週間)
現在の「供給リスク指数」に加え、以下の外部変数をPolarsで多重結合し、予測の解像度を劇的に向上させる。
- 原材料市場価格（鉄鋼、銅など）
- 日経平均・為替変動（経済動向）
- 海外特定地域の政情不安指数（SNS・ニュースAPI連携）

### Phase 3: 「地熱」への転用シミュレーション (1ヶ月〜)
この需要予測ロジックを、製造業の「製品需要」から「電力需要・熱源出力」の最適化に応用。
地熱発電や熱供給システムの需給バランスを数分単位で予測し、エネルギーマネジメント・システム (EMS) のバックボーンとしてプロトタイプを構築する。

---
*Created by Antigravity AI Code Assistant for the Next-Gen AI Engineer.*
