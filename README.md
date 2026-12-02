# WACRC: Wasserstein-Adaptive Conformal Risk Control Under Streaming Covariate Shift

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch%20%7C%20XGBoost-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Reproducibility suite for **WACRC**, a score-free, dual-timescale Wasserstein-adaptive conformal risk control wrapper for selective prediction and abstention on non-stationary real-world data streams.

---

## Problem & Method

Standard selective classifiers (softmax thresholding, temperature scaling) and static exchangeable conformal predictors (`Split-CRC`, `IW-CRC`) suffer sharp selective-risk spikes above target $\alpha = 5\%$ budgets as feature distributions drift over time.

**WACRC** couples local Wasserstein-1 ($W_1$) drift estimation with delayed feedback risk tracking (`Open` / `Abstain` control) over **5 heterogeneous host architectures**:
- `DeepMLP` (Residual Feedforward)
- `HostResNet1D` (1D Convolutional Residual Network)
- `HostUNet1D` (Encoder-Decoder Architecture)
- `HostBiLSTMAttn` (Recurrent Self-Attention Network)
- `XGBoost` (Gradient Boosted Trees)

---

## 270-Run Factorial Streaming Benchmark (`main.ipynb`, Cell 11)

Evaluated across **3 natural covariate-shift streams $\times$ 5 host architectures $\times$ 6 wrappers $\times$ 3 random seeds** (`270` runs):

| Benchmark Stream | Modality & Natural Shift | Train / Cal / Stream Test | Mean (Peak) Shift $W_1 / \sigma$ |
| :--- | :--- | :---: | :---: |
| **Chemical Sensor Drift** | 128-Ch MOX Gas Sensors (36-month aging) | 7,300 / 2,425 / 4,175 | 0.736 (4.787) |
| **Wearable HAR Drift** | 561-Ch Smartphone IMU (30 disjoint human subjects) | 5,009 / 1,673 / 3,617 | 0.630 (1.277) |
| **Ecological Transect Drift** | 54-Ch Topographic Survey (500 spatial plots) | 10,520 / 3,480 / 6,000 | 3.663 (8.047) |

### Chemical Sensor Drift Selective Risk Summary (Target Risk $\le 5\%$, 15-Run Aggregate)

| Calibration / Abstention Wrapper | Selective Risk (%) `[95% CI]` | Accepted Coverage (%) | Window Violation Rate (%) | BH-FDR $q$ vs. WACRC |
| :--- | :---: | :---: | :---: | :---: |
| Uncalibrated Softmax | 16.08 $\pm$ 7.79 `[12.72, 20.01]` | 87.56 $\pm$ 8.16 | 67.00 $\pm$ 19.89 | $3.27 \times 10^{-5}$ |
| Temperature Scaling | 10.52 $\pm$ 7.06 `[7.28, 13.92]` | 72.80 $\pm$ 10.44 | 49.00 $\pm$ 28.36 | $3.27 \times 10^{-5}$ |
| Split-CRC (Static Conformal) | 8.54 $\pm$ 6.61 `[5.57, 11.70]` | 66.11 $\pm$ 10.00 | 40.33 $\pm$ 30.26 | $3.27 \times 10^{-5}$ |
| IW-CRC (Importance-Weighted) | 7.32 $\pm$ 6.28 `[4.55, 10.30]` | 61.85 $\pm$ 10.32 | 35.33 $\pm$ 29.43 | $3.27 \times 10^{-5}$ |
| Online ACI (Delayed Feedback) | 1.75 $\pm$ 1.78 `[0.97, 2.66]` | 41.39 $\pm$ 13.45 | 8.67 $\pm$ 8.96 | $1.00 \times 10^{-3}$ |
| **WACRC (Proposed)** | **0.59 $\pm$ 0.53 `[0.33, 0.85]`** | 19.96 $\pm$ 9.20 | **3.00 $\pm$ 4.14** | **Ref** |

Includes full delay-horizon sensitivity ($D = 0..800$ steps), progressive 5-stage ablations, score-free controls, and warm-started inference latency profiling.

---

## Repository Contents

- `main.ipynb` - Full 17-cell experimental pipeline (UCI Gas Drift, UCI HAR, Forest Covertype ingestion, host training, 270-run factorial conformal sweep, and Wilcoxon + BH-FDR tables).
- `requirements.txt` - Python dependencies.
- `LICENSE` - MIT License.

---

## Usage

```bash
git clone https://github.com/ahkharsha/WACRC.git
cd WACRC
pip install -r requirements.txt
```

Run `main.ipynb` sequentially in JupyterLab or Google Colab.

---

## License

Released under the [MIT License](./LICENSE).
