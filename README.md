# Bitcoin Daily Price Forecasting with an Enhanced BiLSTM

A from-scratch re-implementation of my MSc thesis, *Cryptocurrency Price Forecasting Using Machine Learning* (Urmia University of Technology, December 2025).

The goal is to predict the **next-day closing price of Bitcoin** and to test honestly whether three enhancements to a standard BiLSTM improve accuracy.

## Data

Daily observations from **1 January 2020 to 30 September 2025** (2,085 usable days after feature construction).

| Feature | Source |
|---|---|
| Open, High, Low, Close, Volume | Yahoo Finance (`yfinance`, ticker `BTC-USD`) |
| Fear & Greed Index | alternative.me API |
| Federal Funds Rate | FRED (series `DFF`) |

Missing values are forward-filled (only past information is used).

### Features used in the final model

All features are **relative** (they do not depend on the price level):

- `LogReturn`: log(Close_t / Close_t-1)
- `RangePct`: (High − Low) / Close
- `BodyPct`: (Close − Open) / Close
- `VolChange`: daily % change in volume
- `Volatility`: 14-day rolling std of log returns (regime indicator)
- `FearGreed`, `FedRate`

## Method

**Baseline BiLSTM:** one bidirectional LSTM layer (64 units), uses the last hidden state, no volatility feature.

**Enhanced BiLSTM** adds three ideas from the thesis:

1. **Log-return target:** the model predicts the next-day log return, and the price is rebuilt as `C_t+1 = C_t × exp(r_t+1)`.
2. **Regime-aware input:** a rolling-volatility feature tells the model whether the market is calm or volatile.
3. **Weighted temporal aggregation:** an attention-style layer learns a weight for each day in the input window instead of using only the last day.

### Setup

| Setting | Value |
|---|---|
| Window length (M) | 7 days |
| Units per direction | 64 |
| Optimizer | SGD with momentum 0.9, learning rate 0.001 |
| Loss | MSE |
| Dropout | 0.2 |
| Early stopping | patience 20, best weights restored |
| Split | chronological 70% / 15% / 15% (train / validation / test) |
| Normalization | mean and std from the training set only |

Test period: **22 November 2024 to 30 September 2025**.

## Results (test set, mean ± std over 5 random seeds)

| Model | MAE (USD) | MAPE |
|---|---|---|
| Baseline BiLSTM | 1565 ± 13 | 1.58% |
| Enhanced BiLSTM | 1557 ± 11 | 1.58% |
| Naive forecast (tomorrow = today) | 1540 | 1.56% |

![Actual vs predicted prices](results.png)

## Key findings

1. **Price-level features hurt.** A first version that also used raw prices and coin supply reached MAE ≈ 1787. The test period (≈ 80k–120k USD) lies far outside the training range (≈ 5k–70k USD), so the network had to extrapolate. Switching to relative features reduced MAE to ≈ 1552.
2. **The enhancements give only a small gain.** The enhanced model is about 8 USD better than the baseline on average, which is smaller than the variation between random seeds. The improvement is therefore not statistically clear.
3. **No model beats the naive forecast.** In the zoomed plot, the predictions follow the actual price with a one-day lag. This is consistent with Bitcoin's daily price behaving close to a random walk.

## Note on the thesis results

The thesis reports lower errors (test MAE ≈ 675). This independent re-implementation did not reproduce those numbers. All results in this repository are exactly what this code produces.

## How to run

1. Open `bitcoin_bilstm.ipynb` in [Google Colab](https://colab.research.google.com).
2. Run the cells from top to bottom. No installation is needed.

## Possible next steps

- Walk-forward (rolling) evaluation instead of a single split
- Directional accuracy (up/down) as an extra metric
- On-chain features (hash rate, active addresses)
- Probabilistic forecasts with prediction intervals

## Author

**Ali Khalid Abdulwahid Alsadi**

MSc in Computer Science (Artificial Intelligence)

ali.khalid.alsadi@gmail.com
