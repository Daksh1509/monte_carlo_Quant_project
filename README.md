# Monte Carlo Simulation for Stock Price Forecasting

Simulates thousands of possible future stock price paths using **Geometric Brownian Motion (GBM)**, computes portfolio risk metrics including **Value at Risk (VaR)** and **CVaR**, using real market data.

---

## What Is Monte Carlo Simulation?

Instead of predicting one future price, we simulate **1,000+ possible futures** based on historical volatility and return. The distribution of those outcomes tells us the range of likely prices and the risk of large losses.

---

## Core Formula — Geometric Brownian Motion

$$S(t + \Delta t) = S(t) \cdot \exp\left[\left(\mu - \frac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\, Z\right]$$

Where $Z \sim \mathcal{N}(0,1)$ is a random draw from a standard normal distribution.

---

## Features
- Simulates N price paths over any time horizon
- Computes **VaR (95% & 99%)** and **CVaR / Expected Shortfall**
- Pulls real stock parameters from Yahoo Finance via `yfinance`
- Supports **portfolio-level** simulation with weights
- 3 publication-quality charts

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Results

### Simulated Price Paths
![Paths](outputs/simulation_paths.png)

### Return Distribution
![Distribution](outputs/return_distribution.png)

### Value at Risk
![VaR](outputs/var_chart.png)

---

## Sample Output

| Metric             | Value     |
|--------------------|-----------|
| Initial Price      | $174.50   |
| Expected Price (1yr)| $192.30  |
| Prob. of Profit    | 63.40%    |
| VaR (95%)          | -18.72%   |
| CVaR (95%)         | -24.31%   |

---

## Project Structure

```
monte_carlo_project/
├── src/
│   ├── __init__.py
│   ├── monte_carlo.py
│   └── real_data.py
├── notebooks/analysis.ipynb
├── outputs/
├── tests/test_monte_carlo.py
├── main.py
├── requirements.txt
└── README.md
```
