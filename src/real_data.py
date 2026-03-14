import yfinance as yf
import numpy as np


def get_stock_params(ticker: str, period: str = '2y'):
    """
    Downloads historical data and computes:
    - Latest closing price (S0)
    - Annualized mean daily return (mu)
    - Annualized volatility (sigma)
    """
    data = yf.download(ticker, period=period, progress=False)
    close = data['Close'].dropna()

    log_returns = np.log(close / close.shift(1)).dropna()

    S0    = float(close.iloc[-1])
    mu    = float(log_returns.mean() * 252)       # annualized
    sigma = float(log_returns.std() * np.sqrt(252))  # annualized

    print(f"\n  [{ticker}] S0=${S0:.2f} | μ={mu:.2%} | σ={sigma:.2%}")
    return S0, mu, sigma


def get_portfolio_params(tickers: list, weights: list, period: str = '2y'):
    """
    Computes weighted portfolio mu and sigma for a list of tickers.
    weights must sum to 1.0
    """
    import pandas as pd

    assert abs(sum(weights) - 1.0) < 1e-6, "Weights must sum to 1.0"

    all_returns = {}
    prices = {}

    for ticker in tickers:
        data = yf.download(ticker, period=period, progress=False)
        close = data['Close'].dropna()
        prices[ticker] = float(close.iloc[-1])
        all_returns[ticker] = np.log(close / close.shift(1)).dropna()

    returns_df = pd.DataFrame(all_returns).dropna()

    # Weighted portfolio return and volatility
    mu_individual    = returns_df.mean() * 252
    cov_matrix       = returns_df.cov() * 252
    weights_arr      = np.array(weights)

    portfolio_mu     = float(weights_arr @ mu_individual.values)
    portfolio_sigma  = float(np.sqrt(weights_arr @ cov_matrix.values @ weights_arr))

    # Weighted average starting price (for a $10,000 portfolio)
    portfolio_S0     = 10000.0

    print(f"\n  Portfolio μ={portfolio_mu:.2%} | σ={portfolio_sigma:.2%}")
    return portfolio_S0, portfolio_mu, portfolio_sigma
