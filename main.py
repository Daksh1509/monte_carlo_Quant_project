import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from src.monte_carlo import MonteCarlo
from src.real_data import get_stock_params

os.makedirs('outputs', exist_ok=True)


# ── 1. Parameters ────────────────────────────────────────────────
ticker = 'AAPL'
S0, mu, sigma = get_stock_params(ticker)

T            = 1          # 1 year
dt           = 1 / 252    # daily steps
n_sims       = 1000       # number of simulation paths


# ── 2. Run Simulation ────────────────────────────────────────────
mc = MonteCarlo(S0=S0, mu=mu, sigma=sigma, T=T, dt=dt, n_simulations=n_sims)
mc.run_simulation()
mc.summary()


# ── 3. Chart 1: Simulated Price Paths ────────────────────────────
def plot_simulation_paths(mc, ticker):
    time_axis = np.linspace(0, mc.T, mc.n_steps + 1)

    plt.figure(figsize=(12, 6))
    # Plot first 200 paths with low opacity
    plt.plot(time_axis, mc.paths[:, :200], alpha=0.15, linewidth=0.7, color='steelblue')
    # Plot mean path on top
    plt.plot(time_axis, mc.paths.mean(axis=1), color='red',
             linewidth=2.5, label='Mean Path')
    plt.axhline(y=mc.S0, linestyle='--', color='black',
                linewidth=1.2, label=f'Start Price ${mc.S0:.2f}')
    plt.title(f'Monte Carlo Simulation — {ticker} ({mc.n_simulations:,} Paths, {mc.T}yr)',
              fontsize=14)
    plt.xlabel('Time (Years)')
    plt.ylabel('Stock Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/simulation_paths.png', dpi=150)
    plt.close()
    print("Saved → outputs/simulation_paths.png")


# ── 4. Chart 2: Final Return Distribution ────────────────────────
def plot_return_distribution(mc, ticker):
    final   = mc.final_prices()
    returns = (final - mc.S0) / mc.S0 * 100  # in %

    var_pct = mc.value_at_risk(0.95) * 100

    plt.figure(figsize=(10, 5))
    plt.hist(returns, bins=80, color='steelblue', edgecolor='white',
             alpha=0.85, label='Simulated Returns')
    plt.axvline(x=var_pct, color='red', linewidth=2,
                linestyle='--', label=f'VaR 95%: {var_pct:.2f}%')
    plt.axvline(x=returns.mean(), color='green', linewidth=2,
                linestyle='--', label=f'Mean: {returns.mean():.2f}%')
    plt.title(f'Distribution of {ticker} Final Returns ({mc.n_simulations:,} Simulations)',
              fontsize=14)
    plt.xlabel('Return (%)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/return_distribution.png', dpi=150)
    plt.close()
    print("Saved → outputs/return_distribution.png")


# ── 5. Chart 3: VaR Visualization ────────────────────────────────
def plot_var_chart(mc, ticker):
    final   = mc.final_prices()
    returns = (final - mc.S0) / mc.S0 * 100

    var_95  = mc.value_at_risk(0.95) * 100
    var_99  = mc.value_at_risk(0.99) * 100
    cvar_95 = mc.conditional_var(0.95) * 100

    plt.figure(figsize=(10, 5))
    plt.hist(returns, bins=80, color='lightsteelblue',
             edgecolor='white', alpha=0.9, label='All Returns')

    # Shade the loss tail (below VaR 95%)
    loss_returns = returns[returns <= var_95]
    plt.hist(loss_returns, bins=40, color='red', alpha=0.6,
             label=f'Loss Tail (below VaR 95%)')

    plt.axvline(x=var_95,  color='red',    linewidth=2, linestyle='--',
                label=f'VaR  95%:  {var_95:.2f}%')
    plt.axvline(x=var_99,  color='darkred', linewidth=2, linestyle='-.',
                label=f'VaR  99%:  {var_99:.2f}%')
    plt.axvline(x=cvar_95, color='orange', linewidth=2, linestyle=':',
                label=f'CVaR 95%: {cvar_95:.2f}%')

    plt.title(f'Value at Risk (VaR) — {ticker}', fontsize=14)
    plt.xlabel('Return (%)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/var_chart.png', dpi=150)
    plt.close()
    print("Saved → outputs/var_chart.png")


# ── Run all charts ───────────────────────────────────────────────
plot_simulation_paths(mc, ticker)
plot_return_distribution(mc, ticker)
plot_var_chart(mc, ticker)
