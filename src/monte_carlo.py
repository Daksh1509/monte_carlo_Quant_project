import numpy as np


class MonteCarlo:
    def __init__(self, S0, mu, sigma, T, dt, n_simulations):
        """
        S0           = Initial stock price
        mu           = Expected annual return (e.g., 0.10 = 10%)
        sigma        = Annual volatility (e.g., 0.20 = 20%)
        T            = Time horizon in years (e.g., 1 = 1 year)
        dt           = Time step (e.g., 1/252 = 1 trading day)
        n_simulations= Number of simulation paths
        """
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.T = T
        self.dt = dt
        self.n_simulations = n_simulations
        self.n_steps = int(T / dt)
        self.paths = None  # filled after run_simulation()

    def run_simulation(self):
        """
        Simulates stock price paths using Geometric Brownian Motion (GBM):
        S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
        where Z ~ N(0,1)
        """
        np.random.seed(42)  # reproducibility
        paths = np.zeros((self.n_steps + 1, self.n_simulations))
        paths[0] = self.S0

        for t in range(1, self.n_steps + 1):
            Z = np.random.standard_normal(self.n_simulations)
            paths[t] = paths[t - 1] * np.exp(
                (self.mu - 0.5 * self.sigma ** 2) * self.dt
                + self.sigma * np.sqrt(self.dt) * Z
            )

        self.paths = paths
        return paths

    def final_prices(self):
        """Returns the final price of each simulation path."""
        if self.paths is None:
            raise ValueError("Run run_simulation() first.")
        return self.paths[-1]

    def expected_price(self):
        return np.mean(self.final_prices())

    def price_std(self):
        return np.std(self.final_prices())

    def value_at_risk(self, confidence=0.95):
        """
        VaR at given confidence level.
        Returns the dollar loss not exceeded with (confidence)% probability.
        """
        final = self.final_prices()
        returns = (final - self.S0) / self.S0
        var = np.percentile(returns, (1 - confidence) * 100)
        return var  # negative value = loss

    def conditional_var(self, confidence=0.95):
        """CVaR / Expected Shortfall — average loss beyond the VaR threshold."""
        final = self.final_prices()
        returns = (final - self.S0) / self.S0
        var = self.value_at_risk(confidence)
        cvar = returns[returns <= var].mean()
        return cvar

    def probability_of_profit(self):
        """% of simulations where final price > initial price."""
        return np.mean(self.final_prices() > self.S0) * 100

    def summary(self):
        final = self.final_prices()
        returns = (final - self.S0) / self.S0
        print(f"\n{'='*52}")
        print(f"  Monte Carlo Simulation Summary")
        print(f"{'='*52}")
        print(f"  Initial Price       : ${self.S0:.2f}")
        print(f"  Simulations         : {self.n_simulations:,}")
        print(f"  Time Horizon        : {self.T} year(s)")
        print(f"  Expected Final Price: ${self.expected_price():.2f}")
        print(f"  Std Dev of Prices   : ${self.price_std():.2f}")
        print(f"  Min Final Price     : ${final.min():.2f}")
        print(f"  Max Final Price     : ${final.max():.2f}")
        print(f"  Prob. of Profit     : {self.probability_of_profit():.2f}%")
        print(f"  VaR  (95%)          : {self.value_at_risk(0.95):.2%}")
        print(f"  CVaR (95%)          : {self.conditional_var(0.95):.2%}")
        print(f"{'='*52}\n")
