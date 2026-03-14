import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.monte_carlo import MonteCarlo


def get_mc():
    mc = MonteCarlo(S0=100, mu=0.10, sigma=0.20, T=1, dt=1/252, n_simulations=5000)
    mc.run_simulation()
    return mc


def test_paths_shape():
    mc = get_mc()
    expected_steps = int(1 / (1/252)) + 1  # 253 rows
    assert mc.paths.shape == (expected_steps, 5000), \
        f"Unexpected shape: {mc.paths.shape}"
    print("✅ test_paths_shape passed")


def test_initial_price_correct():
    mc = get_mc()
    assert mc.paths[0, 0] == 100.0, "First row must equal S0"
    print("✅ test_initial_price_correct passed")


def test_all_prices_positive():
    mc = get_mc()
    assert (mc.paths > 0).all(), "All simulated prices must be positive"
    print("✅ test_all_prices_positive passed")


def test_expected_price_reasonable():
    mc = get_mc()
    # E[S(T)] = S0 * exp(mu * T) = 100 * exp(0.1) ≈ 110.5
    theoretical = 100 * np.exp(0.10 * 1)
    actual = mc.expected_price()
    assert abs(actual - theoretical) < 5.0, \
        f"Expected price {actual:.2f} too far from theoretical {theoretical:.2f}"
    print(f"✅ test_expected_price_reasonable passed (got ${actual:.2f}, theory ${theoretical:.2f})")


def test_var_is_negative():
    mc = get_mc()
    var = mc.value_at_risk(0.95)
    assert var < 0, f"VaR must represent a loss (negative), got {var}"
    print(f"✅ test_var_is_negative passed (VaR={var:.2%})")


def test_cvar_worse_than_var():
    mc = get_mc()
    var  = mc.value_at_risk(0.95)
    cvar = mc.conditional_var(0.95)
    assert cvar <= var, "CVaR must be worse (more negative) than VaR"
    print(f"✅ test_cvar_worse_than_var passed (CVaR={cvar:.2%} ≤ VaR={var:.2%})")


def test_prob_of_profit_range():
    mc = get_mc()
    pop = mc.probability_of_profit()
    assert 0 <= pop <= 100, f"Probability must be 0–100, got {pop}"
    print(f"✅ test_prob_of_profit_range passed ({pop:.2f}%)")


if __name__ == '__main__':
    test_paths_shape()
    test_initial_price_correct()
    test_all_prices_positive()
    test_expected_price_reasonable()
    test_var_is_negative()
    test_cvar_worse_than_var()
    test_prob_of_profit_range()
    print("\n🎉 All 7 tests passed!")
