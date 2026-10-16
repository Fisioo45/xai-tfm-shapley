"""
Proposition 1 check: closed-form proxy credit under the conditional value function,
c(rho) = rho / (rho + sqrt(4 - 3 rho^2)), against the observed proxy credit (linear family).

Usage (after analyze_e1e2.py):
  python proposition_check.py --metrics analysis/e1e2/metrics.csv
"""
import argparse

import numpy as np
import pandas as pd


def proxy_credit_conditional(rho):
    rho = np.asarray(rho, float)
    return rho / (rho + np.sqrt(4 - 3 * rho ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="analysis/e1e2/metrics.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.metrics)
    lin = d[d.family == "linear"]
    obs = lin.pivot_table(index=["model", "paradigm"], columns="rho", values="proxy_credit")
    pred = pd.Series(proxy_credit_conditional(obs.columns.values), index=obs.columns, name="Proposition 1")
    pd.set_option("display.width", 200)
    print("Proxy credit, linear family (mean over conditions)")
    print(pd.concat([obs, pred.to_frame().T]).round(3).to_string())


if __name__ == "__main__":
    main()
