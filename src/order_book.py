"""
order_book.py
=============
Simulation d'un carnet d'ordres (Limit Order Book)
avec arrivées d'ordres modélisées par des processus de Poisson.

Paramètres clés :
    lambda_b : intensité d'arrivée des ordres buy
    lambda_s : intensité d'arrivée des ordres sell
    sigma    : volatilité du prix mid
    dt       : pas de temps
"""

import numpy as np
import pandas as pd


class OrderBook:
    """
    Simule un carnet d'ordres simplifié.

    Le prix mid suit un mouvement brownien.
    Les ordres arrivent selon des processus de Poisson.
    """

    def __init__(self, S0=100.0, sigma=0.2, lambda_b=10.0,
                 lambda_s=10.0, dt=1/252, seed=42):
        """
        S0       : prix initial du sous-jacent
        sigma    : volatilité annuelle
        lambda_b : nb moyen d'ordres buy par unité de temps
        lambda_s : nb moyen d'ordres sell par unité de temps
        dt       : pas de temps (1/252 = 1 jour)
        """
        self.S0       = S0
        self.sigma    = sigma
        self.lambda_b = lambda_b
        self.lambda_s = lambda_s
        self.dt       = dt
        self.seed     = seed
        np.random.seed(seed)

    def simuler_prix_mid(self, n_steps):
        """
        Simule le prix mid via mouvement brownien géométrique.
        dS = sigma * S * dW
        """
        dW = np.random.randn(n_steps) * self.sigma * np.sqrt(self.dt)
        log_returns = -0.5 * self.sigma**2 * self.dt + dW
        prix = self.S0 * np.exp(np.cumsum(log_returns))
        return np.insert(prix, 0, self.S0)

    def simuler_arrivees(self, n_steps):
        """
        Simule les arrivées d'ordres buy et sell
        via processus de Poisson.

        Nb d'arrivées sur [t, t+dt] ~ Poisson(lambda * dt)
        """
        arrivees_buy  = np.random.poisson(self.lambda_b * self.dt, n_steps)
        arrivees_sell = np.random.poisson(self.lambda_s * self.dt, n_steps)
        return arrivees_buy, arrivees_sell

    def simuler(self, n_steps=1000):
        """
        Simulation complète du carnet d'ordres.

        Returns:
            DataFrame avec prix, arrivées, spread implicite
        """
        prix = self.simuler_prix_mid(n_steps)
        arrivees_buy, arrivees_sell = self.simuler_arrivees(n_steps)

        # Spread bid-ask implicite (proportionnel à la vol)
        spread = self.sigma * np.sqrt(self.dt) * prix[:-1] * 2

        # Déséquilibre order flow
        imbalance = arrivees_buy - arrivees_sell

        data = []
        for i in range(n_steps):
            data.append({
                "step":          i,
                "prix_mid":      round(prix[i], 4),
                "arrivees_buy":  arrivees_buy[i],
                "arrivees_sell": arrivees_sell[i],
                "imbalance":     imbalance[i],
                "spread":        round(spread[i], 6),
                "bid":           round(prix[i] - spread[i]/2, 4),
                "ask":           round(prix[i] + spread[i]/2, 4),
            })

        return pd.DataFrame(data)


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    lob = OrderBook(S0=100, sigma=0.2, lambda_b=10, lambda_s=10, dt=1/252)
    df = lob.simuler(n_steps=252)

    print("=" * 55)
    print("  Simulation LOB — 252 steps")
    print("=" * 55)
    print(f"  Prix initial     : {df['prix_mid'].iloc[0]:.4f} €")
    print(f"  Prix final       : {df['prix_mid'].iloc[-1]:.4f} €")
    print(f"  Volatilité réal. : {df['prix_mid'].pct_change().std()*np.sqrt(252)*100:.2f}%")
    print(f"  Spread moyen     : {df['spread'].mean()*100:.4f}%")
    print(f"  Arrivées buy moy : {df['arrivees_buy'].mean():.3f}/step")
    print(f"  Arrivées sell moy: {df['arrivees_sell'].mean():.3f}/step")
    print(f"  Imbalance moyen  : {df['imbalance'].mean():.3f}")
    print("=" * 55)
    print("\n  Aperçu des 5 premières lignes :")
    print(df[["step","prix_mid","bid","ask","arrivees_buy",
              "arrivees_sell","imbalance"]].head().to_string(index=False))