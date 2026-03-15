"""
avellaneda_stoikov.py
=====================
Modèle de market making optimal d'Avellaneda & Stoikov (2008).

Idée centrale : le market maker pose des quotes bid/ask
en tenant compte de deux risques :
    1. Inventory risk  : il accumule trop d'actions (inventaire)
    2. Adverse selection : il trade contre des investisseurs informés

Solution : décaler les quotes selon l'inventaire actuel.

Équation clé :
    r(s,q,t) = s - q * gamma * sigma² * (T-t)   ← prix de réservation
    spread*   = gamma * sigma² * (T-t) + (2/gamma) * ln(1 + gamma/kappa)

Paramètres :
    gamma : aversion au risque (0.01 à 0.5)
    kappa : intensité d'exécution des ordres
    sigma : volatilité du sous-jacent
    T     : horizon de trading
"""

import numpy as np
import pandas as pd


class AvellanedaStoikov:
    """
    Market maker optimal selon Avellaneda-Stoikov (2008).
    """

    def __init__(self, gamma=0.1, kappa=1.5, sigma=0.2,
                 T=1.0, dt=1/252, q_max=10):
        """
        gamma : aversion au risque d'inventaire
        kappa : paramètre d'intensité d'exécution
        sigma : volatilité du sous-jacent
        T     : horizon total (en années)
        dt    : pas de temps
        q_max : inventaire maximum autorisé
        """
        self.gamma = gamma
        self.kappa = kappa
        self.sigma = sigma
        self.T     = T
        self.dt    = dt
        self.q_max = q_max

    def prix_reservation(self, s, q, t):
        """
        Prix de réservation : prix auquel le MM est indifférent
        entre acheter et vendre.

        r = s - q * gamma * sigma² * (T - t)

        Si q > 0 (long) → r < s : le MM veut vendre → baisse ses quotes
        Si q < 0 (short) → r > s : le MM veut acheter → monte ses quotes
        """
        return s - q * self.gamma * self.sigma**2 * (self.T - t)

    def spread_optimal(self, t):
        """
        Spread optimal selon AS.

        spread* = gamma * sigma² * (T-t) + (2/gamma) * ln(1 + gamma/kappa)

        Le spread augmente quand :
        - gamma est grand (aversion au risque élevée)
        - T-t est grand (beaucoup de temps restant → plus d'incertitude)
        - kappa est petit (ordres rares → spread plus large)
        """
        terme1 = self.gamma * self.sigma**2 * (self.T - t)
        terme2 = (2 / self.gamma) * np.log(1 + self.gamma / self.kappa)
        return terme1 + terme2

    def quotes(self, s, q, t):
        """
        Calcule les quotes bid et ask optimaux.

        bid* = r - spread*/2
        ask* = r + spread*/2

        Returns:
            bid, ask, prix_reservation, spread
        """
        t = min(t, self.T - 1e-6)  # évite T-t = 0
        r  = self.prix_reservation(s, q, t)
        sp = self.spread_optimal(t)

        bid = r - sp / 2
        ask = r + sp / 2

        return {
            "bid":              round(bid, 4),
            "ask":              round(ask, 4),
            "prix_reservation": round(r, 4),
            "spread":           round(sp, 4),
            "delta_bid":        round(s - bid, 4),
            "delta_ask":        round(ask - s, 4),
        }

    def intensite_execution(self, delta):
        """
        Intensité d'exécution d'un ordre posté à delta du mid.

        Lambda(delta) = kappa * exp(-kappa * delta)

        Plus delta est grand → ordre moins susceptible d'être exécuté.
        """
        return self.kappa * np.exp(-self.kappa * delta)

    def probabilite_execution(self, delta, dt):
        """
        Probabilité qu'un ordre posté à delta soit exécuté sur [t, t+dt].
        P = 1 - exp(-lambda(delta) * dt)
        """
        lam = self.intensite_execution(delta)
        return 1 - np.exp(-lam * dt)


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    # Paramètres standard AS
    mm = AvellanedaStoikov(gamma=0.1, kappa=1.5, sigma=0.2, T=1.0)

    S = 100.0  # prix mid actuel

    print("=" * 60)
    print("  Avellaneda-Stoikov — Quotes optimaux")
    print("  S=100, gamma=0.1, kappa=1.5, sigma=20%, T=1an")
    print("=" * 60)

    print(f"\n  Impact de l'inventaire q sur les quotes (t=0) :")
    print(f"  {'q':>6} {'Réserv.':>10} {'Bid':>10} {'Ask':>10} "
          f"{'Spread':>8} {'Skew bid':>10} {'Skew ask':>10}")
    print("  " + "-" * 68)

    for q in [-5, -3, -1, 0, 1, 3, 5]:
        r = mm.quotes(S, q, t=0)
        print(f"  {q:>6} {r['prix_reservation']:>10.4f} "
              f"{r['bid']:>10.4f} {r['ask']:>10.4f} "
              f"{r['spread']:>8.4f} "
              f"{r['delta_bid']:>10.4f} {r['delta_ask']:>10.4f}")

    print(f"\n  Impact du temps restant (T-t) sur le spread :")
    print(f"  {'T-t':>8} {'Spread*':>10} {'Terme vol':>12} {'Terme log':>12}")
    print("  " + "-" * 46)
    for t in [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]:
        sp = mm.spread_optimal(t)
        t1 = mm.gamma * mm.sigma**2 * (mm.T - t)
        t2 = (2/mm.gamma) * np.log(1 + mm.gamma/mm.kappa)
        print(f"  {mm.T-t:>8.2f} {sp:>10.4f} {t1:>12.4f} {t2:>12.4f}")

    print(f"\n  Probabilité d'exécution selon delta (dt=1/252) :")
    print(f"  {'delta':>8} {'Lambda':>10} {'P(exec)':>10}")
    print("  " + "-" * 30)
    for delta in [0.1, 0.5, 1.0, 2.0, 3.0]:
        lam = mm.intensite_execution(delta)
        p   = mm.probabilite_execution(delta, 1/252)
        print(f"  {delta:>8.1f} {lam:>10.4f} {p:>10.6f}")
    print("=" * 60)