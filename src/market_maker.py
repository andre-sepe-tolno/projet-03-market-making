"""
market_maker.py
===============
Simulation complète d'un market maker
utilisant la stratégie Avellaneda-Stoikov.
"""

import numpy as np
import pandas as pd
from order_book import OrderBook
from avellaneda_stoikov import AvellanedaStoikov


def simuler_market_maker(
    S0=100.0, sigma=0.2, gamma=0.1, kappa=1.5,
    lambda_b=50.0, lambda_s=50.0,
    T=1.0, n_steps=252, q_max=10, seed=42
):
    """
    Simulation complète du market maker AS sur n_steps.

    À chaque pas :
        1. Calcul des quotes optimaux bid/ask (AS)
        2. Arrivée aléatoire d'ordres (Poisson)
        3. Exécution selon probabilité
        4. Mise à jour inventaire et cash
        5. Calcul P&L mark-to-market
    """
    dt = T / n_steps
    np.random.seed(seed)

    lob = OrderBook(S0=S0, sigma=sigma,
                    lambda_b=lambda_b, lambda_s=lambda_s,
                    dt=dt, seed=seed)
    mm  = AvellanedaStoikov(gamma=gamma, kappa=kappa,
                            sigma=sigma, T=T, dt=dt, q_max=q_max)

    prix = lob.simuler_prix_mid(n_steps)

    inventaire = 0
    cash       = 0.0
    historique = []

    for i in range(n_steps):
        t = i * dt
        S = prix[i]

        # ── Quotes optimaux AS ────────────────────────────
        q_clamp = np.clip(inventaire, -q_max, q_max)
        r   = mm.quotes(S, q_clamp, t)
        bid = r['bid']
        ask = r['ask']

        # ── Arrivées d'ordres (Poisson) ───────────────────
        n_buy  = np.random.poisson(lambda_b * dt)
        n_sell = np.random.poisson(lambda_s * dt)

        # ── Probabilité d'exécution ───────────────────────
        # Plus le spread est petit, plus les ordres s'exécutent
        p_exec = np.exp(-kappa * r['spread'] / 2)

        exec_buy  = 0
        exec_sell = 0

        for _ in range(n_buy):
            if np.random.random() < p_exec and abs(inventaire) < q_max:
                exec_buy   += 1
                cash       += ask       # MM reçoit le ask
                inventaire -= 1         # MM vend 1 action

        for _ in range(n_sell):
            if np.random.random() < p_exec and abs(inventaire) < q_max:
                exec_sell  += 1
                cash       -= bid       # MM paie le bid
                inventaire += 1         # MM achète 1 action

        # ── P&L mark-to-market ────────────────────────────
        pnl = cash + inventaire * S

        historique.append({
            "step":        i,
            "t":           round(t, 4),
            "prix_mid":    round(S, 4),
            "bid":         round(bid, 4),
            "ask":         round(ask, 4),
            "spread":      round(r['spread'], 4),
            "reservation": round(r['prix_reservation'], 4),
            "inventaire":  inventaire,
            "cash":        round(cash, 4),
            "pnl":         round(pnl, 4),
            "exec_buy":    exec_buy,
            "exec_sell":   exec_sell,
            "n_buy":       n_buy,
            "n_sell":      n_sell,
        })

    return pd.DataFrame(historique)


def calculer_metriques_mm(df):
    """Calcule les métriques de performance du market maker."""
    pnl_final  = df['pnl'].iloc[-1]
    pnl_std    = df['pnl'].diff().std()
    sharpe     = (df['pnl'].diff().mean() /
                  pnl_std * np.sqrt(252)) if pnl_std > 0 else 0

    inv_max    = df['inventaire'].abs().max()
    inv_mean   = df['inventaire'].abs().mean()
    inv_std    = df['inventaire'].std()

    total_exec   = df['exec_buy'].sum() + df['exec_sell'].sum()
    total_orders = df['n_buy'].sum() + df['n_sell'].sum()
    fill_rate    = total_exec / total_orders * 100 if total_orders > 0 else 0
    drawdown     = (df['pnl'] - df['pnl'].cummax()).min()

    return {
        "pnl_final":  round(pnl_final, 4),
        "pnl_std":    round(pnl_std, 4),
        "sharpe":     round(sharpe, 3),
        "inv_max":    inv_max,
        "inv_mean":   round(inv_mean, 3),
        "inv_std":    round(inv_std, 3),
        "total_exec": total_exec,
        "fill_rate":  round(fill_rate, 2),
        "drawdown":   round(drawdown, 4),
        "nb_steps":   len(df),
    }


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    print("Simulation market maker AS en cours...")
    df = simuler_market_maker(
        S0=100, sigma=0.2, gamma=0.1, kappa=1.5,
        lambda_b=50, lambda_s=50,
        T=1.0, n_steps=252, q_max=10
    )

    m = calculer_metriques_mm(df)

    print("\n" + "=" * 55)
    print("  Market Maker AS — Résultats (252 steps)")
    print("=" * 55)
    print(f"  P&L final          : {m['pnl_final']:+.4f} €")
    print(f"  Sharpe ratio       : {m['sharpe']:.3f}")
    print(f"  Max drawdown       : {m['drawdown']:.4f} €")
    print(f"  Inventaire max     : {m['inv_max']} actions")
    print(f"  Inventaire moyen   : {m['inv_mean']} actions")
    print(f"  Ordres exécutés    : {m['total_exec']}")
    print(f"  Fill rate          : {m['fill_rate']}%")
    print("=" * 55)

    print("\n  Aperçu des 5 premières lignes :")
    cols = ["step", "prix_mid", "bid", "ask", "inventaire", "pnl"]
    print(df[cols].head().to_string(index=False))

    print("\n  Aperçu des 5 dernières lignes :")
    print(df[cols].tail().to_string(index=False))
