"""
simulation.py
=============
Comparaison de stratégies de market making :
    1. Avellaneda-Stoikov (optimal)
    2. Stratégie naïve (spread fixe, pas de skew)
    3. Impact des paramètres gamma et kappa
"""

import numpy as np
import pandas as pd
from market_maker import simuler_market_maker, calculer_metriques_mm


def strategie_naive(
    S0=100.0, sigma=0.2, spread_fixe=1.3,
    lambda_b=50.0, lambda_s=50.0,
    T=1.0, n_steps=252, q_max=10, seed=42
):
    """
    Stratégie naïve : spread fixe centré sur le mid.
    Pas de skew selon l'inventaire.
    """
    rng = np.random.default_rng(seed)
    dt  = T / n_steps

    dW   = rng.normal(0, sigma * np.sqrt(dt), n_steps)
    logr = -0.5 * sigma**2 * dt + dW
    prix = S0 * np.exp(np.cumsum(logr))
    prix = np.insert(prix, 0, S0)

    inventaire = 0
    cash       = 0.0
    historique = []

    for i in range(n_steps):
        S   = prix[i]
        bid = S - spread_fixe / 2
        ask = S + spread_fixe / 2

        n_buy  = rng.poisson(lambda_b * dt)
        n_sell = rng.poisson(lambda_s * dt)
        p_exec = 0.4  # prob fixe

        exec_buy = exec_sell = 0

        for _ in range(n_buy):
            if rng.random() < p_exec and abs(inventaire) < q_max:
                exec_buy   += 1
                cash       += ask
                inventaire -= 1

        for _ in range(n_sell):
            if rng.random() < p_exec and abs(inventaire) < q_max:
                exec_sell  += 1
                cash       -= bid
                inventaire += 1

        pnl = cash + inventaire * S

        historique.append({
            "step": i, "prix_mid": round(S, 4),
            "bid": round(bid, 4), "ask": round(ask, 4),
            "inventaire": inventaire, "cash": round(cash, 4),
            "pnl": round(pnl, 4),
            "exec_buy": exec_buy, "exec_sell": exec_sell,
            "n_buy": n_buy, "n_sell": n_sell,
        })

    return pd.DataFrame(historique)


def comparer_strategies(n_simulations=50, seed_base=0):
    """
    Compare AS vs Naïve sur N simulations indépendantes.
    Retourne les métriques moyennes de chaque stratégie.
    """
    resultats_as    = []
    resultats_naive = []

    print(f"Comparaison AS vs Naïve ({n_simulations} simulations)...")

    for i in range(n_simulations):
        df_as = simuler_market_maker(seed=seed_base + i)
        df_nv = strategie_naive(seed=seed_base + i)

        m_as = calculer_metriques_mm(df_as)
        m_nv = calculer_metriques_mm(df_nv)

        resultats_as.append(m_as)
        resultats_naive.append(m_nv)

    def moyenne(liste, cle):
        return round(np.mean([r[cle] for r in liste]), 4)

    return {
        "AS": {
            "pnl_moyen":   moyenne(resultats_as, 'pnl_final'),
            "sharpe_moyen":moyenne(resultats_as, 'sharpe'),
            "inv_max_moyen":moyenne(resultats_as, 'inv_max'),
            "drawdown_moyen":moyenne(resultats_as, 'drawdown'),
            "fill_rate_moyen":moyenne(resultats_as, 'fill_rate'),
        },
        "Naive": {
            "pnl_moyen":   moyenne(resultats_naive, 'pnl_final'),
            "sharpe_moyen":moyenne(resultats_naive, 'sharpe'),
            "inv_max_moyen":moyenne(resultats_naive, 'inv_max'),
            "drawdown_moyen":moyenne(resultats_naive, 'drawdown'),
            "fill_rate_moyen":moyenne(resultats_naive, 'fill_rate'),
        }
    }


def frontiere_efficiente(gammas=None, n_steps=252, seed=42):
    """
    Calcule la frontière efficiente P&L vs Risque d'inventaire
    en faisant varier le paramètre gamma (aversion au risque).

    Gamma faible → plus agressif → plus de P&L mais plus de risque
    Gamma élevé → plus défensif → moins de risque mais moins de P&L
    """
    if gammas is None:
        gammas = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

    resultats = []
    for gamma in gammas:
        df = simuler_market_maker(gamma=gamma, n_steps=n_steps, seed=seed)
        m  = calculer_metriques_mm(df)
        resultats.append({
            "gamma":    gamma,
            "pnl":      m['pnl_final'],
            "inv_std":  m['inv_std'],
            "inv_max":  m['inv_max'],
            "sharpe":   m['sharpe'],
            "drawdown": m['drawdown'],
        })

    return pd.DataFrame(resultats)


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":

    # 1. Frontière efficiente
    print("=" * 58)
    print("  Frontière efficiente — Impact de gamma")
    print("=" * 58)
    df_fe = frontiere_efficiente()
    print(f"\n  {'Gamma':>8} {'P&L':>10} {'Inv std':>10} "
          f"{'Inv max':>10} {'Sharpe':>8} {'Drawdown':>12}")
    print("  " + "-" * 60)
    for _, row in df_fe.iterrows():
        print(f"  {row['gamma']:>8.2f} {row['pnl']:>10.4f} "
              f"{row['inv_std']:>10.3f} {row['inv_max']:>10.0f} "
              f"{row['sharpe']:>8.3f} {row['drawdown']:>12.4f}")

    # 2. Comparaison AS vs Naive
    print("\n" + "=" * 58)
    print("  Comparaison AS vs Stratégie Naïve (50 simulations)")
    print("=" * 58)
    comp = comparer_strategies(n_simulations=50)
    print(f"\n  {'Métrique':<22} {'AS':>12} {'Naïve':>12}")
    print("  " + "-" * 48)
    for k in comp['AS']:
        print(f"  {k:<22} {comp['AS'][k]:>12} {comp['Naive'][k]:>12}")