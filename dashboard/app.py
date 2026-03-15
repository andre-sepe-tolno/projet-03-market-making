"""
app.py — Dashboard Streamlit Projet 03
=======================================
Market Making Avellaneda-Stoikov
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from avellaneda_stoikov import AvellanedaStoikov
from market_maker import simuler_market_maker, calculer_metriques_mm
from simulation import strategie_naive, frontiere_efficiente

st.set_page_config(
    page_title="Market Making AS",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Market Making — Modèle Avellaneda-Stoikov")
st.markdown("**Quotes optimaux · Inventaire · P&L · Frontière efficiente**")
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres du modèle")
S0     = st.sidebar.slider("Prix initial S₀ (€)", 50, 200, 100)
sigma  = st.sidebar.slider("Volatilité σ (%)", 5, 60, 20) / 100
gamma  = st.sidebar.slider("Aversion risque γ", 0.01, 1.0, 0.1, step=0.01)
kappa  = st.sidebar.slider("Intensité exécution κ", 0.5, 5.0, 1.5, step=0.1)
st.sidebar.markdown("---")
st.sidebar.header("📊 Simulation")
n_steps  = st.sidebar.slider("Nb de steps", 50, 500, 252, step=10)
lambda_b = st.sidebar.slider("Intensité ordres buy λ", 10, 100, 50)
lambda_s = st.sidebar.slider("Intensité ordres sell λ", 10, 100, 50)
q_max    = st.sidebar.slider("Inventaire max |q|", 5, 20, 10)
seed     = st.sidebar.number_input("Seed", 0, 999, 42)

# ── Calculs ───────────────────────────────────────────────
mm = AvellanedaStoikov(gamma=gamma, kappa=kappa, sigma=sigma, T=1.0)
df = simuler_market_maker(
    S0=S0, sigma=sigma, gamma=gamma, kappa=kappa,
    lambda_b=lambda_b, lambda_s=lambda_s,
    n_steps=n_steps, q_max=q_max, seed=seed
)
m = calculer_metriques_mm(df)

# ════ SECTION 1 — Quotes AS ══════════════════════════════
st.header("1. Quotes Optimaux — Impact de l'Inventaire")

col1, col2, col3, col4 = st.columns(4)
q_demo = mm.quotes(S0, 0, 0)
col1.metric("Spread optimal", f"{q_demo['spread']:.4f} €")
col2.metric("Bid (q=0)",      f"{q_demo['bid']:.4f} €")
col3.metric("Ask (q=0)",      f"{q_demo['ask']:.4f} €")
col4.metric("Prix réservation", f"{q_demo['prix_reservation']:.4f} €")

inventaires = range(-8, 9)
bids = [mm.quotes(S0, q, 0)['bid'] for q in inventaires]
asks = [mm.quotes(S0, q, 0)['ask'] for q in inventaires]
ress = [mm.quotes(S0, q, 0)['prix_reservation'] for q in inventaires]

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 4))
fig1.patch.set_facecolor('white')

axes1[0].plot(inventaires, bids, 'o-', color='green',     lw=2, ms=6, label='Bid optimal')
axes1[0].plot(inventaires, asks, 's-', color='red',       lw=2, ms=6, label='Ask optimal')
axes1[0].plot(inventaires, ress, '^-', color='steelblue', lw=2, ms=6, label='Prix réservation')
axes1[0].axhline(S0, color='black', ls='--', alpha=0.5, label=f'Mid S={S0}')
axes1[0].axvline(0, color='gray', ls=':', alpha=0.5)
axes1[0].set_title('Skew des quotes selon l\'inventaire', fontweight='bold')
axes1[0].set_xlabel('Inventaire q')
axes1[0].set_ylabel('Prix (€)')
axes1[0].legend(fontsize=8)
axes1[0].grid(alpha=0.3)
axes1[0].spines['top'].set_visible(False)
axes1[0].spines['right'].set_visible(False)

spreads = [mm.quotes(S0, q, 0)['spread'] for q in inventaires]
axes1[1].plot(inventaires, spreads, 'o-', color='purple', lw=2, ms=6)
axes1[1].axhline(np.mean(spreads), color='red', ls='--', alpha=0.7,
                 label=f'Spread moyen : {np.mean(spreads):.4f}€')
axes1[1].set_title('Spread optimal selon l\'inventaire', fontweight='bold')
axes1[1].set_xlabel('Inventaire q')
axes1[1].set_ylabel('Spread (€)')
axes1[1].legend()
axes1[1].grid(alpha=0.3)
axes1[1].spines['top'].set_visible(False)
axes1[1].spines['right'].set_visible(False)

plt.tight_layout()
st.pyplot(fig1)
plt.close()

# ════ SECTION 2 — Simulation ═════════════════════════════
st.markdown("---")
st.header("2. Simulation du Market Maker")

col1, col2, col3, col4 = st.columns(4)
col1.metric("P&L final",        f"{m['pnl_final']:+.4f} €")
col2.metric("Sharpe ratio",      m['sharpe'])
col3.metric("Ordres exécutés",   m['total_exec'])
col4.metric("Fill rate",        f"{m['fill_rate']}%")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Inventaire max",   m['inv_max'])
col2.metric("Inventaire moyen", m['inv_mean'])
col3.metric("Max drawdown",     f"{m['drawdown']:.4f} €")
col4.metric("Std inventaire",   m['inv_std'])

fig2, axes2 = plt.subplots(4, 1, figsize=(14, 14))
fig2.patch.set_facecolor('white')

axes2[0].plot(df['step'], df['prix_mid'], color='black',     lw=1.5, label='Prix mid', alpha=0.8)
axes2[0].plot(df['step'], df['bid'],      color='green',     lw=1,   label='Bid AS', alpha=0.7)
axes2[0].plot(df['step'], df['ask'],      color='red',       lw=1,   label='Ask AS', alpha=0.7)
axes2[0].plot(df['step'], df['reservation'], color='steelblue', lw=1.2,
              ls='--', label='Prix réservation', alpha=0.8)
axes2[0].fill_between(df['step'], df['bid'], df['ask'], alpha=0.1, color='purple')
axes2[0].set_title('Prix mid, quotes bid/ask et prix de réservation', fontweight='bold')
axes2[0].set_ylabel('Prix (€)')
axes2[0].legend(fontsize=8)
axes2[0].grid(alpha=0.3)

axes2[1].fill_between(df['step'], 0, df['inventaire'],
    where=df['inventaire'] > 0, alpha=0.4, color='green', label='Long')
axes2[1].fill_between(df['step'], 0, df['inventaire'],
    where=df['inventaire'] < 0, alpha=0.4, color='red', label='Short')
axes2[1].plot(df['step'], df['inventaire'], color='black', lw=1)
axes2[1].axhline(0, color='gray', ls='--', alpha=0.5)
axes2[1].set_title('Inventaire du market maker', fontweight='bold')
axes2[1].set_ylabel('Nb actions')
axes2[1].legend()
axes2[1].grid(alpha=0.3)

axes2[2].bar(df['step'],  df['exec_buy'],  color='green', alpha=0.6, label='Buy exécutés')
axes2[2].bar(df['step'], -df['exec_sell'], color='red',   alpha=0.6, label='Sell exécutés')
axes2[2].axhline(0, color='black', lw=0.8)
axes2[2].set_title('Ordres exécutés par step', fontweight='bold')
axes2[2].set_ylabel('Nb ordres')
axes2[2].legend()
axes2[2].grid(alpha=0.3)

axes2[3].plot(df['step'], df['pnl'], color='purple', lw=2, label='P&L cumulé')
axes2[3].axhline(0, color='red', ls='--', alpha=0.6)
axes2[3].fill_between(df['step'], 0, df['pnl'],
    where=df['pnl'] >= 0, alpha=0.2, color='green')
axes2[3].fill_between(df['step'], 0, df['pnl'],
    where=df['pnl'] < 0, alpha=0.2, color='red')
axes2[3].set_title(
    f'P&L cumulé — Final: {m["pnl_final"]:+.4f}€ | Sharpe: {m["sharpe"]}',
    fontweight='bold')
axes2[3].set_ylabel('P&L (€)')
axes2[3].set_xlabel('Steps')
axes2[3].legend()
axes2[3].grid(alpha=0.3)

for ax in axes2:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle(f'Simulation Market Maker AS — {n_steps} steps | γ={gamma} | κ={kappa}',
             fontsize=13, fontweight='bold')
plt.tight_layout()
st.pyplot(fig2)
plt.close()

# ════ SECTION 3 — Frontière efficiente ═══════════════════
st.markdown("---")
st.header("3. Frontière Efficiente — Trade-off P&L vs Risque")

with st.spinner("Calcul de la frontière efficiente..."):
    df_fe = frontiere_efficiente(
        gammas=[0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
        n_steps=n_steps, seed=seed
    )

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
fig3.patch.set_facecolor('white')

sc = axes3[0].scatter(df_fe['inv_std'], df_fe['pnl'],
    c=df_fe['gamma'], cmap='RdYlGn_r', s=150, zorder=5)
for _, row in df_fe.iterrows():
    axes3[0].annotate(f"γ={row['gamma']}", (row['inv_std'], row['pnl']),
                      textcoords="offset points", xytext=(8, 4), fontsize=8)
axes3[0].plot(df_fe['inv_std'], df_fe['pnl'], 'k--', alpha=0.3, lw=1)
plt.colorbar(sc, ax=axes3[0], label='Gamma (γ)')
axes3[0].set_title('Frontière efficiente P&L vs Risque inventaire', fontweight='bold')
axes3[0].set_xlabel('Std inventaire (risque)')
axes3[0].set_ylabel('P&L (€)')
axes3[0].grid(alpha=0.3)
axes3[0].spines['top'].set_visible(False)
axes3[0].spines['right'].set_visible(False)

bar_colors = ['green' if p > 0 else 'red' for p in df_fe['pnl']]
axes3[1].bar([f'γ={g}' for g in df_fe['gamma']], df_fe['pnl'],
             color=bar_colors, alpha=0.8)
axes3[1].axhline(0, color='black', lw=1, alpha=0.5)
axes3[1].set_title('P&L selon gamma', fontweight='bold')
axes3[1].set_xlabel('Gamma (γ)')
axes3[1].set_ylabel('P&L (€)')
axes3[1].tick_params(axis='x', rotation=30)
axes3[1].grid(alpha=0.3)
axes3[1].spines['top'].set_visible(False)
axes3[1].spines['right'].set_visible(False)

plt.suptitle('Frontière efficiente — Trade-off P&L vs Risque d\'inventaire',
             fontsize=13, fontweight='bold')
plt.tight_layout()
st.pyplot(fig3)
plt.close()

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:gray; font-size:0.85em'>
    Projet 03 — Market Making · Avellaneda-Stoikov (2008)<br>
    Tolno Andre Sepe · Candidature M1 Maths & Applications — Sorbonne Université
</div>
""", unsafe_allow_html=True)
