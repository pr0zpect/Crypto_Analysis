import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as plt_sns
import scipy.stats as stats
import os

# Use dark-background style
plt.style.use('dark_background')

# File paths
fg_file = 'fear_greed_index.csv'
hd_file = 'historical_data.csv'

# STEP 1 — Load & inspect
print("--- STEP 1: Load & Inspect ---")
fg_df = pd.read_csv(fg_file)
hd_df = pd.read_csv(hd_file)

print(f"Fear/Greed Index shape: {fg_df.shape}")
print(f"Historical Data shape: {hd_df.shape}")
print("\nFear/Greed columns & dtypes:")
print(fg_df.dtypes)
print("\nHistorical Data columns & dtypes:")
print(hd_df.dtypes)

print("\nFear/Greed first 5 rows:")
print(fg_df.head())
print("\nHistorical Data first 5 rows:")
print(hd_df.head())

print("\nFear/Greed nulls:")
print(fg_df.isnull().sum())
print("\nHistorical Data nulls:")
print(hd_df.isnull().sum())

# Check for leverage column
leverage_col = [c for c in hd_df.columns if 'leverage' in c.lower()]
has_leverage = len(leverage_col) > 0
if has_leverage:
    leverage_col = leverage_col[0]
else:
    print("\nWARNING: 'leverage' column not found in historical_data.csv. Skipping leverage analysis.")

# STEP 2 — Clean & merge
print("\n--- STEP 2: Clean & Merge ---")
hd_df['datetime'] = pd.to_datetime(hd_df['Timestamp'], unit='ms', errors='coerce')
hd_df['date'] = hd_df['datetime'].dt.strftime('%Y-%m-%d')

fg_df['classification'] = fg_df['classification'].str.strip().str.title()
fg_df['date'] = pd.to_datetime(fg_df['date']).dt.strftime('%Y-%m-%d')

merged_df = pd.merge(hd_df, fg_df[['date', 'classification', 'value']], on='date', how='left')

match_pct = merged_df['classification'].notnull().mean() * 100
print(f"Percentage of trades matched with a sentiment label: {match_pct:.2f}%")

analysis_df = merged_df.dropna(subset=['classification']).copy()

pnl_col = 'Closed PnL' if 'Closed PnL' in analysis_df.columns else 'ClosedPnL'
if pnl_col not in analysis_df.columns:
    pnl_col = [c for c in analysis_df.columns if 'pnl' in c.lower()][0]

analysis_df['Win'] = analysis_df[pnl_col] > 0

# STEP 3 — Core analysis
print("\n--- STEP 3: Core Analysis ---")
print("\nA. Win rate and average closedPnL grouped by sentiment:")
grouped_sentiment = analysis_df.groupby('classification').agg(
    Win_Rate=('Win', 'mean'),
    Avg_PnL=(pnl_col, 'mean'),
    Trade_Count=('Win', 'count')
).reset_index()
print(grouped_sentiment.to_string(index=False))

print("\nB. BUY vs SELL win rate and avg PnL, split by sentiment:")
grouped_buy_sell = analysis_df.groupby(['classification', 'Side']).agg(
    Win_Rate=('Win', 'mean'),
    Avg_PnL=(pnl_col, 'mean'),
    Trade_Count=('Win', 'count')
).reset_index()
print(grouped_buy_sell.to_string(index=False))

print("\nC. Top 20 traders by total PnL (min 10 trades):")
trader_stats = analysis_df.groupby('Account').agg(
    Total_PnL=(pnl_col, 'sum'),
    Win_Rate=('Win', 'mean'),
    Trade_Count=('Win', 'count')
).reset_index()
top_traders = trader_stats[trader_stats['Trade_Count'] >= 10].sort_values(by='Total_PnL', ascending=False).head(20)
print(top_traders.to_string(index=False))

if has_leverage:
    print("\nD. Average leverage used in each sentiment regime:")
    leverage_stats = analysis_df.groupby('classification')[leverage_col].mean().reset_index()
    print(leverage_stats.to_string(index=False))

print("\nE. Per-symbol average PnL broken down by sentiment (top 10 most-traded):")
top_symbols = analysis_df['Coin'].value_counts().head(10).index
symbol_stats = analysis_df[analysis_df['Coin'].isin(top_symbols)].groupby(['Coin', 'classification'])[pnl_col].mean().unstack()
print(symbol_stats.to_string())

# STEP 4 — Statistical test
print("\n--- STEP 4: Statistical Test ---")
fear_pnl = analysis_df[analysis_df['classification'].str.contains('Fear', case=False, na=False)][pnl_col]
greed_pnl = analysis_df[analysis_df['classification'].str.contains('Greed', case=False, na=False)][pnl_col]

if len(fear_pnl) > 0 and len(greed_pnl) > 0:
    u_stat, p_val = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative='two-sided')
    print(f"Mann-Whitney U Test: U-statistic = {u_stat}, p-value = {p_val}")
    if p_val < 0.05:
        print("Result: The difference in Closed PnL distributions between Fear and Greed regimes IS statistically significant (p < 0.05).")
    else:
        print("Result: The difference in Closed PnL distributions between Fear and Greed regimes is NOT statistically significant (p >= 0.05).")
else:
    print("Not enough data to run Mann-Whitney U test between Fear and Greed.")

# STEP 5 — Visualisations
print("\n--- STEP 5: Generating Visualisations ---")

plt.figure(figsize=(10, 6))
plt_sns.barplot(data=grouped_sentiment, x='classification', y='Trade_Count')
plt.title('Trade Count per Sentiment Class')
plt.ylabel('Trade Count')
plt.xlabel('Sentiment')
plt.tight_layout()
plt.savefig('1_trade_count_sentiment.png')
plt.close()

plt.figure(figsize=(10, 6))
ax = plt_sns.barplot(data=grouped_sentiment, x='classification', y='Win_Rate')
plt.axhline(0.5, color='red', linestyle='--', label='50% Baseline')
plt.title('Win Rate per Sentiment Class')
plt.ylabel('Win Rate')
plt.xlabel('Sentiment')
plt.legend()
plt.tight_layout()
plt.savefig('2_win_rate_sentiment.png')
plt.close()

plt.figure(figsize=(10, 6))
plt_sns.barplot(data=grouped_sentiment, x='classification', y='Avg_PnL')
plt.title('Average PnL per Sentiment Class')
plt.ylabel('Average PnL')
plt.xlabel('Sentiment')
plt.tight_layout()
plt.savefig('3_avg_pnl_sentiment.png')
plt.close()

plt.figure(figsize=(10, 6))
clipped_df = analysis_df.copy()
clipped_df[pnl_col] = clipped_df[pnl_col].clip(lower=-500, upper=500)
plt_sns.violinplot(data=clipped_df, x='classification', y=pnl_col)
plt.title('PnL Distribution per Sentiment Class (Clipped at ±500)')
plt.ylabel('Closed PnL')
plt.xlabel('Sentiment')
plt.tight_layout()
plt.savefig('4_violin_pnl_sentiment.png')
plt.close()

plt.figure(figsize=(10, 6))
plt_sns.barplot(data=grouped_buy_sell, x='classification', y='Win_Rate', hue='Side')
plt.title('BUY vs SELL Win Rate across Sentiment Classes')
plt.ylabel('Win Rate')
plt.xlabel('Sentiment')
plt.tight_layout()
plt.savefig('5_buy_sell_win_rate.png')
plt.close()

if has_leverage:
    plt.figure(figsize=(10, 6))
    plt_sns.boxplot(data=analysis_df, x='classification', y=leverage_col)
    plt.title('Leverage Distribution per Sentiment Class')
    plt.ylabel('Leverage')
    plt.xlabel('Sentiment')
    plt.tight_layout()
    plt.savefig('6_boxplot_leverage.png')
    plt.close()
else:
    print("Skipping plot 6 (leverage boxplot) as column is missing.")

daily_df = analysis_df.groupby('date').agg(
    Total_PnL=(pnl_col, 'sum'),
    Trade_Count=('Win', 'count'),
    Win_Sum=('Win', 'sum'),
    Value=('value', 'mean')
).reset_index()
daily_df['date'] = pd.to_datetime(daily_df['date'])
daily_df = daily_df.sort_values('date').set_index('date')

daily_df['Rolling_Win_Rate'] = daily_df['Win_Sum'].rolling(7).sum() / daily_df['Trade_Count'].rolling(7).sum()

fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
axes[0].plot(daily_df.index, daily_df['Total_PnL'], color='cyan')
axes[0].set_title('Daily Total PnL')
axes[0].set_ylabel('PnL')
axes[1].plot(daily_df.index, daily_df['Trade_Count'], color='magenta')
axes[1].set_title('Daily Trade Count')
axes[1].set_ylabel('Count')
axes[2].plot(daily_df.index, daily_df['Rolling_Win_Rate'], color='yellow')
axes[2].set_title('7-Day Rolling Win Rate')
axes[2].set_ylabel('Win Rate')

for i in range(len(daily_df)-1):
    val = daily_df['Value'].iloc[i]
    color = 'red' if val < 45 else ('green' if val > 55 else 'gray')
    for ax in axes:
        ax.axvspan(daily_df.index[i], daily_df.index[i+1], color=color, alpha=0.1, lw=0)

plt.tight_layout()
plt.savefig('7_time_series_panels.png')
plt.close()

plt.figure(figsize=(12, 8))
top_15_symbols = analysis_df['Coin'].value_counts().head(15).index
heatmap_data = analysis_df[analysis_df['Coin'].isin(top_15_symbols)].groupby(['Coin', 'classification'])[pnl_col].mean().unstack()
plt_sns.heatmap(heatmap_data, annot=True, cmap='coolwarm', center=0, fmt=".2f")
plt.title('Average PnL: Top 15 Symbols x Sentiment')
plt.ylabel('Symbol')
plt.xlabel('Sentiment')
plt.tight_layout()
plt.savefig('8_heatmap_symbol_sentiment.png')
plt.close()

print("\n--- Analysis Complete ---")
