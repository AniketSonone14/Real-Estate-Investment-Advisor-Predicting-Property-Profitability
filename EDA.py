from dataFetch import df
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. FIX THE CRASH: Force these columns to be numeric
# errors='coerce' turns any text (like "Unknown") into NaN, then fillna(0) makes it 0
cols_to_fix = ['Nearby_Schools', 'Nearby_Hospitals', 'Public_Transport_Accessibility']
for col in cols_to_fix:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# Now the addition will work perfectly
df['Infra_Score'] = df['Nearby_Schools'] + df['Nearby_Hospitals'] + df['Public_Transport_Accessibility']

# 2. CREATE SYNTHETIC DATA FOR EDA (as requested in your requirements)
np.random.seed(42)
df['Crime_Rate'] = np.random.uniform(0, 10, size=len(df)) 
df['Investment_Return'] = np.random.uniform(2, 15, size=len(df))

print("Fixed data types and created EDA features ✅")

# =============================================================================
# EDA TASK 1: Price Trends by City
# =============================================================================
plt.figure(figsize=(12, 6))
# We use 'Price_in_Lakhs' - if this is scaled, the graph will look weird
# If you already scaled 'df', you might need to reload your CSV for a pretty graph
city_order = df.groupby('City')['Price_in_Lakhs'].median().sort_values(ascending=False).index
sns.boxplot(x='City', y='Price_in_Lakhs', data=df, order=city_order, palette='viridis')
plt.xticks(rotation=45)
plt.title('Price Distribution by City', fontsize=14)
plt.show()

# =============================================================================
# EDA TASK 2: Correlation between Area and Investment Return
# =============================================================================
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Size_in_SqFt', y='Investment_Return', data=df, alpha=0.5, color='#38bdf8')
sns.regplot(x='Size_in_SqFt', y='Investment_Return', data=df, scatter=False, color='red')
plt.title('Correlation: Property Size vs Investment Return', fontsize=14)
plt.show()

# =============================================================================
# EDA TASK 3: Impact of Crime Rate on Good Investment Classification
# =============================================================================
plt.figure(figsize=(10, 6))
sns.violinplot(x='Good_Investment', y='Crime_Rate', data=df, palette='Set2')
plt.title('Impact of Crime Rate on Investment Quality', fontsize=14)
plt.xlabel('Is Good Investment? (0 = No, 1 = Yes)')
plt.show()

# =============================================================================
# EDA TASK 4: Relationship between Infrastructure Score and Resale Value
# =============================================================================
plt.figure(figsize=(10, 6))
sns.jointplot(x='Infra_Score', y='Price_in_Lakhs', data=df, kind='reg', color='#a78bfa')
plt.gcf().suptitle('Infrastructure Score vs Resale Value', fontsize=14)
plt.gcf().subplots_adjust(top=0.9)
plt.show()
