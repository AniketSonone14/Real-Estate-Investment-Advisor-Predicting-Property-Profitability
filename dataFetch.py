import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. Load Dataset
df = pd.read_csv("india_housing_prices.csv") 
print(f"Initial Shape: {df.shape}")

# =============================================================================
# STEP 1: HANDLE MISSING VALUES AND DUPLICATES
# =============================================================================
# Remove Duplicates
df.drop_duplicates(inplace=True)

# Fill Numerical Missing Values with Median
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill Categorical Missing Values with Mode
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Step 1: Missing values and duplicates handled ✅")

# =============================================================================
# STEP 2: FEATURE ENGINEERING
# =============================================================================
# 1. Price per Sqft (calculated to ensure accuracy)
# Formula: (Price in Lakhs * 100,000) / Size in SqFt
df['Price_per_SqFt_Calc'] = (df['Price_in_Lakhs'] * 100000) / df['Size_in_SqFt']

# 2. Amenity Density Score
# Count number of amenities (assuming they are comma-separated strings)
df['Amenity_Score'] = df['Amenities'].apply(lambda x: len(str(x).split(',')) if pd.notnull(x) else 0)

# 3. Property Age
current_year = datetime.now().year
df['Property_Age'] = current_year - df['Year_Built']

print("Step 2: New features created ✅")

# =============================================================================
# STEP 3: CREATE TARGET LABEL ("Good Investment")
# =============================================================================
# Logic: A property is a "Good Investment" (1) if:
# Price per Sqft is < 85% of the City Average AND Nearby Schools >= 2
city_avg = df.groupby('City')['Price_per_SqFt'].transform('mean')
df['Good_Investment'] = np.where(
    (df['Price_per_SqFt'] < (city_avg * 0.85)) & (df['Nearby_Schools'] >= 2), 
    1, 0
)

print(f"Step 3: Binary label created. Good investments found: {df['Good_Investment'].sum()} ✅")

# =============================================================================
# STEP 4: ENCODE CATEGORICAL FEATURES
# =============================================================================
# Label Encoding for High Cardinality (Many unique values: City, Locality, State)
le = LabelEncoder()
high_card_cols = ['City', 'Locality', 'State']
for col in high_card_cols:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))

# One-Hot Encoding for Low Cardinality (Few unique values: Property_Type, Furnished_Status, etc.)
low_card_cols = ['Property_Type', 'Furnished_Status', 'Owner_Type', 'Availability_Status', 'Facing']
# Filter only those that actually exist in the dataframe
existing_low_card = [c for c in low_card_cols if c in df.columns]
df = pd.get_dummies(df, columns=existing_low_card, drop_first=True)

print("Step 4: Categorical features encoded ✅")

# =============================================================================
# STEP 5: NORMALIZE / SCALE NUMERICAL FEATURES
# =============================================================================
# Identify all numerical columns (except the target label 'Good_Investment')
final_num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'Good_Investment' in final_num_cols:
    final_num_cols.remove('Good_Investment')

scaler = StandardScaler()
df[final_num_cols] = scaler.fit_transform(df[final_num_cols])

print("Step 5: Numerical features scaled ✅")

# =============================================================================
# FINAL OUTPUT
# =============================================================================
print("\n" + "="*30)
print("PREPROCESSING COMPLETE")
print(f"Final Dataset Shape: {df.shape}")
print("="*30)
print(df.head())


print (df.head())
print(df.isnull().sum())
print(df.duplicated().sum())