#!/usr/bin/env python3
"""
=============================================================
 Edutech Solution – AI & ML Internship
 Task 6: Data Cleaning & Preprocessing
 Dataset : Online Retail Dataset (simulated)
 Author  : Intern Submission
=============================================================
"""

# ── 0. IMPORTS ────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer          # noqa
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import (StandardScaler, MinMaxScaler,
                                   LabelEncoder, OneHotEncoder)
from sklearn.feature_selection import VarianceThreshold

print("=" * 65)
print("  TASK 6 – DATA CLEANING & PREPROCESSING PIPELINE")
print("=" * 65)

# ── 1. LOAD DATASET & INITIAL INSPECTION ─────────────────
print("\n[STEP 1] Loading dataset …")
df = pd.read_csv('/home/claude/OnlineRetail.csv')

print(f"\n  Shape         : {df.shape}")
print(f"  Columns       : {list(df.columns)}")
print(f"\n  Data Types:\n{df.dtypes.to_string()}")
print(f"\n  First 5 rows:\n{df.head().to_string()}")
print(f"\n  Basic Statistics:\n{df.describe().to_string()}")

# ── 2. DUPLICATE CHECK & REMOVAL ─────────────────────────
print("\n[STEP 2] Duplicate Detection & Removal")
n_dups = df.duplicated().sum()
print(f"  Duplicate rows found : {n_dups}")
df = df.drop_duplicates()
print(f"  Shape after removal  : {df.shape}")

# ── 3. NULL VALUE ANALYSIS ────────────────────────────────
print("\n[STEP 3] Null Value Analysis")
null_df = pd.DataFrame({
    'Null Count': df.isnull().sum(),
    'Null %'    : (df.isnull().sum() / len(df) * 100).round(2)
})
print(null_df[null_df['Null Count'] > 0].to_string())

# ── 4. DATA TYPE FIXES ─────────────────────────────────────
print("\n[STEP 4] Data Type Fixes")
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['CustomerID']  = df['CustomerID'].astype('Int64')   # nullable int
# Derive helper columns
df['Year']   = df['InvoiceDate'].dt.year
df['Month']  = df['InvoiceDate'].dt.month
df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
print("  InvoiceDate → datetime  ✔")
print("  Year, Month, DayOfWeek, TotalAmount columns added  ✔")

# ── 5. HANDLE MISSING DATA ─────────────────────────────────
print("\n[STEP 5] Handling Missing Data")

# 5a. Description – fill with 'Unknown' (categorical)
df['Description'] = df['Description'].fillna('Unknown')
print(f"  Description nulls filled with 'Unknown'")

# 5b. CustomerID – use KNN Imputer on a numeric proxy
#     We cannot directly impute an ID, so we flag the missing
df['CustomerID_missing'] = df['CustomerID'].isna().astype(int)
print(f"  CustomerID: created binary flag 'CustomerID_missing'")

# For demonstration: KNN Imputer on numeric columns with controlled missingness
print("\n  Demonstrating KNN Imputer on UnitPrice (artificially masking 5%)…")
df_num = df[['Quantity','UnitPrice','Month','DayOfWeek']].copy().astype(float)
mask_idx = df_num.sample(frac=0.05, random_state=1).index
df_num.loc[mask_idx, 'UnitPrice'] = np.nan

knn_imp = KNNImputer(n_neighbors=5)
df_num_imputed = pd.DataFrame(knn_imp.fit_transform(df_num),
                               columns=df_num.columns)
mae = np.mean(np.abs(
    df_num_imputed.loc[mask_idx, 'UnitPrice'] -
    df.loc[mask_idx, 'UnitPrice'].astype(float)
))
print(f"  KNN Imputer MAE on held-out UnitPrice: {mae:.4f}")

# Iterative Imputer demo
print("\n  Demonstrating Iterative Imputer on same subset…")
iter_imp = IterativeImputer(max_iter=10, random_state=42)
df_num_iter = df_num.copy()
df_num_iter_imp = pd.DataFrame(iter_imp.fit_transform(df_num_iter),
                                columns=df_num_iter.columns)
mae2 = np.mean(np.abs(
    df_num_iter_imp.loc[mask_idx, 'UnitPrice'] -
    df.loc[mask_idx, 'UnitPrice'].astype(float)
))
print(f"  Iterative Imputer MAE on held-out UnitPrice: {mae2:.4f}")

# ── 6. OUTLIER DETECTION & TREATMENT ─────────────────────
print("\n[STEP 6] Outlier Detection & Treatment")

# 6a. Filter obvious bad data first
print(f"  Rows with Quantity ≤ 0   : {(df['Quantity'] <= 0).sum()}")
print(f"  Rows with UnitPrice = 0  : {(df['UnitPrice'] == 0).sum()}")
df_clean = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)].copy()
print(f"  Shape after removing negatives/zeros: {df_clean.shape}")

# 6b. Z-score method
print("\n  Z-score Outlier Detection (threshold = 3):")
for col in ['Quantity','UnitPrice','TotalAmount']:
    z_scores = np.abs(stats.zscore(df_clean[col].astype(float)))
    n_out = (z_scores > 3).sum()
    print(f"    {col:<15}: {n_out} outliers")

# 6c. IQR method – cap outliers (Winsorisation)
print("\n  IQR Capping (Winsorisation):")
for col in ['Quantity','UnitPrice']:
    Q1  = df_clean[col].quantile(0.25)
    Q3  = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = df_clean[col].max()
    df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
    after = df_clean[col].max()
    print(f"    {col:<12}: max {before:.1f} → capped to {after:.1f}")

df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']

# ── 7. ENCODING CATEGORICAL VARIABLES ────────────────────
print("\n[STEP 7] Encoding Categorical Variables")

# 7a. Label Encoding – StockCode (high cardinality)
le = LabelEncoder()
df_clean['StockCode_enc'] = le.fit_transform(df_clean['StockCode'])
print(f"  StockCode Label Encoded → StockCode_enc  ({df_clean['StockCode'].nunique()} classes)")

# 7b. One-Hot Encoding – Country (avoid dummy variable trap → drop_first=True)
print(f"  Country One-Hot Encoding ({df_clean['Country'].nunique()} categories, drop_first=True to avoid dummy trap)…")
ohe = pd.get_dummies(df_clean['Country'], prefix='Country', drop_first=True)
df_clean = pd.concat([df_clean.reset_index(drop=True), ohe.reset_index(drop=True)], axis=1)
print(f"  {len(ohe.columns)} dummy columns created")

# 7c. Binary flag for cancelled invoices
df_clean['IsCancelled'] = df_clean['InvoiceNo'].str.startswith('C').astype(int)
print(f"  IsCancelled flag created ({df_clean['IsCancelled'].sum()} cancelled invoices)")

# ── 8. SCALING NUMERICAL FEATURES ────────────────────────
print("\n[STEP 8] Scaling Numerical Features")
num_cols = ['Quantity','UnitPrice','TotalAmount','Month','DayOfWeek']

# StandardScaler
ss = StandardScaler()
ss_arr = ss.fit_transform(df_clean[num_cols].astype(float))
df_standard = pd.DataFrame(ss_arr, columns=[c+'_std' for c in num_cols])
print(f"  StandardScaler applied  → mean≈0, std≈1")
print(f"  Sample: Quantity_std mean={df_standard['Quantity_std'].mean():.4f}, std={df_standard['Quantity_std'].std():.4f}")

# MinMaxScaler
mms = MinMaxScaler()
mms_arr = mms.fit_transform(df_clean[num_cols].astype(float))
df_minmax = pd.DataFrame(mms_arr, columns=[c+'_mm' for c in num_cols])
print(f"  MinMaxScaler applied    → range [0, 1]")
print(f"  Sample: Quantity_mm min={df_minmax['Quantity_mm'].min():.4f}, max={df_minmax['Quantity_mm'].max():.4f}")

# ── 9. FEATURE ENGINEERING & LOG TRANSFORM ───────────────
print("\n[STEP 9] Feature Engineering & Log Transform")

# Skewness check
print("  Skewness (before transform):")
for col in ['Quantity','UnitPrice','TotalAmount']:
    sk = df_clean[col].skew()
    print(f"    {col:<15}: skewness = {sk:.3f}")

# Log1p transform for right-skewed columns
for col in ['TotalAmount','UnitPrice']:
    df_clean[f'{col}_log'] = np.log1p(df_clean[col])
    print(f"  log1p({col}) skewness: {df_clean[col].skew():.3f} → {df_clean[col+'_log'].skew():.3f}")

# Revenue bucket (feature engineering)
df_clean['Revenue_bucket'] = pd.cut(df_clean['TotalAmount'],
    bins=[0, 10, 50, 200, np.inf],
    labels=['Low','Medium','High','Premium'])
print(f"  Revenue_bucket created: {df_clean['Revenue_bucket'].value_counts().to_dict()}")

# ── 10. VARIANCE THRESHOLD (feature selection) ────────────
print("\n[STEP 10] Feature Selection via Variance Threshold")
feat_cols = [c for c in df_clean.columns if df_clean[c].dtype in [np.float64, np.int64, 'int64', 'float64']
             and c not in ['Year']]
df_feat = df_clean[feat_cols].fillna(0).astype(float)
vt = VarianceThreshold(threshold=0.01)
vt.fit(df_feat)
kept = [c for c, s in zip(feat_cols, vt.get_support()) if s]
dropped = [c for c, s in zip(feat_cols, vt.get_support()) if not s]
print(f"  Features kept   : {len(kept)}")
print(f"  Features dropped: {len(dropped)} → {dropped}")

# ── 11. VISUALISATIONS ────────────────────────────────────
print("\n[STEP 11] Generating Visualisations …")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Online Retail – EDA & Preprocessing Visuals', fontsize=15, fontweight='bold')

# (a) Null heatmap
null_matrix = df[['Description','CustomerID']].isnull()
sns.heatmap(null_matrix.T, cbar=False, yticklabels=True, cmap='viridis', ax=axes[0,0])
axes[0,0].set_title('Missing Value Heatmap (sample)')
axes[0,0].set_xlabel('Row index')

# (b) Quantity distribution before vs after capping
axes[0,1].hist(df[df['Quantity']>0]['Quantity'], bins=60, color='tomato', alpha=0.6, label='Before')
axes[0,1].hist(df_clean['Quantity'], bins=60, color='steelblue', alpha=0.6, label='After cap')
axes[0,1].set_title('Quantity: Before vs After Outlier Capping')
axes[0,1].set_xlabel('Quantity')
axes[0,1].legend()

# (c) TotalAmount log transform
axes[0,2].hist(np.log1p(df_clean['TotalAmount']), bins=50, color='mediumseagreen', edgecolor='white')
axes[0,2].set_title('log1p(TotalAmount) Distribution')
axes[0,2].set_xlabel('log1p(TotalAmount)')

# (d) Country distribution
country_counts = df_clean['Country'].value_counts().head(7)
axes[1,0].barh(country_counts.index[::-1], country_counts.values[::-1], color='coral')
axes[1,0].set_title('Top 7 Countries by Transactions')
axes[1,0].set_xlabel('Count')

# (e) Monthly revenue
monthly = df_clean.groupby('Month')['TotalAmount'].sum()
axes[1,1].plot(monthly.index, monthly.values, marker='o', color='purple')
axes[1,1].fill_between(monthly.index, monthly.values, alpha=0.2, color='purple')
axes[1,1].set_title('Monthly Revenue')
axes[1,1].set_xlabel('Month')
axes[1,1].set_ylabel('Total Revenue')

# (f) Correlation heatmap of numeric features
corr_cols = ['Quantity','UnitPrice','TotalAmount','Month','DayOfWeek','CustomerID_missing']
corr = df_clean[corr_cols].astype(float).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1,2], linewidths=0.5)
axes[1,2].set_title('Feature Correlation Heatmap')

plt.tight_layout()
plt.savefig('/home/claude/preprocessing_visuals.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved → preprocessing_visuals.png")

# ── 12. FINALISE CLEAN DATASET ────────────────────────────
print("\n[STEP 12] Finalising Preprocessed Dataset")

# Select final feature set for model consumption
final_num_cols = ['Quantity','UnitPrice','TotalAmount','TotalAmount_log',
                  'UnitPrice_log','Month','DayOfWeek','CustomerID_missing',
                  'IsCancelled','StockCode_enc']
country_dummies = [c for c in df_clean.columns if c.startswith('Country_')]
final_cols = final_num_cols + country_dummies

df_final = df_clean[final_cols].copy()

# Scale final numeric features
scaler_final = StandardScaler()
df_final[final_num_cols] = scaler_final.fit_transform(df_final[final_num_cols].astype(float))

df_final.to_csv('/home/claude/OnlineRetail_Preprocessed.csv', index=False)
print(f"  Final preprocessed shape : {df_final.shape}")
print(f"  Null values remaining    : {df_final.isnull().sum().sum()}")
print(f"  Saved → OnlineRetail_Preprocessed.csv")

# ── 13. SUMMARY REPORT ────────────────────────────────────
print("\n" + "=" * 65)
print("  PREPROCESSING SUMMARY")
print("=" * 65)
summary = {
    "Raw dataset shape"          : "(5150, 8)",
    "After dedup"                : f"{df.shape}",
    "After quality filter"       : f"{df_clean.shape}",
    "Final model-ready shape"    : f"{df_final.shape}",
    "Duplicates removed"         : 150,
    "Nulls handled"              : "KNN Imputer (UnitPrice demo) + fill/flag",
    "Outlier method"             : "IQR Winsorisation",
    "Encoding"                   : "LabelEncoder (StockCode) + OHE (Country, drop_first)",
    "Scaling"                    : "StandardScaler on all numeric features",
    "Feature engineering"        : "log1p(TotalAmount/UnitPrice), Revenue_bucket, IsCancelled",
}
for k, v in summary.items():
    print(f"  {k:<35}: {v}")

print("\n  Interview Q&A Quick Reference")
print("  " + "-"*60)
qas = [
    ("Normalisation vs Standardisation",
     "Normalisation (MinMax) scales to [0,1]; Standardisation (Z-score)\n"
     "    centres around mean=0, std=1. Use Std when data is Gaussian;\n"
     "    use MinMax when bounds matter (e.g. neural nets)."),
    ("KNN Imputer vs Mean Imputation",
     "KNN preserves relationships between features; mean imputation\n"
     "    ignores correlations and distorts distributions. Prefer KNN\n"
     "    when features are correlated and dataset is not too large."),
    ("Dummy Variable Trap",
     "With k categories, OHE creates k columns that sum to 1,\n"
     "    causing multicollinearity. Fix: drop_first=True drops one\n"
     "    redundant column."),
    ("Handling Outliers",
     "Options: remove (strict), cap/Winsorise (IQR), transform\n"
     "    (log), or use robust models. Choice depends on data context."),
    ("Feature Engineering vs Preprocessing",
     "Preprocessing cleans/scales existing features (imputation,\n"
     "    encoding, scaling). Feature engineering creates NEW features\n"
     "    (log transforms, interaction terms, date parts)."),
]
for q, a in qas:
    print(f"\n  Q: {q}")
    print(f"    A: {a}")

print("\n" + "=" * 65)
print("  PIPELINE COMPLETE ✔")
print("=" * 65)
