import pandas as pd
import numpy as np
import os
from datetime import datetime

# ============================================
# CONFIGURATION
# ============================================
parquet_path = r"D:\mobile-money-fraud-detection\data\raw\PS_20174392719_1491204439457.parquet"
output_dir = r"D:\mobile-money-fraud-detection\outputs"
output_file = os.path.join(output_dir, "eda_raw_data_report.txt")

os.makedirs(output_dir, exist_ok=True)

# ============================================
# READ DATA
# ============================================
print("Loading parquet file...")
df = pd.read_parquet(parquet_path)
print(f"Loaded: {len(df):,} rows, {len(df.columns)} columns")

# ============================================
# OPEN OUTPUT FILE
# ============================================
with open(output_file, 'w') as f:
    
    # Header
    f.write("=" * 80 + "\n")
    f.write("EXPLORATORY DATA ANALYSIS - RAW DATA REPORT\n")
    f.write("=" * 80 + "\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Dataset: {os.path.basename(parquet_path)}\n")
    f.write("=" * 80 + "\n\n")

    # ============================================
    # 1. DATASET OVERVIEW
    # ============================================
    f.write("[1] DATASET OVERVIEW\n")
    f.write("-" * 80 + "\n")
    f.write(f"Total rows: {len(df):,}\n")
    f.write(f"Total columns: {len(df.columns)}\n")
    f.write(f"Memory usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB\n")
    f.write(f"Fraud rate: {df['isFraud'].mean():.4%} ({df['isFraud'].sum():,} fraud cases)\n\n")

    # ============================================
    # 2. COLUMN INFORMATION
    # ============================================
    f.write("[2] COLUMN INFORMATION\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Column':<18} {'Dtype':<12} {'Nulls':<10} {'Unique':<12} {'Sample Values'}\n")
    f.write("-" * 80 + "\n")
    
    for col in df.columns:
        dtype = df[col].dtype
        nulls = df[col].isnull().sum()
        unique = df[col].nunique()
        
        # Get sample values
        if dtype == 'category' or dtype == 'object' or dtype == 'string':
            if unique <= 10:
                sample = str(df[col].dropna().unique().tolist())
            else:
                sample = str(df[col].dropna().head(3).tolist())
        else:
            sample = f"min:{df[col].min():.2f} max:{df[col].max():.2f}"
            if len(sample) > 30:
                sample = sample[:27] + "..."
        
        f.write(f"{col:<18} {str(dtype):<12} {nulls:<10} {unique:<12,} {sample}\n")
    
    f.write("\n")

    # ============================================
    # 3. NUMERIC COLUMNS - DETAILED STATISTICS
    # ============================================
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove isFraud and isFlaggedFraud from numeric stats (they're binary)
    numeric_cols = [c for c in numeric_cols if c not in ['isFraud', 'isFlaggedFraud']]
    
    if numeric_cols:
        f.write("[3] NUMERIC COLUMNS - STATISTICAL SUMMARY\n")
        f.write("-" * 80 + "\n")
        
        for col in numeric_cols:
            f.write(f"\n{col}:\n")
            f.write(f"  Count: {df[col].count():,}\n")
            f.write(f"  Mean: {df[col].mean():.4f}\n")
            f.write(f"  Std: {df[col].std():.4f}\n")
            f.write(f"  Min: {df[col].min():.4f}\n")
            f.write(f"  25%: {df[col].quantile(0.25):.4f}\n")
            f.write(f"  50% (Median): {df[col].median():.4f}\n")
            f.write(f"  75%: {df[col].quantile(0.75):.4f}\n")
            f.write(f"  Max: {df[col].max():.4f}\n")
            
            # Skewness and kurtosis (useful for distribution shape)
            f.write(f"  Skewness: {df[col].skew():.4f}\n")
            f.write(f"  Kurtosis: {df[col].kurtosis():.4f}\n")
            
            # Zero counts (important for balance columns)
            zero_count = (df[col] == 0).sum()
            zero_pct = (zero_count / len(df)) * 100
            f.write(f"  Zero values: {zero_count:,} ({zero_pct:.2f}%)\n")
            
            # Negative values (should be none for this dataset)
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                f.write(f"  WARNING: {neg_count:,} negative values found\n")
            
            f.write("\n")
    
    # ============================================
    # 4. CATEGORICAL COLUMNS
    # ============================================
    categorical_cols = df.select_dtypes(include=['category', 'object', 'string']).columns.tolist()
    
    if categorical_cols:
        f.write("[4] CATEGORICAL COLUMNS - DISTRIBUTION\n")
        f.write("-" * 80 + "\n")
        
        for col in categorical_cols:
            f.write(f"\n{col}:\n")
            f.write(f"  Unique values: {df[col].nunique():,}\n")
            
            value_counts = df[col].value_counts()
            
            # Show top 10 most common
            f.write(f"  Top 10 values:\n")
            for val, count in value_counts.head(10).items():
                pct = (count / len(df)) * 100
                f.write(f"    {val}: {count:,} ({pct:.2f}%)\n")
            
            # Show bottom 5 (rare values)
            if len(value_counts) > 10:
                f.write(f"  Bottom 5 values:\n")
                for val, count in value_counts.tail(5).items():
                    pct = (count / len(df)) * 100
                    f.write(f"    {val}: {count:,} ({pct:.4f}%)\n")
            
            f.write("\n")
    
    # ============================================
    # 5. STEP COLUMN (TEMPORAL)
    # ============================================
    f.write("[5] TEMPORAL ANALYSIS (step column)\n")
    f.write("-" * 80 + "\n")
    f.write(f"  Step range: {df['step'].min()} to {df['step'].max()}\n")
    f.write(f"  Total time steps: {df['step'].nunique()}\n")
    f.write(f"  Transactions per step:\n")
    f.write(f"    Mean: {df.groupby('step').size().mean():.2f}\n")
    f.write(f"    Min: {df.groupby('step').size().min()}\n")
    f.write(f"    Max: {df.groupby('step').size().max()}\n")
    f.write(f"    Std: {df.groupby('step').size().std():.2f}\n")
    
    # Check if steps are sequential (no gaps)
    steps = df['step'].unique()
    steps_sorted = sorted(steps)
    max_gap = max([steps_sorted[i+1] - steps_sorted[i] for i in range(len(steps_sorted)-1)]) if len(steps_sorted) > 1 else 0
    f.write(f"  Max gap between steps: {max_gap}\n")
    f.write("\n")
    
    # ============================================
    # 6. TRANSACTION TYPE ANALYSIS
    # ============================================
    f.write("[6] TRANSACTION TYPE ANALYSIS\n")
    f.write("-" * 80 + "\n")
    
    type_counts = df['type'].value_counts()
    for t, count in type_counts.items():
        pct = (count / len(df)) * 100
        fraud_count = df[df['type'] == t]['isFraud'].sum()
        fraud_pct = (fraud_count / count) * 100 if count > 0 else 0
        f.write(f"\n  {t}:\n")
        f.write(f"    Transactions: {count:,} ({pct:.2f}% of total)\n")
        f.write(f"    Fraud cases: {fraud_count:,} ({fraud_pct:.4f}% of type)\n")
        f.write(f"    Amount - Mean: {df[df['type'] == t]['amount'].mean():.2f}\n")
        f.write(f"    Amount - Median: {df[df['type'] == t]['amount'].median():.2f}\n")
        f.write(f"    Amount - Max: {df[df['type'] == t]['amount'].max():.2f}\n")
    f.write("\n")
    
    # ============================================
    # 7. AMOUNT ANALYSIS
    # ============================================
    f.write("[7] AMOUNT ANALYSIS\n")
    f.write("-" * 80 + "\n")
    
    # Overall amount stats
    f.write(f"\n  Overall:\n")
    f.write(f"    Mean: {df['amount'].mean():.2f}\n")
    f.write(f"    Median: {df['amount'].median():.2f}\n")
    f.write(f"    Std: {df['amount'].std():.2f}\n")
    f.write(f"    Min: {df['amount'].min():.2f}\n")
    f.write(f"    Max: {df['amount'].max():.2f}\n")
    
    # Amount percentiles (important for threshold analysis)
    f.write(f"\n  Percentiles:\n")
    for p in [50, 75, 90, 95, 99, 99.5, 99.9]:
        val = df['amount'].quantile(p/100)
        f.write(f"    {p}th: {val:.2f}\n")
    
    # Fraud vs non-fraud amounts
    f.write(f"\n  Fraudulent transactions:\n")
    fraud_amounts = df[df['isFraud'] == 1]['amount']
    if len(fraud_amounts) > 0:
        f.write(f"    Count: {len(fraud_amounts):,}\n")
        f.write(f"    Mean: {fraud_amounts.mean():.2f}\n")
        f.write(f"    Median: {fraud_amounts.median():.2f}\n")
        f.write(f"    Min: {fraud_amounts.min():.2f}\n")
        f.write(f"    Max: {fraud_amounts.max():.2f}\n")
    
    f.write(f"\n  Non-fraudulent transactions:\n")
    legit_amounts = df[df['isFraud'] == 0]['amount']
    f.write(f"    Count: {len(legit_amounts):,}\n")
    f.write(f"    Mean: {legit_amounts.mean():.2f}\n")
    f.write(f"    Median: {legit_amounts.median():.2f}\n")
    f.write(f"    Min: {legit_amounts.min():.2f}\n")
    f.write(f"    Max: {legit_amounts.max():.2f}\n")
    f.write("\n")
    
    # ============================================
    # 8. BALANCE ANALYSIS
    # ============================================
    f.write("[8] BALANCE ANALYSIS\n")
    f.write("-" * 80 + "\n")
    
    balance_cols = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
    for col in balance_cols:
        f.write(f"\n  {col}:\n")
        f.write(f"    Mean: {df[col].mean():.2f}\n")
        f.write(f"    Median: {df[col].median():.2f}\n")
        f.write(f"    Max: {df[col].max():.2f}\n")
        zero_pct = (df[col] == 0).sum() / len(df) * 100
        f.write(f"    Zero values: {zero_pct:.2f}%\n")
        if col == 'newbalanceDest':
            # Check if destination balance is zero for many transactions (common in fraud)
            zero_dest = (df[col] == 0).sum() / len(df) * 100
            f.write(f"    Note: {zero_dest:.2f}% have zero destination balance\n")
    
    f.write("\n")
    
    # ============================================
    # 9. ISFLAGGEDFRAUD ANALYSIS
    # ============================================
    f.write("[9] FLAGGED FRAUD ANALYSIS\n")
    f.write("-" * 80 + "\n")
    
    flagged_count = df['isFlaggedFraud'].sum()
    f.write(f"  isFlaggedFraud count: {flagged_count:,} ({flagged_count/len(df)*100:.4f}%)\n")
    
    # Compare flagged vs actual fraud
    both = df[(df['isFlaggedFraud'] == 1) & (df['isFraud'] == 1)].shape[0]
    flagged_not_fraud = df[(df['isFlaggedFraud'] == 1) & (df['isFraud'] == 0)].shape[0]
    fraud_not_flagged = df[(df['isFlaggedFraud'] == 0) & (df['isFraud'] == 1)].shape[0]
    
    f.write(f"  Flagged AND actually fraud: {both:,}\n")
    f.write(f"  Flagged BUT not fraud: {flagged_not_fraud:,} (false positives from rule)\n")
    f.write(f"  Fraud BUT not flagged: {fraud_not_flagged:,} (missed by rule)\n")
    f.write("\n")
    
    # ============================================
    # 10. CORRELATION (for fraud)
    # ============================================
    f.write("[10] CORRELATION WITH FRAUD TARGET\n")
    f.write("-" * 80 + "\n")
    
    # Numeric columns correlation with isFraud
    numeric_for_corr = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_for_corr = [c for c in numeric_for_corr if c != 'isFraud']
    
    correlations = df[numeric_for_corr + ['isFraud']].corr()['isFraud'].drop('isFraud')
    correlations_sorted = correlations.abs().sort_values(ascending=False)
    
    f.write("  Absolute correlation with isFraud:\n")
    for col, corr in correlations_sorted.items():
        actual_corr = df[col].corr(df['isFraud'])
        f.write(f"    {col}: {actual_corr:.4f}\n")
    f.write("\n")
    
    # ============================================
    # 11. KEY FINDINGS & OBSERVATIONS
    # ============================================
    f.write("[11] KEY FINDINGS & OBSERVATIONS\n")
    f.write("-" * 80 + "\n")
    
    observations = []
    
    # Fraud rate
    fraud_rate = df['isFraud'].mean()
    observations.append(f"  • Fraud rate is {fraud_rate:.4%} ({df['isFraud'].sum():,} cases)")
    
    # Amount skew
    amount_skew = df['amount'].skew()
    observations.append(f"  • Amount distribution is highly skewed (skewness: {amount_skew:.2f})")
    
    # Transaction type distribution
    main_type = df['type'].value_counts().index[0]
    main_type_pct = df['type'].value_counts().iloc[0] / len(df) * 100
    observations.append(f"  • '{main_type}' is the most common transaction type ({main_type_pct:.1f}%)")
    
    # Balance features
    zero_balance_org = (df['oldbalanceOrg'] == 0).mean() * 100
    observations.append(f"  • {zero_balance_org:.1f}% of transactions have zero origin balance")
    
    # Fraud concentration by type
    fraud_by_type = df[df['isFraud'] == 1]['type'].value_counts()
    if len(fraud_by_type) > 0:
        top_fraud_type = fraud_by_type.index[0]
        top_fraud_pct = fraud_by_type.iloc[0] / df['isFraud'].sum() * 100
        observations.append(f"  • {top_fraud_pct:.1f}% of fraud occurs in '{top_fraud_type}' transactions")
    
    # Step range
    observations.append(f"  • Data spans {df['step'].nunique()} time steps (hours)")
    
    # Flagged fraud effectiveness
    flagged_total = df['isFlaggedFraud'].sum()
    if flagged_total > 0:
        flagged_caught = df[(df['isFlaggedFraud'] == 1) & (df['isFraud'] == 1)].shape[0]
        catch_rate = flagged_caught / df['isFraud'].sum() * 100 if df['isFraud'].sum() > 0 else 0
        observations.append(f"  • isFlaggedFraud rule catches {catch_rate:.1f}% of actual fraud")
    
    # Write observations
    for obs in observations:
        f.write(obs + "\n")
    
    f.write("\n")
    
    # ============================================
    # 12. RECOMMENDATIONS
    # ============================================
    f.write("[12] RECOMMENDATIONS FOR DATA CLEANING/PREPROCESSING\n")
    f.write("-" * 80 + "\n")
    
    recommendations = []
    
    # Based on skewness
    if amount_skew > 5:
        recommendations.append("  • Apply log transformation to 'amount' due to high skewness")
    
    # Based on zero balances
    if zero_balance_org > 50:
        recommendations.append("  • Consider creating 'has_balance' flag for origin accounts (many have zero)")
    
    # Based on correlation
    if len(correlations_sorted) > 0:
        top_corr = correlations_sorted.index[0]
        recommendations.append(f"  • '{top_corr}' has strongest correlation with fraud - prioritize this feature")
    
    # Based on transaction type
    if len(fraud_by_type) > 0:
        top_fraud_type = fraud_by_type.index[0]
        recommendations.append(f"  • Focus on '{top_fraud_type}' transactions - they contain most fraud")
    
    # Based on flagged fraud
    if flagged_total > 0:
        fp_rate = df[(df['isFlaggedFraud'] == 1) & (df['isFraud'] == 0)].shape[0] / flagged_total * 100 if flagged_total > 0 else 0
        recommendations.append(f"  • isFlaggedFraud has {fp_rate:.1f}% false positive rate - consider as feature but not ground truth")
    
    # Temporal considerations
    recommendations.append("  • Use chronological split (step column) for train/test - no random split")
    recommendations.append("  • Consider time-based features (hour of day, day of week from step)")
    
    # Class imbalance
    recommendations.append("  • Use class weighting or cost-sensitive evaluation for class imbalance")
    recommendations.append("  • Use Precision-Recall AUC (not ROC-AUC) for model evaluation")
    
    for rec in recommendations:
        f.write(rec + "\n")
    
    f.write("\n")
    
    # ============================================
    # FOOTER
    # ============================================
    f.write("=" * 80 + "\n")
    f.write("END OF REPORT\n")
    f.write("=" * 80 + "\n")

print(f"\nReport saved to: {output_file}")
print(f"File size: {os.path.getsize(output_file) / 1024:.2f} KB")