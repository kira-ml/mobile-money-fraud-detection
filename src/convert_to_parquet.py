import pandas as pd
import numpy as np
import os
import time
import hashlib

file_path = r"D:\paysim\PS_20174392719_1491204439457_log.csv"
output_dir = r"D:\mobile-money-fraud-detection\data\raw"
output_path = os.path.join(output_dir, "PS_20174392719_1491204439457.parquet")

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

print("=" * 70)
print("CSV TO PARQUET CONVERSION")
print("=" * 70)

start_time = time.time()

# ============================================
# DEFINE OPTIMIZED DTYPES
# ============================================
dtype_spec = {
    'step': 'uint8',
    'type': 'category',
    'amount': 'float32',
    'nameOrig': 'string',
    'oldbalanceOrg': 'float32',
    'newbalanceOrig': 'float32',
    'nameDest': 'string',
    'oldbalanceDest': 'float32',
    'newbalanceDest': 'float32',
    'isFraud': 'uint8',
    'isFlaggedFraud': 'uint8'
}

print("\n[1] OPTIMIZED DTYPES APPLIED")
print("-" * 40)
for col, dtype in dtype_spec.items():
    print(f"  {col}: {dtype}")

# ============================================
# READ CSV WITH OPTIMIZED DTYPES
# ============================================
print("\n[2] READING CSV...")
print("-" * 40)

df = pd.read_csv(
    file_path,
    dtype=dtype_spec,
    low_memory=False
)

print(f"  Rows: {len(df):,}")
print(f"  Columns: {len(df.columns)}")
print(f"  Memory: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")

# ============================================
# DATA VALIDATION LAYER
# ============================================
print("\n[3] DATA VALIDATION")
print("-" * 40)

validation_passed = True

# 3.1 Check row count
expected_rows = 6362620
actual_rows = len(df)
if actual_rows == expected_rows:
    print(f"  ✓ Row count: {actual_rows:,} (matches expected)")
else:
    print(f"  ✗ Row count: {actual_rows:,} (expected: {expected_rows:,})")
    validation_passed = False

# 3.2 Check columns
expected_columns = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 
                    'newbalanceOrig', 'nameDest', 'oldbalanceDest', 
                    'newbalanceDest', 'isFraud', 'isFlaggedFraud']
actual_columns = list(df.columns)
if actual_columns == expected_columns:
    print(f"  ✓ Columns: {len(actual_columns)} columns (all present)")
else:
    missing = set(expected_columns) - set(actual_columns)
    extra = set(actual_columns) - set(expected_columns)
    if missing:
        print(f"  ✗ Missing columns: {missing}")
    if extra:
        print(f"  ✗ Extra columns: {extra}")
    validation_passed = False

# 3.3 Check null values
null_count = df.isnull().sum().sum()
if null_count == 0:
    print(f"  ✓ Null values: {null_count} (none found)")
else:
    print(f"  ✗ Null values: {null_count} (expected: 0)")
    validation_passed = False

# 3.4 Check isFraud values are 0 or 1
isFraud_values = df['isFraud'].unique()
if set(isFraud_values) == {0, 1}:
    print(f"  ✓ isFraud values: {sorted(isFraud_values)} (valid)")
else:
    print(f"  ✗ isFraud values: {sorted(isFraud_values)} (expected: [0, 1])")
    validation_passed = False

# 3.5 Check fraud rate
fraud_rate = df['isFraud'].mean()
expected_fraud_rate = 0.0013
if 0.001 <= fraud_rate <= 0.0016:
    print(f"  ✓ Fraud rate: {fraud_rate:.4%} (within expected range ~0.13%)")
else:
    print(f"  ⚠ Fraud rate: {fraud_rate:.4%} (expected ~0.13%) - warning only")

# 3.6 Check step range
step_min = df['step'].min()
step_max = df['step'].max()
if step_min >= 0 and step_max > 0:
    print(f"  ✓ Step range: {step_min} to {step_max} (valid)")
else:
    print(f"  ⚠ Step range: {step_min} to {step_max} - check if valid")
    validation_passed = False

# 3.7 Check data types after conversion
print("\n  Data types:")
for col, dtype in df.dtypes.items():
    expected_dtype = dtype_spec.get(col)
    if expected_dtype:
        # category is a pandas dtype, 'string' is also a pandas dtype
        if str(dtype) == str(expected_dtype) or (expected_dtype == 'category' and str(dtype) == 'category'):
            print(f"    ✓ {col}: {dtype}")
        else:
            print(f"    ⚠ {col}: {dtype} (expected: {expected_dtype})")
    else:
        print(f"    {col}: {dtype}")

# 3.8 Check for duplicate rows (optional - quick check)
duplicate_count = df.duplicated().sum()
if duplicate_count == 0:
    print(f"\n  ✓ Duplicate rows: {duplicate_count} (none found)")
else:
    print(f"\n  ⚠ Duplicate rows: {duplicate_count:,} (warning only)")

# ============================================
# VALIDATION RESULT
# ============================================
if not validation_passed:
    print("\n" + "!" * 70)
    print("VALIDATION FAILED - Conversion will NOT proceed")
    print("!" * 70)
    print("\nFix the issues above and rerun.")
    exit(1)
else:
    print("\n  ✓ All critical validations passed")

# ============================================
# CONVERT TO PARQUET
# ============================================
print("\n[4] CONVERTING TO PARQUET...")
print("-" * 40)
print(f"  Output: {output_path}")
print(f"  Compression: snappy")

# Save to Parquet
df.to_parquet(
    output_path,
    compression='snappy',
    index=False
)

print("  ✓ Parquet file created")

# ============================================
# POST-CONVERSION VALIDATION
# ============================================
print("\n[5] POST-CONVERSION VALIDATION")
print("-" * 40)

# 5.1 File exists
if os.path.exists(output_path):
    parquet_size = os.path.getsize(output_path) / (1024**2)
    csv_size = os.path.getsize(file_path) / (1024**2)
    savings = (1 - (parquet_size / csv_size)) * 100
    print(f"  ✓ File exists: {output_path}")
    print(f"  ✓ CSV size: {csv_size:.2f} MB")
    print(f"  ✓ Parquet size: {parquet_size:.2f} MB")
    print(f"  ✓ Space saved: {savings:.1f}%")
else:
    print(f"  ✗ File not found: {output_path}")
    exit(1)

# 5.2 Read back and verify
try:
    test_df = pd.read_parquet(output_path)
    
    # Compare row counts
    if len(test_df) == len(df):
        print(f"  ✓ Rows match: {len(test_df):,}")
    else:
        print(f"  ✗ Row mismatch: original {len(df):,} vs parquet {len(test_df):,}")
        exit(1)
    
    # Compare columns
    if list(test_df.columns) == list(df.columns):
        print(f"  ✓ Columns match: {len(test_df.columns)}")
    else:
        print(f"  ✗ Column mismatch")
        exit(1)
    
    # Compare first few rows (sample check)
    sample_size = min(5, len(df))
    if test_df.head(sample_size).equals(df.head(sample_size)):
        print(f"  ✓ Sample data matches (first {sample_size} rows)")
    else:
        print(f"  ✗ Sample data mismatch")
        exit(1)
    
    # Check dtypes in parquet (converted version)
    print("  Parquet dtypes:")
    for col, dtype in test_df.dtypes.items():
        print(f"    {col}: {dtype}")
    
    print("\n  ✓ All post-conversion validations passed")
    
except Exception as e:
    print(f"  ✗ Error reading parquet: {e}")
    exit(1)

# ============================================
# COMPLETE
# ============================================
elapsed = time.time() - start_time
print(f"\n  Time taken: {elapsed:.2f} seconds")

print("\n" + "=" * 70)
print("CONVERSION COMPLETE - SUCCESS")
print("=" * 70)
print(f"\nParquet file saved to: {output_path}")
print(f"Size: {parquet_size:.2f} MB ({savings:.1f}% smaller than CSV)")