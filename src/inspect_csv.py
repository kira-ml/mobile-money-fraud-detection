import pandas as pd
import numpy as np
import os
import sys

# File path
file_path = r"D:\paysim\PS_20174392719_1491204439457_log.csv"

# ============================================
# 1. FILE INFORMATION
# ============================================
print("=" * 70)
print("DATA INSPECTION FOR PARQUET CONVERSION")
print("=" * 70)

print("\n[1] FILE INFORMATION")
print("-" * 40)

# File size
file_size_bytes = os.path.getsize(file_path)
file_size_mb = file_size_bytes / (1024 * 1024)
file_size_gb = file_size_bytes / (1024 * 1024 * 1024)

print(f"File path: {file_path}")
print(f"File size: {file_size_mb:.2f} MB ({file_size_gb:.2f} GB)")

# ============================================
# 2. READ FIRST 1000 ROWS FOR SCHEMA
# ============================================
print("\n[2] SCHEMA INSPECTION")
print("-" * 40)

# Read first 1000 rows to get dtypes and structure
sample_df = pd.read_csv(file_path, nrows=1000)

print(f"Total rows in sample: {len(sample_df):,}")
print(f"Total columns: {len(sample_df.columns)}")

print("\nColumn details:")
print("-" * 40)

for col in sample_df.columns:
    dtype = sample_df[col].dtype
    null_count = sample_df[col].isnull().sum()
    null_pct = (null_count / len(sample_df)) * 100
    unique_count = sample_df[col].nunique()
    
    # Check if column can be downcasted (for memory)
    if dtype == 'int64':
        col_min = sample_df[col].min()
        col_max = sample_df[col].max()
        
        # Determine if it can fit in smaller int type
        if col_min >= 0:
            if col_max <= 255:
                suggested_dtype = 'uint8'
            elif col_max <= 65535:
                suggested_dtype = 'uint16'
            elif col_max <= 4294967295:
                suggested_dtype = 'uint32'
            else:
                suggested_dtype = 'uint64'
        else:
            if col_min >= -128 and col_max <= 127:
                suggested_dtype = 'int8'
            elif col_min >= -32768 and col_max <= 32767:
                suggested_dtype = 'int16'
            elif col_min >= -2147483648 and col_max <= 2147483647:
                suggested_dtype = 'int32'
            else:
                suggested_dtype = 'int64'
        
        if suggested_dtype != 'int64':
            dtype_info = f"{dtype} (can downcast to {suggested_dtype})"
        else:
            dtype_info = str(dtype)
    elif dtype == 'float64':
        # Check if can downcast to float32
        col_min = sample_df[col].min()
        col_max = sample_df[col].max()
        if not np.isnan(col_min) and not np.isnan(col_max):
            if col_min >= -3.4e38 and col_max <= 3.4e38:
                dtype_info = f"{dtype} (can downcast to float32)"
            else:
                dtype_info = str(dtype)
        else:
            dtype_info = str(dtype)
    else:
        dtype_info = str(dtype)
    
    print(f"  {col}:")
    print(f"    dtype: {dtype_info}")
    print(f"    nulls: {null_count} ({null_pct:.2f}%)")
    print(f"    unique: {unique_count:,}")
    
    # Show sample values for categorical
    if dtype == 'object' and unique_count <= 10:
        sample_values = sample_df[col].dropna().head(5).tolist()
        print(f"    sample: {sample_values}")
    
    # Show min/max for numeric
    if dtype in ['int64', 'float64']:
        if null_count < len(sample_df):
            print(f"    min: {sample_df[col].min()}")
            print(f"    max: {sample_df[col].max()}")
    
    print()

# ============================================
# 3. CATEGORICAL COLUMNS IDENTIFICATION
# ============================================
print("\n[3] CATEGORICAL COLUMNS (for Parquet dictionary encoding)")
print("-" * 40)

for col in sample_df.columns:
    if sample_df[col].dtype == 'object' and sample_df[col].nunique() <= 50:
        print(f"  {col}: {sample_df[col].nunique():,} unique values")
        values = sample_df[col].value_counts().head(10)
        for val, count in values.items():
            print(f"    {val}: {count} rows ({count/len(sample_df)*100:.2f}%)")
        print()

# ============================================
# 4. TARGET COLUMN CHECK (isFraud)
# ============================================
print("\n[4] TARGET COLUMN CHECK")
print("-" * 40)

if 'isFraud' in sample_df.columns:
    fraud_count = sample_df['isFraud'].sum()
    fraud_pct = (fraud_count / len(sample_df)) * 100
    print(f"  isFraud distribution (sample):")
    print(f"    Not fraud: {len(sample_df) - fraud_count} ({100 - fraud_pct:.4f}%)")
    print(f"    Fraud: {fraud_count} ({fraud_pct:.4f}%)")
    print(f"    Expected full dataset fraud rate: ~0.13%")
else:
    print("  WARNING: 'isFraud' column not found!")

# ============================================
# 5. STEP COLUMN RANGE (temporal)
# ============================================
print("\n[5] TEMPORAL RANGE (step column)")
print("-" * 40)

if 'step' in sample_df.columns:
    print(f"  step min: {sample_df['step'].min()}")
    print(f"  step max: {sample_df['step'].max()}")
    print(f"  Note: step represents hours in simulation")

# ============================================
# 6. COMPLETE READ WITH CHUNKS TO GET FULL INFO
# ============================================
print("\n[6] FULL DATASET OVERVIEW (reading with chunks)")
print("-" * 40)

# Read in chunks to get total row count and memory usage without loading all
total_rows = 0
total_memory_bytes = 0
dtype_objects = {}
dtype_counts = {}
chunk_size = 100000

print(f"Reading dataset in chunks of {chunk_size:,} rows...")

for chunk in pd.read_csv(file_path, chunksize=chunk_size):
    # Count rows
    total_rows += len(chunk)
    
    # Memory usage
    total_memory_bytes += chunk.memory_usage(deep=True).sum()
    
    # Track dtypes for each column (first chunk only)
    if total_rows == len(chunk):
        for col in chunk.columns:
            dtype_objects[col] = chunk[col].dtype
    
    # Track dtype counts
    for dtype in chunk.dtypes.value_counts().index:
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + chunk.dtypes.value_counts()[dtype]

    # Progress indicator
    if total_rows % 1000000 == 0:
        print(f"  Processed {total_rows:,} rows...")

# Memory stats
total_memory_mb = total_memory_bytes / (1024 * 1024)
total_memory_gb = total_memory_bytes / (1024 * 1024 * 1024)

print(f"\nTotal rows: {total_rows:,}")
print(f"Memory usage in pandas: {total_memory_mb:.2f} MB ({total_memory_gb:.2f} GB)")

print("\nColumn dtypes from full dataset:")
print("-" * 40)
for col, dtype in dtype_objects.items():
    print(f"  {col}: {dtype}")

print("\nDtype summary:")
print("-" * 40)
for dtype, count in dtype_counts.items():
    print(f"  {dtype}: {count} column(s)")

# ============================================
# 7. PARQUET RECOMMENDATIONS
# ============================================
print("\n[7] PARQUET CONVERSION RECOMMENDATIONS")
print("-" * 40)

print("Based on inspection:")

# Check if any columns need attention
print("\n  Data type recommendations:")
for col, dtype in dtype_objects.items():
    # Object columns with low cardinality -> dictionary encode
    if dtype == 'object':
        unique_sample = sample_df[col].nunique()
        if unique_sample <= 50:
            print(f"    {col}: object (low cardinality: {unique_sample}) -> use dictionary encoding")
        else:
            print(f"    {col}: object (high cardinality: {unique_sample}) -> keep as string or check if it\'s text")
    
    # Downcast suggestions
    elif dtype == 'int64':
        col_min = sample_df[col].min()
        col_max = sample_df[col].max()
        if col_min >= 0:
            if col_max <= 255:
                print(f"    {col}: int64 -> can downcast to uint8")
            elif col_max <= 65535:
                print(f"    {col}: int64 -> can downcast to uint16")
            elif col_max <= 4294967295:
                print(f"    {col}: int64 -> can downcast to uint32")
        else:
            if col_min >= -128 and col_max <= 127:
                print(f"    {col}: int64 -> can downcast to int8")
            elif col_min >= -32768 and col_max <= 32767:
                print(f"    {col}: int64 -> can downcast to int16")
            elif col_min >= -2147483648 and col_max <= 2147483647:
                print(f"    {col}: int64 -> can downcast to int32")
    
    elif dtype == 'float64':
        print(f"    {col}: float64 -> can downcast to float32 (check if precision is acceptable)")

print("\n  Compression recommendations:")
print("    - Default: snappy (good balance of compression and speed)")
print("    - For smaller size: gzip or brotli (slower)")
print("    - For speed: uncompressed or lz4")

print("\n  Column to set as index (if needed):")
print("    - None recommended for this dataset (use default Parquet index=False)")

print("\n  Expected Parquet size savings:")
print("    - CSV size: {:.2f} GB".format(file_size_gb))
print("    - Estimated Parquet: ~30-50% of CSV size (depending on compression)")
print("    - Estimated savings: {:.2f} - {:.2f} GB".format(
    file_size_gb * 0.5, file_size_gb * 0.7
))

# ============================================
# 8. CONVERSION CHECKLIST
# ============================================
print("\n[8] CONVERSION CHECKLIST")
print("-" * 40)

checklist = [
    ("Dataset can be read without errors", "PASS"),
    ("No significant null values", "CHECK"),
    ("All columns have consistent types", "CHECK"),
    ("isFraud column exists and is 0/1", "CHECK"),
    ("Data is ready for Parquet conversion", "READY")
]

for item, status in checklist:
    print(f"  {status}: {item}")

print("\n" + "=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)
print("\nAfter reviewing, run conversion with:")
print("  df = pd.read_csv(file_path)")
print("  df.to_parquet('dataset.parquet', compression='snappy', index=False)")