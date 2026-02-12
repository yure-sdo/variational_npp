import torch
import numpy as np
import pandas as pd

all_data = []

for dim in range(10, 101, 10):
    torch.manual_seed(0) 

    n0 = 10 * dim
    n = 10 * dim
    beta_true = torch.ones(dim)
    sigma_true = 1.0

    # Current data
    X_curr = torch.randn(n, dim)
    y_curr = X_curr @ beta_true + sigma_true * torch.randn(n)

    cols_X = [f'x_{i}' for i in range(dim)]
    df_curr = pd.DataFrame(X_curr, columns=cols_X)
    df_curr.insert(0, 'y', y_curr)
    df_curr['dim'] = dim
    df_curr['dataset'] = 'current'
    all_data.append(df_curr)

    # Historical data
    X_hist = torch.randn(n0, dim)
    y_hist = 1 + X_hist @ beta_true + sigma_true * torch.randn(n0)

    df_hist = pd.DataFrame(X_hist, columns=cols_X)
    df_hist.insert(0, 'y', y_hist)
    df_hist['dim'] = dim
    df_hist['dataset'] = 'historical'
    all_data.append(df_hist)

# Combine all datasets
df_all = pd.concat(all_data, ignore_index=True)

# Save as a single Parquet file
df_all.to_parquet("data/linear_regression/all_data.parquet", engine="fastparquet", index=False)