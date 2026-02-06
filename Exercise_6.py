import os
import polars as pl
import seaborn.objects as so
import seaborn as sns
import matplotlib.pyplot as plt

# Import data
sl_data = pl.read_parquet(os.path.join('data', 'soft_launch.parquet'))