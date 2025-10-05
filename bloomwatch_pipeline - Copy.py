import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# Example function to plot vegetation indices, bloom index, and reflectance bands for next 7 days
def plot_bloom_predictions(df, start_date_str):
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    dates_to_plot = [start_date + timedelta(days=i) for i in range(7)]

    # Filter data for those dates
    df_filtered = df[df.index.isin(dates_to_plot)]
    
    plt.figure(figsize=(12, 10))
    
    # Plot vegetation indices (NDVI, EVI)
    plt.subplot(3, 1, 1)
    plt.plot(df_filtered.index, df_filtered['NDVI'], label='NDVI', color='green')
    plt.plot(df_filtered.index, df_filtered['EVI'], label='EVI', color='blue')
    plt.title("Vegetation Indices Over Time")
    plt.ylabel("Index Value")
    plt.legend()
    
    # Plot bloom index
    plt.subplot(3, 1, 2)
    plt.plot(df_filtered.index, df_filtered['bloom_index_norm'], label='Normalized Bloom Index', color='red')
    plt.fill_between(df_filtered.index, df_filtered['bloom_index_norm'], color='red', alpha=0.3)
    plt.title("Bloom Index Over Time")
    plt.ylabel("Normalized Bloom Index")
    
    # Plot surface reflectance bands
    plt.subplot(3, 1, 3)
    for band in ['Band_1_Red', 'Band_2_NIR', 'Band_3_Blue', 'Band_4_Green']:
        if band in df_filtered.columns:
            plt.plot(df_filtered.index, df_filtered[band], label=band)
    plt.title("Surface Reflectance Bands Over Time")
    plt.ylabel("Reflectance")
    plt.legend()
    
    plt.xlabel("Date")
    
    plt.tight_layout()
    save_path = f"bloom_predictions_{start_date_str}_7days.png"
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Saved bloom prediction image at {save_path}")

# Assuming you have your processed dataframe 'consolidated_data' from the pipeline
# with a datetime index and the required columns:

# Example usage:
# plot_bloom_predictions(consolidated_data, "2024-10-01")

# Replace 'consolidated_data' and start date with your actual data and starting prediction date

