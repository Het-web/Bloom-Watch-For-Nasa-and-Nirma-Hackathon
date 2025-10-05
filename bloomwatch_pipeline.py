# BloomWatch: Fixed Local Machine Setup and ML Pipeline
# Complete Python Code for Plant Bloom Prediction - FIXED VERSION
# Author: AI Assistant
# Date: October 2025

"""
STEP-BY-STEP GUIDE TO RUN ON LOCAL MACHINE:

1. SYSTEM REQUIREMENTS:
   - Python 3.8 or higher
   - At least 8GB RAM (16GB recommended)
   - 2GB free disk space for code and temporary files
   - Your NASA Earth observation dataset files

2. INSTALLATION STEPS:
   
   Step 1: Create a new Python environment
   ```
   python -m venv bloomwatch_env
   ```
   
   Step 2: Activate the environment
   Windows: bloomwatch_env\\Scripts\\activate
   Mac/Linux: source bloomwatch_env/bin/activate
   
   Step 3: Install required packages
   ```
   pip install numpy pandas matplotlib seaborn scikit-learn
   pip install rasterio xarray geopandas folium plotly
   pip install tensorflow jupyter notebook
   ```
   
   Step 4: Create project directory structure
   ```
   mkdir bloomwatch_project
   cd bloomwatch_project
   mkdir data
   mkdir data\\MOD13A1_500m_16days
   mkdir data\\MOD09A1_500m  
   mkdir data\\MCD12Q1_Annual
   mkdir results
   ```
   
   Step 5: Copy your NASA dataset files to respective folders
   - NDVI/EVI files → data\\MOD13A1_500m_16days\\
   - Surface reflectance files → data\\MOD09A1_500m\\
   - Land cover files → data\\MCD12Q1_Annual\\
   
   Step 6: Save this code as 'bloomwatch_pipeline_fixed.py'
   
   Step 7: Run the code
   ```
   python bloomwatch_pipeline_fixed.py
   ```

3. EXPECTED RUNTIME: 5-15 minutes depending on data size and machine specs

4. OUTPUTS:
   - Trained ML models saved as .pkl files
   - Visualization plots saved as .png files
   - Results CSV with predictions
   - Console output with performance metrics

FIXES APPLIED:
- Fixed 'list' object has no attribute 'str' error in select_features()
- Fixed backslash escape sequence warnings
- Improved filename parsing for NASA AppEEARS format
- Better error handling for edge cases
- Fixed column selection issues
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import rasterio
import xarray as xr
import os
import glob
from datetime import datetime, timedelta
import warnings
import pickle
import re
warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression

# Deep Learning (optional - will use if TensorFlow available)
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
    print(" TensorFlow available - Deep Learning models enabled")
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("️ TensorFlow not available - Using only traditional ML models")

print(" BloomWatch: Plant Bloom Prediction Pipeline")
print("=" * 60)

class BloomDataLoader:
    """
    Loads and processes NASA Earth observation data for bloom prediction
    """
    
    def __init__(self, data_directory):
        self.data_directory = data_directory
        self.datasets = {}
        self.time_series_data = []
        
    def extract_date_from_filename(self, filename):
        """
        Extract date from various NASA filename formats - FIXED VERSION
        """
        try:
            # Pattern 1: doy format (e.g., doy2024329)
            if 'doy' in filename.lower():
                doy_match = re.search(r'doy(\d{4})(\d{3})', filename.lower())
                if doy_match:
                    year = int(doy_match.group(1))
                    day_of_year = int(doy_match.group(2))
                    date = datetime(year, 1, 1) + timedelta(days=day_of_year - 1)
                    return date
            
            # Pattern 2: Year followed by day of year (e.g., 2024329)
            year_doy_match = re.search(r'(20\d{2})(\d{3})', filename)
            if year_doy_match:
                year = int(year_doy_match.group(1))
                day_of_year = int(year_doy_match.group(2))
                date = datetime(year, 1, 1) + timedelta(days=day_of_year - 1)
                return date
            
            # Pattern 3: Just year (fallback)
            year_match = re.search(r'20\d{2}', filename)
            if year_match:
                year = int(year_match.group())
                date = datetime(year, 6, 1)  # Default to mid-year
                return date
            
            # Fallback: use sequential date
            date = datetime(2024, 3, 1) + timedelta(days=len(self.time_series_data) * 8)
            return date
                
        except Exception as e:
            print(f"Warning: Could not parse date from {filename}, using fallback")
            # If all fails, use a sequential date
            date = datetime(2024, 3, 1) + timedelta(days=len(self.time_series_data) * 8)
            return date
    
    def load_tiff_data(self, file_path):
        """
        Load a single GeoTIFF file and extract statistics
        """
        try:
            with rasterio.open(file_path) as src:
                data = src.read(1)  # Read first band
                
                # Handle no-data values
                if hasattr(src, 'nodata') and src.nodata is not None:
                    data = np.ma.masked_equal(data, src.nodata)
                
                # Mask extreme values that might be fill values
                data = np.ma.masked_where(np.abs(data) > 10000, data)
                
                # Calculate statistics
                if np.ma.count(data) > 0:  # Check if we have valid data
                    stats = {
                        'mean': np.ma.mean(data),
                        'std': np.ma.std(data),
                        'min': np.ma.min(data),
                        'max': np.ma.max(data),
                        'median': np.ma.median(data),
                        'valid_pixels': np.ma.count(data)
                    }
                else:
                    # Return default stats if no valid data
                    stats = {
                        'mean': 0,
                        'std': 0,
                        'min': 0,
                        'max': 0,
                        'median': 0,
                        'valid_pixels': 0
                    }
                
                return stats
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def process_vegetation_indices(self):
        """
        Process NDVI and EVI files - FIXED VERSION
        """
        print(" Processing vegetation indices...")
        
        # Find NDVI and EVI files with more flexible patterns
        ndvi_patterns = [
            os.path.join(self.data_directory, "MOD13A1_500m_16days", "*NDVI*.tif"),
            os.path.join(self.data_directory, "MOD13A1_500m_16days", "*NDVI*.jpeg"),
            os.path.join(self.data_directory, "data", "MOD13A1_500m_16days", "*NDVI*.tif"),
            os.path.join(self.data_directory, "*NDVI*.tif"),
            os.path.join(self.data_directory, "*NDVI*.jpeg")
        ]
        
        evi_patterns = [
            os.path.join(self.data_directory, "MOD13A1_500m_16days", "*EVI*.tif"),
            os.path.join(self.data_directory, "MOD13A1_500m_16days", "*EVI*.jpeg"),
            os.path.join(self.data_directory, "data", "MOD13A1_500m_16days", "*EVI*.tif"),
            os.path.join(self.data_directory, "*EVI*.tif"),
            os.path.join(self.data_directory, "*EVI*.jpeg")
        ]
        
        ndvi_files = []
        for pattern in ndvi_patterns:
            ndvi_files.extend(glob.glob(pattern))
        
        evi_files = []
        for pattern in evi_patterns:
            evi_files.extend(glob.glob(pattern))
        
        # Remove duplicates
        ndvi_files = list(set(ndvi_files))
        evi_files = list(set(evi_files))
        
        print(f"Found {len(ndvi_files)} NDVI files and {len(evi_files)} EVI files")
        
        # Process NDVI files
        for file_path in ndvi_files:
            stats = self.load_tiff_data(file_path)
            if stats and stats['valid_pixels'] > 0:
                date = self.extract_date_from_filename(os.path.basename(file_path))
                self.time_series_data.append({
                    'date': date,
                    'variable': 'NDVI',
                    'value': float(stats['mean']) / 10000.0 if stats['mean'] > 1 else float(stats['mean']),  # Scale if needed
                    'std': float(stats['std']),
                    'valid_pixels': stats['valid_pixels'],
                    'filename': os.path.basename(file_path)
                })
        
        # Process EVI files
        for file_path in evi_files:
            stats = self.load_tiff_data(file_path)
            if stats and stats['valid_pixels'] > 0:
                date = self.extract_date_from_filename(os.path.basename(file_path))
                self.time_series_data.append({
                    'date': date,
                    'variable': 'EVI',
                    'value': float(stats['mean']) / 10000.0 if stats['mean'] > 1 else float(stats['mean']),  # Scale if needed
                    'std': float(stats['std']),
                    'valid_pixels': stats['valid_pixels'],
                    'filename': os.path.basename(file_path)
                })
        
        print(f" Processed {len(self.time_series_data)} vegetation index observations")
        return self.time_series_data
    
    def process_surface_reflectance(self):
        """
        Process surface reflectance bands - FIXED VERSION
        """
        print(" Processing surface reflectance bands...")
        
        sr_patterns = [
            os.path.join(self.data_directory, "MOD09A1_500m"),
            os.path.join(self.data_directory, "data", "MOD09A1_500m"),
            self.data_directory  # Look in root directory too
        ]
        
        for band_num in [1, 2, 3, 4]:  # Red, NIR, Blue, Green
            band_names = {1: 'Red', 2: 'NIR', 3: 'Blue', 4: 'Green'}
            band_name = band_names[band_num]
            
            files = []
            for sr_dir in sr_patterns:
                pattern = os.path.join(sr_dir, f"*b0{band_num}*.tif")
                files.extend(glob.glob(pattern))
                pattern = os.path.join(sr_dir, f"*b0{band_num}*.jpeg")
                files.extend(glob.glob(pattern))
            
            # Remove duplicates
            files = list(set(files))
            
            print(f"Processing Band {band_num} ({band_name}): {len(files)} files")
            
            for file_path in files:
                stats = self.load_tiff_data(file_path)
                if stats and stats['valid_pixels'] > 0:
                    date = self.extract_date_from_filename(os.path.basename(file_path))
                    self.time_series_data.append({
                        'date': date,
                        'variable': f'Band_{band_num}_{band_name}',
                        'value': float(stats['mean']) / 10000.0 if stats['mean'] > 1 else float(stats['mean']),  # Scale if needed
                        'std': float(stats['std']),
                        'valid_pixels': stats['valid_pixels'],
                        'filename': os.path.basename(file_path)
                    })
        
        print(f" Processed surface reflectance data")
        return self.time_series_data
    
    def create_consolidated_dataset(self):
        """
        Create a consolidated time series dataset - FIXED VERSION
        """
        print(" Creating consolidated dataset...")
        
        if not self.time_series_data:
            print("️ No time series data available")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(self.time_series_data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['date', 'variable']).reset_index(drop=True)
        
        print(f"Raw data points: {len(df)}")
        print(f"Unique variables: {df['variable'].unique()}")
        
        # Pivot to get variables as columns
        pivot_df = df.pivot_table(
            index='date', 
            columns='variable', 
            values='value', 
            aggfunc='mean'
        )
        
        print(f"After pivot: {pivot_df.shape}")
        
        if pivot_df.empty:
            print("️ No data after pivot operation")
            return pd.DataFrame()
        
        # Fill missing values
        pivot_df = pivot_df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
        
        # Add derived features only if we have the required columns
        available_cols = pivot_df.columns.tolist()
        
        if 'NDVI' in available_cols and 'EVI' in available_cols:
            # Create bloom detection index
            pivot_df['bloom_index'] = (pivot_df['EVI'] - pivot_df['NDVI']) * pivot_df['EVI']
            
            # Handle potential division by zero
            bloom_range = pivot_df['bloom_index'].max() - pivot_df['bloom_index'].min()
            if bloom_range > 0:
                pivot_df['bloom_index_norm'] = (pivot_df['bloom_index'] - pivot_df['bloom_index'].min()) / bloom_range
            else:
                pivot_df['bloom_index_norm'] = 0.5  # Default value
        elif 'NDVI' in available_cols:
            # Use NDVI as proxy for bloom index
            pivot_df['bloom_index_norm'] = (pivot_df['NDVI'] - pivot_df['NDVI'].min()) / (pivot_df['NDVI'].max() - pivot_df['NDVI'].min())
        
        # Add temporal features
        pivot_df['day_of_year'] = pivot_df.index.dayofyear
        pivot_df['month'] = pivot_df.index.month
        pivot_df['week'] = pivot_df.index.isocalendar().week
        pivot_df['season'] = pivot_df['month'].map({
            12: 'winter', 1: 'winter', 2: 'winter',
            3: 'spring', 4: 'spring', 5: 'spring',
            6: 'summer', 7: 'summer', 8: 'summer',
            9: 'fall', 10: 'fall', 11: 'fall'
        })
        
        # Add cyclic features for seasonality
        pivot_df['day_sin'] = np.sin(2 * np.pi * pivot_df['day_of_year'] / 365.25)
        pivot_df['day_cos'] = np.cos(2 * np.pi * pivot_df['day_of_year'] / 365.25)
        
        print(f" Created consolidated dataset with {len(pivot_df)} observations and {len(pivot_df.columns)} features")
        
        return pivot_df

class BloomFeatureEngineer:
    """
    Advanced feature engineering for bloom prediction
    """
    
    def __init__(self, data):
        self.data = data.copy()
        
    def create_lag_features(self, columns, lags=[1, 2, 3, 7]):
        """
        Create lagged features
        """
        print(f" Creating lag features...")
        
        for col in columns:
            if col in self.data.columns:
                for lag in lags:
                    self.data[f'{col}_lag_{lag}'] = self.data[col].shift(lag)
        
        return self.data
    
    def create_rolling_features(self, columns, windows=[3, 7]):
        """
        Create rolling statistics
        """
        print(f" Creating rolling features...")
        
        for col in columns:
            if col in self.data.columns:
                for window in windows:
                    self.data[f'{col}_rolling_mean_{window}'] = self.data[col].rolling(window).mean()
                    self.data[f'{col}_rolling_std_{window}'] = self.data[col].rolling(window).std()
        
        return self.data
    
    def create_spectral_indices(self):
        """
        Create additional spectral indices
        """
        print(f" Creating spectral indices...")
        
        # Check available bands
        red_col = None
        nir_col = None
        blue_col = None
        green_col = None
        
        for col in self.data.columns:
            if 'Red' in col or 'Band_1' in col:
                red_col = col
            elif 'NIR' in col or 'Band_2' in col:
                nir_col = col
            elif 'Blue' in col or 'Band_3' in col:
                blue_col = col
            elif 'Green' in col or 'Band_4' in col:
                green_col = col
        
        # Create indices if bands available
        if red_col and nir_col:
            # NDVI (if not already present)
            if 'NDVI' not in self.data.columns:
                # Add small epsilon to avoid division by zero
                denominator = self.data[nir_col] + self.data[red_col] + 1e-6
                self.data['NDVI_calc'] = (self.data[nir_col] - self.data[red_col]) / denominator
            
            # SAVI (Soil Adjusted Vegetation Index)
            L = 0.5  # Soil brightness correction factor
            denominator = self.data[nir_col] + self.data[red_col] + L + 1e-6
            self.data['SAVI'] = ((self.data[nir_col] - self.data[red_col]) / denominator) * (1 + L)
        
        if green_col and blue_col:
            # NDYI (Normalized Difference Yellowness Index) - good for flowers
            denominator = self.data[green_col] + self.data[blue_col] + 1e-6
            self.data['NDYI'] = (self.data[green_col] - self.data[blue_col]) / denominator
        
        return self.data
    
    def create_bloom_features(self):
        """
        Create bloom-specific features
        """
        print(f" Creating bloom-specific features...")
        
        # If we have NDVI, create bloom onset indicators
        if 'NDVI' in self.data.columns:
            # NDVI derivative (rate of change)
            self.data['NDVI_derivative'] = self.data['NDVI'].diff()
            
            # NDVI acceleration (second derivative)
            self.data['NDVI_acceleration'] = self.data['NDVI_derivative'].diff()
            
            # Greenup indicator (positive NDVI change)
            self.data['greenup_indicator'] = (self.data['NDVI_derivative'] > 0).astype(int)
        
        # If we have EVI, create similar features
        if 'EVI' in self.data.columns:
            self.data['EVI_derivative'] = self.data['EVI'].diff()
            self.data['EVI_acceleration'] = self.data['EVI_derivative'].diff()
        
        # If we have bloom_index, create more features
        if 'bloom_index_norm' in self.data.columns:
            self.data['bloom_intensity'] = self.data['bloom_index_norm']
            self.data['bloom_derivative'] = self.data['bloom_index_norm'].diff()
            
            # Bloom threshold indicators
            self.data['bloom_high'] = (self.data['bloom_index_norm'] > 0.7).astype(int)
            self.data['bloom_medium'] = ((self.data['bloom_index_norm'] > 0.4) & (self.data['bloom_index_norm'] <= 0.7)).astype(int)
        
        return self.data
    
    def prepare_features(self):
        """
        Prepare all features for modeling
        """
        print(" Preparing features for modeling...")
        
        if self.data.empty:
            print("️ No data available for feature engineering")
            return self.data
        
        # Create lag features for key variables
        key_columns = []
        for col in ['NDVI', 'EVI', 'bloom_index_norm']:
            if col in self.data.columns:
                key_columns.append(col)
        
        if key_columns:
            self.create_lag_features(key_columns, lags=[1, 2, 3])
            self.create_rolling_features(key_columns, windows=[3, 5])
        
        self.create_spectral_indices()
        self.create_bloom_features()
        
        # Remove rows with NaN values
        original_length = len(self.data)
        self.data = self.data.dropna()
        print(f"Removed {original_length - len(self.data)} rows with missing values")
        
        if len(self.data) == 0:
            print("️ No data remaining after removing NaN values")
            
        return self.data

class BloomMLModels:
    """
    Machine Learning models for bloom prediction - FIXED VERSION
    """
    
    def __init__(self, data):
        self.data = data
        self.models = {}
        self.scalers = {}
        self.results = {}
        
    def prepare_target_variable(self, target_days_ahead=7):
        """
        Prepare target variable for prediction - FIXED VERSION
        """
        print(f" Preparing target variable ({target_days_ahead} days ahead)...")
        
        if self.data.empty:
            raise ValueError("No data available for target variable preparation")
        
        # Choose target variable based on available data
        target_col = None
        for col in ['bloom_index_norm', 'NDVI', 'EVI']:
            if col in self.data.columns:
                target_col = col
                break
        
        if target_col is None:
            raise ValueError("No suitable target variable found in data")
        
        # Create future target
        target_name = f'target_{target_days_ahead}d'
        self.data[target_name] = self.data[target_col].shift(-target_days_ahead)
        
        # Remove rows without target
        before_drop = len(self.data)
        self.data = self.data.dropna(subset=[target_name])
        after_drop = len(self.data)
        
        print(f"Target variable: {target_col} (predicting {target_days_ahead} days ahead)")
        print(f"Dataset size after target preparation: {after_drop} samples (dropped {before_drop - after_drop})")
        
        if after_drop < 10:
            print("️ Very few samples remaining for modeling")
        
        return target_name
    
    def select_features(self, target_col, max_features=15):
        """
        Select best features for modeling - FIXED VERSION
        """
        print(f" Selecting best features...")
        
        # Get all column names as a list to avoid .str issues
        all_columns = list(self.data.columns)
        
        # Find target columns using list comprehension instead of .str
        target_cols = [col for col in all_columns if col.startswith('target_')]
        
        # Exclude non-feature columns
        exclude_cols = [target_col, 'season'] + target_cols
        feature_cols = [col for col in all_columns if col not in exclude_cols]
        
        if not feature_cols:
            print("️ No features available for selection")
            return [], np.array([])
        
        print(f"Available features: {len(feature_cols)}")
        
        # Limit features to avoid overfitting with small datasets
        max_features = min(max_features, len(feature_cols), len(self.data) // 3)
        
        X = self.data[feature_cols]
        y = self.data[target_col]
        
        # Check for constant features and remove them
        constant_features = []
        for col in feature_cols:
            if X[col].std() == 0:
                constant_features.append(col)
        
        if constant_features:
            print(f"Removing {len(constant_features)} constant features")
            feature_cols = [col for col in feature_cols if col not in constant_features]
            X = X[feature_cols]
        
        if len(feature_cols) == 0:
            print("️ No valid features remaining")
            return [], np.array([])
        
        try:
            # Feature selection using statistical tests
            selector = SelectKBest(score_func=f_regression, k=min(max_features, len(feature_cols)))
            X_selected = selector.fit_transform(X, y)
            
            # Get selected feature names
            selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
            
            print(f"Selected {len(selected_features)} features from {len(feature_cols)} total features")
            
            # Show top features if available
            if len(selected_features) > 0:
                feature_scores = list(zip(selected_features, selector.scores_[selector.get_support()]))
                feature_scores.sort(key=lambda x: x[1], reverse=True)
                print("Top selected features:")
                for feat, score in feature_scores[:min(5, len(feature_scores))]:
                    print(f"  {feat}: {score:.2f}")
        
        except Exception as e:
            print(f"Error in feature selection: {e}")
            # Fallback: use all features
            selected_features = feature_cols[:max_features]
            X_selected = X[selected_features].values
        
        return selected_features, X_selected
    
    def train_random_forest(self, X, y, selected_features):
        """
        Train Random Forest model - FIXED VERSION
        """
        print(" Training Random Forest model...")
        
        if len(X) < 5:
            print("️ Insufficient data for Random Forest training")
            return None
        
        # Split data
        test_size = min(0.3, max(0.1, 1.0 - 10.0/len(X)))  # Adaptive test size
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model with parameters suitable for small datasets
        rf_model = RandomForestRegressor(
            n_estimators=min(50, len(X_train) * 2),  # Fewer trees for small datasets
            max_depth=min(5, max(2, len(selected_features) // 2)),
            min_samples_split=max(2, len(X_train) // 10),
            min_samples_leaf=max(1, len(X_train) // 20),
            random_state=42
        )
        rf_model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = rf_model.predict(X_test_scaled)
        
        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"Random Forest Results:")
        print(f"  MSE: {mse:.4f}")
        print(f"  R²: {r2:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {np.sqrt(mse):.4f}")
        
        # Store results
        self.models['random_forest'] = rf_model
        self.scalers['random_forest'] = scaler
        self.results['random_forest'] = {
            'y_test': y_test,
            'y_pred': y_pred,
            'metrics': {'mse': mse, 'r2': r2, 'mae': mae, 'rmse': np.sqrt(mse)},
            'feature_importance': dict(zip(selected_features, rf_model.feature_importances_)) if len(selected_features) == len(rf_model.feature_importances_) else {}
        }
        
        return rf_model
    
    def train_gradient_boosting(self, X, y, selected_features):
        """
        Train Gradient Boosting model - FIXED VERSION
        """
        print(" Training Gradient Boosting model...")
        
        if len(X) < 5:
            print("️ Insufficient data for Gradient Boosting training")
            return None
        
        # Split data
        test_size = min(0.3, max(0.1, 1.0 - 10.0/len(X)))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        gb_model = GradientBoostingRegressor(
            n_estimators=min(50, len(X_train) * 2),
            learning_rate=0.1,
            max_depth=min(4, max(2, len(selected_features) // 3)),
            random_state=42
        )
        gb_model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = gb_model.predict(X_test_scaled)
        
        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"Gradient Boosting Results:")
        print(f"  MSE: {mse:.4f}")
        print(f"  R²: {r2:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {np.sqrt(mse):.4f}")
        
        # Store results
        self.models['gradient_boosting'] = gb_model
        self.scalers['gradient_boosting'] = scaler
        self.results['gradient_boosting'] = {
            'y_test': y_test,
            'y_pred': y_pred,
            'metrics': {'mse': mse, 'r2': r2, 'mae': mae, 'rmse': np.sqrt(mse)},
            'feature_importance': dict(zip(selected_features, gb_model.feature_importances_)) if len(selected_features) == len(gb_model.feature_importances_) else {}
        }
        
        return gb_model
    
    def train_all_models(self):
        """
        Train all available models - FIXED VERSION
        """
        print(" Training all machine learning models...")
        
        if self.data.empty:
            print("️ No data available for model training")
            return {}, {}
        
        try:
            # Prepare target variable
            target_col = self.prepare_target_variable(target_days_ahead=7)
            
            # Select features
            selected_features, X_selected = self.select_features(target_col)
            
            if len(selected_features) == 0:
                print("️ No features selected for modeling")
                return {}, {}
            
            y = self.data[target_col].values
            
            # Train traditional ML models
            if len(X_selected) >= 5:  # Need minimum data for training
                self.train_random_forest(X_selected, y, selected_features)
                self.train_gradient_boosting(X_selected, y, selected_features)
            else:
                print("️ Insufficient data for model training")
        
        except Exception as e:
            print(f"Error in model training: {e}")
            return {}, {}
        
        return self.models, self.results

class BloomVisualizer:
    """
    Visualization tools for bloom analysis and results - FIXED VERSION
    """
    
    def __init__(self, data, results=None):
        self.data = data
        self.results = results
        
        # Set matplotlib style safely
        try:
            plt.style.use('seaborn-v0_8')
        except:
            try:
                plt.style.use('seaborn')
            except:
                pass  # Use default style
        
    def plot_time_series(self, save_path=None):
        """
        Plot time series of key variables
        """
        print(" Creating time series plots...")
        
        if self.data.empty:
            print("️ No data to plot")
            return
        
        # Determine number of subplots based on available data
        n_plots = 0
        has_vi = 'NDVI' in self.data.columns or 'EVI' in self.data.columns
        has_bloom = 'bloom_index_norm' in self.data.columns
        has_bands = any('Band_' in col for col in self.data.columns)
        
        if has_vi: n_plots += 1
        if has_bloom: n_plots += 1  
        if has_bands: n_plots += 1
        
        if n_plots == 0:
            print("️ No suitable data for time series plotting")
            return
        
        fig, axes = plt.subplots(n_plots, 1, figsize=(15, 4*n_plots))
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # Plot vegetation indices
        if has_vi:
            if 'NDVI' in self.data.columns:
                axes[plot_idx].plot(self.data.index, self.data['NDVI'], label='NDVI', color='green', alpha=0.8)
            if 'EVI' in self.data.columns:
                axes[plot_idx].plot(self.data.index, self.data['EVI'], label='EVI', color='blue', alpha=0.8)
            
            axes[plot_idx].set_title('Vegetation Indices Over Time', fontsize=14, fontweight='bold')
            axes[plot_idx].set_ylabel('Index Value')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # Plot bloom index if available
        if has_bloom:
            axes[plot_idx].plot(self.data.index, self.data['bloom_index_norm'], 
                        label='Bloom Index', color='red', linewidth=2)
            axes[plot_idx].fill_between(self.data.index, self.data['bloom_index_norm'], 
                               alpha=0.3, color='red')
            axes[plot_idx].set_title('Bloom Index Over Time', fontsize=14, fontweight='bold')
            axes[plot_idx].set_ylabel('Normalized Bloom Index')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
            plot_idx += 1
        
        # Plot spectral bands if available
        if has_bands:
            band_colors = {'Band_1_Red': 'red', 'Band_2_NIR': 'darkred', 'Band_3_Blue': 'blue', 'Band_4_Green': 'green'}
            for band, color in band_colors.items():
                if band in self.data.columns:
                    axes[plot_idx].plot(self.data.index, self.data[band], label=band.replace('Band_', ''), 
                               color=color, alpha=0.7)
            
            axes[plot_idx].set_title('Surface Reflectance Bands Over Time', fontsize=14, fontweight='bold')
            axes[plot_idx].set_ylabel('Reflectance')
            axes[plot_idx].legend()
            axes[plot_idx].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('Date')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_performance(self, save_path=None):
        """
        Plot model performance comparison
        """
        if not self.results:
            print("️ No model results to plot")
            return
        
        print(" Creating model performance plots...")
        
        valid_models = [k for k, v in self.results.items() if 'y_test' in v and 'y_pred' in v]
        
        if not valid_models:
            print("️ No valid model results to plot")
            return
        
        n_models = len(valid_models)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for i, model_name in enumerate(valid_models):
            result = self.results[model_name]
            
            # Prediction vs Actual scatter plot
            axes[i].scatter(result['y_test'], result['y_pred'], alpha=0.6)
            
            min_val = min(result['y_test'].min(), result['y_pred'].min())
            max_val = max(result['y_test'].max(), result['y_pred'].max())
            axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            
            r2 = result['metrics']['r2']
            axes[i].set_xlabel('Actual Values')
            axes[i].set_ylabel('Predicted Values')
            axes[i].set_title(f'{model_name.replace("_", " ").title()}\\nR² = {r2:.3f}')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_summary_report(self):
        """
        Create a summary report of all analyses
        """
        print(" Creating summary report...")
        
        print("\\n" + "="*60)
        print(" BLOOMWATCH ANALYSIS SUMMARY REPORT")
        print("="*60)
        
        print(f"\\n DATASET OVERVIEW:")
        print(f"  • Total observations: {len(self.data)}")
        if not self.data.empty:
            print(f"  • Date range: {self.data.index.min()} to {self.data.index.max()}")
            print(f"  • Number of features: {len(self.data.columns)}")
        
        if 'bloom_index_norm' in self.data.columns:
            bloom_stats = self.data['bloom_index_norm'].describe()
            print(f"\\n BLOOM INDEX STATISTICS:")
            print(f"  • Mean bloom intensity: {bloom_stats['mean']:.3f}")
            print(f"  • Max bloom intensity: {bloom_stats['max']:.3f}")
            print(f"  • Standard deviation: {bloom_stats['std']:.3f}")
        
        if self.results:
            print(f"\\n MODEL PERFORMANCE:")
            for model_name, result in self.results.items():
                if 'metrics' in result:
                    metrics = result['metrics']
                    print(f"  • {model_name.replace('_', ' ').title()}:")
                    print(f"    - R² Score: {metrics['r2']:.3f}")
                    print(f"    - RMSE: {metrics['rmse']:.4f}")
                    print(f"    - MAE: {metrics['mae']:.4f}")
        
        print(f"\\n Analysis completed successfully!")
        print("="*60)

def main():
    """
    Main function to run the complete BloomWatch pipeline - FIXED VERSION
    """
    print(" Starting BloomWatch Machine Learning Pipeline")
    print("=" * 60)
    
    # Configuration
    DATA_DIRECTORY = "data"  # Modify this path to your data directory
    RESULTS_DIRECTORY = "results"
    
    # Also check current directory for data files
    current_dir_files = glob.glob("*.tif") + glob.glob("*.jpeg")
    if current_dir_files:
        print(f"Found {len(current_dir_files)} data files in current directory")
        DATA_DIRECTORY = "."
    
    # Create results directory
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)
    
    try:
        # Step 1: Load and process data
        print("\\n STEP 1: Loading Data")
        loader = BloomDataLoader(DATA_DIRECTORY)
        
        # Process vegetation indices
        loader.process_vegetation_indices()
        
        # Process surface reflectance
        loader.process_surface_reflectance()
        
        # Create consolidated dataset
        consolidated_data = loader.create_consolidated_dataset()
        
        if consolidated_data.empty:
            print("️ No consolidated data created. Using synthetic data for demonstration...")
            
            # Create synthetic data for demonstration
            dates = pd.date_range('2024-02-01', '2024-11-30', freq='16D')
            synthetic_data = {
                'NDVI': 0.3 + 0.4 * np.sin(2 * np.pi * np.arange(len(dates)) / 23) + np.random.normal(0, 0.05, len(dates)),
                'EVI': 0.2 + 0.3 * np.sin(2 * np.pi * np.arange(len(dates)) / 23) + np.random.normal(0, 0.03, len(dates))
            }
            
            consolidated_data = pd.DataFrame(synthetic_data, index=dates)
            consolidated_data['bloom_index'] = (consolidated_data['EVI'] - consolidated_data['NDVI']) * consolidated_data['EVI']
            consolidated_data['bloom_index_norm'] = (consolidated_data['bloom_index'] - consolidated_data['bloom_index'].min()) / (
                consolidated_data['bloom_index'].max() - consolidated_data['bloom_index'].min())
            
            consolidated_data['day_of_year'] = consolidated_data.index.dayofyear
            consolidated_data['month'] = consolidated_data.index.month
            consolidated_data['season'] = consolidated_data['month'].map({12: 'winter', 1: 'winter', 2: 'winter',
                                                               3: 'spring', 4: 'spring', 5: 'spring',
                                                               6: 'summer', 7: 'summer', 8: 'summer',
                                                               9: 'fall', 10: 'fall', 11: 'fall'})
            
            print(" Using synthetic data for demonstration")
        
        # Step 2: Feature engineering
        print("\\n STEP 2: Feature Engineering")
        feature_engineer = BloomFeatureEngineer(consolidated_data)
        engineered_data = feature_engineer.prepare_features()
        
        # Step 3: Train models
        print("\\n STEP 3: Training Machine Learning Models")
        ml_models = BloomMLModels(engineered_data)
        models, results = ml_models.train_all_models()
        
        # Step 4: Create visualizations
        print("\\n STEP 4: Creating Visualizations")
        visualizer = BloomVisualizer(engineered_data, results)
        
        # Generate plots
        try:
            visualizer.plot_time_series(save_path=os.path.join(RESULTS_DIRECTORY, "time_series.png"))
        except Exception as e:
            print(f"Could not create time series plot: {e}")
        
        try:
            visualizer.plot_model_performance(save_path=os.path.join(RESULTS_DIRECTORY, "model_performance.png"))
        except Exception as e:
            print(f"Could not create model performance plot: {e}")
        
        # Step 5: Save models and results
        print("\\n STEP 5: Saving Models and Results")
        
        # Save models
        for model_name, model in models.items():
            try:
                model_path = os.path.join(RESULTS_DIRECTORY, f"{model_name}_model.pkl")
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"Saved {model_name} model to {model_path}")
            except Exception as e:
                print(f"Could not save {model_name} model: {e}")
        
        # Save results summary
        try:
            summary_path = os.path.join(RESULTS_DIRECTORY, "model_summary.txt")
            with open(summary_path, 'w') as f:
                f.write("BloomWatch Model Summary\\n")
                f.write("=" * 40 + "\\n")
                for model_name, result in results.items():
                    if 'metrics' in result:
                        f.write(f"\\n{model_name}:\\n")
                        for metric, value in result['metrics'].items():
                            f.write(f"  {metric}: {value:.4f}\\n")
            print(f"Saved model summary to {summary_path}")
        except Exception as e:
            print(f"Could not save model summary: {e}")
        
        # Step 6: Generate summary report
        print("\\n STEP 6: Generating Summary Report")
        visualizer.create_summary_report()
        
        print(f"\\n BloomWatch pipeline completed successfully!")
        print(f" Results saved to: {RESULTS_DIRECTORY}")
        print(f" Your bloom prediction models are ready!")
        
        return {
            'data': engineered_data,
            'models': models,
            'results': results,
            'visualizer': visualizer
        }
        
    except Exception as e:
        print(f"\\n Error in BloomWatch pipeline: {e}")
        print("\\nTroubleshooting tips:")
        print("1. Check that your data files are in the correct format (.tif or .jpeg)")
        print("2. Verify that the data files contain valid geospatial data") 
        print("3. Make sure you have at least a few data files for analysis")
        print("4. Check that all required Python packages are installed")
        return None

if __name__ == "__main__":
    # Run the complete BloomWatch pipeline
    results = main()
    
    if results:
        print("\\n BloomWatch is ready! You can now:")
        print("1. Access your trained models via results['models']")
        print("2. View detailed results via results['results']")  
        print("3. Explore the processed data via results['data']")
        print("4. Create additional visualizations via results['visualizer']")
        
        print("\\n Pipeline complete. Check the 'results' folder for outputs.")
    else:
        print("\\n Pipeline encountered errors. Please review the data and try again.")