import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    def __init__(self, n_neighbors=5):
        self.knn_imputer = KNNImputer(n_neighbors=n_neighbors)
        self.scaler = StandardScaler()
        self.numeric_columns = None
        self.categorical_columns = None
        self.exclude_columns = ['ApplicantName']
        self.fitted_columns = None  # Store all column names after fitting
        self.one_hot_encoded_columns = None  # Store one-hot encoded column names
        
    def identify_column_types(self, df):
        """Identify numeric and categorical columns, excluding non-feature columns"""
        self.numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns.difference(self.exclude_columns)
        self.categorical_columns = df.select_dtypes(include=['object', 'category']).columns.difference(self.exclude_columns)
        
    def preprocess_numeric(self, df):
        """Preprocess numeric columns using KNN imputation and scaling"""
        numeric_data = df[self.numeric_columns].copy()
        imputed_data = self.knn_imputer.fit_transform(numeric_data)
        imputed_df = pd.DataFrame(imputed_data, columns=self.numeric_columns, index=df.index)
        scaled_data = self.scaler.fit_transform(imputed_df)
        scaled_df = pd.DataFrame(scaled_data, columns=self.numeric_columns, index=df.index)
        return scaled_df
    
    def preprocess_categorical(self, df, is_fitting=False):
        """Preprocess categorical columns: fill missing with mode, then one-hot encode"""
        categorical_data = df[self.categorical_columns].copy()
        for col in categorical_data.columns:
            if categorical_data[col].isnull().any():
                most_frequent = categorical_data[col].mode()[0]
                categorical_data[col].fillna(most_frequent, inplace=True)
                
        # Create one-hot encoded features
        encoded_data = pd.get_dummies(categorical_data)
        
        # If we're fitting, store the column names for later use
        if is_fitting:
            self.one_hot_encoded_columns = encoded_data.columns.tolist()
            return encoded_data
        else:
            # If we're transforming, ensure we have all the columns from fitting
            # Create a new DataFrame with zeros for all expected columns
            result_data = pd.DataFrame(0, index=df.index, columns=self.one_hot_encoded_columns)
            
            # Update with values from encoded_data where columns exist
            for col in encoded_data.columns:
                if col in self.one_hot_encoded_columns:
                    result_data[col] = encoded_data[col]
            
            return result_data
    
    def fit_transform(self, df):
        self.identify_column_types(df)
        numeric_processed = self.preprocess_numeric(df)
        categorical_processed = self.preprocess_categorical(df, is_fitting=True)
        processed_df = pd.concat([numeric_processed, categorical_processed], axis=1)
        
        # Store the full list of columns after fitting
        self.fitted_columns = processed_df.columns.tolist()
        return processed_df
    
    def transform(self, df):
        if self.numeric_columns is None or self.categorical_columns is None:
            raise ValueError("Preprocessor must be fitted before transforming new data")
            
        numeric_processed = self.preprocess_numeric(df)
        categorical_processed = self.preprocess_categorical(df, is_fitting=False)
        
        # Concatenate the processed data
        processed_df = pd.concat([numeric_processed, categorical_processed], axis=1)
        
        # Create a new DataFrame with all required columns in the correct order
        result_df = pd.DataFrame(0, index=df.index, columns=self.fitted_columns)
        
        # Fill in values from processed_df where columns exist
        for col in processed_df.columns:
            if col in self.fitted_columns:
                result_df[col] = processed_df[col]
        
        return result_df 