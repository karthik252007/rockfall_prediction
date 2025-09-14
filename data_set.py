import pandas as pd

# Step 1: Load dataset
data = pd.read_csv("rockfall_simulated.csv")

# Step 2: Show shape (rows & columns)
print(f"Dataset shape: {data.shape}")  

# Step 3: Preview first 5 rows
print("\nPreview of dataset:")
print(data.head())

# Step 4: Check column details
print("\nColumn Info:")
print(data.info())

# Step 5: Check missing values
print("\nMissing values in each column:")
print(data.isnull().sum())

# Step 6: Quick statistics
print("\nStatistics of numeric columns:")
print(data.describe())

