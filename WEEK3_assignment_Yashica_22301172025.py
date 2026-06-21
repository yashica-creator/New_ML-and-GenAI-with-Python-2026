import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("agriculture_yield_dataset.csv")

print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 10 Records:")
display(df.head(10))

'''answer 1
Rows = 1500
Columns = 8

Columns:
['rainfall_mm', 'temperature_c', 'fertilizer_kg',
'irrigation_hours', 'soil_ph', 'crop_type',
'soil_type', 'yield_ton_per_hectare']
'''

print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

'''answer 2 
No missing values are present in the dataset.
'''

stats = df.describe()
display(stats)

'''answer 3
Highest Mean Value:
rainfall_mm = 754.05

Highest Standard Deviation:
rainfall_mm = 255.10
'''

cols = [
    'rainfall_mm',
    'temperature_c',
    'fertilizer_kg',
    'yield_ton_per_hectare'
]

for col in cols:
    plt.figure(figsize=(6,4))
    plt.hist(df[col], bins=20)
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

'''answer 4
rainfall_mm
1. Rainfall is distributed between 300 and 1200 mm.
2. Most values are concentrated around 750 mm.
3. Distribution appears nearly uniform.

temperature_c
1. Temperature ranges from 18°C to 38°C.
2. Values are evenly distributed.
3. No significant outliers are visible.

fertilizer_kg
1. Fertilizer usage is spread across the full range.
2. Distribution is approximately uniform.
3. No major skewness observed.

yield_ton_per_hectare
1. Yield values are centered around 5 tons/hectare.
2. Distribution is approximately bell-shaped.
3. Very few extreme values.
'''
print(df['crop_type'].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(data=df, x='crop_type')
plt.show()

'''answer 5

Cotton = 311
Soybean = 306
Wheat = 303
Rice = 293
Maize = 287

Most Frequent Crop:
Cotton
'''
print(df['soil_type'].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(data=df, x='soil_type')
plt.show()

'''answer 6
Clay = 534
Sandy = 492
Loamy = 474

Most Common Soil:
Clay
'''
Clay = 534
Sandy = 492
Loamy = 474

Most Common Soil:
Clay

'''answer 7
Clay = 534
Sandy = 492
Loamy = 474

Most Common Soil:
Clay
'''
Clay = 534
Sandy = 492
Loamy = 474

Most Common Soil:
Clay

'''answer 8
Rainfall appears to have a stronger relationship with yield
than fertilizer.
'''
corr = df.select_dtypes(include=np.number).corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()

corr['yield_ton_per_hectare'].sort_values(ascending=False)

'''answer 9
Top Features Correlated with Yield:

1. rainfall_mm (0.554)
2. irrigation_hours (0.543)
3. fertilizer_kg (0.278)
'''
crop_avg = df.groupby('crop_type')['yield_ton_per_hectare'].mean()
soil_avg = df.groupby('soil_type')['yield_ton_per_hectare'].mean()

print(crop_avg)
print()
print(soil_avg)

'''answer 10
Highest Average Yield Crop:
Rice (5.495)

Highest Average Yield Soil:
Loamy (5.367)
'''
df_encoded = pd.get_dummies(
    df,
    columns=['crop_type','soil_type']
)

display(df_encoded.head())

'''answer 11
Categorical Columns:

1. crop_type
2. soil_type

Converted using One-Hot Encoding.
'''
X = df_encoded.drop('yield_ton_per_hectare', axis=1)
y = df_encoded['yield_ton_per_hectare']

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

'''answer 12
Target Variable:
yield_ton_per_hectare
'''
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

'''answer 13
X_train = (1200, 13)
X_test = (300, 13)

y_train = (1200,)
y_test = (300,)
'''

model = LinearRegression()
model.fit(X_train, y_train)

print("Intercept:")
print(model.intercept_)

coef_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': model.coef_
})

coef_df = coef_df.sort_values(
    by='Coefficient',
    ascending=False
)

display(coef_df)

print("\nHighest Positive Coefficient:")
print(coef_df.iloc[0])

'''answer 14
Intercept:
1.9111

Highest Positive Coefficient:
crop_type_Rice = 0.4774
'''




