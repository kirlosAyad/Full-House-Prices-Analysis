
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("train.csv")








#  EDA
print(df.head())
print(df.info())
print(df.describe())

# Missing Values
print("\nMissing Values:\n", df.isnull().sum())

#  cleaning (اختيار أعمدة مهمة)

df = df[['OverallQual','GrLivArea','GarageArea','TotalBsmtSF','YearBuilt','Neighborhood','SalePrice']]

# حذف الصفوف اللي فيها NaN
df = df.dropna()


#  Feature Engineering

# عمر البيت
df['HouseAge'] = 2025 - df['YearBuilt']

# GroupBy Analysis

# متوسط السعر حسب الجودة
qual_price = df.groupby('OverallQual')['SalePrice'].mean()

# متوسط السعر حسب المنطقة (Top 10)
top_neigh = df.groupby('Neighborhood')['SalePrice'].mean().sort_values(ascending=False).head(10)

print("\nPrice by Quality:\n", qual_price)
print("\nTop Neighborhoods:\n", top_neigh)

#   Visualization 

plt.figure(figsize=(14,10))

# Histogram - توزيع الأسعار
plt.subplot(2,3,1)
plt.hist(df['SalePrice'])
plt.title("SalePrice Distribution")

# Bar - السعر حسب الجودة
plt.subplot(2,3,2)
plt.bar(qual_price.index, qual_price.values)
plt.title("Price by Overall Quality")

# Bar - أعلى 10 مناطق
plt.subplot(2,3,3)
plt.bar(top_neigh.index, top_neigh.values)
plt.xticks(rotation=90)
plt.title("Top 10 Neighborhoods")

# Scatter - مساحة المعيشة مقابل السعر
plt.subplot(2,3,4)
plt.scatter(df['GrLivArea'], df['SalePrice'])
plt.title("Living Area vs Price")

# Line - السعر مقابل عمر البيت
age_price = df.groupby('HouseAge')['SalePrice'].mean()
plt.subplot(2,3,5)
plt.plot(age_price.index, age_price.values)
plt.title("House Age vs Price")

plt.tight_layout()
plt.show()
