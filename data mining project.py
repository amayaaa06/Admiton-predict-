import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import statsmodels.api as sm

df1 = pd.read_csv("Admission_Predict.csv")
df2 = pd.read_csv("Admission_Predict_Ver1.1.csv")
df = pd.concat([df1, df2], ignore_index=True)
# نمایش 5 رکورد اول
#print(df.head())

# اطلاعات کلی دیتافریم: تعداد رکورد، ستون‌ها، نوع داده‌ها
#print(df.info())

# آمار خلاصه عددی
#print(df.describe())

#print(df.isnull().sum())

# انتخاب تصادفی 15٪ از ردیف‌ها
missing_gre_index = df.sample(frac=0.15, random_state=42).index

# قرار دادن NaN
df.loc[missing_gre_index, "GRE Score"] = np.nan

missing_toefl_index = df.sample(frac=0.10, random_state=1).index
df.loc[missing_toefl_index, "TOEFL Score"] = np.nan

missing_cgpa_index = df.sample(frac=0.05).index
df.loc[missing_cgpa_index, "CGPA"] = np.nan



df.to_csv("Admission_Predict_with_missing.csv", index=False)
#print(df.describe())

# انتخاب تصادفی 30٪ از داده‌ها
mismatch_index = df.sample(frac=0.3, random_state=10).index

# تبدیل CGPA این افراد به مقیاس 0–4
df.loc[mismatch_index, "CGPA"] = df.loc[mismatch_index, "CGPA"] / 2.5

df["CGPA"].hist()
plt.title("CGPA Distribution with Mismatch")
plt.show()
#print(df[["CGPA", "TOEFL Score"]].describe())

plt.savefig("cgpa_mismatch_hist.png")
plt.show()

toefl_mean = df["TOEFL Score"].mean()
cgpa_median = df["CGPA"].median()

df["TOEFL Score"] = df["TOEFL Score"].fillna(toefl_mean)
df["CGPA"] = df["CGPA"].fillna(cgpa_median)
gre_mean = df["GRE Score"].mean()
df["GRE Score"] = df["GRE Score"].fillna(gre_mean)

#print(df.isnull().sum())


# پیدا کردن ردیف‌هایی که CGPA < 5
scale_4_index = df[df["CGPA"] < 5].index

# تبدیل CGPA از مقیاس 0–4 به 0–10
df.loc[scale_4_index, "CGPA"] = df.loc[scale_4_index, "CGPA"] * 2.5


df["CGPA"].describe()

df.to_csv("Admission_Predict_after_imputation_and_scaling.csv", index=False)
df = df.drop(columns=["Serial No."])


plt.hist(df['Chance of Admit '], bins=20)
plt.xlabel("Chance of Admit ")
plt.ylabel("Frequency")
plt.title("Distribution of Chance of Admit")
plt.show()

plt.scatter(df["CGPA"], df["Chance of Admit "])
plt.xlabel("CGPA")
plt.ylabel("Chance of Admit ")
plt.title("CGPA vs Chance of Admit ")
plt.show()


plt.scatter(df["GRE Score"], df["Chance of Admit "])
plt.xlabel("GRE Score")
plt.ylabel("Chance of Admit ")
plt.title("GRE vs Chance of Admit")
plt.show()

plt.scatter(df["TOEFL Score"], df["Chance of Admit "])
plt.xlabel("TOEFL Score")
plt.ylabel("Chance of Admit ")
plt.title("TOEFL vs Chance of Admit")
plt.show()



corr = df.corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()



#regression 
y = df["Chance of Admit "]
X = df.drop(columns=["Chance of Admit "])



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)



r2 = r2_score(y_test, y_pred)
print("R² =", r2)



coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print(coefficients)
plt.scatter(y_test, y_pred)



X_sm = sm.add_constant(X)   # اضافه کردن b0
model_sm = sm.OLS(y, X_sm).fit()

print(model_sm.summary())



# Suppose your training DataFrame columns are:
cols = ['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research']

# Make a DataFrame for prediction
new_data = pd.DataFrame([[330, 115, 4, 4.5, 4, 9.0, 1]], columns=cols)

predicted = model.predict(new_data)
print(predicted)
