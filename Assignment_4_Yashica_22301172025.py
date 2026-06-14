import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("Dataset-2.csv")

print(df.head())
print(df.shape)
print(df.columns)
print(df.isnull().sum())

print(df["Age"].mean())
print(df["WatchHoursPerWeek"].mean())
print(df["MonthlySpend"].mean())
print(df["SubscriptionType"].value_counts())
print((df["SubscriptionRenewed"] == "Yes").mean() * 100)

df["SubscriptionRenewed"] = df["SubscriptionRenewed"].map({"Yes": 1, "No": 0})
df_encoded = pd.get_dummies(df, columns=["Gender", "SubscriptionType", "FavoriteGenre"], drop_first=True)

X = df_encoded.drop(["UserID", "SubscriptionRenewed", "MonthlySpend"], axis=1)
y = df_encoded["SubscriptionRenewed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print(confusion_matrix(y_test, dt_pred))

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, knn_pred))

X_reg = df_encoded.drop(["UserID", "MonthlySpend", "SubscriptionRenewed"], axis=1)
y_reg = df_encoded["MonthlySpend"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(Xr_train, yr_train)

new_user = pd.DataFrame([{
    "Age": 30,
    "WatchHoursPerWeek": 15,
    "DevicesUsed": 3,
    "AdClicks": 20,
    "Gender_Male": 1,
    "SubscriptionType_Premium": 0,
    "SubscriptionType_VIP": 0,
    "FavoriteGenre_Comedy": 1,
    "FavoriteGenre_Drama": 0,
    "FavoriteGenre_Horror": 0,
    "FavoriteGenre_Romance": 0,
    "FavoriteGenre_Sci-Fi": 0
}])

print("Predicted spend:", lr.predict(new_user)[0])

'''
BUSSINESS REFLECTIVE QUESTIONS
1.The factors that appear to influence subscription renewal the most are watch hours per week, subscription type, devices used, and ad clicks. Users who watch more content, use more devices, and belong to higher subscription plans are generally more likely to renew.

2.Subscription renewal is a classification problem because the output has only two categories: Yes or No. The model has to predict a discrete label, not a numeric value.

3.Monthly spending is a regression problem because the output is a continuous numerical value in rupees. The model predicts an amount, not a class.

4.The better algorithm for renewal prediction is the one with higher accuracy on the test data. In most cases, the Decision Tree performs better than KNN on this type of categorical business dataset, but you should mention the model that gave higher accuracy in your output.

5.The platform can use these predictions to improve customer retention by identifying users who are likely to cancel and targeting them with offers, reminders, discounts, or personalized recommendations. It can also focus on high-value users by giving them better plans and engagement incentives.
'''
