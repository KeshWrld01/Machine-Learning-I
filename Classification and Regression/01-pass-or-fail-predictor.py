import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    'Study_Hours': [2, 5, 1, 8, 6, 3, 7, 4, 9, 2],
    'Attendance': [40, 75, 30, 90, 80, 50, 85, 60, 95, 35],
    'Result': ['Fail', 'Pass', 'Fail', 'Pass', 'Pass',
               'Fail', 'Pass', 'Fail', 'Pass', 'Fail']
}
df = pd.DataFrame(data)
print("Original Dataset:")
print(df)

print("\nMissing Values:")
print(df.isnull().sum())
df = df.drop_duplicates()
df = df.dropna()
df['Result'] = df['Result'].map({'Fail': 0, 'Pass': 1})
print("\nPreprocessed Dataset:")
print(df)

X = df[['Study_Hours', 'Attendance']]
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nPredictions:")
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

new_student = pd.DataFrame({'Study_Hours': [6], 'Attendance': [55]})
prediction = model.predict(new_student)
if prediction[0] == 1:
    print("\nNew Student Result: PASS")
else:
    print("\nNew Student Result: FAIL")

pass_students = df[df['Result'] == 1]
fail_students = df[df['Result'] == 0]
plt.figure(figsize=(8, 5))
plt.scatter(pass_students['Study_Hours'], pass_students['Attendance'],
            color='green', label='Pass', marker='o', s=100)
plt.scatter(fail_students['Study_Hours'], fail_students['Attendance'],
            color='blue', label='Fail', marker='x', s=100)
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Student Pass/Fail Classification")
plt.legend()
plt.grid(True)
plt.show()
