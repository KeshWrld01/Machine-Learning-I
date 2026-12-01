import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from google.colab import files

uploaded = files.upload()
filename = list(uploaded.keys())[0]

df = pd.read_csv(filename)

print("Original Dataset Shape:", df.shape)
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

df.drop(columns=['Cabin'], errors='ignore', inplace=True)
df.dropna(inplace=True)

print("\nDataset Shape After Removing Nulls:", df.shape)
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

plt.figure(figsize=(16, 10))

plt.subplot(2, 2, 1)
sns.countplot(x='Survived', data=df, palette='Set2')
plt.title("Survived vs Dead People")
plt.xlabel("Survived (0 = Dead, 1 = Survived)")
plt.ylabel("Count")

plt.subplot(2, 2, 2)
male_df = df[df['Sex'] == 'male']
sns.countplot(x='Survived', data=male_df, palette='Blues')
plt.title("Survived vs Dead (Males)")
plt.xlabel("Survived (0 = Dead, 1 = Survived)")
plt.ylabel("Number of Males")

plt.subplot(2, 2, 3)
female_df = df[df['Sex'] == 'female']
sns.countplot(x='Survived', data=female_df, palette='Reds')
plt.title("Survived vs Dead (Females)")
plt.xlabel("Survived (0 = Dead, 1 = Survived)")
plt.ylabel("Number of Females")

plt.subplot(2, 2, 4)
sns.countplot(x='Survived', hue='Pclass', data=df, palette='viridis')
plt.title("Survived People by Passenger Class")
plt.xlabel("Survived (0 = Dead, 1 = Survived)")
plt.ylabel("Count")

plt.tight_layout()
plt.show()
