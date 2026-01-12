import pandas as pd

# Load the CSV
df = pd.read_csv("data.csv")

# Preview the data
print(df.head())

# Drop rows with missing essential info
df = df.dropna(subset=['JobTitle', 'Skills'])

# Reset index after dropping rows
df = df.reset_index(drop=True)

# Combine relevant columns into a single text column
df['text_data'] = df['JobTitle'] + " " + df['Skills'] + " " + df['Description']

# Preview the new column
print(df['text_data'].head())


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# Encode job categories
le = LabelEncoder()
y = le.fit_transform(df['Category'])  # Make sure 'Category' column exists

# Convert text to numeric features
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(df['text_data'])

print("Vectorization done. Shape:", X.shape)
print("Labels encoded. Classes:", le.classes_)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Evaluate
accuracy = clf.score(X_test, y_test)
print("Classifier Accuracy:", accuracy)

# Predict a new job
new_job = ["Junior Machine Learning Engineer, Python, SQL, pandas"]
new_job_vec = vectorizer.transform(new_job)
predicted_category = clf.predict(new_job_vec)
predicted_label = le.inverse_transform(predicted_category)
print(f"Predicted Category: {predicted_label[0]}")