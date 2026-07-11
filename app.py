import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
data = pd.read_csv("dataset.csv")

# Convert skills into TF-IDF vectors
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(data["Skills"])

# Get user interests
user_input = input("Enter your interests: ")

# Convert user input into vector
user_vector = vectorizer.transform([user_input])

# Calculate cosine similarity
similarity_scores = cosine_similarity(user_vector, tfidf_matrix)

# Add scores to dataset
data["Similarity"] = similarity_scores.flatten()

# Sort recommendations
recommendations = data.sort_values(by="Similarity", ascending=False)

# Display results
print("\nTop Recommended Courses:\n")

for index, row in recommendations.head(5).iterrows():
    print(f"{row['Course']} - Similarity Score: {row['Similarity']:.2f}")