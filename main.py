import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error

# Sample book data
books_data = {
    'book_id': [1, 2, 3, 4, 5],
    'title': ['The Lord of the Rings', 'Pride and Prejudice', 'To Kill a Mockingbird', '1984', 'The Great Gatsby'],
    'author': ['J.R.R. Tolkien', 'Jane Austen', 'Harper Lee', 'George Orwell', 'F. Scott Fitzgerald'],
    'genre': ['Fantasy', 'Romance', 'Fiction', 'Dystopian', 'Fiction'],
    'description': [
        'A hobbit journeys to destroy a powerful ring.',
        'A story of love and social class in 19th century England.',
        'A young girl learns about justice and prejudice in the South.',
        'A dystopian novel about totalitarianism.',
        'A millionaire pursues a lost love in the Roaring Twenties.'
    ]
}

books_df = pd.DataFrame(books_data)

# Sample user ratings data
ratings_data = {
    'user_id': [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    'book_id': [1, 2, 3, 4, 1, 5, 2, 3, 4, 5],
    'rating': [5, 4, 3, 2, 4, 5, 5, 4, 3, 2]
}

ratings_df = pd.DataFrame(ratings_data)

# 1. Collaborative Filtering
def collaborative_filtering(ratings_df):
    user_book_matrix = ratings_df.pivot_table(index='user_id', columns='book_id', values='rating').fillna(0)
    user_similarity = cosine_similarity(user_book_matrix)
    return user_similarity, user_book_matrix

user_similarity, user_book_matrix = collaborative_filtering(ratings_df)

def predict_rating_cf(user_id, book_id, user_similarity, user_book_matrix):
    similar_users = user_similarity[user_id - 1]
    rated_books_by_others = user_book_matrix[book_id]
    numerator = np.sum(similar_users * rated_books_by_others)
    denominator = np.sum(np.abs(similar_users))
    if denominator == 0:
        return np.mean(user_book_matrix[book_id]) # Return average rating for that book if no similar users
    return numerator / denominator

# 2. Content-Based Filtering
def content_based_filtering(books_df):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(books_df['description'])
    book_similarity = cosine_similarity(tfidf_matrix)
    return book_similarity

book_similarity = content_based_filtering(books_df)

def recommend_books_content_based(book_id, book_similarity, books_df, top_n=3):
    similar_books = list(enumerate(book_similarity[book_id - 1]))
    similar_books = sorted(similar_books, key=lambda x: x[1], reverse=True)[1:top_n+1] # Exclude the book itself
    recommended_books = [books_df['title'][i[0]] for i in similar_books]
    return recommended_books

# 3. Hybrid Approach (Combining Collaborative and Content-Based)
def hybrid_recommendation(user_id, book_id, user_similarity, user_book_matrix, book_similarity, books_df, alpha=0.6):
    cf_prediction = predict_rating_cf(user_id, book_id, user_similarity, user_book_matrix)
    
    # Find similar books using content-based filtering
    similar_books_indices = np.argsort(book_similarity[book_id - 1])[::-1][1:4] # Top 3 similar books
    
    # Average ratings of similar books by the user
    content_based_rating = 0
    count = 0
    for index in similar_books_indices:
        similar_book_id = index + 1
        if similar_book_id in user_book_matrix.columns:
            rating = user_book_matrix.loc[user_id, similar_book_id]
            if rating > 0:
                content_based_rating += rating
                count += 1
    
    if count > 0:
        content_based_rating /= count
    else:
        content_based_rating = np.mean(user_book_matrix.loc[user_id]) if user_id in user_book_matrix.index else 0 # User's average rating
    
    # Combine predictions
    hybrid_prediction = alpha * cf_prediction + (1 - alpha) * content_based_rating
    return hybrid_prediction

# Example usage:
user_id = 1
book_id = 5
predicted_rating = hybrid_recommendation(user_id, book_id, user_similarity, user_book_matrix, book_similarity, books_df)
print(f"Predicted rating for user {user_id} and book {book_id}: {predicted_rating}")

# Evaluate the hybrid model (using a small sample for demonstration)
def evaluate_model(ratings_df, user_similarity, user_book_matrix, book_similarity, books_df):
    X_train, X_test = train_test_split(ratings_df, test_size=0.2, random_state=42)
    
    predictions = []
    actual_ratings = []
    
    for index, row in X_test.iterrows():
        user_id = row['user_id']
        book_id = row['book_id']
        actual_rating = row['rating']
        
        predicted_rating = hybrid_recommendation(user_id, book_id, user_similarity, user_book_matrix, book_similarity, books_df)
        
        predictions.append(predicted_rating)
        actual_ratings.append(actual_rating)
    
    rmse = np.sqrt(mean_squared_error(actual_ratings, predictions))
    return rmse

rmse = evaluate_model(ratings_df, user_similarity, user_book_matrix, book_similarity, books_df)
print(f"RMSE of the hybrid model: {rmse}")