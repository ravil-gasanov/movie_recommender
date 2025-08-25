import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def load_data(path="data/raw/ml-100k/u.data"):
    """Load MovieLens ratings data as a pandas DataFrame."""
    columns = ["user_id", "item_id", "rating", "timestamp"]
    return pd.read_csv(path, sep="\t", names=columns)


def create_user_item_matrix(ratings_df):
    """Create user-item rating matrix."""
    return ratings_df.pivot_table(
        index="user_id",
        columns="item_id",
        values="rating",
        fill_value=0,
    )


def compute_user_similarity(user_item_matrix):
    """Compute cosine similarity between users."""
    return cosine_similarity(user_item_matrix.values)


def get_similar_users(user_id, user_similarity, user_item_matrix, k=50):
    """Find k most similar users to given user."""
    user_idx = user_item_matrix.index.get_loc(user_id)
    similarities = user_similarity[user_idx]

    # Get top k similar users (excluding the user itself)
    similar_indices = np.argsort(similarities)[::-1][1 : k + 1]
    similar_users = []

    for idx in similar_indices:
        similar_user_id = user_item_matrix.index[idx]
        similarity_score = similarities[idx]
        similar_users.append((similar_user_id, similarity_score))

    return similar_users


def predict_rating(user_id, item_id, user_item_matrix, user_similarity, k=50):
    """Predict rating for user-item pair."""
    # Check if user exists
    if user_id not in user_item_matrix.index:
        return 3.0  # Default rating

    # Check if item exists
    if item_id not in user_item_matrix.columns:
        return 3.0  # Default rating

    # If already rated, return actual rating
    if user_item_matrix.loc[user_id, item_id] > 0:
        return user_item_matrix.loc[user_id, item_id]

    # Get similar users
    similar_users = get_similar_users(user_id, user_similarity, user_item_matrix, k)

    # Calculate weighted average
    weighted_sum = 0
    similarity_sum = 0

    for similar_user_id, similarity in similar_users:
        if similarity > 0:
            rating = user_item_matrix.loc[similar_user_id, item_id]
            if rating > 0:  # Similar user rated this item
                weighted_sum += similarity * rating
                similarity_sum += similarity

    if similarity_sum == 0:
        return 3.0  # Default rating

    predicted = weighted_sum / similarity_sum
    return max(1, min(5, predicted))  # Clamp between 1 and 5


def recommend_movies(user_id, user_item_matrix, user_similarity, n_recommendations=10, k=50):
    """Recommend top n movies for a user."""
    if user_id not in user_item_matrix.index:
        return []

    # Find unrated items
    user_ratings = user_item_matrix.loc[user_id]
    unrated_items = user_ratings[user_ratings == 0].index

    # Predict ratings for unrated items
    predictions = []
    for item_id in unrated_items:
        pred_rating = predict_rating(user_id, item_id, user_item_matrix, user_similarity, k)
        predictions.append((item_id, pred_rating))

    # Sort by predicted rating and return top n
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:n_recommendations]


# Example usage
def main():
    # Load data
    ratings_df = load_data()
    print(f"Loaded {len(ratings_df)} ratings")
    print(f"Users: {ratings_df['user_id'].nunique()}, Items: {ratings_df['item_id'].nunique()}")

    # Create user-item matrix
    user_item_matrix = create_user_item_matrix(ratings_df)
    print(f"Matrix shape: {user_item_matrix.shape}")

    # Compute similarity
    user_similarity = compute_user_similarity(user_item_matrix)
    print(f"Similarity matrix shape: {user_similarity.shape}")

    # Get recommendations for user 1
    user_id = 1
    recommendations = recommend_movies(
        user_id, user_item_matrix, user_similarity, n_recommendations=10
    )

    print(f"\nTop 10 recommendations for User {user_id}:")
    for i, (item_id, pred_rating) in enumerate(recommendations, 1):
        print(f"{i:2d}. Item {item_id}: {pred_rating:.2f}")

    # Show what user 1 has already rated highly
    print(f"\nUser {user_id}'s highest rated items:")
    user_ratings = user_item_matrix.loc[user_id]
    high_rated = user_ratings[user_ratings >= 4].sort_values(ascending=False)
    for item_id, rating in high_rated.head(10).items():
        print(f"Item {item_id}: {rating}")


if __name__ == "__main__":
    main()
