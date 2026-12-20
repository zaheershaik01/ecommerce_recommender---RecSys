"""E-commerce product recommendations using collaborative filtering."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"

ACTION_WEIGHTS = {
    "view": 1.0,
    "wishlist": 3.0,
    "add_to_cart": 4.0,
    "purchase": 5.0,
}

ITEM_CF_WEIGHT = 0.60
SVD_WEIGHT = 0.40


class EcommerceRecommender:
    """Build item-based, SVD, and hybrid recommenders from interactions."""

    def __init__(self, products, interactions, n_factors=12):
        self.products = products.reset_index(drop=True).copy()
        self.interactions = interactions.copy()

        self.customer_ids = sorted(self.interactions["customer_id"].unique())
        self.product_ids = self.products["product_id"].astype(str).tolist()
        self.customer_to_index = {
            customer_id: index for index, customer_id in enumerate(self.customer_ids)
        }
        self.product_to_index = {
            product_id: index for index, product_id in enumerate(self.product_ids)
        }

        event_weights = self.interactions["event_type"].map(ACTION_WEIGHTS)
        if event_weights.isna().any():
            unknown_actions = sorted(
                self.interactions.loc[event_weights.isna(), "event_type"].unique()
            )
            raise ValueError(f"Unknown event types: {unknown_actions}")

        user_rows = self.interactions["customer_id"].map(self.customer_to_index).to_numpy()
        item_columns = self.interactions["product_id"].map(self.product_to_index).to_numpy()

        self.interaction_matrix = csr_matrix(
            (
                event_weights.to_numpy(dtype=float),
                (user_rows, item_columns),
            ),
            shape=(len(self.customer_ids), len(self.product_ids)),
        )

        self.item_similarity = cosine_similarity(self.interaction_matrix.T)

        factor_count = min(n_factors, min(self.interaction_matrix.shape) - 1)
        if factor_count < 1:
            raise ValueError("The data needs at least two customers and two products.")
        self.svd = TruncatedSVD(n_components=factor_count, random_state=42)
        self.user_factors = self.svd.fit_transform(self.interaction_matrix)
        self.item_factors = self.svd.components_.T

    @staticmethod
    def _scale_scores(scores):
        """Scale one score list to 0-1 so different models can be blended."""
        lowest = float(np.min(scores))
        highest = float(np.max(scores))
        if highest == lowest:
            return np.zeros_like(scores, dtype=float)
        return (scores - lowest) / (highest - lowest)

    def recommend(self, customer_id, top_n=5, method="hybrid"):
        """Return top products the customer has not interacted with yet."""
        if customer_id not in self.customer_to_index:
            raise ValueError(f"Unknown customer ID: {customer_id}")

        if method not in {"item_cf", "svd", "hybrid"}:
            raise ValueError("method must be 'item_cf', 'svd', or 'hybrid'.")

        user_index = self.customer_to_index[customer_id]
        user_row = self.interaction_matrix[user_index].toarray().ravel()

        candidate_indices = np.flatnonzero(user_row == 0)
        if len(candidate_indices) == 0 or top_n <= 0:
            return pd.DataFrame(columns=["product_id", "product_name", "category", "price", "score"])

        item_cf_scores = user_row @ self.item_similarity

        svd_scores = self.user_factors[user_index] @ self.item_factors.T

        item_cf_scaled = self._scale_scores(item_cf_scores[candidate_indices])
        svd_scaled = self._scale_scores(svd_scores[candidate_indices])

        if method == "item_cf":
            final_scores = item_cf_scaled
        elif method == "svd":
            final_scores = svd_scaled
        else:
            final_scores = ITEM_CF_WEIGHT * item_cf_scaled + SVD_WEIGHT * svd_scaled

        best_positions = np.argsort(-final_scores, kind="stable")[:top_n]
        best_indices = candidate_indices[best_positions]

        recommendations = self.products.iloc[best_indices][
            ["product_id", "product_name", "category", "price"]
        ].copy()
        recommendations["score"] = final_scores[best_positions]
        return recommendations.reset_index(drop=True)


def split_latest_items(interactions, items_per_customer=2):
    """Hold out each customer's latest products for a simple offline evaluation."""
    training_parts = []
    testing_parts = []

    for _, customer_events in interactions.groupby("customer_id"):
        customer_events = customer_events.sort_values("event_timestamp")

        test_count = min(items_per_customer, max(len(customer_events) - 1, 0))
        if test_count == 0:
            training_parts.append(customer_events)
            continue

        training_parts.append(customer_events.iloc[:-test_count])
        testing_parts.append(customer_events.iloc[-test_count:])

    training = pd.concat(training_parts, ignore_index=True)
    testing = pd.concat(testing_parts, ignore_index=True)
    return training, testing


def evaluate_at_k(products, interactions, k=5):
    """Calculate Precision@K, Recall@K, and HitRate@K for three recommenders."""
    training, testing = split_latest_items(interactions)
    model = EcommerceRecommender(products, training)
    actual_by_customer = testing.groupby("customer_id")["product_id"].apply(set)

    results = {}
    for method in ("item_cf", "svd", "hybrid"):
        precisions = []
        recalls = []
        hit_rates = []

        for customer_id, actual_products in actual_by_customer.items():
            suggestions = model.recommend(customer_id, top_n=k, method=method)
            recommended_products = set(suggestions["product_id"])
            hits = len(actual_products & recommended_products)

            precisions.append(hits / k)
            recalls.append(hits / len(actual_products))
            hit_rates.append(1.0 if hits > 0 else 0.0)

        results[method] = {
            f"Precision@{k}": float(np.mean(precisions)),
            f"Recall@{k}": float(np.mean(recalls)),
            f"HitRate@{k}": float(np.mean(hit_rates)),
        }

    return results


def main():
    """Load the sample data, compare models, and recommend for one customer."""
    products_file = DATA_DIR / "products.csv"
    interactions_file = DATA_DIR / "interactions.csv"

    if not products_file.exists() or not interactions_file.exists():
        print("Sample data is missing. Create it first with: python generate_data.py")
        return

    products = pd.read_csv(products_file)
    interactions = pd.read_csv(interactions_file)

    print("E-commerce Product Recommendation System")
    print("----------------------------------------")
    print(
        f"Loaded {interactions['customer_id'].nunique()} customers, "
        f"{len(products)} products, and {len(interactions)} interaction events."
    )

    print("\nOffline evaluation (latest 2 interactions held out per customer):")
    metrics = evaluate_at_k(products, interactions, k=5)
    print(f"{'Model':<12}{'Precision@5':>14}{'Recall@5':>12}{'HitRate@5':>12}")
    for method, values in metrics.items():
        print(
            f"{method:<12}"
            f"{values['Precision@5']:>14.3f}"
            f"{values['Recall@5']:>12.3f}"
            f"{values['HitRate@5']:>12.3f}"
        )

    model = EcommerceRecommender(products, interactions)
    default_customer = sorted(interactions["customer_id"].unique())[0]
    answer = input(f"\nEnter a customer ID (press Enter for {default_customer}): ").strip()
    customer_id = answer or default_customer

    try:
        suggestions = model.recommend(customer_id, top_n=5, method="hybrid")
    except ValueError as error:
        print(error)
        print("Try a customer ID such as C001 or C180.")
        return

    print(f"\nHybrid recommendations for {customer_id} (60% Item-CF + 40% SVD):")
    if suggestions.empty:
        print("No unseen products are available for this customer.")
        return

    for _, product in suggestions.iterrows():
        print(
            f"- {product['product_name']} ({product['category']}) — "
            f"${product['price']:.2f}, score {product['score']:.3f}"
        )


if __name__ == "__main__":
    main()
