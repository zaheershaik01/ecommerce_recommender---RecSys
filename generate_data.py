"""Create a small, repeatable synthetic e-commerce dataset."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
RANDOM_SEED = 42
CUSTOMER_COUNT = 180
INTERACTION_COUNT = 2488

PRODUCTS = [
    ("Electronics", "Wireless Headphones", 79.99, "Noise reducing headphones for music calls and travel."),
    ("Electronics", "Bluetooth Speaker", 49.99, "Portable speaker with clear sound for home and outdoor listening."),
    ("Electronics", "Mechanical Keyboard", 89.99, "Responsive keyboard for coding gaming and office work."),
    ("Electronics", "4K Monitor", 279.99, "High resolution display for work design and entertainment."),
    ("Electronics", "USB-C Hub", 34.99, "Multiport adapter for connecting laptops to displays and accessories."),
    ("Electronics", "Smart Watch", 129.99, "Wearable device for notifications fitness activity and health tracking."),
    ("Electronics", "HD Webcam", 59.99, "Web camera for video calls online classes and streaming."),
    ("Electronics", "Power Bank", 29.99, "Portable battery charger for phones and other mobile devices."),
    ("Books", "Data Science Handbook", 39.99, "Practical introduction to data analysis statistics and machine learning."),
    ("Books", "Python Programming Guide", 29.99, "Beginner friendly guide to Python programming and writing useful scripts."),
    ("Books", "Deep Learning Foundations", 44.99, "Explains neural networks deep learning models and artificial intelligence."),
    ("Books", "Atomic Habits", 18.99, "Self improvement ideas for building small habits and lasting routines."),
    ("Books", "Clean Code", 34.99, "Software engineering advice for readable maintainable programming."),
    ("Books", "Machine Learning Basics", 32.99, "An accessible introduction to machine learning algorithms and data."),
    ("Books", "The Pragmatic Programmer", 39.99, "Practical software development techniques for professional programmers."),
    ("Books", "Design of Everyday Things", 24.99, "Design principles for making everyday products clear and easy to use."),
    ("Home & Kitchen", "French Press Coffee Maker", 24.99, "Glass coffee press for making fresh rich coffee at home."),
    ("Home & Kitchen", "Air Fryer", 99.99, "Kitchen appliance for cooking crispy meals with less oil."),
    ("Home & Kitchen", "Stainless Steel Bottle", 19.99, "Reusable insulated bottle for keeping drinks cold or warm."),
    ("Home & Kitchen", "Adjustable Desk Lamp", 34.99, "Dimmable task light for reading studying and working at a desk."),
    ("Home & Kitchen", "Chef Knife Set", 54.99, "Sharp kitchen knives for chopping slicing and preparing food."),
    ("Home & Kitchen", "Cotton Bedsheet Set", 49.99, "Soft cotton bedding set for a comfortable bedroom."),
    ("Home & Kitchen", "Ceramic Cookware", 79.99, "Nonstick pots and pans for everyday cooking and easy cleaning."),
    ("Home & Kitchen", "Storage Organizer", 22.99, "Stackable home organizer for keeping rooms and shelves tidy."),
    ("Sports & Outdoors", "Yoga Mat", 26.99, "Non slip exercise mat for yoga stretching and home workouts."),
    ("Sports & Outdoors", "Running Shoes", 84.99, "Lightweight running shoes with cushioning for daily training."),
    ("Sports & Outdoors", "Adjustable Dumbbells", 149.99, "Strength training weights for a compact home gym."),
    ("Sports & Outdoors", "Fitness Tracker", 69.99, "Activity band for tracking steps workouts sleep and heart rate."),
    ("Sports & Outdoors", "Hiking Backpack", 74.99, "Outdoor backpack with storage for hiking camping and travel."),
    ("Sports & Outdoors", "Resistance Bands", 16.99, "Portable strength exercise bands for stretching and fitness."),
    ("Sports & Outdoors", "Camping Tent", 119.99, "Weather resistant tent for camping and outdoor adventures."),
    ("Sports & Outdoors", "Cycling Helmet", 54.99, "Protective helmet for road cycling commuting and bike rides."),
    ("Beauty & Personal Care", "Sunscreen SPF 50", 17.99, "Daily sun protection lotion for outdoor activities and skin care."),
    ("Beauty & Personal Care", "Daily Moisturizer", 21.99, "Hydrating face cream for a simple everyday skin care routine."),
    ("Beauty & Personal Care", "Gentle Face Cleanser", 14.99, "Mild cleanser for washing the face and removing daily impurities."),
    ("Beauty & Personal Care", "Hair Dryer", 39.99, "Compact hair dryer with adjustable heat for home grooming."),
    ("Beauty & Personal Care", "Electric Toothbrush", 44.99, "Rechargeable toothbrush for an easy daily oral care routine."),
    ("Beauty & Personal Care", "Body Lotion", 12.99, "Moisturizing body lotion for soft skin and daily personal care."),
    ("Beauty & Personal Care", "Vitamin C Serum", 24.99, "Face serum for a brightening skin care routine."),
    ("Beauty & Personal Care", "Beard Trimmer", 32.99, "Adjustable grooming trimmer for beard shaping and personal care."),
    ("Fashion", "Cotton T-shirt", 19.99, "Comfortable everyday cotton shirt for casual outfits."),
    ("Fashion", "Denim Jeans", 54.99, "Classic denim trousers for everyday casual wear."),
    ("Fashion", "Running Jacket", 64.99, "Lightweight jacket for running workouts and outdoor exercise."),
    ("Fashion", "Casual Sneakers", 59.99, "Comfortable shoes for walking travel and daily outfits."),
    ("Fashion", "Classic Backpack", 42.99, "Everyday bag for carrying a laptop books and personal items."),
    ("Fashion", "Polarized Sunglasses", 29.99, "UV protective sunglasses for driving travel and outdoor style."),
    ("Fashion", "Winter Hoodie", 38.99, "Warm hooded sweatshirt for relaxed everyday clothing."),
    ("Fashion", "Canvas Tote", 14.99, "Reusable shoulder bag for shopping books and daily errands."),
]


def build_products():
    """Add stable product IDs and return the product catalogue table."""
    rows = []
    for number, (category, name, price, description) in enumerate(PRODUCTS, start=1):
        rows.append(
            {
                "product_id": f"P{number:03d}",
                "product_name": name,
                "category": category,
                "price": price,
                "description": description,
            }
        )
    return pd.DataFrame(rows)


def generate_data():
    """Create customers and exactly 2,488 view/wishlist/cart/purchase events."""
    rng = np.random.default_rng(RANDOM_SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    products = build_products()
    categories = products["category"].unique().tolist()
    customer_ids = [f"C{number:03d}" for number in range(1, CUSTOMER_COUNT + 1)]

    regions = ["North", "South", "East", "West", "Central"]
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "region": rng.choice(regions, size=CUSTOMER_COUNT),
            "signup_date": [
                (datetime(2024, 1, 1) + timedelta(days=int(day))).date().isoformat()
                for day in rng.integers(0, 365, size=CUSTOMER_COUNT)
            ],
        }
    )

    events_per_customer = np.full(CUSTOMER_COUNT, INTERACTION_COUNT // CUSTOMER_COUNT)
    extra_events = INTERACTION_COUNT - int(events_per_customer.sum())
    events_per_customer[rng.permutation(CUSTOMER_COUNT)[:extra_events]] += 1

    all_categories = products["category"].to_numpy()
    event_types = ["view", "wishlist", "add_to_cart", "purchase"]
    event_probabilities = [0.48, 0.18, 0.16, 0.18]
    base_time = datetime(2025, 1, 1)
    interaction_rows = []
    event_number = 1

    for customer_index, customer_id in enumerate(customer_ids):
        favorite_categories = set(rng.choice(categories, size=2, replace=False))
        product_weights = np.array(
            [3.5 if category in favorite_categories else 0.65 for category in all_categories],
            dtype=float,
        )
        product_probabilities = product_weights / product_weights.sum()

        chosen_products = rng.choice(
            len(products),
            size=int(events_per_customer[customer_index]),
            replace=False,
            p=product_probabilities,
        )

        for product_index in chosen_products:
            event_type = str(rng.choice(event_types, p=event_probabilities))
            minutes_after_start = int(rng.integers(0, 90 * 24 * 60))
            event_time = base_time + timedelta(minutes=minutes_after_start)
            interaction_rows.append(
                {
                    "event_id": f"E{event_number:05d}",
                    "customer_id": customer_id,
                    "product_id": products.iloc[product_index]["product_id"],
                    "event_type": event_type,
                    "event_timestamp": event_time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            event_number += 1

    interactions = pd.DataFrame(interaction_rows).sort_values("event_timestamp")

    customers.to_csv(DATA_DIR / "customers.csv", index=False)
    products.to_csv(DATA_DIR / "products.csv", index=False)
    interactions.to_csv(DATA_DIR / "interactions.csv", index=False)

    print(f"Created {len(customers)} synthetic customers.")
    print(f"Created {len(products)} products across {len(categories)} categories.")
    print(f"Created {len(interactions)} interaction events in {DATA_DIR}.")


if __name__ == "__main__":
    generate_data()
