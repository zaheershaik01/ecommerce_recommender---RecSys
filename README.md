# E-commerce Product Recommender

A beginner-friendly Python project that recommends products using a customer's past activity. It compares two recommendation methods and combines them into a hybrid model.

## What the project does

- Creates a sample e-commerce dataset with customers, products, and activity such as views, wishlists, cart additions, and purchases.
- Recommends products a customer has not interacted with before.
- Compares three approaches: item-based recommendations, SVD recommendations, and a hybrid of both.
- Prints simple evaluation scores so you can compare the approaches.

The sample data is synthetic, so it does not contain real customer information.

## Requirements

- Python 3
- pip, Python's package installer

## Get started

Download or clone this repository from GitHub, then open a terminal in the project folder.

### 1. Create and activate a virtual environment

A virtual environment keeps this project's Python packages separate from other projects.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS or Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the required packages

```bash
python -m pip install -r requirements.txt
```

### 3. Generate the sample data (optional)

The repository includes sample CSV files in the `data` folder. Run this command if you want to recreate them:

```bash
python generate_data.py
```

### 4. Run the recommender

```bash
python ecommerce_recommender.py
```

The program first displays evaluation scores, then asks for a customer ID. Enter an ID such as `C001` or press Enter to use the default customer. It prints up to five product recommendations.

## Sample data

The project includes:

- `customers.csv` - 180 generated customers, with a region and signup date.
- `products.csv` - 48 products across six categories.
- `interactions.csv` - 2,488 generated customer actions, each with a customer, product, action type, and timestamp.

The recommender uses the product and interaction data. Each action is assigned a weight: view = 1, wishlist = 3, add to cart = 4, and purchase = 5. These example values let stronger actions have more influence on the ranking.

## How recommendations work

1. **Item-based collaborative filtering** finds products that tend to be used by the same customers. For example, if customers often interact with both a keyboard and a monitor, those products may be considered similar.
2. **SVD** looks for broader patterns in customer activity, such as groups of products that tend to interest similar customers.
3. **Hybrid recommendations** combine both methods. The hybrid score uses 60% item-based results and 40% SVD results.
4. Products the selected customer has already interacted with are excluded from the recommendations.

The score is used to order suggestions. It is not a probability that a customer will buy a product.

## Understanding the evaluation

To estimate how well the methods work, the program keeps each customer's two latest interactions aside. It builds recommendations from earlier activity and checks whether the held-aside products appear in the results.

- **Precision@5**: how many of the five suggestions match the held-aside products.
- **Recall@5**: how many of the held-aside products appear among the five suggestions.
- **HitRate@5**: how often a customer gets at least one matching suggestion in the first five.

These scores are a basic check using generated data. Real-world results can be different.

## Project files

```text
.
|-- data/
|   |-- customers.csv
|   |-- interactions.csv
|   `-- products.csv
|-- ecommerce_recommender.py  # Recommendation methods and evaluation
|-- generate_data.py          # Creates the sample CSV data
|-- requirements.txt          # Python packages needed by the project
`-- README.md                 # Project guide
```

## Main packages

- **Pandas** and **NumPy** handle the tables and numeric data.
- **SciPy** stores customer-product activity efficiently.
- **Scikit-learn** provides similarity calculations and SVD.
