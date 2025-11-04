import pandas as pd
from prettytable import PrettyTable
import os

# ------------------------------
# 1. File Paths & Parameters
# ------------------------------
FILE_PATH = r"C:\Food Dataset.csv\Food Dataset.csv"
OUTPUT_FILE = "food_table.txt"
MAX_NAME_LEN = 40
NROWS_TO_LOAD = 1000

# Columns to retain
COLUMNS_TO_KEEP = [
    'code','product_name','energy-kcal_100g','proteins_100g','fat_100g','carbohydrates-total_100g',
    'fiber_100g','sugars_100g','sodium_100g','vitamin-a_100g','vitamin-c_100g',
    'vitamin-e_100g','vitamin-b1_100g','vitamin-b2_100g','vitamin-b6_100g','vitamin-b12_100g',
    'calcium_100g','iron_100g','magnesium_100g','zinc_100g'
]

# ------------------------------
# 2. Load & Preprocess Data
# ------------------------------
df = pd.read_csv(
    FILE_PATH,
    sep='\t',
    nrows=NROWS_TO_LOAD,
    on_bad_lines='skip',
    encoding='utf-8'
)

# Clean and normalize
df_filtered = df[COLUMNS_TO_KEEP].fillna(0).round(2)

# ------------------------------
# 3. Rule-Based Classification Logic
# ------------------------------
def classify_bulking(row):
    """
    Classify foods based on a multi-factor nutrient rule system.
    Focuses on bulking suitability and nutritional quality.
    """

    # --- Macronutrient thresholds (per 100g) ---
    min_protein = 20      # High protein
    min_energy = 300      # High calorie density
    max_sugars = 12       # Avoid high sugar
    max_sodium = 500      # Limit salt
    max_fat = 20          # Control excessive fat
    min_fiber = 2         # Prefer foods with fiber

    # --- Micronutrient thresholds (arbitrary for general healthiness) ---
    min_vitamins = {
        'vitamin-a_100g': 0.05,  # mg
        'vitamin-c_100g': 5.0,
        'vitamin-e_100g': 0.2,
        'vitamin-b1_100g': 0.05,
        'vitamin-b2_100g': 0.05,
        'vitamin-b6_100g': 0.05,
        'vitamin-b12_100g': 0.001,
    }

    min_minerals = {
        'calcium_100g': 20,
        'iron_100g': 0.3,
        'magnesium_100g': 10,
        'zinc_100g': 0.3,
    }

    # --- Stage 1: Macronutrient suitability ---
    high_protein = row['proteins_100g'] >= min_protein
    high_energy = row['energy-kcal_100g'] >= min_energy
    balanced_macros = (
        high_protein
        and (row['fat_100g'] <= max_fat)
        and (row['sugars_100g'] <= max_sugars)
        and (row['sodium_100g'] <= max_sodium)
        and (row['fiber_100g'] >= min_fiber)
    )

    # --- Stage 2: Micronutrient adequacy ---
    vitamin_score = sum(row[v] >= thresh for v, thresh in min_vitamins.items())
    mineral_score = sum(row[m] >= thresh for m, thresh in min_minerals.items())

    # Calculate total "nutrient richness" score
    micronutrient_score = vitamin_score + mineral_score  # Max possible = 11
    nutrient_density = micronutrient_score / 11  # Normalized 0–1 scale

    # --- Stage 3: Final rule-based decision ---
    if high_protein and high_energy and balanced_macros:
        if nutrient_density > 0.6:
            return "Highly Suitable"
        elif nutrient_density > 0.3:
            return "Moderately Suitable"
        else:
            return "Low Micronutrient Value"
    elif high_protein or high_energy:
        return "Partially Suitable"
    else:
        return "Unsuitable"

# Apply rules
df_filtered['bulking_class'] = df_filtered.apply(classify_bulking, axis=1)

# ------------------------------
# 4. Display Summary
# ------------------------------
print("\n=== Bulking Classification Summary ===")
print(df_filtered['bulking_class'].value_counts())

print("\n=== Sample Output ===")
print(df_filtered[['product_name','proteins_100g','energy-kcal_100g',
                   'fat_100g','sugars_100g','sodium_100g','bulking_class']].head(10))

# ------------------------------
# 5. Optional: Export to PrettyTable for Report
# ------------------------------
table = PrettyTable()
table.field_names = df_filtered.columns.tolist()

for _, row in df_filtered.iterrows():
    row_list = row.tolist()
    row_list[1] = str(row_list[1])[:MAX_NAME_LEN]  # Truncate product name
    table.add_row(row_list)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(str(table))

print(f"\nFull classification table exported to: {OUTPUT_FILE}")