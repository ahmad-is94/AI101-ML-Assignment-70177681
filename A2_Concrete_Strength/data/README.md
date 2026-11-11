# Dataset: Concrete Compressive Strength (UCI ID 165)

## Description
This dataset contains 1,030 instances measuring the compressive strength of high-performance concrete formulated from various ingredients (cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate) and cured across ages ranging from 1 to 365 days.

- **Source**: UCI Machine Learning Repository (Dataset ID: 165)
- **URL**: [https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
- **Citation**: Yeh, I-Cheng. (2007). Concrete Compressive Strength. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67.

## Download Instructions

### Programmatic Access (Recommended)
You can directly load the dataset via `ucimlrepo` in Python:
```python
from ucimlrepo import fetch_ucirepo

# Fetch dataset
concrete_data = fetch_ucirepo(id=165)

# Extract features and target
X = concrete_data.data.features
y = concrete_data.data.targets
```

### Manual CSV Download
1. Visit the [UCI Concrete Compressive Strength page](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
2. Download `Concrete_Data.xls` or the CSV version.
3. Save the file into this `data/` directory as `Concrete_Data.csv`.
