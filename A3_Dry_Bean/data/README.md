# Dataset: Dry Bean Dataset (UCI ID 602)

- **Source**: UCI Machine Learning Repository (ID: 602)
- **URL**: [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Citation**: Koklu, M., & Ozkan, I.A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.

## Programmatic Access
```python
from ucimlrepo import fetch_ucirepo
dry_bean = fetch_ucirepo(id=602)
X, y = dry_bean.data.features, dry_bean.data.targets
```
