# Checking a model across groups

**Question:** Does a model that never sees the group still treat groups differently?

## Result

![result](figure.png)

| model | group | selected | true_positive_rate | false_positive_rate |
|---|---|---|---|---|
| skill only | 0 | 0.3256 | 0.5985 | 0.0557 |
| skill only | 1 | 0.3394 | 0.8016 | 0.1718 |
| skill + postcode | 0 | 0.4114 | 0.7073 | 0.1187 |
| skill + postcode | 1 | 0.278 | 0.7166 | 0.1189 |

Without the postcode proxy the groups have similar selection rates (0.33, 0.34). Adding it moves them to 0.41 and 0.28.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Synthetic data where the proxy is built in. Fairness cannot be reduced to one number.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
