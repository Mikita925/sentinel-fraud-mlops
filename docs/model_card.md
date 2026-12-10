# Model card · `account_opening_fraud`

*Sentinel · developed by Isabel Makishi and Beatriz Landeo for the course Analytics as a Service (AaaS),
Data Science Diploma, Pacífico Business School (Lima, 2026).*

| Field | Value |
|---|---|
| Intended use | Prioritise the review of digital bank account opening applications (approve / review / block). Decision support: it does not replace the fraud analyst. |
| Users | Digital onboarding and fraud prevention teams |
| Out of scope | Credit decisions, other products, customers who do not go through digital onboarding |
| Data | Bank Account Fraud Dataset Suite (NeurIPS 2022), Base variant. Synthetic, generated from a real bank's data |
| Training (v2) | Months 0-4 (675,666 applications, 1.00% fraud). Thresholds set on month 5 (119,323, 1.18%) |
| Test | Months 6-7 (205,011, 1.40%), never seen in training |
| Champion | LightGBM (400 trees, learning rate 0.05) inside a scikit-learn `Pipeline` |
| Challengers | Logistic regression (class-balanced) and HistGradientBoosting |
| Main metric | % of frauds caught with 5% of legitimate applicants flagged: 53.2% validation, 58.1% test |
| Other metrics | AUC 0.890 · precision 11.9% (about 1 in 8 alerts is fraud) · 68 alerts per 1,000 applications |
| Fairness | FPR age 50+ 14.2% vs. under 50 4.5% (ratio 3.13). Fraud is also more frequent in the 50+ group (2.3% vs. 0.8%) |
| Monitoring | PSI per feature (alert > 0.25) and monthly recall/FPR. Retrain if the observed FPR moves more than 1.5 points away from 5% or if detection falls |
| Risks | Strong drift in velocity features; age bias; synthetic data (validate with the bank's own data before real use) |
| Registry | MLflow / Azure ML model registry, with `schema.json`, `model_card.json` and `reference.csv` stored next to the model |
