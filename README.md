# House Price Prediction — Week 1 Internship Project

A professional machine learning project that predicts house prices based on structural features and qualitative indicators using the **Housing Prices Dataset**. Built with Python, Scikit-Learn, Matplotlib, and Seaborn.

Developed by **Zoya Tahareen** for the Week 1 Internship Assignment.

---

## 🎯 Project Overview
This repository contains a complete end-to-end data science workflow for predicting real estate values. The primary objectives are:
1. **Data Exploration & Cleaning**: Investigate structural features, check for missing values, and encode categorical data.
2. **Feature Engineering**: Build domain-specific indicators to improve model generalization.
3. **Model Development**: Train and compare **Linear Regression** and **Random Forest Regressor** models.
4. **Visual Diagnostics**: Analyze model error, feature correlations, and price distributions.
5. **Executive Reporting**: Programmatically compile a 1-page PDF summary report for stakeholders.

---

## 📦 Directory Structure
```
HousePricePrediction_ZoyaTahareen/
├── charts/                     # Saved high-resolution visualization charts
│   ├── actual_vs_predicted.png # actual vs predicted comparison scatter plot
│   ├── correlation_heatmap.png # triangular correlation matrix heatmap
│   └── price_distribution.png  # house price histogram with KDE curve
├── analysis.ipynb              # Detailed Jupyter Notebook containing all 5 tasks
├── generate_report.py          # Python automation script (models, charts, PDF generator)
├── Housing.csv                 # Raw dataset
├── summary.pdf                 # 1-page executive summary PDF report
└── README.md                   # Repository documentation (this file)
```

---

## 🛠️ Technologies & Libraries
- **Programming Language**: Python 3.12+
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Visualization**: Matplotlib, Seaborn
- **Document Generation**: ReportLab (PDF compilation)
- **Notebook Environment**: Jupyter Notebook

---

## 🚀 Key Highlights & Feature Engineering
To show analytical depth beyond standard models, we engineered the following features:
- **`luxury_score`**: An aggregate score summing qualitative amenities (`airconditioning` + `prefarea` + `basement` + `guestroom` + `hotwaterheating` + normalized `parking`).
- **`area_per_room`**: The total property area divided by the total count of rooms (bedrooms + bathrooms + stories) indicating spatial layout efficiency.
- **`bathrooms_per_bedroom`**: The ratio of bathrooms to bedrooms (a standard real estate premium indicator).

### Feature Importances (Random Forest)
In the ensemble model, our engineered features proved to be highly predictive, ranking as the **2nd and 3rd most influential features**:
1. **`area` (Property size)**: 43.2%
2. **`luxury_score` (Engineered)**: 14.2%
3. **`area_per_room` (Engineered)**: 12.5%
4. **`bathrooms`**: 9.1%

---

## 📊 Model Performance Comparison
Both models were trained on an 80/20 train/test split. The evaluation metrics on the test set are:

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | $R^2$ Score (Variance Explained) |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | \$961,246.92 | \$1,315,091.82 | **65.78%** |
| **Random Forest Regressor** | \$1,013,560.33 | \$1,418,936.46 | **60.17%** |

### Key Insight:
The **Linear Regression model outperformed the Random Forest model**. With a small dataset (545 rows), complex ensemble models like Random Forests are prone to overfitting the training set, whereas simpler linear models generalize better on unseen test data.

---

## 💡 Strategic Recommendations for Real Estate
- **Focus on Luxury Amenities**: The number of bedrooms has a weak direct correlation with price (0.37). In contrast, modern bathrooms (0.52) and air conditioning (0.45) correlate much more strongly.
- **Actionable Advice**: Developers and house flippers should invest in adding air conditioning, modernizing bathrooms, and optimizing room spaciousness (high area-per-room) rather than partitioning properties to squeeze in extra small bedrooms. This yields a much higher return on investment (ROI).
