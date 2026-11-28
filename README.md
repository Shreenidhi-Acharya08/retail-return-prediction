\# Retail Product Return Prediction



!\[App screenshot](screenshot.png)



Predicts whether an electronics retail order will be returned, using order, product and channel details. Includes a Flask web app for single-order predictions.



\## Dataset

Electronics retail star schema: `fact\_sales` (15,000 transactions, about 2% returns), `dim\_product` (190 products) and `dim\_order` (order channel). Data files are not included in this repo. Place `fact\_sales.csv`, `dim\_product.csv` and `dim\_order.csv` next to the notebook to run it.



\## What it does

\- Joins fact and dimension tables and excludes post-return columns to prevent data leakage

\- Preprocesses with Scikit-learn pipelines (imputation, scaling, one-hot encoding), stratified 80:20 split

\- Compares Logistic Regression, Decision Tree, KNN, SVM, Random Forest and Gradient Boosting using precision, recall, F1 and ROC-AUC

\- Saves the best model (Decision Tree) with joblib and serves it through a Flask app



\## Results

All six models scored near chance level (ROC-AUC 0.48 to 0.52). Accuracy is misleading here: KNN and Gradient Boosting reach about 98% only by predicting "not returned" for every order. The available features carry little return signal.



\## Run

1\. `pip install flask scikit-learn pandas joblib seaborn matplotlib`

2\. Run all cells in `retail\_return\_prediction.ipynb` (creates `model.joblib`, `app.py` and `templates/index.html`)

3\. `python app.py` and open http://127.0.0.1:5000

