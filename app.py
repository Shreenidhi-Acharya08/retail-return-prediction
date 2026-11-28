from flask import Flask, render_template, request
import joblib, pandas as pd

app = Flask(__name__)
model = joblib.load('model.joblib')

CATEGORIES = ['Mobile Phones', 'Laptops', 'Televisions', 'Home Appliances',
              'Audio', 'Wearables', 'Accessories']
CHANNELS = ['Online', 'In-Store']

@app.route('/')
def home():
    return render_template('index.html', categories=CATEGORIES, channels=CHANNELS, result=None)

@app.route('/predict', methods=['POST'])
def predict():
    data = pd.DataFrame([{
        'quantity': int(request.form['quantity']),
        'unit_price': float(request.form['unit_price']),
        'discount_percent': float(request.form['discount_percent']),
        'category': request.form['category'],
        'channel': request.form['channel'],
    }])
    prob = model.predict_proba(data)[0][1]
    label = 'Likely to be returned' if model.predict(data)[0] == 1 else 'Unlikely to be returned'
    return render_template('index.html', categories=CATEGORIES, channels=CHANNELS,
                           result=label, prob=round(prob * 100, 1))

if __name__ == '__main__':
    app.run(debug=True)
