import numpy as np
import joblib
from flask import Flask, request, jsonify

# สร้าง Flask application
app = Flask(__name__)

# โหลดโมเดลและ scaler ที่บันทึกไว้
try:
    model = joblib.load('svc_iris_model.pkl')
    scaler = joblib.load('scaler.pkl')
    iris_target_names = ['setosa', 'versicolor', 'virginica']
except FileNotFoundError:
    print("Error: ไม่พบไฟล์โมเดลหรือ scaler")
    model = None
    scaler = None

# POST /predict
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    try:
        features = np.array(data['features'])
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # ทำการ scale ข้อมูลก่อนทำนาย
        features_scaled = scaler.transform(features)

        prediction_index = model.predict(features_scaled)
        predicted_class_name = iris_target_names[prediction_index[0]]

        result = {
            'input_features': data['features'],
            'predicted_class': predicted_class_name
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def index():
    return "<h1>Iris Prediction API</h1><p>Use the /predict endpoint with a POST request.</p>"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
