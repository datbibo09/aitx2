import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Perceptron

# ---------------------------
# 1. Dữ liệu
# ---------------------------
X = np.array([
    [13, 12, 9],
    [11, 13, 8],
    [8,  8,  8],
    [9,  9,  9],
    [7,  6,  8],
    [6,  7,  9],
    [7,  6,  4],
    [6,  7,  5],
    [2,  1,  2],
    [3,  2,  3]
])

y = np.array(["A","A","B","B","C","C","D","D","E","E"])

# ---------------------------
# 2. Chuẩn hóa nhãn
# ---------------------------
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# ---------------------------
# 3. Huấn luyện Perceptron
# ---------------------------
model = Perceptron(max_iter=1000, eta0=0.1)
model.fit(X, y_encoded)

# ---------------------------
# 4. Dự đoán mẫu (3,3,5)
# ---------------------------
X_test = np.array([[3, 3, 5]])
y_pred = model.predict(X_test)

print("Dự đoán loại:", encoder.inverse_transform(y_pred)[0])
