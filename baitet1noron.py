import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

# Dữ liệu đã cho (Cân nặng, Độ chín, Lớp)
X = np.array([[1, 1],
              [8, 3],
              [2, 7],
              [8, 8],
              [9, 9]])

y = np.array([0, 0, 1, 1, 1])  # Lớp (0: Xanh, 1: Chín)

# Khởi tạo mô hình Perceptron (1 lớp)
model = MLPClassifier(hidden_layer_sizes=(1,), max_iter=1000, random_state=42)

# Huấn luyện mô hình
model.fit(X, y)

# Dự đoán cho dòng 6 (Cân nặng=6, Độ chín=9)
new_data = np.array([[6, 9]])
predicted_class = model.predict(new_data)

# In ra kết quả
print(f"Lớp dự đoán cho dòng 6: {predicted_class[0]} (0: Xanh, 1: Chín)")
