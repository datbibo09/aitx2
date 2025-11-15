import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# ====== Dữ liệu ======
X = np.array([
    [10,1],[5,2],[6,1.8],[7,1],[8,2],[9,0.5],[4,3],[5,2.5],[8,1],[4,2.5],
    [8,0.1],[7,0.15],[4,1],[5,0.8],[7,0.3],[4,1],[5,0.5],[6,0.3],[7,0.2],[8,0.15]
])

y = np.array([1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0,0,0])

# ====== Huấn luyện mô hình ======
model = LogisticRegression()
model.fit(X, y)

# ====== Tham số của mô hình ======
w1, w2 = model.coef_[0]
b = model.intercept_[0]
print("Phương trình biên giới quyết định:")
print(f"{w1:.4f} * Lương + {w2:.4f} * TG + {b:.4f} = 0")

# ====== Vẽ đường phân chia ======
x1_vals = np.linspace(3, 11, 100)
x2_vals = -(w1 * x1_vals + b) / w2

plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr')
plt.plot(x1_vals, x2_vals, 'k', label="Decision Boundary")
plt.xlabel("Lương")
plt.ylabel("Thời gian làm việc")
plt.legend()
plt.title("Logistic Regression Decision Boundary")
plt.show()

# ====== Dự đoán điểm (9, 2.5) ======
x_new = np.array([[9, 2.5]])
p = model.predict_proba(x_new)[0][1]
print("X = (9, 2.5) → Xác suất cho vay:", p)

print("Nhãn với ngưỡng 0.5:", 1 if p>=0.5 else 0)
print("Nhãn với ngưỡng 0.8:", 1 if p>=0.8 else 0)
