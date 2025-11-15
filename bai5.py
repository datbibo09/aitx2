import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dữ liệu
dien_tich = np.array([30, 32.4138, 34.8276, 37.2414, 39.6552, 42.069, 44.4828, 46.8966, 49.3103, 51.7241]).reshape(-1, 1)
gia = np.array([448.524, 509.248, 535.104, 551.432, 623.418, 625.992, 655.248, 701.377, 748.918, 757.881])

# Khởi tạo mô hình hồi quy tuyến tính
model = LinearRegression()

# Huấn luyện mô hình
model.fit(dien_tich, gia)

# Dự đoán giá cho căn nhà có diện tích 50 m²
dien_tich_moi = np.array([[50]])  # diện tích mới
gia_du_doan = model.predict(dien_tich_moi)

# Hiển thị kết quả
print(f"Giá dự đoán của căn nhà có diện tích 50 m² là: {gia_du_doan[0]} triệu đồng")

# Vẽ đồ thị
plt.scatter(dien_tich, gia, color='blue', label='Dữ liệu thực tế')
plt.plot(dien_tich, model.predict(dien_tich), color='red', label='Đường hồi quy')
plt.xlabel('Diện tích (m²)')
plt.ylabel('Giá (triệu đồng)')
plt.title('Hồi quy tuyến tính giữa Diện tích và Giá')
plt.legend()
plt.show()
