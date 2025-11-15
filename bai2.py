import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

# ======================
# 1. Nhập dữ liệu
# ======================
data = {
    "Mau": ["Xanh","Vàng","Xanh","Trắng","Vàng","Vàng","Trắng","Vàng","Xanh","Trắng"],
    "Chieu_cao": ["Cao","Thap","Thap","Thap","Cao","Thap","Cao","TB","TB","Cao"],
    "Hoat_dong": ["Nhieu","It","TB","It","It","TB","Nhieu","TB","Nhieu","It"],
    "Mon": ["Cau long","Chay bo","Chay bo","Cau long","Cau long","Cau long","Chay bo","Chay bo","Cau long","Chay bo"],
    "Loai": [1,1,1,2,2,2,2,1,1,None]
}

df = pd.DataFrame(data)

# Tách dữ liệu train và test
df_train = df[df["Loai"].notnull()]
df_test  = df[df["Loai"].isnull()]

# ======================
# 2. Mã hoá LabelEncoder
# ======================
encoders = {}
for col in ["Mau", "Chieu_cao", "Hoat_dong", "Mon"]:
    le = LabelEncoder()
    df_train[col] = le.fit_transform(df_train[col])
    df_test[col] = le.transform(df_test[col])  # dùng transform, không fit lại
    encoders[col] = le

# ======================
# 3. Huấn luyện Decision Tree (entropy = ID3)
# ======================
X = df_train[["Mau","Chieu_cao","Hoat_dong","Mon"]]
y = df_train["Loai"]

model = DecisionTreeClassifier(criterion="entropy")
model.fit(X, y)

# ======================
# 4. In cây quyết định
# ======================
tree_rules = export_text(model, feature_names=list(X.columns))
print("\n===== CÂY QUYẾT ĐỊNH =====")
print(tree_rules)

# ======================
# 5. Dự đoán mẫu số 10
# ======================
print("\n===== DỰ ĐOÁN MẪU SỐ 10 =====")
X_test = df_test[["Mau","Chieu_cao","Hoat_dong","Mon"]]
prediction = model.predict(X_test)
print("Kết quả dự đoán Loại =", int(prediction[0]))
