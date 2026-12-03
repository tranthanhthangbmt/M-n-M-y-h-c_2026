# HƯỚNG DẪN THỰC HIỆN DỰ ÁN CUỐI KỲ (50% ĐIỂM) — LỚP IT24M
**Học phần:** Học máy (`INFO3150`) — Trường Đại học Đông Á  
**Hình thức:** Nhóm **3 sinh viên** | **Trọng số:** **50% điểm học phần** (Báo cáo + Sản phẩm Demo + Thuyết trình + Kỹ năng nhóm)

---

## 1. Quy Định Bắt Buộc Để Đạt Chuẩn Đầu Ra (Không Bị Điểm Liệt)

Theo **Phiếu chấm điểm học phần Học máy (`Phieu_cham_Hoc_may_1.docx`)**, nhóm cần nắm rõ **4 nguyên tắc sống còn**:
1. **Không copy nguyên mã nguồn từ GitHub/mạng:** Copy nguyên văn không tự huấn luyện lại, không có thực nghiệm đối chứng và không giải thích được dòng code khi vấn đáp sẽ bị **0 điểm (mức F)** phần Sản phẩm.
2. **Bắt buộc có lịch sử GitHub / GitLab của cả 3 thành viên:** Repository phải có commit theo từng tuần (khởi tạo ngay Tuần 1) và **cả 3 sinh viên đều phải có commit thật** đúng với phần việc được phân công.
3. **Bắt buộc có Giao diện Người dùng (Demo UI) dễ dùng:** Chạy được trực tiếp lúc bảo vệ (dùng **Streamlit** hoặc **Gradio**), đáp ứng >70% luồng nghiệp vụ thực tế của đề tài.
4. **Đáp ứng đủ cả Thuật toán Kinh điển (CLO2) & Thuật toán Hiện đại (CLO3):** Dù đề tài là Dữ liệu bảng, Hình ảnh hay Văn bản, Notebook thực nghiệm bắt buộc phải thử nghiệm & lập bảng so sánh ít nhất **1 mô hình Kinh điển** (Scikit-learn cơ bản) với **1 mô hình Hiện đại** (Ensemble nâng cao / MLP / CNN / GRU-LSTM / Transformer / Autoencoder).

---

## 2. Phân Công Vai Trò Trong Nhóm 3 Sinh Viên

| Vai trò | Phụ trách chuyên môn chính | Sản phẩm bàn giao trên GitHub |
| :--- | :--- | :--- |
| **SV1 (Data & Leader)** | Tìm & làm sạch dữ liệu, EDA trực quan hóa, xây Pipeline tiền xử lý chống rò rỉ dữ liệu (`StandardScaler`, `OneHotEncoder`), điều phối tiến độ GitHub của nhóm. | `data/`, `notebooks/01_eda_preprocessing.ipynb`, nhánh/commit tuần 1–2, viết Chương 2 Báo cáo. |
| **SV2 (Modeling & Evaluation)** | Huấn luyện & tinh chỉnh tham số cho **mô hình Kinh điển** và **mô hình Hiện đại** (dựa trên Notebook môn học), lập bảng so sánh metric, lưu model tối ưu. | `notebooks/02_modeling_evaluation.ipynb`, `src/train.py`, file trọng số `models/`, viết Chương 3 & 4 Báo cáo. |
| **SV3 (App UI & Documentation)** | Xây dựng Web Demo **Streamlit/Gradio** (`app.py`), thiết kế giao diện thân thiện, thêm tính năng mở rộng (upload CSV/biểu đồ giải thích), hoàn thiện Báo cáo Word & Slide. | `app.py`, `requirements.txt`, `README.md`, Deploy link live (Streamlit Cloud/HF Spaces), Slide & định dạng Báo cáo chuẩn. |

---

## 3. Cấu Trúc Thư Mục GitHub Chuẩn Cho Mọi Nhóm

Tất cả 12 nhóm thống nhất cấu trúc GitHub như sau (giúp chấm điểm dễ đọc, dễ bảo trì theo mức A của Rubric):

```text
IT24M_NhomXX_TenDeTai/
│
├── data/                         # Dữ liệu mẫu hoặc link tải Kaggle (nếu file >50MB thì ghi hướng dẫn vào README)
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   └── 02_modeling_evaluation.ipynb
├── models/                       # Lưu mô hình & bộ tiền xử lý (.joblib, .pkl hoặc .keras)
├── src/
│   └── train.py                  # Script Python huấn luyện sạch (tách khỏi notebook để tái lập kết quả)
├── report/
│   ├── BaoCao_NhomXX.pdf
│   └── Slide_BaoVe_NhomXX.pdf
├── app.py                        # Giao diện Web Demo Streamlit / Gradio
├── requirements.txt              # Danh sách thư viện cài đặt
└── README.md                     # Giới thiệu đề tài, ảnh chụp giao diện, hướng dẫn cài & chạy chi tiết
```

---

## 4. Hướng Dẫn Kỹ Thuật: Đưa Mô Hình Từ Jupyter Notebook Lên Web Demo Streamlit

Sinh viên thường gặp lỗi *"chạy được trong Colab/Notebook nhưng không chạy được trên Web"*. Hãy làm đúng **2 bước chuẩn** sau:

### Bước 1: Đóng gói `Pipeline + Model` trong `src/train.py` (hoặc ở cuối Notebook)
Thay vì lưu rời rạc khiến lúc dự đoán quên chuẩn hóa `StandardScaler`, hãy đóng gói **chung vào một Scikit-Learn `Pipeline`** (như đã học trong `02.1_end_to_end_machine_learning_project_VN.ipynb`) rồi xuất bằng `joblib`:

```python
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Đóng gói tiền xử lý và mô hình vào cùng 1 Pipeline để chống lệch dữ liệu khi demo
full_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])

full_pipeline.fit(X_train, y_train)

# Lưu xuống thư mục models/
joblib.dump(full_pipeline, "models/best_pipeline.joblib")
```
*(Nếu dùng mạng Nơ-ron Keras/CNN/RNN ở Chương 10–17: lưu mô hình bằng `model.save("models/best_model.keras")` và lưu kèm lớp tiền xử lý `TextVectorization` hoặc `class_names.json`.)*

### Bước 2: Khung sườn `app.py` bằng Streamlit (Chạy bằng lệnh `streamlit run app.py`)

```python
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dự án Học máy - Nhóm XX", page_icon="🤖", layout="wide")

st.title("🤖 Hệ Thống Dự Báo Thông Minh (Nhóm XX - Lớp IT24M)")
st.caption("Đồ án cuối môn Học máy (INFO3150) — Đại học Đông Á")

@st.cache_resource
def load_model():
    return joblib.load("models/best_pipeline.joblib")

model = load_model()

tab1, tab2 = st.tabs(["🔍 Dự báo đơn lẻ", "📂 Dự báo hàng loạt (CSV)"])

with tab1:
    st.subheader("Nhập thông số đầu vào")
    col1, col2 = st.columns(2)
    with col1:
        feat_1 = st.number_input("Đặc trưng 1", min_value=0.0, value=10.0)
    with col2:
        feat_2 = st.slider("Đặc trưng 2", min_value=1, max_value=100, value=50)

    if st.button("🚀 Chạy dự báo", type="primary"):
        input_df = pd.DataFrame([[feat_1, feat_2]], columns=["col_1", "col_2"])
        pred = model.predict(input_df)[0]
        st.success(f"Kết quả dự báo của mô hình: **{pred}**")
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df).max() * 100
            st.info(f"Độ tự tin của mô hình: **{proba:.2f}%**")

with tab2:
    uploaded = st.file_uploader("Tải lên file dữ liệu CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Xem trước dữ liệu:", df.head())
        if st.button("Chạy dự báo toàn bộ file"):
            df["Du_Bao"] = model.predict(df)
            st.dataframe(df)
            st.download_button(
                "📥 Tải kết quả CSV",
                data=df.to_csv(index=False).encode("utf-8-sig"),
                file_name="ket_qua_du_bao.csv",
                mime="text/csv"
            )
```

---

## 5. Quy Cách Viết Báo Cáo & Làm Slide (Tránh Mất Điểm Định Dạng Trong Rubric)

> [!WARNING]
> Trong `Phieu_cham_Hoc_may_1.docx`, báo cáo thiếu **Mục lục tự động, Mục lục Hình ảnh, Mục lục Bảng biểu, Danh mục từ viết tắt**, sai font chữ hoặc thiếu chú thích hình/bảng sẽ bị hạ xuống **mức D (4.0–5.4)** dù code chạy tốt!

### 5.1. Khung Mục lục Báo cáo Chuẩn (15–25 trang, Font Times New Roman 13pt, giãn dòng 1.3–1.5)
- **Trang bìa** (Tên trường/Khoa, Tên đề tài, Nhóm XX — Lớp IT24M, Họ tên & MSSV 3 thành viên, Giảng viên hướng dẫn).
- **Bảng phân công công việc & Tỷ lệ đóng góp (%)** của từng thành viên.
- **Mục lục nội dung** (tạo tự động).
- **Danh mục Hình ảnh**, **Danh mục Bảng biểu**, **Danh mục Từ viết tắt & Thuật ngữ** (VD: ML, EDA, RMSE, F1-Score, CNN, SVM...).
- **Chương 1. Giới thiệu bài toán & Tổng quan dữ liệu (CLO1):**
  - 1.1. Bối cảnh thực tế và lý do chọn đề tài.
  - 1.2. Mục tiêu và phạm vi ứng dụng.
  - 1.3. Mô tả bộ dữ liệu (nguồn, số dòng, số cột, ý nghĩa từng đặc trưng) và Phân tích khám phá dữ liệu (EDA — kèm các biểu đồ được chú thích rõ *Hình 1.1*, *Hình 1.2*...).
  - 1.4. Quy trình tiền xử lý, làm sạch, mã hóa và chuẩn hóa dữ liệu.
- **Chương 2. Cơ sở lý thuyết & Phương pháp thực hiện (CLO2 + CLO3):**
  - 2.1. Tổng quan quy trình xây dựng hệ thống Học máy.
  - 2.2. Các thuật toán **Kinh điển** áp dụng (nguyên lý toán học tóm gọn, ưu/nhược điểm).
  - 2.3. Các thuật toán **Hiện đại** áp dụng & kỹ thuật tinh chỉnh siêu tham số.
  - 2.4. Các thước đo đánh giá mô hình (Metrics) phù hợp bài toán.
- **Chương 3. Thực nghiệm, Đánh giá kết quả & Xây dựng sản phẩm (CLO4):**
  - 3.1. Môi trường thực nghiệm & Cấu trúc mã nguồn GitHub.
  - 3.2. Bảng so sánh kết quả thực nghiệm giữa các mô hình (Kinh điển vs Hiện đại).
  - 3.3. Phân tích sai số (Confusion Matrix / Residual / Case lỗi) và giải thích mô hình.
  - 3.4. Giao diện ứng dụng Web Demo & Chụp màn hình luồng sử dụng.
- **Chương 4. Kết luận & Hướng phát triển:** Tổng kết kết quả đạt được, nêu rõ **hạn chế của dữ liệu/mô hình hiện tại** và đề xuất cải tiến thực tế.
- **Tài liệu tham khảo:** Ghi rõ Giáo trình/Notebook môn học, tài liệu Kaggle, và link **GitHub tham khảo** (ghi rõ phần nào tham khảo, phần nào nhóm tự phát triển).

### 5.2. Checklist Chuẩn bị Slide & Thuyết trình (Tối đa 10–12 phút)
- Số lượng lý tưởng: **12–14 slides** (Font tiêu đề ≥ 28pt, nội dung ≥ 18pt, đọc rõ từ cuối lớp; ưu tiên sơ đồ, bảng so sánh, biểu đồ thay vì đoạn văn dài).
- Cơ cấu thời gian vàng (10 phút):
  - *Phút 0–2 (SV1):* Bài toán thực tế, Dữ liệu & EDA.
  - *Phút 2–5 (SV2):* Pipeline, Thuật toán Kinh điển vs Hiện đại, Bảng kết quả so sánh.
  - *Phút 5–9 (SV3):* **Demo trực tiếp Web App** (chuẩn bị sẵn dữ liệu test và 1 video quay màn hình dự phòng phòng mất mạng) + Giao diện & Kiến trúc hệ thống.
  - *Phút 9–10:* Hạn chế, hướng phát triển & Cảm ơn.

---

## 6. Checklist Tự Kiểm Tra Trước Khi Nộp Bài Lên Canvas
- [ ] Cả **3 thành viên** đều có commit thật trên GitHub Repo công khai.
- [ ] Chạy lệnh `pip install -r requirements.txt` và `streamlit run app.py` trên một máy sạch không bị lỗi thiếu thư viện hay sai đường dẫn tuyệt đối (`C:\Users\...`).
- [ ] Có bảng so sánh ít nhất **1 thuật toán Kinh điển** và **1 thuật toán Hiện đại** từ Notebook môn học.
- [ ] Báo cáo PDF có đủ: **Mục lục tự động, Danh mục hình/bảng, Danh mục viết tắt, Chú thích dưới mọi hình/bảng, Tài liệu tham khảo**.
- [ ] Nộp đủ trên [Canvas — Nộp báo cáo nhóm (IT24M)](https://canvas.donga.edu.vn/courses/3022/assignments/87205) đúng hạn: `BaoCao_NhomXX.pdf`, `Slide_NhomXX.pdf`, link GitHub + link Video demo/Streamlit Cloud.
