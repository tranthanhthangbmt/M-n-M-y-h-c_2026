# 🎓 DỰ ÁN CUỐI MÔN HỌC (50% ĐIỂM) — LỚP IT24M

> **Học phần:** Học máy (`INFO3150`) — 3 Tín chỉ  
> **Đơn vị:** Khoa Công nghệ Thông tin & AI — Trường Đại học Đông Á  
> **Đối tượng áp dụng:** Lớp **IT24M** (~35 sinh viên ➔ **12 nhóm**, tiêu chuẩn **3 SV/nhóm**: 11 nhóm 3 SV + 1 nhóm 2 SV)  
> **Trọng số đánh giá:** **50% tổng điểm học phần** (Thành phần `A4. Đánh giá cuối kỳ` theo Đề cương chi tiết & Rubric CĐR)

---

### 📋 Tổng Quan Yêu Cầu & Phân Bổ Điểm Rubric (`50%`)

| Thành phần Rubric | Tỷ trọng | Điểm tối đa | Điểm sàn đạt CĐR | Tiêu chí cốt lõi để đạt điểm tối đa (Mức A: 8.5–10) |
| :--- | :---: | :---: | :---: | :--- |
| **1. Báo cáo khoa học** | **35%** | **3.5 đ** | **1.5 đ** | Xác định rõ bài toán/dữ liệu (CLO1); giải thích đúng tiền xử lý, thuật toán Kinh điển (CLO2) & Hiện đại (CLO3); so sánh metric, nêu hạn chế/cải tiến; đúng định dạng (font, mục lục hình/bảng/từ viết tắt, TLTK). |
| **2. Sản phẩm & Mã nguồn** | **35%** | **3.5 đ** | **1.5 đ** | Code chạy ổn định, tái lập thí nghiệm; **có Giao diện Demo (Streamlit/Gradio)** đáp ứng >70% nghiệp vụ thực tế (CLO4); **bắt buộc có lịch sử commit GitHub/GitLab của các thành viên** *(copy nguyên mạng không Git = điểm F)*. |
| **3. Thuyết trình & Phản biện** | **20%** | **2.0 đ** | **0.5 đ** *(Phong cách)* | Phong cách tự tin, giải thích rõ & trả lời đúng phản biện cá nhân (10%); Slide đẹp, chữ to rõ (5%); Đúng thời gian 10–12 phút (5%). |
| **4. Kỹ năng làm việc nhóm** | **10%** | **1.0 đ** | **0.5 đ** *(Hiệu quả)* | Phân công 3 vai trò rõ ràng, mọi thành viên hoàn thành đồng đều công việc (5%); Lãnh đạo & giải quyết vấn đề hiệu quả (5%). |

<div style="margin: 18px 0 24px 0; display: flex; gap: 12px; align-items: center; flex-wrap: wrap;">
  <a href="https://docs.google.com/spreadsheets/d/1v7-I2I-ucRqnWNixaEf63J6XsHMiWEDQ/edit?usp=sharing&ouid=112119965222618060652&rtpof=true&sd=true" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 8px; background: #0f9d58; color: white !important; padding: 10px 18px; border-radius: 8px; font-weight: 600; text-decoration: none; box-shadow: 0 4px 12px rgba(15, 157, 88, 0.25);">
    📊 Mở Google Sheet Đăng Ký Nhóm &amp; Đề Tài (IT24M)
  </a>
  <a href="#/docs/du_an_cuoi_ky?id=dang-ky-nhom-google-sheet" style="display: inline-flex; align-items: center; gap: 8px; background: #1a73e8; color: white !important; padding: 10px 18px; border-radius: 8px; font-weight: 600; text-decoration: none; box-shadow: 0 4px 12px rgba(26, 115, 232, 0.25);">
    📝 Hướng Dẫn Đăng Ký 12 Nhóm (Google Sheet) ↓
  </a>
  <a href="https://canvas.donga.edu.vn/courses/3022/assignments/87205" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 8px; background: #e11d48; color: white !important; padding: 10px 18px; border-radius: 8px; font-weight: 600; text-decoration: none; box-shadow: 0 4px 12px rgba(225, 29, 72, 0.25);">
    🎓 Nộp Báo Cáo Nhóm Lên Canvas (IT24M)
  </a>
</div>

---

<!-- tabs:start -->

#### ** 📋 Quy Định & Lộ Trình 5 Tuần **

### 1. Mô Hình Thực Hiện "3 Tầng" (Kế Thừa Notebook ➔ Tham Khảo GitHub ➔ Nâng Cấp Sản Phẩm)

Để đảm bảo đề tài **vừa đủ sức hoàn thành**, **giải quyết bài toán thực tiễn** và **tránh tình trạng copy nguyên code từ trên mạng**, mọi nhóm lớp `IT24M` bắt buộc tuân thủ 4 nguyên tắc sau:

1. **Tầng 1 — Xuất phát từ Jupyter Notebook môn học:** Mỗi đề tài đều kế thừa quy trình chuẩn hóa dữ liệu, Pipeline chống rò rỉ dữ liệu (`Data Leakage`), kiểm định chéo và thuật toán trong các file `*_VN.ipynb` của môn học.
2. **Tầng 2 — Học kiến trúc ứng dụng từ GitHub tham khảo:** Tham khảo các repo uy tín trên GitHub để biết cách lưu mô hình (`.joblib` / `.keras`) và dựng giao diện Web Demo trực quan bằng **Streamlit** hoặc **Gradio**.
3. **Tầng 3 — Bắt buộc đối chứng Kinh điển (CLO2) vs Hiện đại (CLO3) & Tạo dấu ấn riêng (CLO4):**
   - Thực nghiệm và lập bảng so sánh ít nhất **1 thuật toán Kinh điển** (*Linear/Logistic Regression, k-NN, Decision Tree, SVM, Naive Bayes, K-Means, PCA...*) với **1 thuật toán Hiện đại** (*Random Forest/Gradient Boosting, MLP/ANN, CNN/Transfer Learning, GRU/LSTM, Transformer/BERT, Autoencoder*).
   - Tích hợp thêm ít nhất **1 giá trị gia tăng của nhóm**: Việt hóa giao diện, dữ liệu Việt Nam, giải thích mô hình (*Feature Importance*, *Confusion Matrix*, *Grad-CAM*), upload CSV dự đoán hàng loạt hoặc xuất file kết quả.
4. **Minh bạch GitHub theo 3 thành viên:** Repository phải khởi tạo từ Tuần 1, cả **3 sinh viên đều phải có lịch sử commit rõ ràng** theo đúng vai trò. Nhóm không có lịch sử Git hoặc copy toàn bộ từ mạng sẽ nhận **điểm F (<4.0)** theo Rubric.

### 2. Lộ Trình Thực Hiện 5 Tuần

| Giai đoạn | Công việc trọng tâm | Sản phẩm bàn giao (Checkpoint) |
| :--- | :--- | :--- |
| **Tuần 1: Chốt nhóm & Dữ liệu** | - Lập nhóm **3 SV** (12 nhóm IT24M), đăng ký **12 đề tài không trùng lặp** trên Google Sheet.<br>- Tạo Repo GitHub, phân quyền cho 3 thành viên.<br>- Đọc Notebook gốc môn học & tải dữ liệu để khám phá (EDA). | Link GitHub Repo có `README.md` + Notebook `01_eda_preprocessing.ipynb`. |
| **Tuần 2: Huấn luyện & So sánh Model** | - Xây dựng Pipeline tiền xử lý chuẩn.<br>- Huấn luyện **tối thiểu 2 nhóm mô hình (Kinh điển vs Hiện đại)**, tinh chỉnh tham số.<br>- Lưu mô hình tốt nhất vào `models/`. | Notebook `02_modeling_evaluation.ipynb` + `src/train.py` + Checkpoints Commit trên GitHub (SV1, SV2). |
| **Tuần 3: Giao diện Web Demo & Kiểm thử** | - Dựng ứng dụng **Streamlit / Gradio** (`app.py`) kết nối mô hình đã lưu.<br>- Bổ sung tính năng nâng cấp (CSV hàng loạt, biểu đồ trực quan, tiếng Việt).<br>- Kiểm thử tình huống biên (>70% nghiệp vụ). | Demo chạy mượt ở localhost hoặc deploy lên **Streamlit Community Cloud / Hugging Face Spaces**. |
| **Tuần 4: Báo cáo & Slide Chuẩn Rubric** | - Hoàn thiện **Báo cáo Word/PDF** (đầy đủ Mục lục tự động, Danh mục Hình/Bảng/Viết tắt, TLTK).<br>- Làm **Slide 10–12 phút** + quay video demo dự phòng 2 phút. | Nộp lên Canvas trước buổi bảo vệ 48h: Báo cáo `.pdf` + Slide `.pdf/.pptx` + Link GitHub. |
| **Tuần 5: Bảo vệ Cuối kỳ & Vấn đáp** | - Mỗi nhóm trình bày & demo sống **10–12 phút** + hỏi đáp **4–5 phút**.<br>- Chấm điểm Nhóm theo Rubric và đánh giá hệ số **Cá nhân từng thành viên**. | Hoàn tất Phiếu chấm `A4` (50% điểm học phần). |

---

#### ** 🚀 Danh Mục 15 Đề Tài Chi Tiết **

> 💡 **Lưu ý đăng ký:** Lớp `IT24M` gồm ~35 sinh viên (chia **12 nhóm**). Dưới đây là **15 đề tài** (12 đề tài chính + 3 đề tài dự phòng/nâng cao ở Nhóm 5). **Mỗi đề tài chỉ được đăng ký bởi 1 nhóm duy nhất** để đảm bảo không trùng lặp khi chấm bảo vệ.

<div style="background: #f0f9ff; border-left: 4px solid #0284c7; padding: 12px 16px; border-radius: 6px; margin-bottom: 18px; font-size: 0.92rem;">
  <strong>📚 Chú thích cột tham khảo:</strong> Mỗi đề tài đều đính kèm nút mở thẳng các <strong>Jupyter Notebook tiếng Việt của môn học trên Google Colab</strong> và link <strong>GitHub tham khảo thực tế</strong> giúp nhóm bắt đầu nhanh trong 15 phút!
</div>

### Nhóm Lĩnh Vực 1: Dữ Liệu Bảng — Dự Báo & Tài Chính (Chạy nhẹ trên CPU)

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT01. Dự báo Giá Nhà / Bất động sản Việt Nam & Giải thích Yếu tố Ảnh hưởng</h4>
    <span style="background:#dcfce7; color:#166534; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Dễ | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Mở rộng từ bài toán California Housing lên dữ liệu <em>Vietnam Housing Dataset</em> (Kaggle) hoặc dữ liệu bất động sản Đà Nẵng (diện tích, quận, số tầng, pháp lý).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Linear Regression, Ridge, DecisionTreeRegressor <strong>vs</strong> <em>Hiện đại (CLO3):</em> RandomForestRegressor (GridSearchCV), GradientBoostingRegressor hoặc MLP Keras. Metric: <code>RMSE</code>, <code>MAE</code>, <code>R²</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit nhập thông số căn nhà ➔ Dự báo giá + Biểu đồ <em>Feature Importance</em> giải thích giá + Bản đồ phân bố giá theo quận. (SV1: Làm sạch outliers/EDA | SV2: Pipeline & so sánh 4 model | SV3: Streamlit & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/02.1_end_to_end_machine_learning_project_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch02 (End-to-End)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/07_ensemble_learning_and_random_forests_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch07 (Ensemble)</a>
    <a href="https://github.com/AryanADRamteke/House-Price-Prediction-ML" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: House-Price-Prediction-ML</a>
    <a href="https://github.com/prachet283/ML-Project-3-House-Price-Prediction-WebApp" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: House-Price-WebApp</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT02. Hệ thống Dự báo & Cảnh báo Khách hàng Rời bỏ Dịch vụ (Customer Churn)</h4>
    <span style="background:#dcfce7; color:#166534; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Dễ–TB | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Phát hiện sớm khách hàng có nguy cơ hủy hợp đồng viễn thông/SaaS trên bộ <em>Telco Customer Churn</em> (IBM/Kaggle — 7.043 khách hàng, 21 thuộc tính).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Logistic Regression, SVM, Decision Tree <strong>vs</strong> <em>Hiện đại (CLO3):</em> Random Forest (GridSearchCV), Gradient Boosting / MLP + Xử lý mất cân bằng (<code>class_weight</code> / SMOTE). Metric: <code>Recall</code>, <code>F1-Score</code>, <code>ROC-AUC</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit 2 tab: Dự báo đơn lẻ + <strong>Upload file CSV hàng loạt</strong> lọc Top khách hàng rủi ro cao & gợi ý gói giữ chân. (SV1: EDA & xử lý lệch lớp | SV2: Pipeline & tối ưu Recall | SV3: Streamlit 2 tab & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/03_classification_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch03 (Phân loại)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/05_support_vector_machines_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch05 (SVM)</a>
    <a href="https://github.com/Ziad3Alaa3/Customer-Churn-Prediction" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Customer-Churn-Prediction</a>
    <a href="https://github.com/ahmedshahriar/Telco-Customer-Churn-Prediction-Streamlit-App" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Telco-Churn-Streamlit</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT03. Hệ thống Chấm điểm Tín dụng & Thẩm định Khoản vay</h4>
    <span style="background:#dcfce7; color:#166534; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Dễ–TB | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Tự động hóa sàng lọc hồ sơ vay vốn ngân hàng dựa trên thu nhập, lịch sử tín dụng, tỷ lệ vay trên thu nhập (<em>Loan Approval Dataset</em> / <em>German Credit</em> Kaggle).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Logistic Regression, k-NN, Decision Tree <strong>vs</strong> <em>Hiện đại (CLO3):</em> Random Forest, Deep MLP (BatchNormalization + Dropout Chương 11). Metric: <code>Precision-Recall Trade-off</code>, <code>F1</code>, <code>ROC-AUC</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit thẩm định hồ sơ có thanh trượt điều chỉnh ngưỡng quyết định theo khẩu vị rủi ro của ngân hàng và lý do từ chối. (SV1: Feature Engineering & Imputer | SV2: 5 model & Threshold Tuning | SV3: App & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/06_decision_trees_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch06 (Decision Trees)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/11_training_deep_neural_networks_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch11 (Deep NN)</a>
    <a href="https://github.com/Parthiban-web/Loan-Eligibility-Prediction" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Loan-Eligibility-Prediction</a>
  </div>
</div>

### Nhóm Lĩnh Vực 2: Y Tế, Giáo Dục & Khai Phá Không Giám Sát (CPU)

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT04. Trợ lý Sàng lọc Sớm Nguy cơ Bệnh Tim mạch & Tiểu đường</h4>
    <span style="background:#dcfce7; color:#166534; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Dễ | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Hỗ trợ sàng lọc sớm nguy cơ tim mạch và tiểu đường từ chỉ số xét nghiệm (<em>Heart Disease UCI</em> &amp; <em>Pima Indians Diabetes</em>).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> k-NN, Logistic Regression, SVM <strong>vs</strong> <em>Hiện đại (CLO3):</em> Random Forest, VotingClassifier (Ch.07) &amp; Keras ANN (Ch.10). Trọng tâm biện luận tối ưu chỉ số <strong>Recall</strong> tránh bỏ sót bệnh.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit đa trang tiếng Việt (Tab Tim mạch, Tab Tiểu đường, Biểu đồ so sánh chỉ số với ngưỡng an toàn y khoa). (SV1: EDA & xử lý giá trị 0 bất hợp lý | SV2: So sánh model 2 bệnh | SV3: Multi-page UI & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/03_classification_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch03</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/10.1_neural_nets_with_keras_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch10 (Keras ANN)</a>
    <a href="https://github.com/HimangshuSharma01/Heart-Disease-Prediction" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Heart-Disease-Prediction</a>
    <a href="https://github.com/govindvarma1/multiple-disease-prediction" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Multiple-Disease-Prediction</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT05. Dự báo Kết quả Học tập & Cảnh báo Sớm Sinh viên Nguy cơ Rớt môn</h4>
    <span style="background:#dcfce7; color:#166534; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Dễ | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Hỗ trợ Cố vấn học tập Đại học cảnh báo sớm sinh viên có nguy cơ rớt môn/bỏ học (<em>Student Performance Dataset</em> hoặc <em>Student Dropout</em> UCI).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Linear/Logistic Regression, Decision Tree (trích luật <code>plot_tree</code>) <strong>vs</strong> <em>Hiện đại (CLO3):</em> Random Forest (Regressor/Classifier), MLP. Metric: <code>RMSE/R²</code> &amp; <code>F1/Recall</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> Dashboard Cố vấn học tập nhập chuyên cần/điểm thành phần hoặc tải danh sách lớp CSV ➔ tô đỏ SV cảnh báo rủi ro &amp; chỉ ra yếu tố ảnh hưởng. (SV1: EDA & trực quan cây | SV2: Hồi quy + Phân lớp | SV3: Dashboard & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/06_decision_trees_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch06 (Cây quyết định)</a>
    <a href="https://github.com/Pranitha-07/Student-performance-prediction-system" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Student-Performance-System</a>
    <a href="https://github.com/musfirah-kashan/Students-Success-Prediction" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Students-Success-Prediction</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT06. Phân khúc Khách hàng TMĐT bằng RFM, PCA & K-Means / DBSCAN</h4>
    <span style="background:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Trung bình | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Tự động gom cụm khách hàng chưa có nhãn từ hàng trăm ngàn hóa đơn bán lẻ (<em>UCI Online Retail Dataset</em>) thành nhóm VIP, Trung thành, Sắp rời, Mới.</li>
    <li><strong>Thuật toán bắt buộc:</strong> Feature Engineering <strong>RFM</strong> + Log transform + <code>StandardScaler</code> + <code>PCA</code> (Ch.08) ➔ So sánh <code>K-Means</code> (tối ưu $K$ bằng Elbow &amp; <strong>Silhouette Score</strong>) vs <code>DBSCAN</code> vs <code>GaussianMixture (GMM)</code> (Ch.09).</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit cho phép upload CSV giao dịch, chọn số cụm $K$, xem đồ thị cụm 3D Plotly, chân dung cụm &amp; gợi ý chiến lược Marketing. (SV1: Làm sạch hóa đơn &amp; tính RFM | SV2: K-Means/DBSCAN/GMM &amp; PCA | SV3: Plotly Dashboard &amp; Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/08_dimensionality_reduction_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch08 (PCA)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/09_unsupervised_learning_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch09 (K-Means/GMM)</a>
    <a href="https://github.com/tieugem1997/CustomerSegmentation_Streamlit" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: CustomerSegmentation_Streamlit</a>
    <a href="https://github.com/ovgutunc/Customer-Segmentation-with-K-Means-Clustering-based-on-RFM-Model" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: RFM-KMeans</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT07. Hệ thống Gợi ý Phim / Sản phẩm Thông minh (Recommender System)</h4>
    <span style="background:#dcfce7; color:#166534; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Dễ–TB | CPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Xây dựng công cụ gợi ý phim/sách tương đồng sở thích người dùng dựa trên bộ <em>TMDB 5000 Movie Dataset</em> hoặc <em>MovieLens 100k</em>.</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> <code>CountVectorizer</code>/<code>TF-IDF</code> + Cosine Similarity + giảm chiều <code>TruncatedSVD/PCA</code> <strong>vs</strong> <em>Hiện đại (CLO3):</em> Phân cụm <code>K-Means</code> + Sentence Embeddings (<code>sentence-transformers</code> Ch.16) đối chứng chất lượng gợi ý ngữ nghĩa.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> Web Streamlit tìm kiếm tên phim, chuyển đổi giữa 2 thuật toán TF-IDF vs Embedding để thấy top gợi ý &amp; độ tương đồng (%). (SV1: Xử lý JSON metadata | SV2: TF-IDF/SVD vs Embedding/KMeans | SV3: Streamlit UI & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/08_dimensionality_reduction_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch08 (SVD/PCA)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/16_nlp_with_rnns_and_attention_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch16 (Embeddings)</a>
    <a href="https://github.com/abhinandmv/Movie-Recommendation-System" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Movie-Recommendation-System</a>
    <a href="https://github.com/niranjanblank/MovieRecommenderSystem" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: MovieRecommender-MovieLens</a>
  </div>
</div>

### Nhóm Lĩnh Vực 3: Thị Giác Máy Tính & Deep Learning CNN (Train trên Google Colab GPU Free)

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT08. Nhận diện Bệnh trên Lá cây Nông nghiệp bằng CNN & Grad-CAM</h4>
    <span style="background:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Trung bình | Colab GPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Hỗ trợ nông dân nhận diện sớm bệnh trên lá cây trồng (<em>PlantVillage</em> — chọn lọc 5–10 bệnh trên lá Cà chua / Lúa / Khoai tây để huấn luyện gọn trong 10–15 phút).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển/Baseline (CLO2):</em> Histogram màu/kết cấu + SVM/RandomForest (hoặc MLP Ch.10) <strong>vs</strong> <em>Hiện đại (CLO3):</em> Custom CNN vs Transfer Learning <code>MobileNetV2</code> / <code>ResNet50</code> + Data Augmentation (Ch.14).</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit tải ảnh lá cây ➔ Hiển thị tên bệnh tiếng Việt, Top-3 xác suất, <strong>bản đồ nhiệt Grad-CAM</strong> khoanh vùng đốm bệnh & cách phòng trị. (SV1: Lọc tập ảnh & Augmentation | SV2: Custom CNN vs MobileNetV2 & Grad-CAM | SV3: Streamlit & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/14_deep_computer_vision_with_cnns_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch14 (CNN & Transfer Learning)</a>
    <a href="https://github.com/Mukku27/Plant_Disease_Detection" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Plant_Disease_Detection</a>
    <a href="https://github.com/Ishaaq09/Automated_plant_disease_detection_using_Deep_Learning_and_Transfer_Learning" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: ResNet50 + Grad-CAM</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT09. Phân loại Rác thải Thông minh Hỗ trợ Tái chế (Smart Waste)</h4>
    <span style="background:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Trung bình | Colab GPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Phân loại rác tại nguồn (Nhựa, Giấy, Kim loại, Thủy tinh, Hữu cơ...) từ bộ <em>TrashNet</em> (~2.500 ảnh, train rất nhanh) hoặc <em>Garbage Classification</em> Kaggle, tự chụp bổ sung ảnh rác thực tế tại Việt Nam để kiểm thử.</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Histogram màu + SVM/k-NN <strong>vs</strong> <em>Hiện đại (CLO3):</em> Custom CNN (BatchNorm + Dropout) vs <code>MobileNetV2</code> Fine-tuning (Ch.11, 13, 14). Metric: <code>Accuracy</code>, <code>F1-macro</code>, <code>Confusion Matrix</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit cho phép <strong>Upload ảnh hoặc chụp trực tiếp bằng Webcam (<code>st.camera_input</code>)</strong> ➔ Chỉ dẫn đúng màu thùng rác & mẹo xử lý tái chế. (SV1: Dataset & Pipeline <code>tf.data</code> | SV2: SVM vs CNN vs MobileNetV2 | SV3: Streamlit Camera App & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/13_loading_and_preprocessing_data_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch13 (tf.data)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/14_deep_computer_vision_with_cnns_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch14 (CNN)</a>
    <a href="https://github.com/arpanpramanik2003/smart-waste-classification" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: smart-waste-classification</a>
    <a href="https://github.com/iiTzIsh/Trash_Classification_App-CNN" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Trash_Classification_App-CNN</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT10. Hệ thống Nhận diện Biển báo Giao thông & Cảnh báo Luật</h4>
    <span style="background:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Trung bình | Colab GPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Nhận diện biển báo giao thông phục vụ hỗ trợ lái xe (ADAS) dựa trên bộ <em>GTSRB</em> (hoặc chọn 15–20 biển phổ biến) kết hợp ảnh biển báo giao thông Việt Nam tương ứng.</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Trích đặc trưng <code>HOG</code> + <code>LinearSVC</code> / <code>RandomForest</code> <strong>vs</strong> <em>Hiện đại (CLO3):</em> Deep CNN (BatchNorm + Augmentation xoay nhẹ/sáng tối) &amp; MobileNetV2.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit nhận ảnh biển báo, có bộ giả lập làm mờ/thiếu sáng kiểm thử độ bền, trả về ý nghĩa biển báo &amp; quy định luật giao thông tiếng Việt. (SV1: EDA mất cân bằng lớp &amp; HOG | SV2: SVM-HOG vs CNN | SV3: App test nhiễu &amp; Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/14_deep_computer_vision_with_cnns_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch14 (CNN)</a>
    <a href="https://github.com/WasifSohail5/Traffic-Sign-Recognition-System" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Traffic-Sign-Recognition</a>
    <a href="https://github.com/Al-Farhan-Seg/traffic-sign-recognition-app" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: traffic-sign-recognition-app</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT11. Sàng lọc Viêm phổi qua X-Quang Ngực HOẶC Phát hiện Đối tượng YOLOv8</h4>
    <span style="background:#fef3c7; color:#92400e; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: TB–Khá | Colab GPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu (Chọn 1 trong 2 nhánh):</strong> <em>Nhánh A (Y tế):</em> Bộ <em>Chest X-Ray Images (Pneumonia)</em> Kaggle (5.863 ảnh: Bình thường vs Viêm phổi). <em>Nhánh B (Thị giác thời gian thực):</em> Giám sát mũ bảo hộ / Đếm phương tiện giao thông với YOLOv8.</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Nhánh A:</em> PCA + SVM/MLP (Ch.08, 10) vs CNN/DenseNet121 + <code>class_weight</code> xử lý lệch lớp + Grad-CAM. <em>Nhánh B:</em> Cổ điển (Haar/HOG+SVM) vs <code>YOLOv8</code> (<code>mAP@0.5</code>, Precision, Recall, FPS).</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit/Gradio hiển thị ảnh X-quang kèm vùng tổn thương Grad-CAM (hoặc video upload vẽ Bounding Box đếm đối tượng). (SV1: Chuẩn bị ảnh &amp; cân bằng lớp | SV2: Huấn luyện so sánh | SV3: App Grad-CAM/Video &amp; Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/14_deep_computer_vision_with_cnns_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch14 (CNN & Detection)</a>
    <a href="https://github.com/AmirChGit/Pneumonia-CNN-Detection" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Pneumonia-CNN-Detection</a>
    <a href="https://github.com/CodingMantras/yolov8-streamlit-detection-tracking" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: yolov8-streamlit-tracking</a>
  </div>
</div>

### Nhóm Lĩnh Vực 4: Xử Lý Ngôn Ngữ Tự Nhiên — NLP & Transformer (Từ Chương 3, 15, 16)

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT12. Phân tích Cảm xúc Bình luận Tiếng Việt (Sàn TMĐT / Phản hồi Sinh viên)</h4>
    <span style="background:#fef3c7; color:#92400e; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: TB–Khá | Colab GPU</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Tự động phân loại hàng ngàn đánh giá Tích cực / Tiêu cực / Trung lập bằng tiếng Việt từ bộ <em>UIT-VSFC</em> (phản hồi môn học của SV) hoặc <em>Shopee/AIVIVN Vietnamese Sentiment</em>.</li>
    <li><strong>Thuật toán bắt buộc (3 thế hệ Ch.03–16):</strong> (1) Kinh điển: <code>TF-IDF + LogisticRegression / SVM</code>; (2) RNN: <code>TextVectorization + Embedding(mask_zero=True) + Bi-GRU/LSTM</code>; (3) Transformer: <code>PhoBERT</code> / <code>ViSoBERT</code> (Hugging Face).</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit có bộ chuẩn hóa teencode ("ko", "đc", emoji), phân tích 1 câu (cho thấy dự đoán của cả 3 model) + upload CSV vẽ biểu đồ tỷ lệ &amp; <strong>WordCloud</strong> từ khóa khen/chê. (SV1: Teencode &amp; EDA | SV2: So sánh 3 thế hệ model | SV3: Streamlit Dashboard &amp; Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/16_nlp_with_rnns_and_attention_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch16 (NLP & Hugging Face)</a>
    <a href="https://github.com/vndee/bertvi-sentiment" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: bertvi-sentiment</a>
    <a href="https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🤗 HF: Vietnamese-Sentiment-visobert</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT13. Hệ thống Phát hiện Tin giả (Fake News) & Tin nhắn / Email Rác Lừa đảo</h4>
    <span style="background:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Trung bình | CPU/Colab</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Cảnh báo bài viết giật tít sai sự thật hoặc tin nhắn/email lừa đảo tài chính trên bộ <em>VFND (Vietnamese Fake News)</em> hoặc <em>SMS Spam / WELFake</em> (Kaggle).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> <code>TF-IDF (n-gram) + MultinomialNB / LogisticRegression / LinearSVC</code> <strong>vs</strong> <em>Hiện đại (CLO3):</em> <code>Bi-LSTM</code> hoặc <code>DistilBERT / PhoBERT</code>; kiểm tra loại bỏ <em>Data Leakage</em> (nhãn nguồn báo).</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit kiểm tra văn bản theo thời gian thực kèm tính năng <strong>tô màu (Highlight) những từ/cụm từ khiến mô hình cảnh báo rủi ro</strong>. (SV1: Làm sạch &amp; chống Data Leakage | SV2: Naive Bayes/SVM vs Bi-LSTM/BERT | SV3: UI Highlight &amp; Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/03_classification_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch03</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/16_nlp_with_rnns_and_attention_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch16 (RNN & Transformer)</a>
    <a href="https://github.com/AmirhosseinHonardoust/Fake-News-Detector" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Fake-News-Detector</a>
    <a href="https://github.com/muqadasejaz/Fake-News-Detection" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Fake-News-Detection</a>
  </div>
</div>

### Nhóm Lĩnh Vực 5: Dự Phòng & Nâng Cao — Chuỗi Thời Gian & Phát Hiện Bất Thường

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT14. [Dự phòng] Dự báo Chuỗi Thời gian Nhu cầu Điện / Thời tiết / Không khí (AQI)</h4>
    <span style="background:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: Trung bình | CPU/Colab</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Dự báo phụ tải điện năng, nhiệt độ hoặc chỉ số AQI trong 7–14 ngày tiếp theo dựa trên <em>Hourly Energy Consumption</em> / dữ liệu thời tiết Việt Nam.</li>
    <li><strong>Thuật toán bắt buộc:</strong> Chia tập Train/Val/Test <strong>đúng thứ tự thời gian</strong>. <em>Kinh điển (CLO2):</em> Tạo đặc trưng trễ (Lag features) + LinearRegression / RandomForest <strong>vs</strong> <em>Hiện đại (CLO3):</em> <code>GRU</code> / <code>LSTM</code> / <code>Conv1D (causal)</code> + khử mùa vụ bằng sai phân (Ch.15). Metric: <code>RMSE</code>, <code>MAE</code>, <code>MAPE</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> Dashboard Streamlit kết hợp Plotly chọn số bước dự báo tương lai (Multi-step) đối chiếu đường Thực tế vs ML vs LSTM. (SV1: Sai phân & Sliding Window | SV2: Lag-RF vs LSTM | SV3: Plotly UI & Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/15_processing_sequences_using_rnns_and_cnns_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch15 (RNN & CNN 1D)</a>
    <a href="https://github.com/harshitv804/Time-Series-Forecasting-LSTM-Streamlit" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Time-Series-LSTM-Streamlit</a>
  </div>
</div>

<div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
    <h4 style="margin:0; color:#1a73e8;">DT15. [Dự phòng] Phát hiện Gian lận Giao dịch Thẻ Tín dụng bằng Isolation Forest & Autoencoder</h4>
    <span style="background:#fef3c7; color:#92400e; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">Mức độ: TB–Khá | CPU/Colab</span>
  </div>
  <ul style="margin:0 0 12px 0; padding-left:20px; line-height:1.65;">
    <li><strong>Bối cảnh & Dữ liệu:</strong> Bài toán dữ liệu lệch cực đại trên <em>Credit Card Fraud Detection</em> (Kaggle — 284.807 giao dịch, chỉ 0.172% là gian lận).</li>
    <li><strong>Thuật toán bắt buộc:</strong> <em>Kinh điển (CLO2):</em> Logistic Regression (cân bằng trọng số) &amp; <code>IsolationForest</code> (Ch.09) <strong>vs</strong> <em>Hiện đại (CLO3):</em> Mạng <strong>Autoencoder</strong> (Ch.17) chỉ học trên giao dịch hợp lệ để bắt gian lận qua <em>Reconstruction Error</em>. Metric: <code>PR-AUC</code>, <code>Recall</code>, <code>F1</code>.</li>
    <li><strong>Demo Web (CLO4) & Phân công 3 SV:</strong> App Streamlit cho upload CSV giao dịch kèm thanh trượt chỉnh <strong>Ngưỡng sai số tái tạo (Threshold)</strong> xem biểu đồ phân bố bất thường. (SV1: RobustScaler &amp; EDA | SV2: IsolationForest vs Autoencoder | SV3: App Threshold UI &amp; Báo cáo).</li>
  </ul>
  <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:0.84rem;">
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/09_unsupervised_learning_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch09 (Anomaly Detection)</a>
    <a href="https://colab.research.google.com/github/tranthanhthangbmt/M-n-M-y-h-c_2026/blob/main/machineLearningWeb/TaiLieu/NotebookJupyter/17_autoencoders_gans_and_diffusion_models_VN.ipynb" target="_blank" style="background:#fef3c7; color:#92400e !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">📓 Colab Ch17 (Autoencoders)</a>
    <a href="https://github.com/sejalhadke/credit-card-fraud-detection-autoencoder" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: fraud-detection-autoencoder</a>
    <a href="https://github.com/prathamesh693/Credit-Card-Fraud-Detection-Using-Anomaly-Detection" target="_blank" style="background:#f1f5f9; color:#334155 !important; padding:5px 10px; border-radius:6px; text-decoration:none; font-weight:600;">🔗 GitHub: Anomaly-Detection</a>
  </div>
</div>

---

#### ** 💻 Hướng Dẫn GitHub & Code Mẫu Streamlit **

### 1. Phân Công Vai Trò & Quy Định GitHub (Chống Điểm F Rubric)

| Thành viên | Nhiệm vụ chính | Tệp tin phụ trách trên GitHub |
| :--- | :--- | :--- |
| **SV1 (Data & Leader)** | Thu thập & làm sạch dữ liệu, EDA, xây dựng bước tiền xử lý chống Data Leakage, quản lý tiến độ nhóm. | `data/`, `notebooks/01_eda_preprocessing.ipynb`, nhánh/commit tuần 1–2. |
| **SV2 (Modeling & Eval)** | Chạy thực nghiệm so sánh mô hình **Kinh điển (CLO2)** & **Hiện đại (CLO3)**, tối ưu tham số, lưu trọng số. | `notebooks/02_modeling_evaluation.ipynb`, `src/train.py`, thư mục `models/`. |
| **SV3 (App UI & Docs)** | Dựng Web App **Streamlit/Gradio** (`app.py`), triển khai tính năng mở rộng, định dạng Báo cáo chuẩn & Slide. | `app.py`, `requirements.txt`, `README.md`, thư mục `report/`. |

> [!WARNING]
> **Cấu trúc Repository GitHub chuẩn bắt buộc:**
> ```text
> IT24M_NhomXX_TenDeTai/
> ├── data/                 # Dataset hoặc hướng dẫn tải Kaggle trong README
> ├── notebooks/            # 01_eda_preprocessing.ipynb & 02_modeling_evaluation.ipynb
> ├── models/               # File model & pipeline đã lưu (.joblib hoặc .keras)
> ├── src/train.py          # Script huấn luyện độc lập tái lập kết quả
> ├── report/               # BaoCao_NhomXX.pdf & Slide_NhomXX.pdf
> ├── app.py                # Ứng dụng Web Demo (Streamlit / Gradio)
> ├── requirements.txt      # Danh sách thư viện cài đặt
> └── README.md             # Mô tả đề tài, ảnh chụp demo & hướng dẫn chạy
> ```

### 2. Code Khung Mẫu Đưa Mô Hình Từ Notebook Lên Web Streamlit

**Bước A — Đóng gói chung Tiền xử lý & Mô hình trong `src/train.py`** (tránh lỗi lúc demo quên `StandardScaler`):

```python
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

full_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])
full_pipeline.fit(X_train, y_train)
joblib.dump(full_pipeline, "models/best_pipeline.joblib")
```

**Bước B — Dựng Web Demo 2 tab trong `app.py`** (chạy bằng lệnh `streamlit run app.py`):

```python
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dự án Học máy - Nhóm XX", page_icon="🤖", layout="wide")
st.title("🤖 Hệ Thống Dự Báo Thông Minh — Lớp IT24M")

@st.cache_resource
def load_model():
    return joblib.load("models/best_pipeline.joblib")

model = load_model()
tab1, tab2 = st.tabs(["🔍 Dự báo đơn lẻ", "📂 Dự báo hàng loạt (CSV)"])

with tab1:
    c1, c2 = st.columns(2)
    f1 = c1.number_input("Đặc trưng 1", value=10.0)
    f2 = c2.slider("Đặc trưng 2", 1, 100, 50)
    if st.button("🚀 Chạy dự báo", type="primary"):
        df_in = pd.DataFrame([[f1, f2]], columns=["col_1", "col_2"])
        st.success(f"Kết quả: **{model.predict(df_in)[0]}**")

with tab2:
    up = st.file_uploader("Tải file CSV dữ liệu kiểm thử", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        st.dataframe(df.head())
        if st.button("Dự báo hàng loạt"):
            df["Du_Bao"] = model.predict(df)
            st.download_button("📥 Tải kết quả CSV", df.to_csv(index=False).encode("utf-8-sig"), "ket_qua.csv", "text/csv")
```

---

#### ** 📝 Báo Cáo, Slide & Đăng Ký Nhóm **

### 1. Quy Cách Viết Báo Cáo & Làm Slide Theo Đúng Rubric

> [!IMPORTANT]
> Theo `Phieu_cham_Hoc_may_1.docx`, báo cáo thiếu **Mục lục nội dung tự động**, **Mục lục Hình ảnh**, **Mục lục Bảng biểu**, **Danh mục cụm từ viết tắt**, hoặc trình bày hình/bảng thiếu chú thích sẽ bị đánh giá xuống **Mức D (4.0–5.4)** dù code chạy tốt!

- **Bố cục chuẩn Báo cáo (15–25 trang, Font Times New Roman 13pt):** Trang bìa ➔ Bảng phân công tỷ lệ % đóng góp ➔ Mục lục tự động ➔ Danh mục Hình ảnh, Bảng biểu, Thuật ngữ viết tắt ➔ **Chương 1:** Bài toán, Dữ liệu & EDA (CLO1) ➔ **Chương 2:** Lý thuyết thuật toán Kinh điển & Hiện đại + Metric (CLO2, CLO3) ➔ **Chương 3:** Thực nghiệm so sánh model, Phân tích sai số & Giao diện Web Demo (CLO4) ➔ **Chương 4:** Kết luận, Hạn chế & Hướng phát triển ➔ **Tài liệu tham khảo** (ghi rõ giáo trình, notebook & link GitHub tham khảo).
- **Cơ cấu Slide (12–14 slides) & Thời gian bảo vệ (10–12 phút):** SV1 trình bày Dữ liệu & EDA (2 phút) ➔ SV2 trình bày Thực nghiệm & So sánh Model (3 phút) ➔ SV3 **Demo trực tiếp Web App** + Kiến trúc hệ thống (4 phút) ➔ Kết luận & Hỏi đáp phản biện cá nhân (4–5 phút).

### 2. Bộ Câu Hỏi Phản Biện Mẫu (Đánh Giá Điểm Cá Nhân)
- **SV1 (Data):** *"Dữ liệu nhóm gặp vấn đề gì (missing, outlier, lệch lớp)? Vì sao không được `fit` bộ chuẩn hóa trước khi chia Train/Test?"*
- **SV2 (Model):** *"Mở code chỉ rõ mô hình Kinh điển và Hiện đại khác nhau thế nào? Vì sao chọn Metric này mà không chỉ dùng Accuracy?"*
- **SV3 (App & GitHub):** *"Thử nhập ca kiểm thử biên trực tiếp lên Web Demo? Mở tab Insights/Contributors trên GitHub chỉ rõ phần commit em đã làm?"*

---

<span id="dang-ky-nhom-google-sheet"></span>

### 3. 📊 Khu Vực Đăng Ký Nhóm Lớp IT24M (Google Sheet Chính Thức)

<div style="background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 10px; padding: 20px; margin-top: 12px;">
  <h4 style="margin-top: 0; color: #15803d;">📌 Hướng Dẫn Đăng Ký 12 Nhóm Trên Google Sheet</h4>
  <ol style="line-height: 1.75; color: #1e293b; margin-bottom: 14px;">
    <li><strong>Bước 1:</strong> Mở trang tính Google Sheet đăng ký của lớp bằng nút màu xanh bên dưới (chọn sheet <code>Dang_Ky_Nhom_IT24M</code>).</li>
    <li><strong>Bước 2:</strong> Chọn <strong>Mã Đề tài ở cột C</strong> từ danh sách xổ xuống (<code>DT01</code>–<code>DT15</code>) và kiểm tra cột E hiển thị <strong>"✅ Hợp lệ"</strong> (nếu báo đỏ bị trùng thì nhóm đăng ký sau vui lòng đổi sang đề tài còn trống ở sheet <code>Danh_Muc_15_De_Tai</code>).</li>
    <li><strong>Bước 3:</strong> Điền đầy đủ Họ tên + MSSV của 3 thành viên theo đúng vai trò (SV1 Data, SV2 Modeling, SV3 Web UI/Báo cáo) cùng <strong>Link GitHub Repository</strong> ngay trong Tuần 1.</li>
  </ol>
  <div style="display: flex; gap: 12px; flex-wrap: wrap;">
    <a href="https://docs.google.com/spreadsheets/d/1v7-I2I-ucRqnWNixaEf63J6XsHMiWEDQ/edit?usp=sharing&ouid=112119965222618060652&rtpof=true&sd=true" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 8px; background: #0f9d58; color: white !important; padding: 10px 18px; border-radius: 8px; font-weight: 600; text-decoration: none; box-shadow: 0 4px 12px rgba(15, 157, 88, 0.25);">
      📊 Mở Google Sheet Đăng Ký Nhóm &amp; Đề Tài (IT24M)
    </a>
    <a href="https://canvas.donga.edu.vn/courses/3022/assignments/87205" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 8px; background: #e11d48; color: white !important; padding: 10px 18px; border-radius: 8px; font-weight: 600; text-decoration: none; box-shadow: 0 4px 12px rgba(225, 29, 72, 0.25);">
      🎓 Nộp Báo Cáo Nhóm Lên Canvas (IT24M)
    </a>
  </div>
</div>

<!-- tabs:end -->

---

*Chúc các nhóm lớp IT24M hoàn thành xuất sắc dự án cuối kỳ — biến kiến thức từ các Notebook thực hành thành sản phẩm AI thực tiễn chất lượng!*
