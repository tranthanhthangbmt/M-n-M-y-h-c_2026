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

<div style="background: #f0f9ff; border-left: 4px solid #0284c7; padding: 12px 16px; border-radius: 6px; margin-bottom: 18px; font-size: 0.92rem; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
  <div><strong>📚 Chú thích:</strong> Nhấn nút <strong>📖 Xem chi tiết bài toán &amp; Yêu cầu</strong> ở mỗi thẻ để xem đặc tả Input/Output, tiền xử lý, kịch bản mô hình &amp; checklist bảo vệ.</div>
  <div style="display: flex; gap: 8px; flex-wrap: wrap;">
    <button type="button" class="dt-toggle-all-btn" data-action="open" style="background:#0284c7; color:#fff; border:none; padding:6px 12px; border-radius:6px; font-size:0.82rem; font-weight:600; cursor:pointer;">📖 Mở tất cả chi tiết</button>
    <button type="button" class="dt-toggle-all-btn" data-action="close" style="background:#e2e8f0; color:#334155; border:none; padding:6px 12px; border-radius:6px; font-size:0.82rem; font-weight:600; cursor:pointer;">🔼 Thu gọn tất cả</button>
  </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt01-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt01-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Hồi quy (Supervised Regression).</li>
          <li><strong>Đầu vào (X):</strong> Diện tích đất/sử dụng (m²), quận/huyện, số tầng, số phòng ngủ, mặt tiền, đường trước nhà, loại giấy tờ pháp lý.</li>
          <li><strong>Đầu ra (y):</strong> Giá nhà ước lượng (tỷ VNĐ) kèm khoảng dự báo và mức đơn giá trung bình (triệu/m²).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>Vietnam Housing Dataset</em> (Kaggle ~30.000 dòng) hoặc dữ liệu Đà Nẵng/Hà Nội tự lọc sạch.</li>
          <li><strong>Bắt buộc xử lý:</strong> Lọc giá ảo / outliers bằng phân vị (IQR/1%–99%), tách chuỗi đơn vị (m², tầng, triệu/tỷ), xử lý thiếu bằng <code>SimpleImputer</code>, mã hóa <code>OneHotEncoder</code> cho Quận/Pháp lý và chuẩn hóa <code>StandardScaler</code> nằm gọn trong <code>ColumnTransformer</code>.</li>
          <li><strong>Feature Engineering:</strong> Tạo ít nhất 1 biến mới (VD: <code>diện_tích_sử_dụng = diện_tích * số_tầng</code> hoặc giá trung bình theo quận).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển:</strong> <code>LinearRegression</code>, <code>Ridge</code>, <code>DecisionTreeRegressor</code>.</li>
          <li><strong>Hiện đại:</strong> <code>RandomForestRegressor</code> (tinh chỉnh <code>GridSearchCV</code>), <code>GradientBoostingRegressor</code> và/hoặc <code>MLPRegressor / Keras MLP</code>.</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> Bảng so sánh <code>RMSE</code>, <code>MAE</code>, <code>R²</code> + biểu đồ <em>Residual Plot</em> &amp; <em>Actual vs Predicted</em> + top 10 đặc trưng quan trọng nhất.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> (1) Form nhập thông số căn nhà tiếng Việt (tránh nhập số âm/0); (2) Hiển thị giá dự báo + biểu đồ <em>Feature Importance</em> giải thích vì sao giá cao/thấp; (3) Biểu đồ so sánh giá trung bình các quận.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Nhà ngoại ô diện tích nhỏ vs Nhà mặt tiền trung tâm nhiều tầng — kiểm tra dự báo không ra giá âm.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Pipeline tiền xử lý + model đóng gói chung trong 1 file <code>.joblib</code> (SV3 không tự chuẩn hóa lại thủ công trong <code>app.py</code>).</li>
        <li>Có bảng đối chứng ít nhất 4 thuật toán trên cùng tập Test và giải thích lý do mô hình thắng.</li>
        <li>GitHub Repo có commit hàng tuần của đủ 3 thành viên (SV1 EDA/Outliers, SV2 Modeling, SV3 Streamlit/Báo cáo).</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt02-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt02-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân lớp nhị phân mất cân bằng (Imbalanced Binary Classification).</li>
          <li><strong>Đầu vào (X):</strong> Thời gian sử dụng (<code>tenure</code>), loại hợp đồng (Tháng/1 năm/2 năm), cước tháng (<code>MonthlyCharges</code>), dịch vụ Internet/Bảo mật, phương thức thanh toán...</li>
          <li><strong>Đầu ra (y):</strong> Nhãn <code>Rời bỏ (Churn = Yes/No)</code>, xác suất rủi ro (%) và phân tầng mức cảnh báo (Thấp / Trung bình / Cao).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>Telco Customer Churn</em> (IBM/Kaggle — 7.043 khách hàng, 21 cột; tỷ lệ Churn ~26.5%).</li>
          <li><strong>Bắt buộc xử lý:</strong> Ép kiểu <code>TotalCharges</code> (chứa chuỗi rỗng <code>" "</code> gây lỗi nếu không chuyển sang numeric &amp; Impute), bỏ cột ID <code>customerID</code>, chia <code>train_test_split(..., stratify=y)</code>, so sánh trước/sau xử lý lệch lớp bằng <code>class_weight='balanced'</code> hoặc <code>SMOTE</code> (chỉ áp dụng trên tập Train qua <code>imblearn.Pipeline</code>).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển:</strong> <code>LogisticRegression</code>, <code>SVC(probability=True)</code>, <code>DecisionTreeClassifier</code>.</li>
          <li><strong>Hiện đại:</strong> <code>RandomForestClassifier</code> (GridSearchCV), <code>GradientBoostingClassifier</code> hoặc <code>MLP</code> Keras.</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> Giải thích vì sao ưu tiên <strong>Recall</strong> (không bỏ sót khách sắp rời) bên cạnh <code>F1-Score</code> &amp; <code>ROC-AUC</code>; vẽ <em>Confusion Matrix</em> &amp; đường cong <em>ROC / Precision-Recall</em>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App (2 Tab bắt buộc):</strong> Tab 1 dự báo 1 khách hàng + gợi ý chính sách giữ chân; Tab 2 cho <strong>upload CSV hàng loạt</strong>, lọc Top khách hàng có xác suất Churn ≥ 70% và nút tải file kết quả.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Khách dùng hợp đồng theo tháng + cước cao + tenure thấp so với khách hợp đồng 2 năm.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Không để xảy ra Data Leakage khi dùng SMOTE (chỉ oversample trên Train, giữ nguyên phân bố Test).</li>
        <li>Tính năng Upload CSV hàng loạt chạy mượt và xuất được file kết quả <code>ket_qua_churn.csv</code>.</li>
        <li>Có lịch sử commit thật của 3 SV và bảng so sánh Recall/F1 trước-sau xử lý mất cân bằng.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt03-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt03-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân lớp nhị phân hỗ trợ ra quyết định tài chính (Credit Risk Classification).</li>
          <li><strong>Đầu vào (X):</strong> Thu nhập người vay/đồng vay, số tiền xin vay, kỳ hạn vay, lịch sử tín dụng (<code>Credit_History</code>), tình trạng việc làm, tài sản thế chấp/khu vực.</li>
          <li><strong>Đầu ra (y):</strong> Khuyến nghị <code>Duyệt vay / Từ chối</code>, xác suất trả nợ đúng hạn (%) và các yếu tố chính khiến hồ sơ bị đánh dấu rủi ro.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>Loan Approval Prediction</em> / <em>German Credit</em> (Kaggle).</li>
          <li><strong>Bắt buộc xử lý:</strong> Xử lý missing values bằng <code>SimpleImputer(median/most_frequent)</code>, xử lý phân phối lệch phải của thu nhập/khoản vay (<code>np.log1p</code>), tạo đặc trưng mới có ý nghĩa nghiệp vụ như <code>Total_Income</code>, <code>Loan_to_Income</code>, <code>EMI</code> (tiền trả hàng tháng).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển:</strong> <code>LogisticRegression</code>, <code>KNeighborsClassifier</code>, <code>DecisionTreeClassifier</code>.</li>
          <li><strong>Hiện đại:</strong> <code>RandomForestClassifier</code>, <code>ExtraTreesClassifier</code> và <code>Deep MLP</code> (Keras Chương 11 dùng <code>BatchNormalization</code> + <code>Dropout</code>).</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> Phân tích <em>Precision-Recall Trade-off</em> theo ngưỡng xác suất (Threshold Tuning), <code>F1</code>, <code>ROC-AUC</code> và so sánh sai số loại I (duyệt nhầm nợ xấu) vs loại II (từ chối khách tốt).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Form thẩm định hồ sơ tự động tính tỷ lệ <code>Nợ / Thu nhập</code>, có <strong>thanh trượt điều chỉnh ngưỡng quyết định (0.3 – 0.8)</strong> theo khẩu vị rủi ro ngân hàng và giải thích lý do từ chối cụ thể.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Thu nhập rất cao nhưng <code>Credit_History = 0</code> (nợ xấu cũ) hoặc vay vượt quá 5 lần thu nhập năm.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Thử nghiệm thực tế tác động của ngưỡng quyết định (Threshold) ngay trên giao diện Streamlit lúc demo.</li>
        <li>So sánh rõ MLP Keras (BatchNorm/Dropout) với Random Forest &amp; Logistic Regression trên cùng tập Test.</li>
        <li>Đảm bảo các biến tỷ lệ tự tạo trong Pipeline đồng nhất 100% giữa lúc train và lúc nhận input trên web.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt04-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt04-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân lớp nhị phân y tế cho 2 bệnh lý độc lập (Tim mạch &amp; Tiểu đường).</li>
          <li><strong>Đầu vào (X):</strong> Tim mạch (tuổi, giới tính, kiểu đau ngực <code>cp</code>, huyết áp nghỉ, cholesterol, nhịp tim tối đa...); Tiểu đường (số lần mang thai, Glucose, huyết áp, Insulin, BMI, tuổi).</li>
          <li><strong>Đầu ra (y):</strong> Nguy cơ <code>Nguy cơ cao / Thấp</code>, xác suất mắc bệnh (%) kèm bảng đối chiếu các chỉ số vượt ngưỡng an toàn y khoa.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>Heart Disease UCI</em> (303 mẫu, 13 đặc trưng) &amp; <em>Pima Indians Diabetes</em> (768 mẫu, 8 đặc trưng).</li>
          <li><strong>Bắt buộc xử lý:</strong> Phát hiện &amp; thay thế các <strong>giá trị <code>0</code> bất hợp lý về mặt y học</strong> trong bộ Diabetes (Glucose=0, Huyết áp=0, BMI=0, Insulin=0) thành <code>NaN</code> rồi dùng <code>SimpleImputer(median)</code> bên trong Pipeline; áp dụng <code>cross_val_score</code> (k-fold) vì kích thước tập dữ liệu vừa/nhỏ.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển:</strong> <code>KNeighborsClassifier</code> (vẽ biểu đồ chọn <em>k</em>), <code>LogisticRegression</code>, <code>SVC</code>.</li>
          <li><strong>Hiện đại:</strong> <code>RandomForestClassifier</code>, <code>VotingClassifier</code> (Chương 7) và mạng <code>Keras ANN</code> (Chương 10).</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> Giải thích trọng tâm tại sao y tế ưu tiên <strong>Recall (Sensitivity)</strong> để giảm âm tính giả bỏ sót ca bệnh; kèm <code>F1</code>, <code>ROC-AUC</code>, <em>Confusion Matrix</em>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Giao diện Streamlit đa trang/tab tiếng Việt (Tab Tim mạch, Tab Tiểu đường, Tab Giải thích chỉ số); hiển thị <strong>biểu đồ cột hoặc Radar</strong> so sánh chỉ số người dùng với ngưỡng chuẩn bình thường + lời khuyên tham khảo bác sĩ.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Chỉ số đường huyết sát ngưỡng tiểu đường (~126 mg/dL) và cholesterol cao ở người trẻ vs lớn tuổi.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Chứng minh được việc xử lý giá trị <code>0</code> sai y khoa ở bộ Diabetes cải thiện chất lượng mô hình trong Notebook 1.</li>
        <li>App hoàn chỉnh tiếng Việt, ghi rõ cảnh báo miễn trừ trách nhiệm y tế ("Chỉ hỗ trợ sàng lọc tham khảo").</li>
        <li>Hai pipeline riêng biệt (<code>heart_pipeline.joblib</code>, <code>diabetes_pipeline.joblib</code>) hoạt động ổn định.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt05-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt05-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Kết hợp Hồi quy (dự báo điểm tổng kết) &amp; Phân lớp (cảnh báo Đạt / Nguy cơ rớt môn).</li>
          <li><strong>Đầu vào (X):</strong> Chuyên cần/số buổi nghỉ học (<code>absences</code>), thời gian tự học, điểm quá trình/giữa kỳ (<code>G1</code>, <code>G2</code>), số lần nợ môn trước đó (<code>failures</code>), hỗ trợ học tập...</li>
          <li><strong>Đầu ra (y):</strong> Điểm dự kiến <code>G3</code> (thang 20 hoặc quy đổi thang 10) + nhãn cảnh báo <code>Đạt / Cần hỗ trợ / Nguy cơ cao</code>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>UCI Student Performance</em> (<code>student-mat.csv</code>/<code>student-por.csv</code>) hoặc <em>Students' Dropout &amp; Academic Success</em>.</li>
          <li><strong>Bắt buộc xử lý:</strong> Thực nghiệm 2 kịch bản để trả lời câu hỏi thực tế: (Kịch bản A) Có điểm giữa kỳ <code>G1, G2</code> và (Kịch bản B) <strong>Cảnh báo sớm ngay đầu kỳ không dùng G1, G2</strong>! Phân tích tương quan và mã hóa các biến phân loại học đường.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển:</strong> <code>LinearRegression</code>, <code>DecisionTreeClassifier/Regressor</code> — bắt buộc xuất sơ đồ cây (<code>plot_tree</code> / <code>export_text</code> Ch.06) để đọc thành luật "Nếu-Thì" dễ hiểu cho cố vấn học tập!</li>
          <li><strong>Hiện đại:</strong> <code>RandomForest</code>, <code>GradientBoosting</code> / <code>MLP</code>.</li>
          <li><strong>Metric bắt buộc:</strong> <code>RMSE</code>, <code>R²</code> (cho bài toán điểm số) &amp; <code>Recall</code>, <code>F1-Score</code> (cho nhãn cảnh báo SV yếu).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App (Dashboard Cố vấn học tập):</strong> Cho phép nhập 1 SV hoặc tải lên bảng điểm CSV cả lớp ➔ Tự động tô đỏ nhóm SV nguy cơ rớt môn, thống kê tỷ lệ % lớp và gợi ý yếu tố cần can thiệp (vắng nhiều, thiếu giờ tự học...).</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Sinh viên vắng >15 buổi dù điểm G1 trung bình; sinh viên vắng 0 buổi nhưng nợ môn trước.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Trong báo cáo phải có hình ảnh cây quyết định trực quan và phân tích so sánh khi bỏ <code>G1, G2</code>.</li>
        <li>App hỗ trợ cả đánh giá cá nhân và lọc danh sách CSV hàng loạt cho Cố vấn học tập.</li>
        <li>Lịch sử GitHub thể hiện rõ phần EDA, phần mô hình (hồi quy + phân lớp) và phần giao diện của 3 thành viên.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt06-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt06-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Học không giám sát — Gom cụm phân khúc khách hàng (Unsupervised Clustering).</li>
          <li><strong>Đầu vào (X):</strong> Lịch sử hóa đơn bán lẻ (<code>CustomerID</code>, <code>InvoiceNo</code>, <code>InvoiceDate</code>, <code>Quantity</code>, <code>UnitPrice</code>) chuyển thành 3 chỉ số <strong>RFM</strong>: Recency (số ngày từ lần mua cuối), Frequency (tần suất mua), Monetary (tổng chi tiêu).</li>
          <li><strong>Đầu ra (y):</strong> Nhãn cụm tương ứng chân dung hành vi (VD: VIP, Trung thành, Sắp rời bỏ, Khách mới/Vãng lai).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>UCI Online Retail Dataset</em> (~541.000 dòng hóa đơn; tổng hợp lại còn ~4.300 khách hàng).</li>
          <li><strong>Bắt buộc xử lý:</strong> Loại bỏ dòng thiếu <code>CustomerID</code>, loại bỏ hóa đơn hủy (<code>InvoiceNo</code> bắt đầu bằng <code>'C'</code> hoặc <code>Quantity &lt;= 0</code>, <code>UnitPrice &lt;= 0</code>), lọc ngoại lai mua sỉ bất thường, biến đổi log (<code>np.log1p</code>) trị phân phối lệch phải rồi mới <code>StandardScaler</code>!</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Giảm chiều &amp; Trực quan (Ch.08):</strong> Dùng <code>PCA</code> chiếu dữ liệu RFM lên không gian 2D/3D để vẽ ranh giới cụm.</li>
          <li><strong>So sánh 3 thuật toán gom cụm (Ch.09):</strong> <code>K-Means</code> vs <code>DBSCAN</code> (tìm khách hàng ngoại lai nhiễu) vs <code>GaussianMixture (GMM)</code>.</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> Vẽ đường cong <strong>Elbow (Inertia)</strong> &amp; biểu đồ thanh <strong>Silhouette Score</strong> (Ch.09) để chứng minh lý do chọn số cụm tối ưu <code>K</code>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Upload file CSV hóa đơn (hoặc chọn bộ mẫu), thanh trượt chọn số cụm <code>K</code>, vẽ đồ thị cụm <strong>3D Plotly xoay tương tác</strong>, bảng thống kê trung bình R-F-M từng cụm kèm chiến lược Marketing gợi ý + form nhập R, F, M cho 1 khách mới để xem thuộc cụm nào.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Khách chỉ mua 1 lần giá trị rất lớn (khách buôn) vs khách mua nhiều lần giá trị nhỏ.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Giải thích được vì sao phải loại hóa đơn âm/hủy và log-transform trước khi chạy K-Means (nhạy với ngoại lai &amp; tỷ lệ).</li>
        <li>Có bảng đối chứng K-Means, DBSCAN và GMM kèm nhận xét đặc điểm từng phân khúc kinh doanh.</li>
        <li>Giao diện Plotly 3D chạy mượt và có nút tải danh sách khách hàng đã gắn nhãn phân khúc.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt07-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt07-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Hệ gợi ý dựa trên nội dung &amp; phân cụm ngữ nghĩa (Content-Based &amp; Hybrid Recommender).</li>
          <li><strong>Đầu vào (X):</strong> Tên phim/sản phẩm người dùng yêu thích, metadata gồm thể loại (<code>genres</code>), từ khóa (<code>keywords</code>), diễn viên chính, đạo diễn và tóm tắt nội dung (<code>overview</code>).</li>
          <li><strong>Đầu ra (y):</strong> Danh sách Top 5–10 phim/sản phẩm tương đồng nhất kèm điểm tương đồng (%), thể loại và poster/mô tả.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>TMDB 5000 Movie Dataset</em> hoặc <em>MovieLens 100k</em> (hoặc kết hợp dữ liệu sản phẩm/sách Tiki).</li>
          <li><strong>Bắt buộc xử lý:</strong> Parse chuỗi JSON bằng <code>ast.literal_eval</code> (lấy Top 3 diễn viên + Đạo diễn), ghép họ tên thành token liền (VD: <code>ChristopherNolan</code> để không bị nhầm trùng họ/tên), bỏ stopwords, kết hợp cột <code>tags</code> sạch trước khi vector hóa.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển (CLO2):</strong> <code>CountVectorizer</code> / <code>TfidfVectorizer</code> + <code>Cosine Similarity</code> kết hợp giảm chiều <code>TruncatedSVD</code> (Chương 8) đánh giá tốc độ &amp; dung lượng RAM.</li>
          <li><strong>Hiện đại (CLO3):</strong> Biểu diễn mô tả bằng Sentence Embedding (<code>sentence-transformers</code> Chương 16) + phân cụm <code>K-Means</code> (Chương 9) để gợi ý theo ngữ nghĩa câu thay vì trùng lặp đúng từ khóa!</li>
          <li><strong>Đánh giá:</strong> Đo lường thời gian truy vấn, tỷ lệ khớp thể loại (Precision@K theo thể loại) và so sánh định tính cùng 1 phim đầu vào.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Ô tìm kiếm có gợi ý tên phim (autocomplete), công tắc <strong>chuyển đổi trực tiếp giữa TF-IDF vs Embedding</strong> để thấy sự khác biệt kết quả, lọc theo thể loại / điểm đánh giá tối thiểu.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Phim có tiêu đề trùng nhau hoặc mô tả ngắn — kiểm tra không bị gợi ý lại chính phim đang tìm.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Ma trận tương đồng / vector Embedding được tính trước và lưu gọn (<code>.joblib</code>/<code>.npy</code>), app khởi động dưới 3 giây.</li>
        <li>Trình bày được ưu-nhược điểm giữa khớp từ khóa TF-IDF và hiểu ngữ nghĩa Sentence Embedding (bài toán đồng nghĩa).</li>
        <li>Giao diện thân thiện, trực quan và đủ commit của cả 3 thành viên.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt08-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt08-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân lớp ảnh đa lớp trong Thị giác máy tính (Multiclass Image Classification).</li>
          <li><strong>Đầu vào (X):</strong> Ảnh chụp lá cây trồng RGB (ví dụ: Cà chua / Lúa / Khoai tây — chuẩn hóa kích thước <code>224×224</code>).</li>
          <li><strong>Đầu ra (y):</strong> Tên bệnh tiếng Việt (hoặc Lá khỏe mạnh), Top-3 xác suất dự đoán (%) + bản đồ nhiệt <strong>Grad-CAM</strong> chỉ rõ vùng đốm bệnh + gợi ý cách chăm sóc.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> Chọn lọc <strong>5–10 lớp bệnh rõ ràng</strong> của 1–2 loại cây từ bộ <em>PlantVillage</em> (~3.000–6.000 ảnh để huấn luyện vừa trong 10–15 phút trên Google Colab Free).</li>
          <li><strong>Bắt buộc xử lý:</strong> Chia tách <code>Train / Val / Test</code> chuẩn xác (tránh rò rỉ ảnh trùng), áp dụng Data Augmentation (lật ngang/dọc, xoay nhẹ, zoom, độ sáng) và đúng hàm <code>preprocess_input</code> cho từng backbone Transfer Learning!</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển/Baseline (CLO2):</strong> Trích chọn đặc trưng màu HSV + kết cấu (hoặc flatten ảnh sau resize nhỏ) đưa qua <code>SVM</code> / <code>RandomForest</code> (hoặc MLP Ch.10) để làm chuẩn so sánh.</li>
          <li><strong>Hiện đại (CLO3):</strong> So sánh <code>Custom CNN</code> tự thiết kế vs Transfer Learning <code>MobileNetV2</code> / <code>ResNet50</code> (2 pha: đóng băng backbone ➔ mở khóa fine-tune learning rate nhỏ như Ch.14).</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> <code>Accuracy</code>, <code>Precision/Recall/F1</code> từng lớp, đường cong <em>Training/Val Loss &amp; Accuracy</em>, <em>Confusion Matrix</em> &amp; giải thích trực quan <strong>Grad-CAM</strong>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Upload ảnh lá cây (kèm 3–5 ảnh mẫu test sẵn), hiển thị song song <strong>Ảnh gốc</strong> &amp; <strong>Ảnh Grad-CAM</strong> đè lên vùng bệnh, biểu đồ Top-3 xác suất và khuyến nghị xử lý tiếng Việt.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Ảnh chụp lá cây ngoài thực tế có nền phức tạp hoặc ảnh lá khỏe mạnh có bụi bẩn nhẹ.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Giải thích được vì sao Transfer Learning (<code>MobileNetV2</code>/<code>ResNet50</code>) vượt trội hơn Baseline thủ công và ít overfitting hơn Custom CNN nhỏ.</li>
        <li>Chạy được suy luận Grad-CAM trực tiếp ngay trong app Streamlit (không phải gắn ảnh tĩnh chụp sẵn!).</li>
        <li>Nộp kèm notebook huấn luyện trên Colab GPU (<code>.ipynb</code>) và file model đã lưu (<code>.keras</code>) có thể tải lại chạy trên CPU.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt09-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt09-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân loại ảnh rác thải tại nguồn đa lớp (Multi-class Classification).</li>
          <li><strong>Đầu vào (X):</strong> Ảnh rác thải sinh hoạt (upload file ảnh hoặc chụp trực tiếp từ webcam <code>st.camera_input</code>).</li>
          <li><strong>Đầu ra (y):</strong> Nhãn loại rác (Nhựa, Giấy, Bìa carton, Kim loại, Thủy tinh, Rác khác) + độ tin cậy (%) + chỉ dẫn <strong>Màu thùng rác phân loại</strong> &amp; cách xử lý trước khi bỏ rác.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>TrashNet</em> (~2.527 ảnh, 6 lớp — nhẹ, huấn luyện nhanh) hoặc <em>Garbage Classification</em> Kaggle; <strong>bắt buộc tự chụp thêm 50–100 ảnh rác thực tế tại Việt Nam</strong> làm tập kiểm thử thực địa!</li>
          <li><strong>Bắt buộc xử lý:</strong> Xây dựng pipeline <code>tf.data</code> (<code>image_dataset_from_directory</code>, <code>cache()</code>, <code>prefetch()</code> Ch.13), cân bằng trọng số nếu số ảnh giữa các lớp chênh lệch và bổ sung Data Augmentation (xoay góc, cắt ngẫu nhiên, đổi ánh sáng).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển (CLO2):</strong> Trích chọn đặc trưng màu RGB/HSV Histogram + <code>SVM</code> hoặc <code>RandomForestClassifier</code>.</li>
          <li><strong>Hiện đại (CLO3):</strong> <code>Custom CNN</code> (3–4 lớp Conv2D + BatchNorm + Dropout) <strong>vs</strong> <code>MobileNetV2</code> / <code>EfficientNetB0</code> Transfer Learning (2 bước: feature extraction + fine-tune Ch.14).</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> <code>Accuracy</code>, <code>F1-macro</code>, <em>Confusion Matrix</em> phân tích cặp rác dễ nhầm (ví dụ: chai nhựa trong suốt vs chai thủy tinh).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Có 2 chế độ nhập ảnh: <strong>Tải ảnh lên</strong> &amp; <strong>Chụp trực tiếp qua Webcam</strong> (<code>st.camera_input</code>); hiển thị card màu phân loại thùng rác (Xanh dương / Xanh lá / Xám) và cảnh báo khi xác suất cao nhất &lt; 55% ("Chưa chắc chắn — đề nghị chụp lại gần hơn").</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Vỏ chai nhựa bị bóp méo, lon nước ngọt chụp nghiêng, nền bàn học hơi tối.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Demo trực tiếp bằng <strong>đồ vật rác thật trước Webcam</strong> (hoặc ảnh nhóm tự chụp tại Việt Nam) ngay tại buổi bảo vệ.</li>
        <li>Đo và giải thích được độ chênh lệch Accuracy giữa tập Test gốc (TrashNet) và tập ảnh tự chụp thực tế.</li>
        <li>Lịch sử GitHub minh bạch giữa SV1 (dữ liệu &amp; ảnh tự chụp), SV2 (so sánh model) và SV3 (Streamlit Camera App).</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt10-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt10-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Nhận diện &amp; phân loại biển báo giao thông đa lớp phục vụ ADAS.</li>
          <li><strong>Đầu vào (X):</strong> Ảnh biển báo giao thông (chuẩn hóa về kích thước thống nhất, ví dụ <code>32×32</code> / <code>64×64</code> hoặc <code>96×96</code> cho MobileNet).</li>
          <li><strong>Đầu ra (y):</strong> Nhóm &amp; tên biển báo (Cấm, Nguy hiểm, Hiệu lệnh...), ý nghĩa chấp hành và mức xử phạt tham khảo theo quy chuẩn Việt Nam.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> Bộ <em>GTSRB</em> (~39.000 ảnh train, 43 lớp; có thể chọn 15–20 biển phổ biến hoặc đủ 43 lớp) + ảnh test biển báo thực tế Việt Nam tương đồng (Dừng lại, Cấm đi ngược chiều, Giới hạn tốc độ...).</li>
          <li><strong>Bắt buộc xử lý:</strong> Vẽ biểu đồ phân bố số ảnh giữa các lớp để chứng minh <strong>mất cân bằng lớp nghiêm trọng</strong> trong GTSRB (lớp nhiều &gt;2.000 ảnh, lớp ít ~210 ảnh) ➔ xử lý bằng Augmentation thông minh <strong>chú ý không lật ngang (no horizontal flip)</strong> biển mũi tên rẽ trái/phải!</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển (CLO2):</strong> Trích đặc trưng hình học biên <strong>HOG</strong> (<em>Histogram of Oriented Gradients</em>) + <code>LinearSVC</code> / <code>RandomForestClassifier</code>.</li>
          <li><strong>Hiện đại (CLO3):</strong> <code>Deep CNN</code> (Conv2D + BatchNorm + MaxPool + Dropout) <strong>vs</strong> <code>MobileNetV2</code> Transfer Learning.</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> <code>Accuracy</code>, <code>F1-weighted / F1-macro</code> (tránh bị Accuracy che giấu lỗi ở lớp ít mẫu) &amp; Top cặp biển báo dễ nhầm trong Confusion Matrix (VD: Tốc độ 30 vs 50 vs 80).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Tải ảnh biển báo &amp; tích hợp <strong>Thanh giả lập điều kiện bất lợi (làm mờ chuyển động, giảm độ sáng ban đêm, nhiễu hạt)</strong> để kiểm thử trực tiếp độ bền của CNN vs SVM-HOG; hiển thị cảnh báo luật tiếng Việt.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Biển báo bị xoay nghiêng 10–15°, ánh sáng yếu ban đêm, biển giới hạn tốc độ có chữ số gần giống nhau.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Giải thích được bài học miền dữ liệu: <em>"Tại sao KHÔNG được lật ngang ảnh khi Augment bài toán biển báo rẽ trái/phải?"</em>.</li>
        <li>Chạy thử bộ lọc làm mờ/tối ảnh trên Streamlit và đối chứng kết quả nhận diện giữa 2 mô hình.</li>
        <li>File model &amp; bảng ánh xạ <code>class_id ➔ tên biển báo tiếng Việt</code> đồng bộ sạch sẽ trong Repo GitHub.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt11-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt11-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Chọn 1 trong 2 nhánh chuyên sâu:</strong></li>
          <li><strong>Nhánh A (Y tế — X-Quang Viêm phổi):</strong> Input là ảnh X-quang ngực; Output là phân loại <code>Bình thường / Viêm phổi</code> + xác suất + vùng phổi mờ <strong>Grad-CAM</strong>.</li>
          <li><strong>Nhánh B (Object Detection — YOLOv8):</strong> Input là ảnh/video camera giao thông hoặc công trường; Output là tọa độ Bounding Box đếm xe cộ / cảnh báo không đội mũ bảo hộ theo thời gian thực.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nhánh A:</strong> Bộ <em>Chest X-Ray Images (Pneumonia)</em> Kaggle (5.863 ảnh, tập Train lệch ~3:1 về lớp Viêm phổi; tập Val gốc chỉ có 16 ảnh nên <strong>bắt buộc gộp lại và chia lại tỷ lệ Val chuẩn</strong> để tránh đánh giá sai!).</li>
          <li><strong>Nhánh B:</strong> Dataset Roboflow / tự gán nhãn ~300–500 ảnh đối tượng thực tế định dạng YOLO (<code>images/ + labels/*.txt</code>), tách rõ tập kiểm thử video thực địa.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Nhánh A:</strong> Đối chứng <code>PCA + SVM/MLP</code> (Kinh điển) vs <code>Custom CNN</code> &amp; <code>DenseNet121/ResNet50</code> + <code>class_weight</code>. Metric: <strong>Recall (Sensitivity)</strong>, <code>F1</code>, <code>ROC-AUC</code>.</li>
          <li><strong>Nhánh B:</strong> Đối chứng phương pháp cổ điển (<code>Haar Cascade / HOG+SVM</code>) vs <code>YOLOv8n / YOLOv8s</code> (fine-tune từ trọng số COCO). Metric: <code>mAP@0.5</code>, <code>Precision</code>, <code>Recall</code>, tốc độ suy luận <code>FPS</code>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Thanh trượt chỉnh ngưỡng tin cậy (<code>Confidence Threshold</code>) và <code>IoU</code> (nếu chọn YOLOv8) hoặc xem lớp nhiệt Grad-CAM (nếu chọn X-quang); hỗ trợ thống kê đếm số lượng đối tượng &amp; xuất ảnh/báo cáo kết quả.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Ảnh X-quang chụp lệch/mờ nhẹ (Nhánh A) hoặc khung hình nhiều xe chồng lấp nhau (Nhánh B).</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Xác nhận rõ nhóm chọn Nhánh A hay Nhánh B ngay khi đăng ký Tuần 1 trên Google Sheet.</li>
        <li>Nhánh A phải chứng minh xử lý lại tập Validation 16 ảnh gốc; Nhánh B phải có bảng đo <code>mAP@0.5</code> &amp; <code>FPS</code> giữa các phiên bản.</li>
        <li>Demo trực tiếp ảnh/video mới chưa từng thấy trong tập Train.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt12-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt12-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân loại sắc thái cảm xúc văn bản tiếng Việt (Sentiment Classification — 2 hoặc 3 lớp).</li>
          <li><strong>Đầu vào (X):</strong> Câu bình luận sản phẩm TMĐT hoặc đánh giá môn học của sinh viên (tiếng Việt có dấu/không dấu, chứa teencode, emoji).</li>
          <li><strong>Đầu ra (y):</strong> Nhãn <code>Tích cực / Trung lập / Tiêu cực</code> kèm xác suất tự tin (%) và tổng hợp từ khóa nổi bật.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> Bộ <em>UIT-VSFC</em> (~16.000 phản hồi SV tiếng Việt) hoặc <em>AIVIVN / Shopee Reviews Vietnamese</em>.</li>
          <li><strong>Bắt buộc xử lý (đặc thù tiếng Việt):</strong> Xây dựng từ điển chuẩn hóa teencode (<code>"ko"/"k" ➔ "không"</code>, <code>"đc" ➔ "được"</code>, <code>"sp" ➔ "sản phẩm"</code>, <code>"okela"</code>...), chuẩn hóa chữ lặp ký tự (<code>"đẹpppp" ➔ "đẹp"</code>), xử lý dấu thanh &amp; emoji trước khi tách từ (<code>underthesea</code> / <code>pyvi</code> cho mô hình cổ điển).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm 3 Thế hệ &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Thế hệ 1 — Kinh điển (CLO2):</strong> <code>TfidfVectorizer</code> (word 1–2 gram) + <code>LogisticRegression</code> / <code>LinearSVC</code>.</li>
          <li><strong>Thế hệ 2 — RNN (CLO3 Ch.16):</strong> <code>TextVectorization</code> + <code>Embedding(mask_zero=True)</code> + <code>Bidirectional(GRU/LSTM)</code> trong Keras.</li>
          <li><strong>Thế hệ 3 — Transformer (CLO3 Ch.16):</strong> Đánh giá/Fine-tune <code>PhoBERT</code> hoặc <code>ViSoBERT</code> (Hugging Face). Metric: <code>F1-macro</code>, <code>Accuracy</code>, <em>Confusion Matrix</em>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> (1) Tab nhập 1 câu bình luận ➔ hiển thị câu sau chuẩn hóa teencode &amp; <strong>bảng so sánh kết quả của cả 3 mô hình</strong>; (2) Tab upload file CSV đánh giá sản phẩm ➔ vẽ <strong>Biểu đồ tròn Khen/Chê</strong> &amp; <strong>WordCloud</strong> lý do khách phàn nàn.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Câu có từ phủ định hoặc mỉa mai (VD: <em>"Giao hàng nhanh nhưng sản phẩm dùng đc 1 hôm hỏng rồi"</em>, <em>"ko chê vào đâu đc"</em>).</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Chứng minh bộ chuẩn hóa teencode thực sự cải thiện độ chính xác trên các câu bình luận đời thực có chữ viết tắt.</li>
        <li>Thử nghiệm ngay câu phủ định kép / châm biếm để thấy hạn chế của Bag-of-Words TF-IDF so với ngữ cảnh Transformer.</li>
        <li>App chạy ổn định Batch CSV ≥ 200 dòng bình luận trong vài giây.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt13-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt13-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phân lớp văn bản phát hiện tin giả (Fake News) hoặc tin nhắn/email lừa đảo (Phishing/Spam).</li>
          <li><strong>Đầu vào (X):</strong> Tiêu đề + nội dung bài viết (hoặc nội dung SMS/Email tiếng Anh/Việt).</li>
          <li><strong>Đầu ra (y):</strong> Nhãn <code>Tin thật (Real/Ham) / Nghi ngờ giả mạo (Fake/Spam)</code>, xác suất &amp; <strong>tô màu (Highlight) những từ khóa</strong> khiến mô hình nghi ngờ!</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>VFND (Vietnamese Fake News)</em>, <em>WELFake / Kaggle Fake &amp; Real News</em> hoặc <em>SMS Spam Collection</em>.</li>
          <li><strong>Lưu ý cốt lõi chống Data Leakage:</strong> Trong nhiều bộ Fake News (như ISOT/Kaggle), tin thật luôn có chuỗi <code>"WASHINGTON (Reuters) -"</code> ở đầu câu còn tin giả thì không! <strong>Nhóm bắt buộc phải xóa tên hãng thông tấn/nguồn báo</strong> để mô hình học ngữ nghĩa thật sự chứ không học vẹt từ <code>Reuters</code>!</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển (CLO2):</strong> <code>TfidfVectorizer</code> (unigram + bigram, <code>sublinear_tf=True</code>) kết hợp <code>MultinomialNB</code>, <code>LogisticRegression</code>, <code>LinearSVC</code>.</li>
          <li><strong>Hiện đại (CLO3):</strong> <code>Embedding + Bi-LSTM / TextCNN (1D)</code> hoặc Fine-tune <code>DistilBERT / PhoBERT</code> (Ch.16).</li>
          <li><strong>Metric &amp; Biểu đồ bắt buộc:</strong> <code>Precision</code>, <code>Recall</code>, <code>F1-Score</code>, <em>Confusion Matrix</em> &amp; biểu đồ Top 20 n-gram trọng số cao nhất cho 2 lớp Real/Fake.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Ô dán đoạn tin nhắn/bài báo + nút ví dụ mẫu, hiển thị thanh đồng hồ rủi ro và <strong>tô nền đỏ/xanh trực tiếp lên từng từ trong đoạn văn</strong> theo trọng số ảnh hưởng của mô hình (Interpretability).</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Tin giả viết theo văn phong nghiêm túc hoặc tin nhắn chuyển khoản/trúng thưởng biến thể chữ cái.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Báo cáo phải có mục phân tích phát hiện &amp; xử lý rò rỉ dữ liệu (xóa tag nguồn báo / HTML / URL trùng lặp).</li>
        <li>App Streamlit chạy tính năng Highlight giải thích từ khóa nghi ngờ mượt mà theo thời gian thực.</li>
        <li>Kiểm chứng bằng Cross-Validation (<code>StratifiedKFold</code>) và giữ nguyên Pipeline TF-IDF khi đóng gói.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt14-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt14-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Dự báo chuỗi thời gian đơn bước &amp; đa bước (Multi-step Time Series Forecasting).</li>
          <li><strong>Đầu vào (X):</strong> Chuỗi lịch sử theo giờ/ngày (cửa sổ trượt 24 giờ hoặc 14–30 ngày gần nhất) của phụ tải điện, nhiệt độ hoặc chỉ số ô nhiễm không khí AQI.</li>
          <li><strong>Đầu ra (y):</strong> Giá trị dự báo cho <strong>1 đến 7 ngày / 24 giờ tiếp theo</strong> kèm đường đối chiếu lịch sử &amp; sai số dự báo.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>Hourly Energy Consumption (PJM)</em>, dữ liệu thời tiết / chất lượng không khí Việt Nam (AQI Hà Nội/Đà Nẵng/TP.HCM).</li>
          <li><strong>Quy tắc BẮT BUỘC về thời gian:</strong> Tuyệt đối <strong>không chia Train/Val/Test bằng random shuffle</strong>! Phải cắt tuần tự theo mốc thời gian (VD: 70% đầu Train ➔ 15% giữa Val ➔ 15% cuối Test); xử lý dữ liệu khuyết thiếu bằng nội suy thời gian (<code>interpolate(method='time')</code>) &amp; kiểm tra tính mùa vụ bằng sai phân (Ch.15).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Baseline Ngây thơ (Naive):</strong> Luôn dự báo bằng giá trị bước trước hoặc cùng giờ hôm qua (để mọi mô hình ML phải thắng được Naive!).</li>
          <li><strong>Kinh điển (CLO2):</strong> Tạo đặc trưng trễ (<code>lag_1, lag_24, rolling_mean_7, hour, day_of_week</code>) ➔ huấn luyện <code>LinearRegression</code> &amp; <code>RandomForestRegressor</code>.</li>
          <li><strong>Hiện đại (CLO3 Ch.15):</strong> Cửa sổ trượt <code>tf.data.Dataset.window</code> qua mạng <code>GRU / LSTM</code> hoặc <code>Conv1D(padding='causal')</code>. Metric: <code>RMSE</code>, <code>MAE</code>, <code>MAPE</code>.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Giao diện Plotly tương tác chọn khoảng ngày lịch sử, chọn <strong>số bước dự báo tương lai</strong> (slider), bật/tắt so sánh cùng lúc đường Thực tế vs Naive vs RandomForest vs LSTM + thống kê sai số thực tế.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Giai đoạn chuyển mùa hoặc ngày cuối tuần/ngày lễ có hành vi tiêu thụ điện khác ngày thường.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Chứng minh được mô hình RandomForest / LSTM cho sai số <code>MAE/RMSE</code> thấp hơn rõ rệt so với đường Baseline Naive!</li>
        <li>Không xảy ra lỗi rò rỉ tương lai khi chuẩn hóa dữ liệu (<code>MinMaxScaler</code> chỉ fit trên đoạn Train đầu thời gian).</li>
        <li>Đồ thị Plotly trên Streamlit có thể zoom vào từng ngày để kiểm tra độ trễ pha của dự báo.</li>
      </ul>
    </div>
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
    <button type="button" class="dt-detail-btn" data-target="dt15-detail" aria-expanded="false">📖 Xem chi tiết bài toán &amp; Yêu cầu</button>
  </div>
  <div id="dt15-detail" class="dt-detail-panel">
    <div class="dt-detail-grid">
      <div class="dt-detail-box">
        <h5>🎯 1. Đặc tả Bài toán Input / Output</h5>
        <ul>
          <li><strong>Loại bài toán:</strong> Phát hiện bất thường trên dữ liệu lệch cực đại (Extreme Imbalanced Anomaly Detection).</li>
          <li><strong>Đầu vào (X):</strong> Dữ liệu giao dịch thẻ tín dụng (30 thuộc tính: <code>Time</code>, <code>V1..V28</code> từ PCA và <code>Amount</code>).</li>
          <li><strong>Đầu ra (y):</strong> Điểm bất thường (<em>Reconstruction Error</em> của Autoencoder / Anomaly Score) &amp; cảnh báo <code>Hợp lệ (0) / Gian lận (1)</code> khi vượt ngưỡng.</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>📊 2. Dữ liệu &amp; Tiền xử lý (CLO1)</h5>
        <ul>
          <li><strong>Nguồn gợi ý:</strong> <em>Credit Card Fraud Detection</em> (Kaggle / ULB — 284.807 giao dịch, chỉ có <strong>492 ca gian lận ~ 0.172%</strong>!).</li>
          <li><strong>Bắt buộc xử lý:</strong> Chuẩn hóa <code>Amount</code> và <code>Time</code> bằng <strong><code>RobustScaler</code></strong> (kháng ngoại lai tốt hơn StandardScaler); với mô hình Autoencoder (Ch.17), <strong>chỉ đưa các giao dịch HỢP LỆ (Class=0) vào tập Train</strong> để mạng học cấu trúc bình thường!</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>⚙️ 3. Thực nghiệm &amp; Đánh giá (CLO2 vs CLO3)</h5>
        <ul>
          <li><strong>Kinh điển (CLO2):</strong> <code>LogisticRegression(class_weight='balanced')</code> / <code>RandomForestClassifier</code> <strong>vs</strong> <code>IsolationForest</code> (Ch.09 Không giám sát).</li>
          <li><strong>Hiện đại (CLO3 Ch.17):</strong> Mạng <code>Autoencoder</code> đối xứng (Encoder nén từ 30 ➔ 8 chiều ➔ Decoder tái tạo 30 chiều), tính sai số tái tạo <code>MSE</code> từng giao dịch để bắt gian lận!</li>
          <li><strong>Metric BẮT BUỘC:</strong> <strong><code>PR-AUC (Average Precision)</code></strong>, <code>Recall</code>, <code>Precision</code>, <code>F1</code> (giải thích vì sao <code>Accuracy = 99.83%</code> là vô nghĩa khi dự đoán toàn số 0!).</li>
        </ul>
      </div>
      <div class="dt-detail-box">
        <h5>💻 4. Yêu cầu Web Demo &amp; Phản biện (CLO4)</h5>
        <ul>
          <li><strong>Chức năng App:</strong> Upload file CSV mẫu các giao dịch, có <strong>Thanh trượt chỉnh Ngưỡng sai số tái tạo (Threshold)</strong> cập nhật tức thì biểu đồ phân bố MSE của giao dịch Sạch vs Gian lận, số báo động giả &amp; danh sách giao dịch bị gắn cờ nghi vấn.</li>
          <li><strong>Ca biên cần kiểm thử:</strong> Giao dịch hợp lệ giá trị lớn vs giao dịch gian lận giá trị nhỏ liên tiếp.</li>
        </ul>
      </div>
    </div>
    <div class="dt-dod-box">
      <h5>✅ 5. Tiêu chí Nghiệm thu khi Bảo vệ</h5>
      <ul>
        <li>Phân biệt rõ học có nhãn (Random Forest) vs học không cần nhãn gian lận lúc train (Autoencoder &amp; Isolation Forest).</li>
        <li>Vẽ được đồ thị phân bố <em>Reconstruction Error</em> chứng minh hai đỉnh tách biệt giữa lớp Sạch và Gian lận.</li>
        <li>Dùng đúng thước đo <strong>Precision-Recall AUC</strong> thay cho Accuracy khi báo cáo kết quả thực nghiệm.</li>
      </ul>
    </div>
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
