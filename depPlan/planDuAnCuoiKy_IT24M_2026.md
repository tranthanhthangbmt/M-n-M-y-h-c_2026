# KẾ HOẠCH TỔ CHỨC DỰ ÁN CUỐI MÔN HỌC (50% ĐIỂM) — LỚP IT24M
**Học phần:** Học máy (`INFO3150`) — 3 Tín chỉ (30 LT / 30 TH / 90 Tự học)  
**Đơn vị:** Khoa Công nghệ Thông tin — Trường Đại học Đông Á  
**Lớp áp dụng:** `IT24M` (~35 sinh viên ➔ Chia **12 nhóm**, tiêu chuẩn **3 SV/nhóm**: 11 nhóm 3 SV + 1 nhóm 2 SV)  
**Trọng số đánh giá:** **50% tổng điểm học phần** (Thành phần `A4. Đánh giá cuối kỳ` — Hình thức: Báo cáo & Sản phẩm Demo theo Rubric)

---

## 1. Căn Cứ Thiết Kế Theo Đề Cương & Chuẩn Đầu Ra (CĐR)

Kế hoạch được xây dựng bám sát 3 tài liệu chính thức của Khoa CNTT:
1. `Tài liệu/Đề cương môn Học máy.pdf` (và `TTNT.2025.31.Hoc may.docx`)
2. `Tài liệu/CDR hoc phan va tieu chi danh gia [Hoc May].pdf`
3. `Phieu_cham_Hoc_may_1.docx` (Phiếu chấm điểm chi tiết theo Rubric)

### 1.1. Ánh xạ 4 Chuẩn đầu ra (CLO) vào Dự án
Theo Đề cương môn học, đánh giá cuối kỳ (`A4` — 50%) bắt buộc đánh giá đồng thời **100% cả 4 CLO**:

| Mã CĐR | Nội dung Chuẩn đầu ra | Yêu cầu cụ thể trong Dự án nhóm |
| :--- | :--- | :--- |
| **CLO1** | Trình bày được bài toán Machine Learning và tầm quan trọng của dữ liệu | Xác định đúng dạng bài toán (Hồi quy/Phân lớp/Gom cụm/NLP/CV); phân tích EDA, chất lượng dữ liệu, xử lý thiếu/nhiễu/mất cân bằng và chuẩn hóa đặc trưng có cơ sở. |
| **CLO2** | Áp dụng thuật toán **kinh điển** giải quyết bài toán Machine Learning | Cài đặt, huấn luyện và tinh chỉnh tối thiểu 1–2 thuật toán kinh điển trong chương trình (Linear/Logistic Regression, k-NN, Decision Tree, SVM, Naive Bayes, K-Means, DBSCAN, PCA). |
| **CLO3** | Áp dụng thuật toán **hiện đại** vào bài toán Machine Learning | Áp dụng và đối chứng với tối thiểu 1 thuật toán hiện đại/nâng cao từ các notebook thực hành (Ensemble/Random Forest/Gradient Boosting, Gradient Descent tối ưu, MLP/ANN, CNN/Transfer Learning, GRU/LSTM, Attention/Transformer/BERT, Autoencoder). |
| **CLO4** | Có khả năng giải quyết một số **vấn đề thực tế** | Đóng gói mô hình thành ứng dụng có giao diện tương tác (Streamlit / Gradio) phục vụ bài toán đời sống/doanh nghiệp/địa phương, phân tích được giới hạn và hướng cải tiến. |

### 1.2. Cấu trúc Điểm theo Rubric (`Phieu_cham_Hoc_may_1.docx`)
Tổng điểm **10.0 điểm** (tương ứng **50%** điểm học phần), kèm điều kiện **điểm tối thiểu (điểm sàn đạt CĐR)**:

| TT | Tiêu chí chung | Tiêu chí cụ thể | Tỷ trọng | Điểm tối đa | Điểm sàn đạt CĐR | Lưu ý cốt lõi để đạt mức A (8.5–10) |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | **Báo cáo** | Nội dung khoa học, dữ liệu, thuật toán, metric, trích dẫn & hình thức | **35%** | **3.5 đ** | **1.5 đ** | Không sai định dạng (font, mục lục hình/bảng/từ viết tắt); so sánh định lượng rõ giữa mô hình Kinh điển & Hiện đại; có trích dẫn tài liệu & nguồn GitHub. |
| 2 | **Sản phẩm & Mã nguồn** | Code chạy ổn định, tái lập thí nghiệm, giao diện đẹp, đáp ứng nghiệp vụ >70%, **GitHub/GitLab** | **35%** | **3.5 đ** | **1.5 đ** | Bắt buộc có **Giao diện người dùng (UI)** dễ dùng và **lịch sử commit trên GitHub/GitLab** của các thành viên. **Điểm F (<4.0)** nếu copy nguyên source trên mạng hoặc không có lịch sử Git! |
| 3 | **Thuyết trình** | Phong cách & trả lời phản biện (10%), Slides (5%), Thời gian (5%) | **20%** | **2.0 đ** | **0.5 đ** *(Phong cách)* | Trình bày 10–12 phút (quá >5 phút bị 0đ mục thời gian), demo trực tiếp chạy thật, trả lời đúng câu hỏi phản biện cá nhân. |
| 4 | **Kỹ năng nhóm** | Hiệu quả làm việc nhóm (5%), Khả năng lãnh đạo (5%) | **10%** | **1.0 đ** | **0.5 đ** *(Nhóm)* | Kế hoạch phân công rõ ràng cho 3 thành viên; khối lượng đóng góp đồng đều (~100% hoàn thành vai trò). |

---

## 2. Chiến Lược Triển Khai "3 Tầng" Vừa Sức Cho Lớp IT24M & Chống Đạo Văn

Để đề tài **không quá dễ** (chỉ chạy lại notebook trên lớp thì thiếu giao diện/nghiệp vụ thực tế) và **không quá khó** (tự train mô hình nặng hay code web backend phức tạp gây quá tải cho SV năm 2–3), mọi đề tài đều thiết kế theo **Mô hình 3 Tầng**:

1. **Tầng 1 — Kế thừa lõi thuật toán từ Jupyter Notebook môn học:**
   - Sinh viên xuất phát trực tiếp từ các file `*_VN.ipynb` trong thư mục `machineLearningWeb/TaiLieu/NotebookJupyter/` (Ch.02 đến Ch.17).
   - Giữ lại tư duy chuẩn mực của sách Aurélien Géron: `Pipeline` chống rò rỉ dữ liệu (Data Leakage), `StandardScaler`/`OneHotEncoder`, kiểm định chéo (`cross_val_score`), `GridSearchCV`/`RandomizedSearchCV`, đánh giá bằng metric chuẩn (`RMSE`, `MAE`, `F1`, `Recall`, `ROC-AUC`, `Silhouette`).
2. **Tầng 2 — Học kiến trúc đóng gói sản phẩm từ GitHub tham khảo trên mạng:**
   - Sinh viên tham khảo cấu trúc repo chuẩn từ các dự án mã nguồn mở uy tín (đã sàng lọc sẵn trong Mục 4) để biết cách:
     - Xuất mô hình đã huấn luyện (`.pkl` / `.joblib` bằng `joblib`, hoặc `.keras` / `.h5`).
     - Tách riêng phần huấn luyện (`notebooks/` + `src/train.py`) và phần suy luận web (`app.py`).
     - Xây dựng giao diện web tương tác nhanh gọn bằng **Streamlit** (ưu tiên hàng đầu — chỉ dùng Python thuần, cực kỳ vừa sức SV CNTT) hoặc **Gradio** (rất hợp cho ảnh CNN và NLP Hugging Face).
3. **Tầng 3 — Bắt buộc "Cá nhân hóa & Nâng cấp" (Chống sao chép 100%):**
   - Mỗi nhóm muốn đạt từ mức **B (7.0+)** đến **A (8.5–10)** bắt buộc tự thực hiện tối thiểu **3 yêu cầu riêng**:
     1. **Thực nghiệm đối chứng Kinh điển vs Hiện đại:** Đa số repo GitHub trên mạng chỉ chạy 1 thuật toán đơn lẻ. Nhóm phải tự code thêm ít nhất 1 mô hình Kinh điển (CLO2) và 1 mô hình Hiện đại (CLO3) trên cùng tập dữ liệu, lập bảng so sánh tốc độ và độ chính xác.
     2. **Tính năng giá trị gia tăng thiết thực (CLO4):** Bổ sung tối thiểu 1 tính năng do nhóm tự phát triển (ví dụ: Việt hóa toàn bộ giao diện & nhãn kết quả; thêm dữ liệu Việt Nam/Đà Nẵng; hiển thị biểu đồ giải thích quyết định như *Feature Importance*, *Confusion Matrix*, *Grad-CAM*; hỗ trợ upload hàng loạt CSV và tải kết quả về).
     3. **Minh bạch GitHub theo từng thành viên:** Repo phải khởi tạo từ tuần 1, chia rõ nhánh hoặc commit lịch sử từng tuần của **đủ 3 sinh viên**. Khi bảo vệ, Giảng viên kiểm tra tab `Insights > Contributors` và hỏi code trực tiếp dòng nào do ai viết.

---

## 3. Lộ Trình Thực Hiện 5 Tuần & Cơ Chế Kiểm Soát Tiến Độ

*(Khởi động ngay từ Tuần kết thúc học phần / Tuần 15 theo Đề cương)*

| Giai đoạn | Mục tiêu & Công việc trọng tâm | Sản phẩm bàn giao (Checkpoint) | Ghi chú đánh giá |
| :--- | :--- | :--- | :--- |
| **Tuần 1: Khởi tạo & Dữ liệu** | - Chốt **12 nhóm** (3 SV/nhóm, 1 nhóm 2 SV) và đăng ký **12 đề tài không trùng lặp**.<br>- Tạo Repo GitHub công khai, mời 3 thành viên làm Collaborator.<br>- Đọc kỹ Notebook môn học & Repo GitHub tham khảo; tải & khám phá dữ liệu (EDA). | 1. Link GitHub Repo có `README.md` + đề cương tóm tắt 1 trang.<br>2. Notebook `01_eda_preprocessing.ipynb` có biểu đồ phân tích dữ liệu (CLO1). | Điểm chuyên cần/thái độ nhóm; kiểm tra tính hợp lý của bộ dữ liệu. |
| **Tuần 2: Huấn luyện & So sánh Mô hình** | - Cài đặt hoàn chỉnh Pipeline tiền xử lý.<br>- Huấn luyện **tối thiểu 2 thuật toán** (1 Kinh điển CLO2 + 1 Hiện đại CLO3) + tinh chỉnh siêu tham số.<br>- Lưu mô hình tốt nhất (`.pkl`/`.keras`) và ghi bảng kết quả thực nghiệm. | Notebook `02_modeling_evaluation.ipynb` chạy sạch từ đầu đến cuối + file trọng số trong thư mục `models/` + tối thiểu **3–5 commits** của SV Data & SV Model. | Giảng viên kiểm tra nhanh giữa kỳ dự án (Checkpoint 1) để đảm bảo không nhóm nào "ngâm" đến sát ngày thi. |
| **Tuần 3: Xây dựng Web Demo & Nâng cấp** | - Lập trình giao diện **Streamlit / Gradio** (`app.py`) kết nối với mô hình đã lưu.<br>- Bổ sung tính năng mở rộng (Việt hóa, biểu đồ phân tích, dự báo hàng loạt CSV, giải thích kết quả).<br>- Kiểm thử toàn diện các trường hợp biên (input thiếu/sai định dạng). | Ứng dụng chạy ổn định trên localhost (khuyến khích deploy miễn phí lên **Streamlit Community Cloud** hoặc **Hugging Face Spaces** lấy link live). | Đảm bảo đáp ứng >70% nghiệp vụ & UI thân thiện (`Sản phẩm 35%`). |
| **Tuần 4: Hoàn thiện Báo cáo & Slide** | - Viết **Báo cáo Word/PDF** bám sát chuẩn học thuật (Mục lục tự động, Mục lục hình ảnh, Mục lục bảng biểu, Danh mục thuật ngữ viết tắt, Trích dẫn TLTK).<br>- Thiết kế **Slide bảo vệ** (12–15 slide, chữ to, nhiều biểu đồ, ít chữ) + quay video demo dự phòng dài 2 phút. | Nộp lên Canvas/LMS trước buổi bảo vệ 48h:<br>1. File Báo cáo (`.pdf` + `.docx`)<br>2. Slide thuyết trình (`.pdf`/`.pptx`)<br>3. Link GitHub Repo + Link Demo. | Rà soát chống lỗi định dạng mức D trong Rubric; rà lịch sử commit cuối kỳ của cả 3 SV. |
| **Tuần 5: Bảo vệ Dự án Cuối kỳ** | - Mỗi nhóm có **12–15 phút** (8–10 phút trình bày + demo trực tiếp trên app; 4–5 phút trả lời câu hỏi phản biện từ Giảng viên).<br>- Chấm đồng thời điểm Nhóm và **hệ số đóng góp Cá nhân**. | Hoàn tất `Phieu_cham_Hoc_may_1.docx` cho 35 sinh viên và chốt điểm 50% cuối kỳ (`A4`). | Căn cứ bộ câu hỏi phản biện theo từng vai trò (Mục 6) để phân loại công bằng. |

---

## 4. Bảng Tổng Hợp 15 Đề Tài Đề Xuất Cho Lớp IT24M

Lớp IT24M (~35 SV) cần **12 đề tài**. Bảng dưới đây cung cấp **15 đề tài** (12 đề tài chính + 3 đề tài dự phòng ở Nhóm 5) trải đều 5 lĩnh vực thực tiễn, chạy tốt trên máy tính cá nhân / Google Colab miễn phí:

| Mã | Tên đề tài thực tế | Thuật toán Kinh điển (CLO2) & Hiện đại (CLO3) | Notebook gốc môn học | GitHub tham khảo trên mạng | Độ khó & Phần cứng |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **DT01** | Dự báo Giá Nhà / Bất động sản Việt Nam & Giải thích Đặc trưng | Linear Regression, Decision Tree **vs** Random Forest, Gradient Boosting, MLP | `02.1`, `04.1`, `06`, `07`, `10.1` | `ageron/handson-ml3`<br>`AryanADRamteke/House-Price-Prediction-ML`<br>`prachet283/ML-Project-3-House-Price-Prediction-WebApp` | Dễ (CPU) |
| **DT02** | Dự báo & Cảnh báo Khách hàng Rời bỏ Dịch vụ (Customer Churn) | Logistic Regression, SVM, Decision Tree **vs** Random Forest (GridSearchCV), MLP | `03`, `04.1`, `05`, `07`, `10.1` | `Ziad3Alaa3/Customer-Churn-Prediction`<br>`ahmedshahriar/Telco-Customer-Churn-Prediction-Streamlit-App` | Dễ–TB (CPU) |
| **DT03** | Hệ thống Chấm điểm Tín dụng & Thẩm định Khoản vay | Logistic Regression, k-NN, Decision Tree **vs** Random Forest, Deep MLP | `03`, `05`, `06`, `07`, `11` | `Parthiban-web/Loan-Eligibility-Prediction` | Dễ–TB (CPU) |
| **DT04** | Sàng lọc Sớm Nguy cơ Bệnh Tim mạch & Tiểu đường | k-NN, Logistic Regression, SVM **vs** Random Forest, Voting, Keras ANN | `03`, `05`, `07`, `10.1` | `HimangshuSharma01/Heart-Disease-Prediction`<br>`isinghabhishek/diseases-prediction-ml-model`<br>`govindvarma1/multiple-disease-prediction` | Dễ (CPU) |
| **DT05** | Dự báo Kết quả Học tập & Cảnh báo Nguy cơ Rớt môn | Linear/Logistic Regression, Decision Tree **vs** Random Forest, MLP | `02.1`, `03`, `06`, `07` | `Pranitha-07/Student-performance-prediction-system`<br>`musfirah-kashan/Students-Success-Prediction` | Dễ (CPU) |
| **DT06** | Phân khúc Khách hàng Bán lẻ TMĐT bằng RFM, PCA & K-Means / DBSCAN | StandardScaler, PCA **vs** K-Means (Elbow/Silhouette), DBSCAN, GMM | `02.2`, `02.3`, `08`, `09` | `tieugem1997/CustomerSegmentation_Streamlit`<br>`ovgutunc/Customer-Segmentation-with-K-Means-Clustering-based-on-RFM-Model` | Trung bình (CPU) |
| **DT07** | Hệ thống Gợi ý Phim / Sản phẩm Thông minh (Recommender System) | TF-IDF/CountVectorizer, Cosine Similarity, PCA/SVD **vs** K-Means Clustering | `02.2`, `08`, `09`, `16` | `abhinandmv/Movie-Recommendation-System`<br>`manishkr6/movie-recommendation-system`<br>`niranjanblank/MovieRecommenderSystem` | Dễ–TB (CPU) |
| **DT08** | Nhận diện Bệnh trên Lá cây Nông nghiệp bằng CNN & Transfer Learning | trích chọn đặc trưng màu/HOG + SVM/RF **vs** Custom CNN, MobileNetV2/ResNet50 | `10.1`, `11`, `14` | `Mukku27/Plant_Disease_Detection`<br>`kainatmoin/Plant-Disease-Classification-Using-Deep-Learning`<br>`Ishaaq09/Automated_plant_disease_detection_using_Deep_Learning_and_Transfer_Learning` | Trung bình (Colab GPU) |
| **DT09** | Phân loại Rác thải Thông minh Hỗ trợ Tái chế | Histogram + k-NN/SVM **vs** Custom CNN, MobileNetV2 / VGG16 Fine-tune | `11`, `13`, `14` | `arpanpramanik2003/smart-waste-classification`<br>`iiTzIsh/Trash_Classification_App-CNN` | Trung bình (Colab GPU) |
| **DT10** | Nhận diện Biển báo Giao thông & Cảnh báo Luật Giao thông | HOG + SVM / Random Forest **vs** Deep CNN (BatchNorm + Augmentation) | `03`, `11`, `14` | `WasifSohail5/Traffic-Sign-Recognition-System`<br>`Al-Farhan-Seg/traffic-sign-recognition-app` | Trung bình (Colab GPU) |
| **DT11** | Sàng lọc Viêm phổi qua X-Quang Ngực **hoặc** Phát hiện Đối tượng YOLOv8 | k-NN/Random Forest trên đặc trưng ảnh **vs** CNN/DenseNet hoặc YOLOv8 + OpenCV | `10.1`, `11`, `14` | `AmirChGit/Pneumonia-CNN-Detection`<br>`SiddharthRajpal/HealthVision`<br>`CodingMantras/yolov8-streamlit-detection-tracking` | TB–Khá (Colab GPU) |
| **DT12** | Phân tích Cảm xúc Bình luận Tiếng Việt (TMĐT / Đánh giá Phim) | TF-IDF + Logistic Regression / Naive Bayes / SVM **vs** GRU/LSTM, PhoBERT/ViSoBERT | `03`, `13`, `16` | `vndee/bertvi-sentiment`<br>`undertheseanlp/NLP-Vietnamese` *(+ HuggingFace `5CD-AI/Vietnamese-Sentiment-visobert`)* | TB–Khá (Colab GPU) |
| **DT13** | Phát hiện Tin giả (Fake News) & Tin nhắn / Email Rác (Spam) | TF-IDF + Multinomial Naive Bayes / Logistic Regression / SVM **vs** Bi-LSTM hoặc DistilBERT | `03`, `04.1`, `16` | `AmirhosseinHonardoust/Fake-News-Detector`<br>`muqadasejaz/Fake-News-Detection` | Trung bình (CPU/Colab) |
| **DT14** *(Dự phòng)* | Dự báo Chuỗi Thời gian Nhu cầu Điện năng / Thời tiết / Chất lượng Không khí | Lag features + Linear Regression / Random Forest **vs** GRU / LSTM / Conv1D | `02.1`, `07`, `15` | `harshitv804/Time-Series-Forecasting-LSTM-Streamlit`<br>`AmirhosseinHonardoust/LSTM-Time-Series-Forecasting` | Trung bình (CPU/Colab) |
| **DT15** *(Dự phòng)* | Phát hiện Gian lận Giao dịch Thẻ Tín dụng bằng Isolation Forest & Autoencoder | Logistic Regression / Random Forest **vs** Isolation Forest, Autoencoder (Reconstruction Error) | `03`, `08`, `09`, `17` | `sejalhadke/credit-card-fraud-detection-autoencoder`<br>`prathamesh693/Credit-Card-Fraud-Detection-Using-Anomaly-Detection` | TB–Khá (CPU/Colab) |

---

## 5. Đặc Tả Chi Tiết Từng Đề Tài (Dành Cho Nhóm 3 Sinh Viên)

*(Cấu trúc chuẩn mỗi đề tài gồm: Bối cảnh thực tiễn — Notebook gốc — GitHub tham khảo — Thực nghiệm thuật toán — Sản phẩm Web & Dấu ấn nhóm — Phân công 3 thành viên)*

### DT01: Hệ thống Dự báo Giá Nhà / Bất động sản Việt Nam & Giải thích Yếu tố Ảnh hưởng
- **Bối cảnh thực tiễn:** Người mua nhà và môi giới cần công cụ ước lượng nhanh giá trị bất động sản dựa trên diện tích, số phòng, quận/huyện, mặt tiền, pháp lý thay vì định giá cảm tính.
- **Kế thừa Notebook môn học:**
  - `02.1_end_to_end_machine_learning_project_VN.ipynb`: Quy trình chia tập Stratified, `ColumnTransformer`, `Pipeline`, viết Custom Transformer nếu tạo đặc trưng mới (VD: mật độ phòng/diện tích).
  - `04.1_training_linear_models_VN.ipynb`, `06_decision_trees_VN.ipynb`, `07_ensemble_learning_and_random_forests_VN.ipynb`, `10.1_neural_nets_with_keras_VN.ipynb`.
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/ageron/handson-ml3`, `https://github.com/AryanADRamteke/House-Price-Prediction-ML`, `https://github.com/prachet283/ML-Project-3-House-Price-Prediction-WebApp`.
  - Dữ liệu gợi ý: *Vietnam Housing Dataset* (Kaggle, hơn 30.000 tin rao bất động sản Hà Nội/TP.HCM hoặc thu thập thêm dữ liệu Đà Nẵng từ Kaggle/file CSV công khai).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: `LinearRegression`, `Ridge`, `DecisionTreeRegressor`.
  - Hiện đại: `RandomForestRegressor` (tinh chỉnh bằng `GridSearchCV`), `GradientBoostingRegressor` hoặc `MLP` Keras hồi quy.
  - Metric: **RMSE**, **MAE**, **R² Score**, biểu đồ Residual Plot.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Giao diện nhập thông số căn nhà (Quận, Diện tích, Số tầng, Số phòng ngủ, Giấy tờ pháp lý...) ➔ Trả về mức giá dự báo kèm **khoảng tin cậy** và biểu đồ **Feature Importance** giải thích yếu tố nào đẩy giá lên/xuống.
  - Khuyến khích vẽ bản đồ phân bố giá trung bình theo quận.
- **Phân công 3 SV:** SV1 (Thu thập, làm sạch outliers giá ảo, EDA bản đồ/biểu đồ) — SV2 (Xây dựng Pipeline, huấn luyện & so sánh 4–5 mô hình, lưu `.joblib`) — SV3 (App Streamlit + Biểu đồ giải thích + Báo cáo & Slide).

---

### DT02: Hệ thống Dự báo & Cảnh báo Khách hàng Rời bỏ Dịch vụ (Customer Churn Prediction)
- **Bối cảnh thực tiễn:** Chi phí tìm khách hàng mới cao gấp 5 lần giữ chân khách hàng cũ; doanh nghiệp viễn thông/SaaS cần phát hiện sớm khách hàng có ý định hủy hợp đồng để tung ưu đãi kịp thời.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb`: Đánh giá phân lớp nhị phân mất cân bằng, đường cong Precision-Recall, ROC-AUC.
  - `04.1_training_linear_models_VN.ipynb` (Logistic Regression), `05_support_vector_machines_VN.ipynb` (SVM), `07_ensemble_learning_and_random_forests_VN.ipynb` (Random Forest), `10.1_neural_nets_with_keras_VN.ipynb` (MLP).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/Ziad3Alaa3/Customer-Churn-Prediction`, `https://github.com/ahmedshahriar/Telco-Customer-Churn-Prediction-Streamlit-App`, `https://github.com/amkumirab/customer-churn-intelligence`.
  - Dữ liệu: *Telco Customer Churn* (Kaggle / IBM — 7.043 khách hàng, 21 thuộc tính).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: `LogisticRegression`, `SVC(probability=True)`, `DecisionTreeClassifier`.
  - Hiện đại: `RandomForestClassifier`, `GradientBoostingClassifier` hoặc `MLP` Keras; so sánh trước và sau khi xử lý mất cân bằng (`class_weight='balanced'` hoặc `SMOTE`).
  - Metric: **Recall** (ưu tiên không bỏ sót khách sắp rời), **F1-Score**, **ROC-AUC**, **Confusion Matrix**.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - 2 chế độ: (1) Dự báo đơn lẻ theo hồ sơ khách hàng kèm cảnh báo mức độ rủi ro (Thấp/Trung bình/Cao) và gợi ý gói chăm sóc; (2) **Upload file CSV hàng loạt** xuất ra danh sách Top khách hàng có nguy cơ rời bỏ cao nhất kèm nút tải về.
- **Phân công 3 SV:** SV1 (EDA, phân tích tỷ lệ churn theo hợp đồng/cước, xử lý TotalCharges thiếu) — SV2 (Scikit-Learn Pipeline, GridSearchCV, xử lý imbalance, so sánh model) — SV3 (Streamlit 2 tab Đơn lẻ/Hàng loạt + Dashboard thống kê + Báo cáo).

---

### DT03: Hệ thống Chấm điểm Tín dụng & Thẩm định Khoản vay (Loan Approval Prediction)
- **Bối cảnh thực tiễn:** Ngân hàng và tổ chức tài chính cần tự động hóa bước sàng lọc hồ sơ vay vốn ban đầu, giảm rủi ro nợ xấu đồng thời đảm bảo tính giải thích minh bạch cho nhân viên tín dụng.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb` (Precision-Recall threshold tuning), `05_support_vector_machines_VN.ipynb`, `06_decision_trees_VN.ipynb`, `07_ensemble_learning_and_random_forests_VN.ipynb`, `11_training_deep_neural_networks_VN.ipynb` (BatchNorm, Dropout cho dữ liệu bảng).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/Parthiban-web/Loan-Eligibility-Prediction`.
  - Dữ liệu: *Loan Approval Prediction Dataset* / *Home Credit / German Credit* (Kaggle).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`.
  - Hiện đại: `RandomForestClassifier`, `ExtraTreesClassifier`, Deep `MLP` (Keras với BatchNormalization & Dropout).
  - Metric: **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Giao diện thẩm định hồ sơ tín dụng (Thu nhập, số tiền vay, kỳ hạn, lịch sử tín dụng, tỷ lệ thu nhập/nợ tự tính) ➔ Hiển thị xác suất trả nợ đúng hạn, trạng thái Duyệt/Từ chối và thanh trượt **Điều chỉnh ngưỡng rủi ro** theo khẩu vị của ngân hàng.
- **Phân công 3 SV:** SV1 (Xử lý missing value bằng Imputer, tạo feature mới như `Loan_to_Income`, EDA) — SV2 (Thử nghiệm & so sánh 5 model + Threshold tuning) — SV3 (Giao diện thẩm định + Lịch sử kiểm tra + Báo cáo/Slide).

---

### DT04: Trợ lý Sàng lọc Sớm Nguy cơ Bệnh Tim mạch & Tiểu đường (Multi-Disease Screener)
- **Bối cảnh thực tiễn:** Tạo công cụ hỗ trợ bác sĩ tuyến cơ sở và người dân tự kiểm tra nhanh nguy cơ mắc bệnh mạn tính (tim mạch, tiểu đường) dựa trên các chỉ số sinh hóa cơ bản.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb`, `05_support_vector_machines_VN.ipynb`, `07_ensemble_learning_and_random_forests_VN.ipynb`, `10.1_neural_nets_with_keras_VN.ipynb`.
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/HimangshuSharma01/Heart-Disease-Prediction`, `https://github.com/isinghabhishek/diseases-prediction-ml-model`, `https://github.com/govindvarma1/multiple-disease-prediction`.
  - Dữ liệu: *Heart Disease UCI* + *Pima Indians Diabetes Dataset* (hoặc *Cardiovascular Disease Dataset* Kaggle).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: `LogisticRegression`, `KNeighborsClassifier` (tìm $k$ tối ưu), `SVC`.
  - Hiện đại: `RandomForestClassifier`, `VotingClassifier` (kết hợp nhiều mô hình như Chương 7), Mạng `ANN/MLP` Keras.
  - Trọng tâm CĐR: Biện luận tại sao bài toán y tế phải tối ưu **Recall** (tránh âm tính giả bỏ sót người bệnh).
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Ứng dụng đa trang tiếng Việt (Tab Sàng lọc Tim mạch, Tab Sàng lọc Tiểu đường, Tab So sánh Chỉ số với ngưỡng bình thường y khoa), xuất phiếu kết quả sàng lọc kèm lưu ý "Chỉ mang tính tham khảo, cần khám chuyên khoa".
- **Phân công 3 SV:** SV1 (EDA cho cả 2 bộ dữ liệu y tế, xử lý giá trị 0 bất hợp lý ở đường huyết/BMI của bộ Diabetes) — SV2 (Huấn luyện & so sánh 2 bộ model cho Tim mạch & Tiểu đường) — SV3 (Multi-page Streamlit UI + Biểu đồ radar/cột so sánh chỉ số bệnh nhân + Báo cáo).

---

### DT05: Hệ thống Dự báo Kết quả Học tập & Cảnh báo Sớm Sinh viên Nguy cơ Bỏ học / Nợ môn
- **Bối cảnh thực tiễn:** Cố vấn học tập tại trường đại học (liên hệ trực tiếp Đại học Đông Á) cần công cụ phát hiện sớm sinh viên có nguy cơ rớt môn hoặc bỏ học dựa trên chuyên cần, điểm giữa kỳ, thói quen học tập.
- **Kế thừa Notebook môn học:**
  - `02.1_end_to_end_machine_learning_project_VN.ipynb`, `03_classification_VN.ipynb`, `06_decision_trees_VN.ipynb`, `07_ensemble_learning_and_random_forests_VN.ipynb`.
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/Pranitha-07/Student-performance-prediction-system`, `https://github.com/musfirah-kashan/Students-Success-Prediction`, `https://github.com/youngcoder45/Student-Performance-Predictor`.
  - Dữ liệu: *Student Performance Dataset* (UCI — `student-mat.csv` / `student-por.csv`) hoặc *Predict Students' Dropout and Academic Success* (UCI).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Thực hiện song song hoặc chọn 1 trọng tâm: Hồi quy dự báo điểm cuối kỳ (`LinearRegression` vs `RandomForestRegressor` / `MLPRegressor`) VÀ Phân lớp cảnh báo Đạt/Rớt (`DecisionTreeClassifier`, `SVM` vs `RandomForestClassifier`).
  - Trích xuất luật cây quyết định (`export_text` / `plot_tree` Chương 6) để xem quy tắc nào dẫn đến rớt môn!
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Giao diện cho Giảng viên/Cố vấn: nhập thông số sinh viên hoặc tải lên bảng điểm CSV của lớp ➔ thống kê số sinh viên thuộc nhóm "Cảnh báo đỏ", chỉ rõ yếu tố tác động lớn nhất (số buổi vắng, điểm G1/G2...) và gợi ý hành động hỗ trợ.
- **Phân công 3 SV:** SV1 (EDA tương quan điểm số, trực quan hóa cây quyết định) — SV2 (So sánh mô hình Hồi quy & Phân lớp, lưu pipeline) — SV3 (Streamlit Dashboard cho Cố vấn học tập + Báo cáo/Slide).

---

### DT06: Phân khúc Khách hàng Bán lẻ TMĐT bằng RFM, Giảm chiều PCA & K-Means / DBSCAN
- **Bối cảnh thực tiễn:** Doanh nghiệp thương mại điện tử có hàng trăm ngàn hóa đơn giao dịch nhưng chưa gắn nhãn phân loại khách hàng. Dùng Học không giám sát để tự động chia phân khúc phục vụ chiến dịch chăm sóc khách hàng.
- **Kế thừa Notebook môn học:**
  - `08_dimensionality_reduction_VN.ipynb` (`PCA` giữ lại 95% phương sai, trực quan hóa 2D/3D), `09_unsupervised_learning_VN.ipynb` (`KMeans`, Inertia/Elbow, `silhouette_score`, biểu đồ Silhouette, `DBSCAN`, `GaussianMixture`), `02.2_tools_pandas_VN.ipynb`.
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/tieugem1997/CustomerSegmentation_Streamlit`, `https://github.com/ovgutunc/Customer-Segmentation-with-K-Means-Clustering-based-on-RFM-Model`, `https://github.com/shrutibharat01/Customer_segmentation_using_RFM_analysis`.
  - Dữ liệu: *Online Retail Dataset* (UCI / Kaggle — hơn 500.000 dòng giao dịch bán lẻ).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Tiền xử lý hóa đơn hủy, tính 3 chỉ số **RFM** (Recency, Frequency, Monetary), xử lý lệch phải bằng `np.log1p` và `StandardScaler`.
  - Kinh điển & Nâng cao trong Không giám sát: So sánh `K-Means` (chứng minh chọn $K$ bằng Elbow & Silhouette như Chương 9) vs `DBSCAN` (phát hiện khách hàng ngoại lai/mua sỉ bất thường) vs `GaussianMixture (GMM)`; dùng `PCA` trực quan hóa cụm 2D/3D.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Cho phép người dùng upload dữ liệu giao dịch CSV, tự chọn số cụm $K$ xem biểu đồ phân cụm tương tác Plotly 3D, xem hồ sơ chân dung từng cụm (VIP, Tiềm năng, Ngủ đông, Rủi ro mất khách) và dự đoán phân khúc cho khách hàng mới.
- **Phân công 3 SV:** SV1 (Làm sạch hóa đơn lỗi/trả hàng, tính bảng RFM, xử lý outliers) — SV2 (Thực nghiệm K-Means, DBSCAN, GMM, PCA + vẽ biểu đồ Silhouette) — SV3 (App Streamlit tương tác Plotly + Đề xuất chiến lược Marketing + Báo cáo).

---

### DT07: Hệ thống Gợi ý Phim / Sản phẩm Thông minh (Recommender System)
- **Bối cảnh thực tiễn:** Khi danh mục phim/sách/sản phẩm quá lớn, người dùng cần hệ thống tự động gợi ý các mục có nội dung tương tự sở thích dựa trên đặc trưng văn bản và phân cụm.
- **Kế thừa Notebook môn học:**
  - `02.2_tools_pandas_VN.ipynb` (xử lý chuỗi JSON/metadata), `08_dimensionality_reduction_VN.ipynb` (SVD/PCA giảm chiều ma trận thưa), `09_unsupervised_learning_VN.ipynb` (phân cụm nhóm sản phẩm/người dùng), `16_nlp_with_rnns_and_attention_VN.ipynb` (Word/Sentence Embeddings).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/abhinandmv/Movie-Recommendation-System`, `https://github.com/manishkr6/movie-recommendation-system`, `https://github.com/niranjanblank/MovieRecommenderSystem`.
  - Dữ liệu: *TMDB 5000 Movie Dataset* hoặc *MovieLens 100k* (hoặc mở rộng sang dữ liệu *Tiki/Shopee Product/Book Dataset*).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Phương pháp Kinh điển: `CountVectorizer` / `TfidfVectorizer` + **Cosine Similarity** kết hợp `TruncatedSVD` (giảm chiều ma trận tương đồng).
  - Phương pháp Hiện đại/Nâng cao: Thử nghiệm thêm `K-Means` phân cụm theo đặc trưng nội dung hoặc dùng Pretrained Sentence Embedding (`sentence-transformers` / Universal Sentence Encoder từ Chương 16) để so sánh chất lượng gợi ý ngữ nghĩa so với khớp từ khóa TF-IDF thuần!
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Giao diện tìm kiếm tên phim/sản phẩm, chọn chế độ gợi ý (*Theo từ khóa TF-IDF* vs *Theo ngữ nghĩa Embedding*), hiển thị Top 5–10 gợi ý kèm độ tương đồng (%), thể loại, mô tả và bộ lọc đánh giá.
- **Phân công 3 SV:** SV1 (Tiền xử lý metadata, tách từ khóa thể loại/diễn viên/tóm tắt) — SV2 (Tính ma trận TF-IDF + SVD + K-Means/Sentence Embedding, đo lường chất lượng gợi ý) — SV3 (Giao diện Streamlit đẹp mắt + So sánh trực tiếp 2 thuật toán + Báo cáo).

---

### DT08: Nhận diện Bệnh trên Lá cây Nông nghiệp bằng CNN & Transfer Learning
- **Bối cảnh thực tiễn:** Nông dân thường phát hiện bệnh trên lá cây trồng quá muộn hoặc chẩn đoán nhầm dẫn đến phun sai thuốc. Cần ứng dụng nhận diện ảnh lá cây tức thì trên web/điện thoại.
- **Kế thừa Notebook môn học:**
  - `10.1_neural_nets_with_keras_VN.ipynb` (MLP baseline trên ảnh), `11_training_deep_neural_networks_VN.ipynb` (Transfer Learning, BatchNorm, Callbacks EarlyStopping), `14_deep_computer_vision_with_cnns_VN.ipynb` (CNN, Data Augmentation, ResNet/Xception/MobileNet + `preprocess_input`).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/Mukku27/Plant_Disease_Detection`, `https://github.com/kainatmoin/Plant-Disease-Classification-Using-Deep-Learning`, `https://github.com/Ishaaq09/Automated_plant_disease_detection_using_Deep_Learning_and_Transfer_Learning`.
  - Dữ liệu: *PlantVillage* (chọn subset vừa sức từ **5–10 loại bệnh** trên lá Lúa / Cà chua / Khoai tây, khoảng 3.000–6.000 ảnh để train nhanh trên Google Colab Free!).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển/Baseline: Trích chọn đặc trưng màu HSV + kết cấu hoặc Flatten ảnh qua `RandomForestClassifier` / `SVM` (hoặc MLP cơ bản Chương 10) để thấy hạn chế khi nhận diện ảnh.
  - Hiện đại: So sánh `Custom CNN` tự xây dựng vs Transfer Learning `MobileNetV2` / `ResNet50` (Chương 14) có áp dụng Data Augmentation (xoay, lật ảnh).
  - Metric: **Accuracy**, **Precision/Recall/F1 từng lớp**, **Confusion Matrix**.
- **Sản phẩm Web Demo (Streamlit / Gradio) & Dấu ấn nhóm:**
  - Tải ảnh lá cây ➔ Hiển thị tên bệnh tiếng Việt, tỷ lệ xác suất Top-3, trực quan hóa vùng lá bị bệnh bằng bản đồ nhiệt **Grad-CAM** (tham khảo repo Ishaaq09), kèm phác đồ phòng trị tham khảo.
- **Phân công 3 SV:** SV1 (Lọc subset PlantVillage sạch, chia train/val/test, Data Augmentation & Baseline SVM/MLP) — SV2 (Huấn luyện Custom CNN vs MobileNetV2 trên Colab GPU, xuất `.keras` & Grad-CAM) — SV3 (App Streamlit tiếng Việt + Bảng hướng dẫn chăm sóc cây + Báo cáo).

---

### DT09: Phân loại Rác thải Thông minh Hỗ trợ Tái chế (Smart Waste Classification)
- **Bối cảnh thực tiễn:** Hỗ trợ phân loại rác thải sinh hoạt tại nguồn (Nhựa, Giấy, Kim loại, Thủy tinh, Rác hữu cơ, Rác khác) nhằm nâng cao tỷ lệ tái chế và bảo vệ môi trường đô thị.
- **Kế thừa Notebook môn học:**
  - `11_training_deep_neural_networks_VN.ipynb` (Learning rate scheduling, EarlyStopping, Dropout), `13_loading_and_preprocessing_data_VN.ipynb` (`image_dataset_from_directory`, `prefetch`), `14_deep_computer_vision_with_cnns_VN.ipynb` (CNN & Transfer Learning).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/arpanpramanik2003/smart-waste-classification`, `https://github.com/iiTzIsh/Trash_Classification_App-CNN`, `https://github.com/Hardik-Sankhla/CNN-Plastic-Waste-Classification`.
  - Dữ liệu: *TrashNet* (~2.500 ảnh, 6 lớp — rất gọn nhẹ, train cực nhanh!) hoặc *Garbage Classification* (Kaggle, 6–12 lớp).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: Trích đặc trưng màu RGB/Histogram + `SVM` hoặc `RandomForestClassifier`.
  - Hiện đại: `Custom CNN` (3–4 khối Conv2D + MaxPool + BatchNorm) **vs** `MobileNetV2` / `EfficientNetB0` Transfer Learning (fine-tune 2 giai đoạn như Chương 14).
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Hỗ trợ cả **Upload ảnh** và **Chụp trực tiếp từ Webcam (`st.camera_input`)** ➔ Phân loại loại rác, chỉ dẫn bỏ vào **Thùng màu nào** (Tái chế / Hữu cơ / Rác thường), kèm mẹo xử lý (rửa sạch vỏ chai, bóc nhãn...).
- **Phân công 3 SV:** SV1 (Thu thập thêm 50–100 ảnh rác thực tế tại Việt Nam test mô hình, pipeline `tf.data`) — SV2 (So sánh SVM/CNN/MobileNetV2, vẽ biểu đồ loss/accuracy & confusion matrix) — SV3 (Streamlit có Camera Input + Hướng dẫn tái chế + Báo cáo).

---

### DT10: Hệ thống Nhận diện Biển báo Giao thông (Traffic Sign Recognition)
- **Bối cảnh thực tiễn:** Thành phần cốt lõi trong hệ thống hỗ trợ lái xe nâng cao (ADAS) và xe tự hành, giúp nhận dạng chính xác biển báo trên đường trong nhiều điều kiện ánh sáng.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb` (Multiclass Confusion Matrix phân tích lỗi giữa các biển báo dễ nhầm), `11_training_deep_neural_networks_VN.ipynb`, `14_deep_computer_vision_with_cnns_VN.ipynb`.
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/WasifSohail5/Traffic-Sign-Recognition-System`, `https://github.com/Al-Farhan-Seg/traffic-sign-recognition-app`.
  - Dữ liệu: *GTSRB (German Traffic Sign Recognition Benchmark)* (43 lớp, có thể lọc chọn 15–20 lớp phổ biến hoặc chạy đủ 43 lớp trên Colab) + bổ sung ảnh kiểm thử biển báo Việt Nam tương đồng (cấm đi ngược chiều, giới hạn tốc độ, dừng lại...).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: Trích đặc trưng `HOG` (Histogram of Oriented Gradients) bằng `skimage` / `OpenCV` + `LinearSVC` hoặc `RandomForestClassifier`.
  - Hiện đại: Mạng `CNN` (BatchNorm + Dropout + Data Augmentation xoay nhẹ/thay đổi độ sáng) và đối chứng với `MobileNetV2`.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Cho phép tải ảnh biển báo, có chức năng **giả lập điều kiện thời tiết/mờ/thiếu sáng** để kiểm tra độ bền của mô hình, dịch nghĩa tên biển báo & mức phạt/chỉ dẫn tiếng Việt theo quy chuẩn giao thông.
- **Phân công 3 SV:** SV1 (EDA phân bố mất cân bằng 43 lớp, trích xuất HOG & Augmentation) — SV2 (Huấn luyện SVM-HOG vs CNN, phân tích cặp biển dễ nhầm qua Confusion Matrix) — SV3 (App Streamlit có bộ lọc test ảnh nhiễu + Báo cáo/Slide).

---

### DT11: Sàng lọc Viêm phổi qua X-Quang Ngực **HOẶC** Giám sát An toàn Lao động / Đếm Phương tiện với YOLOv8
*(Nhóm có thể chọn **1 trong 2 hướng** tùy định hướng Y tế hay Thị giác thời gian thực)*
- **Kế thừa Notebook môn học:** `10.1_neural_nets_with_keras_VN.ipynb`, `11_training_deep_neural_networks_VN.ipynb`, `14_deep_computer_vision_with_cnns_VN.ipynb` (mục Object Detection & CNN Architectures).
- **GitHub & Dữ liệu tham khảo:**
  - *Nhánh A (Y tế — X-Quang Viêm phổi):* `https://github.com/AmirChGit/Pneumonia-CNN-Detection`, `https://github.com/SiddharthRajpal/HealthVision` — Bộ *Chest X-Ray Images (Pneumonia)* (Kaggle — 5.863 ảnh, 2 lớp `NORMAL` vs `PNEUMONIA`).
  - *Nhánh B (Object Detection — YOLOv8):* `https://github.com/CodingMantras/yolov8-streamlit-detection-tracking`, `https://github.com/josebenitezg/yolov8-streamlit-app` — Đếm phương tiện giao thông / Phát hiện người đội mũ bảo hiểm.
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - *Nhánh A:* So sánh `RandomForest`/`SVM` trên đặc trưng giảm chiều PCA (hoặc MLP) với `CNN` tùy chỉnh & `DenseNet121`/`ResNet50` Transfer Learning + `class_weight` xử lý lệch lớp; tối ưu **Recall** phát hiện ca bệnh + **Grad-CAM** vùng phổi mờ.
  - *Nhánh B:* So sánh kiến trúc cổ điển (Haar Cascade / HOG+SVM) với mạng hiện đại `YOLOv8` (Ultralytics), đánh giá bằng **mAP@0.5**, **Precision**, **Recall**, tốc độ **FPS**.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:** Hiển thị ảnh đầu ra có vùng khoanh chú ý (Grad-CAM hoặc Bounding Box), thống kê số lượng/tỷ lệ tin cậy và xuất kết quả.
- **Phân công 3 SV:** SV1 (Chuẩn bị dữ liệu, xử lý lệch lớp / gán nhãn Roboflow) — SV2 (Huấn luyện so sánh mô hình cổ điển vs CNN/YOLOv8) — SV3 (Streamlit App + Grad-CAM / Video upload + Báo cáo).

---

### DT12: Hệ thống Phân tích Cảm xúc Bình luận Tiếng Việt (Thương mại Điện tử / Phim ảnh)
- **Bối cảnh thực tiễn:** Hàng ngàn bình luận trên Shopee, Tiki, TikTok Shop hoặc rạp phim khiến chủ cửa hàng không thể đọc thủ công; cần hệ thống AI tiếng Việt tự phân loại khen/chê/góp ý và rút trích từ khóa nổi bật.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb`, `13_loading_and_preprocessing_data_VN.ipynb` (`TextVectorization`), `16_nlp_with_rnns_and_attention_VN.ipynb` (Padding, `mask_zero=True`, `GRU`/`LSTM`, `Attention`, thư viện `transformers` của Hugging Face).
- **GitHub & Models tham khảo:**
  - GitHub: `https://github.com/vndee/bertvi-sentiment`, `https://github.com/undertheseanlp/NLP-Vietnamese`.
  - Hugging Face Hub: `5CD-AI/Vietnamese-Sentiment-visobert`, `wonrax/phobert-base-vietnamese-sentiment`.
  - Dữ liệu: *UIT-VSFC* (Đánh giá giảng viên của sinh viên ĐH CNTT) hoặc *AIVIVN 2019 Vietnamese Sentiment* / *Shopee Reviews Vietnamese* (Kaggle).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Thực nghiệm tiến hóa qua **3 thế hệ** đúng tinh thần Chương 3–16:
    1. Kinh điển (CLO2): `TF-IDF` (word & n-gram) + `LogisticRegression` / `LinearSVC` / `MultinomialNB`.
    2. Hồi quy RNN (CLO3): `TextVectorization` + `Embedding(mask_zero=True)` + `Bidirectional(GRU/LSTM)` trong Keras.
    3. Transformer (CLO3): Fine-tune hoặc đánh giá so sánh `PhoBERT` / `ViSoBERT` qua Hugging Face `transformers`.
- **Sản phẩm Web Demo (Streamlit / Gradio) & Dấu ấn nhóm:**
  - Chuẩn hóa teencode/viết tắt tiếng Việt ("ko", "đc", "sp ok", emoji); cho phép nhập câu đơn hoặc upload CSV hàng trăm bình luận để vẽ **Biểu đồ tròn tỷ lệ Khen/Chê**, **WordCloud** từ khóa phàn nàn, và so sánh dự đoán giữa 3 mô hình trên cùng 1 câu!
- **Phân công 3 SV:** SV1 (Thu thập & tiền xử lý teencode tiếng Việt, EDA độ dài câu & WordCloud) — SV2 (Huấn luyện & lập bảng so sánh TF-IDF+SVM vs Bi-GRU vs PhoBERT/ViSoBERT) — SV3 (Streamlit Dashboard phân tích batch CSV + Báo cáo/Slide).

---

### DT13: Hệ thống Phát hiện Tin giả (Fake News) & Tin nhắn / Email Lừa đảo Rác (Spam Detector)
- **Bối cảnh thực tiễn:** Người dùng mạng xã hội và email đối mặt với lượng lớn tin nhắn lừa đảo tài chính, tin giả giật gân; cần công cụ phân loại nhanh tin đáng tin hay nghi ngờ lừa đảo.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb` (Precision/Recall trade-off, Confusion Matrix), `04.1_training_linear_models_VN.ipynb` (Logistic Regression), `16_nlp_with_rnns_and_attention_VN.ipynb` (RNN/LSTM & Hugging Face Transformers).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/AmirhosseinHonardoust/Fake-News-Detector`, `https://github.com/muqadasejaz/Fake-News-Detection`.
  - Dữ liệu: *VFND (Vietnamese Fake News Dataset)* / *VNTC* hoặc *SMS Spam Collection* + *WELFake / Fake and Real News* (Kaggle).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: `TfidfVectorizer` (unigram + bigram) + `MultinomialNB`, `LogisticRegression`, `LinearSVC`.
  - Hiện đại: Mạng `Embedding + Bi-LSTM` (hoặc `1D CNN` xử lý chuỗi văn bản) và/hoặc `DistilBERT`/`PhoBERT`.
  - Phân tích sâu **Data Leakage** (loại bỏ tên báo nguồn bị lộ nhãn như gợi ý từ repo tham khảo!) và giải thích trọng số từ khóa nghi ngờ.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Dán nội dung tin nhắn/bài báo ➔ Trả về nhãn Thật / Giả (hoặc Spam / An toàn), xác suất tin cậy và **Highlight các từ/cụm từ khiến mô hình đánh dấu rủi ro** (dựa trên trọng số hệ số Logistic Regression/TF-IDF).
- **Phân công 3 SV:** SV1 (Làm sạch văn bản, loại stopword & chống rò rỉ nhãn) — SV2 (So sánh Naive Bayes, SVM, Bi-LSTM/BERT, kiểm định Cross-validation) — SV3 (Streamlit highlighting từ khóa nghi ngờ + Báo cáo/Slide).

---

### DT14 *(Dự phòng / Nâng cao)*: Dự báo Chuỗi Thời gian Nhu cầu Điện năng / Thời tiết / Chất lượng Không khí
- **Bối cảnh thực tiễn:** Dự báo phụ tải tiêu thụ điện hoặc chỉ số AQI/nhiệt độ các ngày tiếp theo giúp điều phối lưới điện và cảnh báo môi trường đô thị.
- **Kế thừa Notebook môn học:**
  - `02.1_end_to_end_machine_learning_project_VN.ipynb`, `07_ensemble_learning_and_random_forests_VN.ipynb`, `15_processing_sequences_using_rnns_and_cnns_VN.ipynb` (Cửa sổ trượt `tf.data.Dataset.window`, sai phân khử tính thời vụ, dự báo đa bước Multi-step, `GRU`, `LSTM`, `Conv1D` WaveNet).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/harshitv804/Time-Series-Forecasting-LSTM-Streamlit`, `https://github.com/AmirhosseinHonardoust/LSTM-Time-Series-Forecasting`, `https://github.com/zq1412/Streamlit-LSTM-Stock-Prediction`.
  - Dữ liệu: *Hourly Energy Consumption (PJM)* / *Vietnam Weather / Air Quality (AQI)* / *Bitcoin & Stock Historical Data*.
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Chú ý chia tập Train/Val/Test **theo trình tự thời gian** (tuyệt đối không random shuffle phá vỡ thời gian!).
  - Kinh điển: Biến đổi chuỗi thành bảng đặc trưng trễ (Lag features + Rolling mean + đặc trưng thứ/giờ) chạy `LinearRegression` và `RandomForestRegressor`.
  - Hiện đại: Mạng `LSTM` / `GRU` hoặc `Conv1D` với `padding='causal'` theo Chương 15. Đánh giá bằng **RMSE**, **MAE**, **MAPE**.
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Dashboard chọn số bước dự báo tương lai (1–14 ngày), vẽ biểu đồ đường tương tác **Plotly** đối chiếu Thực tế vs Mô hình Kinh điển vs Mô hình LSTM.
- **Phân công 3 SV:** SV1 (Phân tích xu hướng & tính mùa vụ, sai phân, tạo cửa sổ trượt) — SV2 (Huấn luyện Linear/RF lag-features vs GRU/LSTM, đánh giá RMSE/MAE) — SV3 (Streamlit Plotly Dashboard + Báo cáo/Slide).

---

### DT15 *(Dự phòng / Nâng cao)*: Phát hiện Gian lận Giao dịch Thẻ Tín dụng (Anomaly Detection)
- **Bối cảnh thực tiễn:** Giao dịch gian lận chỉ chiếm dưới 0.2% tổng giao dịch nên mô hình phân lớp thông thường rất dễ bỏ sót. Cần kết hợp phương pháp phát hiện bất thường Không giám sát.
- **Kế thừa Notebook môn học:**
  - `03_classification_VN.ipynb` (Precision-Recall Curve cho dữ liệu lệch cực đại), `08_dimensionality_reduction_VN.ipynb` (PCA), `09_unsupervised_learning_VN.ipynb` (Phát hiện bất thường GMM/Clustering), `17_autoencoders_gans_and_diffusion_models_VN.ipynb` (Autoencoder học tái tạo dữ liệu bình thường).
- **GitHub & Dữ liệu tham khảo:**
  - Repo: `https://github.com/sejalhadke/credit-card-fraud-detection-autoencoder`, `https://github.com/prathamesh693/Credit-Card-Fraud-Detection-Using-Anomaly-Detection`, `https://github.com/goutamhegde002/Creditcard-Fraud-Detection-Application-`.
  - Dữ liệu: *Credit Card Fraud Detection* (Kaggle / ULB — 284.807 giao dịch, 0.172% gian lận).
- **Thực nghiệm bắt buộc (CLO2 + CLO3):**
  - Kinh điển: `LogisticRegression` / `RandomForestClassifier` (kết hợp `RobustScaler` cho `Amount` và `Time`) **vs** thuật toán phát hiện bất thường kinh điển `IsolationForest`.
  - Hiện đại: Mạng **Autoencoder** (Keras Chương 17) **chỉ huấn luyện trên giao dịch hợp lệ**, phát hiện gian lận dựa trên **Reconstruction Error** vượt ngưỡng!
  - Metric: **PR-AUC (Average Precision)**, **Precision**, **Recall**, **F1-Score** (tuyệt đối không chỉ khoe Accuracy 99.8%!).
- **Sản phẩm Web Demo (Streamlit) & Dấu ấn nhóm:**
  - Upload file CSV giao dịch kiểm thử, hiển thị thanh trượt điều chỉnh **Ngưỡng lỗi tái tạo (Threshold)** để thấy trực tiếp biểu đồ phân bố sai số tái tạo giữa giao dịch Sạch và Gian lận.
- **Phân công 3 SV:** SV1 (EDA, trực quan hóa phân bố lệch, chuẩn hóa `RobustScaler`) — SV2 (Huấn luyện IsolationForest vs Autoencoder Keras, tính PR-AUC) — SV3 (App Streamlit điều chỉnh ngưỡng động + Báo cáo/Slide).

---

## 6. Bộ Câu Hỏi Vấn Đáp Phản Biện Mẫu (Phân Loại Công Bằng Từng Cá Nhân)

Trong **4–5 phút hỏi đáp** khi bảo vệ, để chống tình trạng 1 bạn gánh team còn 2 bạn đứng đọc slide, Giảng viên hỏi trực tiếp theo đúng vai trò đã đăng ký của từng sinh viên:

1. **Hỏi Thành viên phụ trách Dữ liệu & Tiền xử lý (CLO1):**
   - *"Trong bộ dữ liệu của nhóm có những vấn đề gì (thiếu dữ liệu, ngoại lai, mất cân bằng lớp, văn bản nhiễu)? Nhóm đã xử lý thế nào?"*
   - *"Tại sao phải dùng `StandardScaler` / `fit_transform` chỉ trên tập Train mà không `fit` trên toàn bộ dữ liệu trước khi chia Train/Test?"* (Kiểm tra khái niệm Data Leakage).
   - *"Biểu đồ EDA nào chỉ ra đặc trưng ảnh hưởng mạnh nhất đến bài toán?"*
2. **Hỏi Thành viên phụ trách Thuật toán & Đánh giá (CLO2 + CLO3):**
   - *"Hãy mở file `.ipynb` hoặc `train.py`: chỉ rõ mô hình Kinh điển và mô hình Hiện đại chạy ở dòng nào? Khi đổi tham số X thì kết quả thay đổi ra sao?"*
   - *"Tại sao bài toán của nhóm lại dùng Metric này (ví dụ: tại sao ưu tiên Recall thay vì Accuracy, hoặc dùng RMSE thay vì MAE)?"*
   - *"Vì sao mô hình hiện đại thắng (hoặc không thắng vượt trội) so với mô hình kinh điển trong thực nghiệm của nhóm?"*
3. **Hỏi Thành viên phụ trách Sản phẩm Demo & GitHub (CLO4 + Kỹ năng nhóm):**
   - *"Mở ứng dụng Demo và thử nhập một dữ liệu bất thường / trường hợp biên (hoặc ảnh mới ngoài tập test) xem kết quả dự đoán có hợp lý không?"*
   - *"File `app.py` tải mô hình từ đâu và tiền xử lý dữ liệu nhập từ người dùng thế nào để khớp 100% lúc huấn luyện?"*
   - *"Mở trang GitHub của nhóm, chỉ rõ những commit nào do em tự thực hiện và khó khăn lớn nhất cả nhóm gặp phải là gì?"*
