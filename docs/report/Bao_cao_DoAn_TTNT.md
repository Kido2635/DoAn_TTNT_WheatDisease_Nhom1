KHUNG BÁO CÁO ĐỒ ÁN TTNT – ĐỌC TRƯỚC KHI VIẾT (phần này không vào file Word)

Build: python docs/report/scripts/build_report_docx.py  -> docs/report/Bao_cao_DoAn_TTNT.docx
Bìa, bảng phân công (tên, MSSV, vai trò theo bản đã nộp) và mục lục do script tự dựng, không viết ở đây.

Văn phong: văn xuôi học thuật, ngôi "nhóm", không in đậm trong thân bài, hạn chế gạch đầu dòng,
số thập phân dùng dấu phẩy (0,8323), thuật ngữ tiếng Anh để trong ngoặc ở lần đầu,
mỗi hình/bảng đều được nhắc tới trong đoạn văn trước nó.

# Danh mục các ký hiệu, các chữ viết tắt

| Ký hiệu / Viết tắt | Tên gọi và ý nghĩa |
|---|---|
| CNN | Convolutional Neural Network (Mạng nơ-ron tích chập) |
| CV | Cross-Validation (Kiểm tra chéo) |
| EDA | Exploratory Data Analysis (Phân tích dữ liệu khám phá) |
| F1 | F1-Score, trung bình điều hòa của Precision và Recall |
| FN / FP / TN / TP | False Negative / False Positive / True Negative / True Positive |
| IoU | Intersection over Union |
| PCA | Principal Component Analysis (Phân tích thành phần chính) |
| SAM | Segment Anything Model |
| SVM | Support Vector Machine |
| t-SNE / UMAP | Các phương pháp giảm chiều phi tuyến để trực quan hóa |
| YOLO-cls | Biến thể phân loại ảnh của họ mô hình YOLO (Ultralytics) |

# Chương 1. Giới thiệu đề tài và cơ sở lựa chọn phương án

## 1.1. Đặt vấn đề và mục tiêu đề tài

Lúa mì là một trong những cây lương thực chủ lực trên toàn cầu, nhưng năng suất thường xuyên bị suy giảm nghiêm trọng bởi các loại nấm bệnh, vi khuẩn và sâu hại như rỉ sắt vàng, rỉ sắt nâu, rỉ sắt đen, phấn trắng, đạo ôn, Fusarium bông hay rệp hại. Trong thực tiễn canh tác, việc giám định bệnh cây trồng chủ yếu dựa vào quan sát trực quan bằng mắt thường của người nông dân hoặc cán bộ bảo vệ thực vật. Cách tiếp cận này tốn nhiều thời gian, phụ thuộc lớn vào kinh nghiệm cá nhân và rất dễ nhầm lẫn giữa các bệnh có biểu hiện hình thái gần giống nhau trên đồng ruộng, đặc biệt trong điều kiện ánh sáng thay đổi và hậu cảnh phức tạp.

Trước yêu cầu đó, đồ án hướng tới xây dựng một quy trình nhận diện và phân loại tự động 15 lớp bệnh, sâu hại và lá khỏe trên cây lúa mì dựa trên thị giác máy tính và học sâu. Đề tài tập trung vào ba mục tiêu chính. Mục tiêu thứ nhất là phân tích khám phá, làm sạch dữ liệu chống rò rỉ, chia cố định ba tập huấn luyện, kiểm định và kiểm tra theo tỷ lệ 70/15/15, đồng thời tích hợp mô hình tách nền SAM để tạo ra hai nhánh dữ liệu đối chứng gồm ảnh gốc và ảnh đã tách nền. Mục tiêu thứ hai là xây dựng, huấn luyện và tối ưu hóa siêu tham số cho hai họ mô hình phân loại ảnh đại diện là YOLO-cls và mạng CNN đối chứng EfficientNet-B0 trên cả hai nhánh dữ liệu nhằm đánh giá định lượng hiệu quả của tiền xử lý tách nền. Mục tiêu thứ ba là đánh giá khách quan các kịch bản trên tập kiểm tra độc lập bằng bộ chỉ số phù hợp với bài toán mất cân bằng lớp, lựa chọn mô hình vô địch một cách khoa học và đóng gói thành ứng dụng Demo Gradio có thể tương tác trực tiếp.

## 1.2. Tính tương thích dữ liệu và cơ sở điều chỉnh sang Hướng A

Tập dữ liệu Wheat Plant Diseases được nhóm khai thác trên nền tảng Kaggle [1] chỉ cung cấp nhãn phân loại ở cấp độ toàn ảnh (image-level classification), hoàn toàn không có nhãn khung bao (bounding box) hay mặt nạ phân vùng (segmentation mask) cho từng vết bệnh. Do đó, các kiến trúc phát hiện vật thể như R-CNN hay YOLO phiên bản phát hiện không thể áp dụng trực tiếp nếu không gán nhãn thủ công lại trên hơn mười nghìn ảnh. Ngược lại, mô hình Segment Anything Model (SAM) [2] hoạt động theo cơ chế phân vùng không gắn nhãn lớp (class-agnostic segmentation), nghĩa là mô hình chỉ cần gợi ý điểm (point prompt) để tách vùng lá hoặc bông lúa mì khỏi hậu cảnh đất, cỏ và bầu trời mà không yêu cầu nhãn phân vùng bệnh học sẵn có.

Trên cơ sở tương thích dữ liệu đó, nhóm chốt triển khai theo Hướng A đã đăng ký trong bản phân công nộp cho giảng viên. Trong phương án này, SAM (cụ thể là biến thể nhẹ MobileSAM [3]) đóng vai trò bước tiền xử lý tách nền tự động để so sánh song song với nhánh ảnh gốc. Đối với bài toán phân loại đa lớp, nhóm lựa chọn mô hình YOLO-cls [4] của hệ sinh thái Ultralytics làm nhánh chính nhờ tốc độ suy luận nhanh, đồng thời sử dụng EfficientNet-B0 [5] làm mạng CNN đối chứng nhằm đánh giá cân bằng giữa độ chính xác và chi phí tính toán.

## 1.3. Kiến trúc tổng thể hệ thống

Toàn bộ luồng xử lý của hệ thống được tổ chức nhất quán theo một hợp đồng tệp đầu vào và đầu ra duy nhất, khóa hạt giống ngẫu nhiên (RANDOM_SEED = 42) để bảo đảm khả năng tái lập. Từ dữ liệu thô Kaggle, quy trình đi qua giai đoạn làm sạch và chuẩn hóa kích thước 224 × 224 RGB, sau đó chia phân tầng bảo toàn cụm ảnh gần trùng thành ba tập độc lập. Dữ liệu tập huấn luyện được đưa qua bước phân tích khám phá, học không giám sát và huấn luyện mô hình học máy cơ sở để rút ra trọng số lớp, chính sách tăng cường dữ liệu giữ màu và giả thuyết các cặp lớp dễ nhầm lẫn. Tiếp theo, hệ thống tách làm hai nhánh dữ liệu gồm ảnh gốc và ảnh qua MobileSAM, đưa lần lượt vào hai họ mô hình YOLO11s-cls và EfficientNet-B0 với hai cấu hình Baseline và Tuned. Cuối cùng, mô hình vô địch được chọn dựa trên điểm Macro F1 của tập kiểm định trước khi mở tập kiểm tra duy nhất một lần để lập bảng so sánh và tích hợp vào giao diện Demo Gradio. Sơ đồ khối tổng thể của hệ thống được trình bày ở Hình 1.1.

![Hình 1.1: Kiến trúc tổng thể hệ thống phân loại bệnh cây lúa mì theo Hướng A](outputs/figures/00_kien_truc_tong_the.png)

# Chương 2. Phân tích, làm sạch và tiền xử lý dữ liệu

## 2.1. Tổng quan và các thông số của tập dữ liệu

Tập dữ liệu gốc Wheat Plant Diseases (kushagra3204/wheat-plant-diseases) trên Kaggle [1] gồm 14.154 tệp ảnh phân bổ vào 15 lớp, bao gồm 14 lớp bệnh hoặc sâu hại và 1 lớp lá khỏe (Healthy). Trong cấu trúc thư mục gốc, tên lớp bị đặt không đồng nhất giữa các tập con, ví dụ như thư mục *Black Rust* trong tập huấn luyện nhưng lại là *black_rust_test* hoặc *blast_test_valid* trong các tập còn lại. Nhóm đã chuẩn hóa toàn bộ tên thư mục về 15 tên chuẩn theo thứ tự bảng chữ cái và thực hiện đổi mã nhãn (label encoding) sang số nguyên *label_id* từ 0 đến 14, lưu cố định trong tệp *data_processed/label_mapping.json* để dùng xuyên suốt mọi giai đoạn sau. Phân bố số lượng ảnh sau khi làm sạch giữa 15 lớp cùng tỷ lệ chia tập được thể hiện trên Hình 2.1, còn hình thái triệu chứng điển hình của từng lớp được minh họa trong lưới ảnh mẫu tại Hình 2.2.

![Hình 2.1: Phân bố số lượng ảnh theo 15 lớp](outputs/figures/02_eda_class_distribution.png)

![Hình 2.2: Ảnh mẫu của 15 lớp](outputs/figures/02_eda_sample_grid_15_classes.png)

Để tránh rò rỉ thông tin từ tập kiểm tra, mọi thống kê về khoảng giá trị điểm ảnh, kích thước ảnh gốc và phân bố màu sắc đều chỉ được tính trên tập huấn luyện. Giá trị cường độ điểm ảnh trước chuẩn hóa trải đều toàn bộ miền từ 0 đến 255 ở cả ba kênh đỏ, lục và lam, trong đó kênh lam có giá trị trung bình thấp hơn rõ rệt do sắc xanh lá và vàng nâu của cây lúa mì chiếm ưu thế. Sau khi quy đổi về khoảng 0 đến 1 và chuẩn hóa theo trung bình cùng độ lệch chuẩn chuẩn ImageNet, phân bố ba kênh được đưa về quanh giá trị 0 với độ lệch chuẩn gần 1, giúp ổn định quá trình lan truyền ngược khi tinh chỉnh mạng sâu. Các chỉ số định lượng cụ thể của từng kênh màu được tổng hợp trong Bảng 2.1.

{{csv outputs/tables/02_eda_pixel_stats.csv | cols=channel,raw_min,raw_max,raw_mean,raw_std,imagenet_norm_mean,imagenet_norm_std | headers=Kênh,Min,Max,Trung bình,Độ lệch chuẩn,TB sau chuẩn hóa,ĐLC sau chuẩn hóa | caption=Bảng 2.1: Khoảng giá trị điểm ảnh theo kênh màu trên tập huấn luyện | digits=3}}

Về kích thước và hệ màu, ảnh gốc có độ phân giải biến thiên rất mạnh: các lớp như *Brown Rust* chứa những ảnh nhỏ đến 44 × 31 điểm ảnh trong khi một số ảnh *Brown Rust* và *Healthy* đạt tới 6.000 × 6.600 điểm ảnh; riêng lớp *Yellow Rust* được đồng nhất ở kích thước 256 × 256 điểm ảnh. Ngoài hệ màu RGB chiếm đa số (10.032 ảnh sau làm sạch), dữ liệu còn chứa 820 ảnh RGBA, 34 ảnh hệ màu bảng (P) và 1 ảnh CMYK, tất cả đều được chuyển đổi an toàn về RGB ba kênh. Phân bố kích thước và tỷ lệ khung hình theo từng lớp được trực quan hóa trên Hình 2.3. Đối với đặc trưng sắc độ (Hue) và kênh RGB trên Hình 2.4, nhóm bệnh rỉ sắt thể hiện rõ sự khác biệt về tỷ lệ kênh đỏ trên xanh lá và góc sắc độ: *Brown Rust* có sắc độ trung bình 54,03° (R/G = 1,0584), *Black Rust* ở mức 58,40° (R/G = 1,0240), trong khi *Yellow Rust* dịch về 71,70° (R/G = 0,9307), *Healthy* quanh 68,99° và *Mildew* nghiêng hẳn về 86,39°. Nhận định này là cơ sở trực tiếp để nhóm hạn chế biến đổi sắc độ mạnh trong bước tăng cường dữ liệu.

![Hình 2.3: Phân bố kích thước ảnh gốc](outputs/figures/02_eda_image_dimensions.png)

![Hình 2.4: Đặc trưng màu RGB và HSV theo lớp](outputs/figures/02_eda_rgb_hsv_by_class.png)

## 2.2. Xử lý dữ liệu lỗi và dữ liệu trùng lặp

Quy trình quét đệ quy toàn bộ dữ liệu gốc sử dụng hai bước xác thực tệp ảnh bằng thư viện PIL (*verify* cấu trúc và giải mã toàn bộ điểm ảnh) cho thấy không tồn tại thư mục ẩn, tệp không phải ảnh hay ảnh hỏng không đọc được. Tuy nhiên, khi kiểm toán mã băm MD5 trên 14.154 ảnh hợp lệ, nhóm phát hiện tình trạng trùng lặp và rò rỉ dữ liệu (data leakage) nghiêm trọng trong bộ chia gốc của Kaggle: toàn bộ 295 giá trị MD5 duy nhất của tập *valid* gốc đều trùng hoàn toàn với tập *test* gốc, đồng thời 193 ảnh *valid* và 486 ảnh *test* cũng xuất hiện trong tập *train* gốc. Nếu giữ nguyên cách chia này, điểm đánh giá sẽ bị thổi phồng giả tạo do mô hình thực chất đã nhìn thấy ảnh kiểm tra trong lúc huấn luyện.

Nhóm xử lý triệt để bằng cách loại bỏ toàn bộ 582 ảnh thuộc 256 nhóm MD5 có nhãn mâu thuẫn nhau (cùng một nội dung tệp nhưng bị gán hai bệnh khác nhau) và loại 2.685 bản sao trùng cùng nhãn (gồm 1.689 bản sao nội tập và 996 bản sao xuyên tập gốc). Toàn bộ 10.887 ảnh sạch duy nhất còn lại được chuẩn hóa về hệ màu RGB và thu nhỏ trước (offline resize) về kích thước 224 × 224 bằng phép nội suy Lanczos, giúp tổng dung lượng ảnh giảm từ 6.280,57 MB xuống 351,32 MB (giảm 94,41%), rút ngắn đáng kể thời gian đọc dữ liệu trên GPU. Quá trình làm sạch chi tiết theo từng bước được trình bày trong Bảng 2.2.

{{csv outputs/tables/01_cleaning_summary.csv | cols=step,count,note | headers=Bước,Số ảnh,Ghi chú | caption=Bảng 2.2: Kết quả làm sạch dữ liệu | digits=0}}

## 2.3. Chia tập huấn luyện, kiểm định, kiểm tra

Cách chia mặc định của Kaggle phân bổ rất mất cân đối: tập huấn luyện chiếm 13.104 ảnh (92,58%), tập kiểm định chỉ có 300 ảnh (2,12%) và tập kiểm tra có 750 ảnh (5,30%). Với tập kiểm định quá nhỏ, mỗi lớp chỉ có trung bình 20 ảnh nên chỉ số đánh giá giữa các epoch bị nhiễu rất mạnh, khó tin cậy khi chọn siêu tham số và áp dụng dừng sớm. Ngoài trùng lặp tuyệt đối theo MD5, nhóm còn quét ảnh gần trùng (near-duplicate) bằng hàm băm cảm nhận dHash 64-bit với ngưỡng khoảng cách Hamming nhỏ hơn hoặc bằng 4 và phát hiện 1.173 cụm đa ảnh bao gồm 2.602 ảnh.

Để ngăn rò rỉ dữ liệu tinh vi từ các ảnh chụp gần giống nhau, nhóm áp dụng phương pháp chia phân tầng bảo toàn cụm dHash (group-aware stratified split) theo tỷ lệ chuẩn 70% huấn luyện, 15% kiểm định và 15% kiểm tra với hạt giống ngẫu nhiên cố định bằng 42. Kết quả thu được 7.611 ảnh Train (69,91%), 1.638 ảnh Validation (15,05%) và 1.638 ảnh Test (15,05%). Tập Train chỉ dùng để cập nhật trọng số và tính các thống kê có tham số; tập Validation được dùng để theo dõi quá trình hội tụ, dừng sớm và chọn mô hình vô địch; tập Test được phong tỏa hoàn toàn cho đến Giai đoạn 9 và chỉ mở đúng một lần để báo cáo khách quan. Mọi phép kiểm chứng tự động đều xác nhận không có bất kỳ MD5 hay cụm dHash nào giao nhau giữa ba tập và cả 15 lớp đều hiện diện đầy đủ trong từng tập như thống kê tại Bảng 2.3.

{{csv outputs/tables/01_split_summary.csv | cols=label_name,train,val,test,total | headers=Lớp,Train,Validation,Test,Tổng | caption=Bảng 2.3: Số ảnh mỗi lớp trong ba tập sau khi chia 70/15/15 | digits=0}}

## 2.4. Cân bằng dữ liệu

Dù đã khử trùng và chia phân tầng, dữ liệu sau làm sạch vẫn tồn tại sự mất cân bằng lớp đáng kể với tỷ số giữa lớp lớn nhất và nhỏ nhất là 7,85 lần: *Yellow Rust* có 1.351 ảnh (945 ảnh trong tập Train) trong khi *Stem Fly* chỉ có 172 ảnh (120 ảnh trong tập Train). Nếu huấn luyện bằng hàm mất mát thông thường và chỉ tối ưu Accuracy, mô hình sẽ có xu hướng ưu tiên các lớp đông ảnh và bỏ sót các bệnh hiếm nhưng nguy hiểm. Do đó, nhóm quyết định tính trọng số lớp (class weights) duy nhất từ phân bố tập Train để đưa vào hàm mất mát Cross-Entropy có trọng số, đồng thời sử dụng Macro F1 làm thước đo chính.

Bên cạnh trọng số nghịch đảo tần suất chuẩn (*balanced*), trong đó *Stem Fly* chịu hệ số rất lớn (4,2283 so với 0,5369 của *Yellow Rust*), nhóm còn tính thêm trọng số làm mượt theo căn bậc hai nghịch đảo tần suất (được chuẩn hóa về giá trị trung bình bằng 1,0). Phiên bản căn bậc hai đưa hệ số của *Stem Fly* về 1,8608 và *Yellow Rust* về 0,6631, giúp tăng mức độ chú ý cho các lớp thiểu số mà vẫn giữ gradient ổn định khi huấn luyện mạng sâu. Ngoài ra, để tăng đa dạng hình học mà không làm sai lệch màu sắc đặc trưng của vết bệnh, chính sách tăng cường dữ liệu (Data Augmentation) chỉ bật trên tập Train gồm lật ngang (xác suất 0,5), lật dọc (0,3), xoay ngẫu nhiên ±15°, cắt ngẫu nhiên tỷ lệ 0,8 đến 1,0 và biến đổi sáng, tương phản, bão hòa nhẹ với biên độ sắc độ *hue* giới hạn ở mức 0,02. Toàn bộ trọng số lớp tính trên tập Train được liệt kê tại Bảng 2.4.

{{csv outputs/tables/02_train_class_weights.csv | cols=label_name,train_count,weight_balanced_sklearn,weight_sqrt_smoothed_dl | headers=Lớp,Số ảnh train,Trọng số balanced,Trọng số căn bậc hai | caption=Bảng 2.4: Trọng số lớp tính trên tập huấn luyện | digits=4}}

## 2.5. Tìm hiểu nhóm dữ liệu và giảm chiều bằng học không giám sát

Nhằm hiểu cấu trúc tự nhiên của tập dữ liệu trước khi huấn luyện có giám sát, nhóm dùng mạng ResNet50 [6] tiền huấn luyện ImageNet1K_V2 ở trạng thái đóng băng để trích xuất vector đặc trưng 2.048 chiều cho toàn bộ ảnh. Sau đó, phép chuẩn hóa StandardScaler và phân tích thành phần chính (PCA) được khớp duy nhất trên tập Train rồi biến đổi sang tập Validation và Test. Đường cong phương sai tích lũy trên Hình 2.5 cho thấy cần 588 thành phần chính để giữ 80% phương sai, 962 thành phần cho 90%, 1.285 thành phần để bảo toàn 95,01% phương sai và 1.770 thành phần cho ngưỡng 99%. Như vậy, tập dữ liệu ảnh bệnh lúa mì phân tán trên rất nhiều hướng biến thiên (góc chụp, hậu cảnh, kích thước lá) nên khó nén xuống ít chiều mà không mất thông tin.

![Hình 2.5: Phương sai tích lũy của PCA](outputs/figures/02_pca_explained_variance.png)

Chiếu 50 thành phần PCA đầu tiên của mẫu phân tầng tập Train xuống không gian 2 chiều bằng hai thuật toán phi tuyến t-SNE [7] và UMAP [8] (Hình 2.6), có thể thấy một số lớp có màu sắc hoặc đối tượng nổi bật như *Yellow Rust* hay *Fusarium Head Blight* tạo thành các vùng tương đối tách biệt, nhưng nhiều lớp bệnh lá khác vẫn đan xen phức tạp.

![Hình 2.6: Trực quan hóa 2 chiều bằng t-SNE và UMAP](outputs/figures/02_tsne_umap_2d.png)

Nhóm tiếp tục áp dụng phân cụm K-Means trên không gian PCA 1.285 chiều với số cụm *k* quét từ 5 đến 25 để khảo sát qua biểu đồ Elbow và Silhouette Score (Hình 2.7). Điểm Silhouette đạt cực đại tại *k* = 5 với giá trị 0,1781 rồi giảm dần khi tăng số cụm; tại *k* = 15 (tương ứng đúng số lớp thực tế), điểm Silhouette là -0,0206, cho thấy các cụm tự nhiên chồng lấn đáng kể trong không gian Euclid sau PCA. Đối chiếu 15 cụm K-Means với 15 nhãn thật trên Hình 2.8 (đã căn chéo bằng thuật toán Hungarian) ghi nhận chỉ số Adjusted Rand Index (ARI) chỉ đạt 0,1493, Normalized Mutual Information (NMI) đạt 0,3443 và độ tinh khiết cụm (Purity) đạt 39,31%.

![Hình 2.7: Chọn số cụm K-Means bằng phương pháp elbow và silhouette](outputs/figures/02_kmeans_elbow_silhouette.png)

![Hình 2.8: Đối chiếu cụm K-Means (k = 15) với nhãn thật](outputs/figures/02_kmeans_k15_cluster_vs_label.png)

Để định lượng giả thuyết các cặp bệnh khó trước khi bước vào mô hình hóa, nhóm kết hợp tỷ lệ chồng lấn láng giềng 15-NN (theo độ đo cosine trong không gian PCA) và độ tương đồng cosine phân bố cụm K-Means. Mười cặp lớp có mức độ chồng lấn mạnh nhất được tổng hợp ở Bảng 2.5, đứng đầu là *Aphid <-> Mite* (chồng lấn kNN 15,10%, cosine cụm 0,9929), *Leaf Blight <-> Tan Spot* (15,39%, 0,9810) và *Aphid <-> Stem Fly* (10,28%, 0,9956). Phát hiện này chứng minh đặc trưng ImageNet cố định chưa đủ phân tách rành mạch 15 lớp bệnh, tạo cơ sở khoa học để chuyển sang các mô hình phân loại tinh chỉnh sâu ở Chương 3 và kiểm chứng lại sự cải thiện ở Chương 4.

{{csv outputs/tables/02_unsupervised_confused_pairs.csv | cols=pair,knn15_sym_overlap_pct,kmeans15_cluster_cosine,combined_overlap_score | headers=Cặp lớp,Chồng lấn kNN (%),Cosine cụm,Điểm tổng hợp | caption=Bảng 2.5: Mười cặp lớp chồng lấn mạnh nhất trong không gian đặc trưng | digits=4 | rows=10}}

## 2.6. Tách nền bằng SAM

Ở Giai đoạn 6, nhóm triển khai MobileSAM [3] thông qua thư viện Ultralytics để tách nền cho toàn bộ 10.887 ảnh kích thước 224 × 224. Do dữ liệu không có khung bao, mỗi ảnh được cấp một điểm prompt dương tại chính tâm ảnh (112, 112). Hợp của các mặt nạ sinh ra được dùng để giữ lại vùng tiền cảnh (lá, thân hoặc bông lúa mì), trong khi vùng nền bên ngoài được đặt về màu đen (giá trị điểm ảnh bằng 0). Để tránh trường hợp SAM bắt nhầm một vết đốm quá nhỏ hoặc phủ kín cả khung hình, nhóm thiết lập ngưỡng kiểm tra diện tích mặt nạ từ 5% đến 97%; những ảnh nằm ngoài khoảng này kích hoạt cơ chế dự phòng (*fallback*), giữ nguyên ảnh gốc để không làm hỏng dữ liệu huấn luyện.

Kết quả thực thi trên toàn bộ 10.887 ảnh (*outputs/tables/06_stage6_report.json*) ghi nhận tỷ lệ *fallback* chung ở mức 28,54% và diện tích mặt nạ trung bình đạt 32,85%. Phân tích theo từng lớp cho thấy hiệu quả tách nền phụ thuộc mạnh vào bố cục ảnh. Các lớp có đối tượng lá hoặc vết bệnh chiếm vùng trung tâm rõ nét đạt tỷ lệ *fallback* thấp nhất, tiêu biểu là *Brown Rust* (15,59%, diện tích mặt nạ trung bình 39,82%), *Yellow Rust* (18,73%, 46,43%), *Stem Fly* (22,67%, 22,57%) và *Leaf Blight* (22,89%, 30,16%). Ngược lại, những lớp thường chụp cả bụi lúa dày đặc hoặc thân lá mảnh dễ hòa lẫn hậu cảnh có tỷ lệ *fallback* rất cao, đứng đầu là *Septoria* (58,17%, diện tích mặt nạ trung bình chỉ 12,61%), *Black Rust* (42,42%, 30,71%), *Mite* (35,93%, 33,44%), *Mildew* (35,63%, 20,41%) và *Smut* (33,14%, 35,12%), còn lớp *Healthy* cũng có tới 31,76% ảnh rơi vào dự phòng. Hình 2.9 minh họa trực quan ảnh gốc cạnh ảnh sau khi MobileSAM tách nền của cả 15 lớp, cho thấy một số trường hợp như *Septoria*, *Leaf Blight* hay *Yellow Rust* dù vượt qua ngưỡng diện tích nhưng vẫn bị cắt mất các phần lá nằm ở rìa khung hình.

![Hình 2.9: Ảnh gốc và ảnh sau khi SAM tách nền](outputs/figures/06_sam_before_after.png)

# Chương 3. Xây dựng và tối ưu hóa mô hình

## 3.1. Mô hình cơ sở và kiểm tra chéo 5-fold

Trước khi huấn luyện các mạng học sâu từ ảnh trực tiếp, nhóm thiết lập mốc cơ sở (baseline) thuộc nhánh học máy truyền thống gồm ba họ thuật toán khác nhau: máy vector hỗ trợ với nhân RBF (SVM-RBF), rừng ngẫu nhiên (Random Forest) và tăng cường gradient dựa trên cây (LightGBM) [9, 10]. Cả ba mô hình đều sử dụng đầu vào là ma trận đặc trưng PCA 1.285 chiều từ Giai đoạn 2 (chỉ nạp tập Train và Validation, giữ khóa tập Test), bật trọng số lớp *class_weight='balanced'* và được đóng gói trong *Pipeline* để chống rò rỉ giữa các fold. Nhóm áp dụng kiểm tra chéo phân tầng 5 phần (5-Fold Stratified Cross-Validation) kết hợp *RandomizedSearchCV* (6 tổ hợp siêu tham số mỗi mô hình) tối ưu trực tiếp theo *f1_macro*.

Kết quả trong Bảng 3.1 cho thấy *SVM_RBF* (chuẩn hóa L2 kết hợp *C* = 10,0 và *gamma* = *scale*) vượt trội rõ rệt hai mô hình dạng cây khi đạt điểm CV Macro F1 trung bình 0,8210 ± 0,0119 và đạt Val Accuracy 0,8089, Val Macro F1 0,7872 trên tập kiểm định độc lập. Ngược lại, *LightGBM* chỉ đạt Val Macro F1 0,7107 và *RandomForest* đạt 0,6651 do đặc trưng PCA dày đặc, liên tục vốn bất lợi với các mặt cắt trực giao theo trục tọa độ của cây quyết định. Mốc Val Macro F1 0,7872 của *SVM_RBF* là chuẩn tham chiếu quan trọng để chứng minh giá trị của việc tinh chỉnh mạng học sâu đầu-cuối (end-to-end).

{{csv outputs/tables/ml_experiment_log.csv | cols=model_name,cv_macro_f1_mean,cv_macro_f1_std,val_accuracy,val_macro_f1 | headers=Mô hình,CV Macro F1 (TB),CV Macro F1 (ĐLC),Val Accuracy,Val Macro F1 | caption=Bảng 3.1: Kết quả kiểm tra chéo 5-fold và trên tập kiểm định của các mô hình cơ sở | digits=4}}

## 3.2. Mô hình 1: YOLO-cls

Ở nhánh mô hình thứ nhất của Hướng A, nhóm sử dụng kiến trúc *YOLO11s-cls* của thư viện Ultralytics [4] tiền huấn luyện trên ImageNet. Khác với biến thể phát hiện vật thể, YOLO-cls lược bỏ phần Neck và Detection Head, chỉ giữ lại backbone trích xuất đặc trưng gồm các khối *C3k2* và *C2PSA* kết hợp tầng Global Average Pooling cùng một tầng phân loại tuyến tính 15 lớp. Sau khi điều chỉnh đầu ra về 15 lớp bệnh, mô hình *yolo11s-cls* có khoảng 5,46 triệu tham số (5.462.223 tham số thực tế).

Toàn bộ quá trình huấn luyện Giai đoạn 7 (YOLO-cls) và Giai đoạn 8 (EfficientNet-B0) được thực thi trên Google Colab Pro sử dụng GPU NVIDIA A100-SXM4-80GB (bước tách nền Giai đoạn 6 chạy trên NVIDIA L4). Với YOLO-cls, nhóm huấn luyện ba kịch bản gồm *yolo_baseline_orig* (cấu hình mặc định trên ảnh gốc), *yolo_tuned_orig* (cấu hình tối ưu trên ảnh gốc) và *yolo_tuned_sam* (cấu hình tối ưu trên ảnh đã tách nền MobileSAM). Lưu ý rằng Ultralytics tự động lưu trọng số tốt nhất (*best.pt*) theo độ chính xác top-1 trên tập kiểm định, sau đó nhóm chấm lại toàn bộ trên cùng hàm đánh giá Macro F1 để bảo đảm so sánh công bằng với mạng CNN đối chứng. Đường cong loss và độ chính xác top-1 theo epoch của ba kịch bản được thể hiện ở Hình 3.1: kịch bản *yolo_tuned_orig* hội tụ ổn định và dừng sớm ở epoch 46, vượt rõ *yolo_baseline_orig* (20 epoch), trong khi *yolo_tuned_sam* hội tụ chậm hơn và đạt mức nền thấp hơn xuyên suốt 50 epoch.

![Hình 3.1: Đường cong loss và accuracy của YOLO-cls](outputs/figures/07_yolo_learning_curves.png)

## 3.3. Mô hình 2: CNN đối chứng EfficientNet-B0

Mô hình đối chứng thứ hai là *EfficientNet-B0* [5] tiền huấn luyện ImageNet1K_V1, kiến trúc đại diện tiêu biểu cho nhóm mạng nơ-ron tích chập gọn nhẹ nhờ kết hợp khối *MBConv* (inverted residual với depthwise separable convolution), mô-đun chú ý kênh *Squeeze-and-Excitation* và nguyên lý mở rộng tỷ lệ kép (*compound scaling*). Sau khi thay đầu phân loại gốc bằng lớp *Dropout* và *Linear* cho 15 lớp lúa mì, mô hình có 4,027 triệu tham số thực tế.

Nhóm áp dụng chiến lược tinh chỉnh hai pha (*two-phase fine-tuning*) cùng độ chính xác hỗn hợp tự động (AMP) để tối ưu độ ổn định hội tụ. Ở pha A, toàn bộ backbone bị đóng băng và chỉ đầu phân loại được huấn luyện bằng bộ tối ưu AdamW với tốc độ học 10^{-3} nhằm làm ấm trọng số mới. Sang pha B, toàn mạng được mở khóa với tốc độ học phân tầng (10^{-4} cho backbone và 5 × 10^{-4} cho đầu phân loại), điều lịch giảm cosine (*CosineAnnealingLR* về mức 10^{-6}) và cắt chuẩn gradient tối đa bằng 1,0. Điểm khác biệt chính của cấu hình *Tuned* so với *Baseline* là bổ sung trọng số lớp căn bậc hai nghịch đảo tần suất, làm mượt nhãn (*label smoothing* = 0,1), tăng *dropout* từ 0,2 lên 0,3, mở rộng giới hạn epoch pha B và dừng sớm theo Val Macro F1 (*patience* = 7). Quá trình huấn luyện trên Hình 3.2 cho thấy *effnet_tuned_orig* đạt đỉnh hội tụ tại epoch 37 (dừng sớm ở epoch 43) với Val Macro F1 đạt 0,8633, cao hơn đáng kể cả *effnet_baseline_orig* (epoch tốt nhất 16/17, Val Macro F1 0,8365) lẫn *effnet_tuned_sam* (epoch tốt nhất 23/30, Val Macro F1 0,7650).

![Hình 3.2: Đường cong loss và Macro F1 của EfficientNet-B0](outputs/figures/08_cnn_learning_curves.png)

## 3.4. Tinh chỉnh siêu tham số và phương pháp lọc tham số tối ưu

Để minh chứng rõ ràng tác động của việc tinh chỉnh siêu tham số theo đúng tiêu chí đánh giá, nhóm giữ cố định dữ liệu chia tập 70/15/15 và hạt giống ngẫu nhiên 42, chỉ thay đổi có kiểm soát các tham số huấn luyện giữa hai cấu hình Baseline và Tuned của từng kiến trúc. Do toàn bộ ảnh đã được chuẩn hóa trước về 224 × 224 điểm ảnh ở Giai đoạn 1, kích thước ảnh đầu vào *imgsz* được giữ nguyên ở mức 224 cho cả hai cấu hình YOLO-cls thay vì phóng to giả tạo lên 256 hoặc 320. Đối với YOLO-cls Tuned, nhóm chuyển từ SGD sang AdamW, hạ tốc độ học khởi đầu từ 0,01 xuống 0,001 kèm làm ấm 3 epoch và lịch cosine, tăng *dropout* lên 0,3 và siết *hsv_h* = 0,01 để bảo toàn màu sắc vết bệnh tương thích với Quyết định 2 ở Giai đoạn 2. Toàn bộ siêu tham số thực tế đã chạy (trích xuất từ *src/stage07_yolo_cls.py* và *src/stage08_cnn_efficientnet.py*) được đối chiếu chi tiết trong Bảng 3.2.

Bảng 3.2: Siêu tham số cấu hình Baseline và Tuned đã thực thi
| Siêu tham số | YOLO-cls Baseline | YOLO-cls Tuned | EfficientNet-B0 Baseline | EfficientNet-B0 Tuned |
|---|---|---|---|---|
| Kích thước ảnh | 224 × 224 | 224 × 224 | 224 × 224 | 224 × 224 |
| Batch size | 16 | 32 | 32 | 32 |
| Bộ tối ưu (Optimizer) | SGD (momentum 0,9) | AdamW | AdamW | AdamW |
| Learning rate (khởi đầu / backbone) | 0,01 | 0,001 (lrf 0,01) | 0,0001 (head 0,0005) | 0,0001 (head 0,0005) |
| Weight decay | 0,0005 | 0,0001 | 0,01 | 0,01 |
| Cosine LR / Warmup | Không / 0 epoch | Có / 3 epoch | Có (pha B) / 2 epoch pha A | Có (pha B) / 3 epoch pha A |
| Số epoch tối đa | 20 | 50 | 2 + 15 (17) | 3 + 40 (43) |
| Early Stopping (patience) | Không (100) | 7 epoch | Không (100) | 7 epoch |
| Dropout | 0,0 | 0,3 | 0,2 | 0,3 |
| Label smoothing | 0,0 | 0,0 | 0,0 | 0,1 |
| Trọng số lớp (Class weights) | Không | Không | Đều (uniform) | Căn bậc hai (Train) |
| Tăng cường sắc độ (Hue) | Mặc định | 0,01 | 0,02 (giữ màu) | 0,02 (giữ màu) |

Phương pháp lọc tham số tối ưu của toàn bộ Hướng A tuân thủ chặt chẽ nguyên tắc không rò rỉ dữ liệu: mọi quyết định so sánh giữa Baseline và Tuned, cũng như chọn ra mô hình vô địch đại diện cuối cùng, đều căn cứ hoàn toàn vào điểm *Val Macro F1* trên tập kiểm định gồm 1.638 ảnh; tập kiểm tra bị khóa tuyệt đối trong suốt Giai đoạn 7 và 8. Kết quả thực nghiệm trên tập kiểm định của ba kịch bản YOLO-cls được tổng hợp ở Bảng 3.3 và của ba kịch bản EfficientNet-B0 được trình bày ở Bảng 3.4. Có thể thấy trên cả hai họ mô hình, cấu hình Tuned đều nâng cao rõ rệt Val Macro F1 trên ảnh gốc (+0,0210 với YOLO-cls và +0,0268 với EfficientNet-B0), đồng thời EfficientNet-B0 vượt trội YOLO-cls ở cả nhánh ảnh gốc lẫn ảnh tách nền SAM.

{{csv outputs/tables/07_yolo_experiment_log.csv | cols=exp_id,epochs_ran,train_time_sec,val_accuracy,val_macro_f1 | headers=Kịch bản,Số epoch,Thời gian (s),Val Accuracy,Val Macro F1 | caption=Bảng 3.3: Kết quả trên tập kiểm định của YOLO-cls | digits=4}}

{{csv outputs/tables/08_cnn_experiment_log.csv | cols=exp_id,epochs_ran,train_time_sec,val_accuracy,val_macro_f1 | headers=Kịch bản,Số epoch,Thời gian (s),Val Accuracy,Val Macro F1 | caption=Bảng 3.4: Kết quả trên tập kiểm định của EfficientNet-B0 | digits=4}}

# Chương 4. Đánh giá mô hình, so sánh kết quả và Demo

## 4.1. Lựa chọn độ đo đánh giá và lý do

Để đánh giá toàn diện bài toán phân loại 15 lớp bệnh cây lúa mì, nhóm sử dụng bốn độ đo chuẩn gồm Accuracy, Precision, Recall và F1-Score, được tính cho từng lớp từ bốn đại lượng TP, TN, FP, FN rồi lấy trung bình đều không trọng số (*macro average*) giữa 15 lớp. Bốn công thức cơ bản được định nghĩa từ (4.1) đến (4.4):

$$ Accuracy = (TP + TN) / (TP + TN + FP + FN) $$ (4.1)

$$ Precision = TP / (TP + FP) $$ (4.2)

$$ Recall = TP / (TP + FN) $$ (4.3)

$$ F1 = 2 × Precision × Recall / (Precision + Recall) $$ (4.4)

Trong bối cảnh tập dữ liệu có tỷ lệ mất cân bằng lớp lên tới 7,85 lần (*Yellow Rust* chiếm gấp gần tám lần *Stem Fly*), độ đo Accuracy tổng thể dễ tạo cảm giác lạc quan giả tạo nếu mô hình chỉ phân loại tốt các lớp đông ảnh. Ngược lại, *Macro F1* gán trọng số bình đẳng cho mỗi lớp bệnh bất kể số lượng mẫu, buộc mô hình vừa đạt Precision tốt để tránh báo động nhầm, vừa giữ Recall cao nhằm giảm thiểu nguy cơ bỏ sót ổ bệnh nguy hiểm. Vì vậy, nhóm lựa chọn *Macro F1* làm tiêu chí chính để xếp hạng và chốt mô hình vô địch, kèm theo Accuracy và Weighted F1 để tham chiếu.

Bên cạnh đó, đồ án không sử dụng chỉ số Intersection over Union (IoU) vì IoU là thước đo đánh giá mức độ chồng lấn không gian giữa khung bao hoặc mặt nạ dự đoán với nhãn vùng chuẩn (*ground-truth*) trong các bài toán phát hiện vật thể (*Object Detection*) và phân vùng ngữ nghĩa (*Semantic Segmentation*). Tập dữ liệu Wheat Plant Diseases chỉ cung cấp nhãn phân loại toàn ảnh và không có mặt nạ chuẩn cho bước tách nền MobileSAM, do đó không tồn tại cơ sở toán học để tính IoU.

## 4.2. Bảng tổng hợp kết quả trên tập kiểm tra

Tuân thủ nguyên tắc chống rò rỉ dữ liệu, mô hình vô địch được chọn trước khi mở tập kiểm tra dựa hoàn toàn trên *Val Macro F1*. Theo đó, kịch bản *effnet_tuned_orig* (EfficientNet-B0 Tuned trên ảnh gốc) đạt *Val Macro F1* cao nhất là 0,8633 nên được chốt làm mô hình vô địch và sao chép trọng số sang *outputs/models/best_model_A.pth*. Sau bước này, tập kiểm tra gồm 1.638 ảnh (cùng nhánh dữ liệu tương ứng cho từng kịch bản) được mở đúng một lần ở Giai đoạn 9 để đánh giá đồng loạt sáu kịch bản của Hướng A. Kết quả tổng hợp cùng độ trễ suy luận một ảnh (ms/ảnh, đo có *warmup* gồm cả tiền xử lý) được trình bày trong Bảng 4.1 và trực quan hóa trên Hình 4.1.

{{csv outputs/tables/09_bang41_test_comparison.csv | cols=kich_ban,du_lieu,test_accuracy,test_macro_precision,test_macro_recall,test_macro_f1,latency_ms_per_img | headers=Kịch bản,Dữ liệu,Accuracy,Precision (Macro),Recall (Macro),F1 (Macro),ms/ảnh | caption=Bảng 4.1: So sánh các kịch bản thực nghiệm trên tập kiểm tra | digits=4}}

Kết quả trên tập kiểm tra hoàn toàn nhất quán với thứ hạng trên tập kiểm định. Mô hình vô địch EfficientNet-B0 (Tuned) trên ảnh gốc tiếp tục dẫn đầu cả năm độ đo chất lượng với Test Accuracy 0,8510, Test Macro Precision 0,8325, Test Macro Recall 0,8350, Test Macro F1 0,8323 và Weighted F1 0,8523 (tăng +0,0193 Macro F1 so với bản Baseline ảnh gốc đạt 0,8130). So với YOLO11s-cls (Tuned) trên ảnh gốc (Test Accuracy 0,8327, Test Macro F1 0,8147, Weighted F1 0,8351), EfficientNet-B0 nhỉnh hơn 0,0176 về Macro F1, nhưng đổi lại YOLO-cls đạt tốc độ suy luận nhanh gấp khoảng 2,4 lần (6,288 ms/ảnh so với 15,259 ms/ảnh), rất phù hợp nếu cần ưu tiên triển khai thời gian thực trên thiết bị hạn chế tài nguyên. Ngoài ra, cả hai kiến trúc học sâu trên ảnh gốc đều vượt xa mốc cơ sở học máy truyền thống SVM-RBF ở Phụ lục A (0,7818 Test Macro F1).

![Hình 4.1: So sánh bốn độ đo của các kịch bản trên tập kiểm tra](outputs/figures/09_bang41_bar.png)

## 4.3. Phân tích nhầm lẫn và tác động của tiền xử lý SAM

Phân tích sâu hiệu năng theo từng lớp của mô hình vô địch EfficientNet-B0 (Tuned) trên ảnh gốc (*outputs/tables/09_per_class_best.csv*) kết hợp với ma trận nhầm lẫn chuẩn hóa theo hàng trên Hình 4.2 cho thấy mô hình phân tách rất tốt các bệnh có màu sắc hoặc kết cấu triệu chứng rõ rệt. Đứng đầu là *Yellow Rust* (Precision 0,9756, Recall 0,9852, F1 0,9804 trên 203 ảnh), *Fusarium Head Blight* (F1 0,9424), *Healthy* (F1 0,9169, Recall 0,9551), *Brown Rust* (F1 0,9038), *Septoria* (F1 0,8929), *Mildew* (F1 0,8869) và *Blast* (F1 0,8736). Nhóm trung bình gồm *Aphid* (0,8425), *Common Root Rot* (0,8324), *Mite* (0,8125), *Smut* (0,7895), *Black Rust* (0,7850) và lớp hiếm nhất *Stem Fly* (0,7843 trên 26 ảnh kiểm tra). Dù chỉ có 120 ảnh huấn luyện, *Stem Fly* vẫn đạt F1 gần 0,785 nhờ tác động tích cực của trọng số lớp căn bậc hai và *Macro F1* làm tiêu chí chọn mô hình.

Hai lớp khó nhất là *Tan Spot* (F1 0,6154, Precision 0,5669, Recall 0,6729) và *Leaf Blight* (F1 0,6264, Precision 0,6404, Recall 0,6129). Trên Hình 4.2, nguồn sai số lớn nhất chính là sự nhầm lẫn *Leaf Blight* sang *Tan Spot* (19%), cùng chiều ngược lại *Tan Spot* sang *Leaf Blight* (6%), *Tan Spot* sang *Common Root Rot* (7%) và *Tan Spot* sang *Mite* (7%). Ngoài ra, cặp sâu hại *Mite* và *Aphid* nhầm nhau lần lượt 8% và 4%, còn *Stem Fly* bị dự đoán nhầm sang *Black Rust* (8%) và *Mite* (8%). Các cặp sai số này khép vòng chính xác với giả thuyết chồng lấn được phát hiện hoàn toàn không giám sát ở Mục 2.5 (*Leaf Blight <-> Tan Spot* và *Aphid <-> Mite*), cho thấy hai bệnh đốm lá nâu này vẫn là thách thức thị giác nội tại do vết bệnh có màu sắc và hình dạng khá tương đồng khi thu nhỏ về 224 × 224 điểm ảnh. Đáng khích lệ là tỷ lệ nguy hiểm khi cây bệnh bị đoán nhầm thành *Healthy* giữ ở mức rất thấp (chỉ khoảng 4% ở *Black Rust* và *Brown Rust*, 3% ở *Mildew*, 2% ở *Septoria* và gần 0% ở hầu hết các lớp bệnh còn lại).

![Hình 4.2: Ma trận nhầm lẫn của mô hình tốt nhất trên tập kiểm tra](outputs/figures/09_confusion_matrix_best.png)

Đối với câu hỏi trọng tâm về tác động của tiền xử lý SAM, biểu đồ đối chứng ở Hình 4.3 cho thấy kết quả rõ ràng và nhất quán trên cả hai họ mô hình: với cấu hình MobileSAM một điểm prompt tại tâm ảnh, bước tách nền làm suy giảm mạnh hiệu năng phân loại. Cụ thể, Test Macro F1 của *YOLO-cls (Tuned)* giảm từ 0,8147 xuống 0,7060 (giảm 0,1087), còn *EfficientNet-B0 (Tuned)* giảm từ 0,8323 xuống 0,7378 (giảm 0,0945). Nguyên nhân định lượng bắt nguồn trực tiếp từ kết quả Giai đoạn 6 ở Mục 2.6: tỷ lệ *fallback* cao tới 28,54% (riêng *Septoria* 58,17%) khiến tập dữ liệu SAM trở nên không đồng nhất giữa ảnh nền đen và ảnh nền tự nhiên. Hơn nữa, diện tích mặt nạ trung bình chỉ chiếm 32,85% dẫn đến nhiều vết bệnh hoặc lá ở rìa khung hình bị cắt đen mất thông tin chẩn đoán, đồng thời tạo ra đường biên tương phản nhân tạo với nền đen khiến cả hai mô hình phân loại học sai ngữ cảnh. Như vậy, trong bài toán ảnh bệnh lúa mì ngoài đồng ruộng không có nhãn vùng chuẩn, sử dụng trực tiếp ảnh gốc kết hợp tăng cường dữ liệu bảo toàn màu mang lại hiệu quả vượt trội hơn so với tách nền tự động đơn điểm bằng MobileSAM.

![Hình 4.3: Tác động của tiền xử lý SAM lên Macro F1](outputs/figures/09_sam_effect.png)

## 4.4. Ứng dụng Demo

Để kiểm chứng khả năng ứng dụng thực tế, mô hình vô địch *best_model_A.pth* (EfficientNet-B0 Tuned trên ảnh gốc) được đóng gói thành giao diện web tương tác bằng Gradio trong tệp *src/app_demo.py*. Ứng dụng tự động đọc tệp *outputs/tables/09_stage9_report.json* để nạp đúng trọng số và cấu hình mô hình vô địch, cho phép người dùng tải lên một ảnh mới hoặc chọn nhanh từ 6 ảnh mẫu thuộc tập kiểm tra chưa từng xuất hiện trong lúc huấn luyện. Giao diện hiển thị song song ảnh đầu vào đã chuẩn hóa 224 × 224, ảnh qua bước tách nền MobileSAM (có nút bật/tắt minh họa quá trình tiền xử lý), bảng xếp hạng Top-3 nhãn dự đoán kèm xác suất tin cậy và ghi chú mô tả triệu chứng bằng tiếng Việt. Ứng dụng hỗ trợ chạy cục bộ tại địa chỉ *http://127.0.0.1:7860* hoặc phát đường dẫn công khai khi trình diễn trên Colab bằng cờ *--share*. Ảnh chụp giao diện minh họa dự đoán thực tế được đặt tại Hình 4.4.

![Hình 4.4: Giao diện ứng dụng Demo](outputs/figures/09_demo_screenshot.png)

# Chương 5. Kết luận và hướng phát triển

## 5.1. Kết luận

Đồ án đã hoàn thành đầy đủ ba mục tiêu đề ra ban đầu trên quy trình thực nghiệm minh bạch và tái lập được. Thứ nhất, nhóm đã phát hiện và khắc phục triệt để tình trạng rò rỉ dữ liệu nghiêm trọng trong bộ chia gốc Kaggle, lọc sạch từ 14.154 ảnh xuống 10.887 ảnh duy nhất 224 × 224 RGB, chia tập chuẩn *Group-Aware Stratified* 70/15/15 theo cụm dHash, hoàn tất phân tích không giám sát (PCA 1.285 chiều, t-SNE, UMAP, K-Means) và tách nền toàn bộ tập ảnh bằng MobileSAM với cơ chế kiểm soát *fallback* (28,54%). Thứ hai, nhóm đã dựng mốc cơ sở học máy truyền thống bằng kiểm tra chéo 5-fold (SVM-RBF đạt Val Macro F1 0,7872) và huấn luyện, tinh chỉnh thành công sáu kịch bản thuộc hai họ mô hình YOLO11s-cls và EfficientNet-B0 trên Google Colab Pro GPU. Trên cả hai họ, cấu hình Tuned đều nâng cao rõ rệt điểm F1 trên ảnh gốc so với Baseline. Thứ ba, mở tập kiểm tra duy nhất một lần (1.638 ảnh) xác nhận mô hình vô địch *EfficientNet-B0 (Tuned)* trên ảnh gốc đạt Test Accuracy 85,10%, Test Macro F1 0,8323 và Weighted F1 0,8523; trong khi *YOLO11s-cls (Tuned)* đạt Test Macro F1 0,8147 nhưng nhanh gấp khoảng 2,4 lần (6,288 ms/ảnh). Thực nghiệm đối chứng cũng khẳng định rõ ràng rằng MobileSAM với gợi ý một điểm tâm làm giảm khoảng 9,5 đến 10,9 điểm phần trăm Macro F1 do cắt mất triệu chứng rìa lá và tỷ lệ *fallback* cao.

## 5.2. Hạn chế và hướng phát triển

Đồ án vẫn còn một số hạn chế cần cải thiện trong các nghiên cứu tiếp theo. Trước hết, chiến lược một điểm prompt tại tâm ảnh của MobileSAM chưa phù hợp cho ảnh chụp cả bụi lúa hoặc lá nằm lệch tâm, gây ra tỷ lệ *fallback* cao và cắt mất vùng bệnh ngoại biên. Bên cạnh đó, việc thu nhỏ toàn bộ ảnh về 224 × 224 điểm ảnh tuy giúp tiết kiệm dung lượng và tăng tốc huấn luyện nhưng có thể làm mờ các đặc trưng kích thước nhỏ của sâu hại như *Aphid*, *Mite* hay *Stem Fly*. Số lượng ảnh ở một số lớp hiếm như *Stem Fly* (172 ảnh) còn khiêm tốn, và cặp bệnh *Leaf Blight* với *Tan Spot* vẫn có tỷ lệ nhầm lẫn đáng kể.

Trong hướng phát triển tiếp theo, nhóm đề xuất cải tiến bước tách nền bằng gợi ý đa điểm (*grid3*) hoặc các mô hình phân vùng theo văn bản (Grounded-SAM, SAM 2) kết hợp làm mờ nền nhẹ thay vì phủ đen hoàn toàn. Đồng thời, có thể tận dụng mặt nạ SAM để sinh nhãn khung bao bán tự động, từng bước chuyển từ phân loại toàn ảnh sang bài toán phát hiện và khoanh vùng đồng thời nhiều ổ bệnh trên cùng một lá. Về mặt triển khai, mô hình chiến thắng và YOLO11s-cls có thể được lượng tử hóa (FP16/INT8) và xuất sang định dạng ONNX hoặc TFLite nhằm chạy trực tiếp trên điện thoại thông minh phục vụ nông dân ngay ngoài đồng ruộng.

## 5.3. Mã nguồn và video thuyết trình

Toàn bộ mã nguồn và quy trình tái lập được tổ chức gọn gàng trong kho dự án với khóa ngẫu nhiên cố định (*RANDOM_SEED = 42*). Để chạy lại toàn bộ các giai đoạn Hướng A (GĐ 6 đến GĐ 9) trên máy cục bộ có GPU, sử dụng lệnh *python run_pipeline.py --stage A*; trên Google Colab có thể mở tệp *colab/DoAn_TTNT_AutoTrain.ipynb* và chọn *Run all*. Ứng dụng Demo được khởi chạy bằng lệnh *python -m src.app_demo* (thêm cờ *--share* khi chạy trên Colab). Đường dẫn kho mã nguồn và video thuyết trình nhóm sẽ được bổ sung tại đây trước khi xuất bản nộp cuối kỳ.

<!-- VIẾT: Điền đường dẫn kho mã nguồn (GitHub/Google Drive) và đường dẫn video thuyết trình (12–15 phút) của nhóm. -->

# Tài liệu tham khảo

[1] K. Singh (kushagra3204), "Wheat Plant Diseases Dataset," Kaggle, 2024. https://www.kaggle.com/datasets/kushagra3204/wheat-plant-diseases

[2] A. Kirillov et al., "Segment Anything," in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2023, pp. 4015–4026.

[3] C. Zhang et al., "Faster Segment Anything: Towards Lightweight SAM for Mobile Applications," arXiv:2306.14289, 2023.

[4] G. Jocher and J. Qiu, "Ultralytics YOLO11," Ultralytics, 2024. https://github.com/ultralytics/ultralytics

[5] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in Proc. Int. Conf. Machine Learning (ICML), 2019, pp. 6105–6114.

[6] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770–778.

[7] L. van der Maaten and G. Hinton, "Visualizing Data using t-SNE," Journal of Machine Learning Research, vol. 9, pp. 2579–2605, 2008.

[8] L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction," arXiv:1802.03426, 2018.

[9] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.

[10] G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in Proc. Advances in Neural Information Processing Systems (NeurIPS), 2017, pp. 3146–3154.

# Phụ lục

## Phụ lục A. Thực nghiệm bổ sung với ResNet50, MobileNetV3 và ConvNeXt-Tiny

Trước khi chốt phạm vi chính thức của Hướng A theo bản phân công đã nộp (MobileSAM, YOLO-cls và EfficientNet-B0), nhóm đã tiến hành một vòng khảo sát mở rộng (Giai đoạn 4 và 5 cũ) trên cùng dữ liệu 10.887 ảnh và cùng cách chia 70/15/15 để tham chiếu năng lực của các kiến trúc hiện đại hơn. Kết quả so sánh trên tập kiểm tra gồm ba mạng học sâu *ConvNeXt-Tiny* (27,83 triệu tham số), *ResNet50* (23,54 triệu tham số), *MobileNetV3-Large* (4,22 triệu tham số) cùng mô hình cơ sở *SVM-RBF* được ghi nhận trong Bảng A.1. Các số liệu này chỉ đóng vai trò đối chứng bổ sung ở phụ lục, không đưa vào Bảng 4.1 của phần đánh giá chính.

{{csv outputs/tables/final_test_comparison.csv | cols=model_name,branch,test_accuracy,test_macro_precision,test_macro_recall,test_macro_f1 | headers=Mô hình,Nhánh,Accuracy,Precision (Macro),Recall (Macro),F1 (Macro) | caption=Bảng A.1: Kết quả trên tập kiểm tra của các mô hình thử nghiệm bổ sung | digits=4}}
