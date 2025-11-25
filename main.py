from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
import cv2
import numpy as np
import tempfile

# 1. Import class ApplyImg từ file apply_img.py của bạn
from apply_img import ApplyImg

app = FastAPI()

# Giả định bạn có thư mục "templates" chứa file "index.html"
templates = Jinja2Templates(directory="templates")

# 2. XÓA BỎ HÀM `apply_img_using_cv2` CŨ
# Chúng ta không cần nó nữa vì logic đã nằm trong class ApplyImg

# 3. TẠO HÀM "ĐIỀU PHỐI" MỚI
# Hàm này sẽ nhận `processing_mode` từ HTML
# và gọi hàm tương ứng trong class ApplyImg
def apply_manual_filter(img_processor: ApplyImg, img: np.ndarray, mode: str):
    """
    Hàm này ánh xạ (map) 'mode' từ HTML
    đến các phương thức trong class ApplyImg.
    """
    if mode == "grayscale":
        return img_processor.grayscale(img)
    
    # --- Nhóm làm mịn ---
    elif mode == "mean_filter":
        # Hàm của bạn có ksize=3 làm mặc định
        return img_processor.mean_filter(img)
    elif mode == "gaussian_filter":
        # Hàm của bạn có ksize=3, sigma=1.0 làm mặc định
        return img_processor.gaussian_filter(img)
    elif mode == "median_filter":
        # Hàm của bạn có ksize=3 làm mặc định
        return img_processor.median_filter(img)
        
    # --- Nhóm phát hiện biên ---
    elif mode == "sobel_filter":
        return img_processor.sobel_filter(img)
    elif mode == "prewitt_filter":
        return img_processor.prewitt_filter(img)
    elif mode == "laplacian_filter":
        return img_processor.laplacian_filter(img)
    
    # --- Trường hợp dự phòng ---
    else:
        # Lỗi này không nên xảy ra nếu HTML của bạn khớp
        raise HTTPException(status_code=400, detail=f"Chế độ xử lý không hợp lệ: {mode}")

# 4. ENDPOINT GET "/" KHÔNG THAY ĐỔI
@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    # Endpoint này phục vụ file index.html
    return templates.TemplateResponse("index.html", {"request": request})

# 5. CẬP NHẬT ENDPOINT POST "/process-image/"
@app.post("/process-image/")
async def process_image(
    request: Request, 
    file: UploadFile = File(...), 
    processing_mode: str = Query(...) # Lấy mode từ query URL
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image format")

    # --- PHẦN LOGIC ĐÃ THAY ĐỔI ---

    # a. Khởi tạo class xử lý ảnh của bạn
    img_processor = ApplyImg()

    # b. Gọi hàm "điều phối" mới
    try:
        processed_img = apply_manual_filter(img_processor, img, processing_mode)
    except Exception as e:
        # Báo lỗi nếu logic NumPy/thủ công của bạn có vấn đề
        print(f"Lỗi trong quá trình xử lý thủ công: {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {e}")
    
    # --- HẾT PHẦN THAY ĐỔI ---

    # Phần encode và trả về file ảnh không thay đổi
    _, processed_img_encoded = cv2.imencode('.png', processed_img)
    processed_img_bytes = processed_img_encoded.tobytes()

    # Tạo file tạm thời và lưu ảnh xử lý vào đó
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        temp_file.write(processed_img_bytes)
        processed_image_path = temp_file.name

    return FileResponse(
        processed_image_path,
        media_type="image/png",
    )

# Lệnh để chạy (đặt ở cuối file hoặc chạy trên terminal):
# uvicorn main:app --reload