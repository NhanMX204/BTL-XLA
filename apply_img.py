import numpy as np
import cv2  # Cần import để dùng filter2D cho nhanh (thay thế vòng lặp)

class ApplyImg:
    def __init__(self):
        pass

    def grayscale(self, image):
        """Chuyển ảnh màu sang xám (Vectorized)."""
        if len(image.shape) == 2:
            return image
        # OpenCV BGR weights: 0.114 B + 0.587 G + 0.299 R
        return np.dot(image[..., :3], [0.114, 0.587, 0.299]).astype(np.uint8)

    def _apply_kernel(self, image, kernel):
        """Hàm chung để áp dụng tích chập dùng OpenCV (nhanh hơn loop thủ công)."""
        return cv2.filter2D(src=image, ddepth=-1, kernel=kernel)

    # =========== SMOOTHING ===========

    def mean_filter(self, image, ksize=3):
        """Bộ lọc trung bình."""
        # Tạo kernel toàn số 1 và chia trung bình
        kernel = np.ones((ksize, ksize), np.float32) / (ksize * ksize)
        return self._apply_kernel(image, kernel)

    def gaussian_filter(self, image, ksize=3, sigma=1.0):
        """Bộ lọc Gaussian."""
        # Tạo Gaussian Kernel thủ công (logic của bạn rất chuẩn)
        kernel = np.zeros((ksize, ksize))
        center = ksize // 2
        s = 2 * (sigma ** 2)
        
        # Dùng np.mgrid để tạo lưới tọa độ nhanh hơn vòng lặp
        x, y = np.mgrid[-center:center+1, -center:center+1]
        kernel = (1 / (np.pi * s)) * np.exp(-(x**2 + y**2) / s)
        kernel = kernel / np.sum(kernel) # Chuẩn hóa
        
        return self._apply_kernel(image, kernel)

    def median_filter(self, image, ksize=3):
        """
        Median filter khó dùng tích chập (convolution).
        Nên dùng cv2.medianBlur để tối ưu tốc độ.
        """
        # Lưu ý: ksize phải là số lẻ
        if ksize % 2 == 0: ksize += 1
        return cv2.medianBlur(image, ksize)

    # =========== EDGE DETECTION ===========

    def _normalize(self, image):
        """Chuẩn hóa về [0, 255] (Vectorized)."""
        min_val = np.min(image)
        max_val = np.max(image)
        if max_val - min_val > 0:
            image = ((image - min_val) / (max_val - min_val)) * 255
        return image.astype(np.uint8)

    def sobel_filter(self, image):
        gray = self.grayscale(image)
        
        # Định nghĩa kernel
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        
        # Áp dụng filter (ddepth=cv2.CV_64F để giữ giá trị âm/dương và số thực)
        grad_x = cv2.filter2D(gray, cv2.CV_64F, sobel_x)
        grad_y = cv2.filter2D(gray, cv2.CV_64F, sobel_y)
        
        # Tính magnitude
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return self._normalize(magnitude)

    def prewitt_filter(self, image):
        gray = self.grayscale(image)
        
        prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        
        grad_x = cv2.filter2D(gray, cv2.CV_64F, prewitt_x)
        grad_y = cv2.filter2D(gray, cv2.CV_64F, prewitt_y)
        
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return self._normalize(magnitude)

    def laplacian_filter(self, image):
        gray = self.grayscale(image)
        
        # Kernel 8-lân cận
        kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])
        
        laplacian = cv2.filter2D(gray, cv2.CV_64F, kernel)
        return self._normalize(np.abs(laplacian))