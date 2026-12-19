import cv2
import numpy as np

def create_printable_marker(marker_id: int = 0, side_mm: int = 50, dpi: int = 300, out_path: str = "aruco_50mm.png"):
    """Generates a printable 4x4 ArUco calibration marker card at exact physical dimensions."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px_size = int((side_mm / 25.4) * dpi)
    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, px_size)

    # Add quiet white border (10 mm margin) for reliable detection
    pad = int((10 / 25.4) * dpi)
    canvas = np.full((px_size + 2 * pad, px_size + 2 * pad), 255, dtype=np.uint8)
    canvas[pad:pad + px_size, pad:pad + px_size] = marker

    cv2.putText(canvas, f"ID:{marker_id} | {side_mm}x{side_mm} mm", (pad, pad - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)
    print(f"Saved {out_path} ({px_size}x{px_size} px inner square at {dpi} DPI). Print at 100% scale on matte paper.")

if __name__ == "__main__":
    create_printable_marker()
