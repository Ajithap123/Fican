# FitScan — Camera-Based Clothing Measurement Estimator

Full-stack computer vision web app that estimates tailor measurements (**shoulder width, chest, waist, hip circumferences, and inseam**) and recommends clothing sizes from a front + side full-body photo and your height.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` and click **Load Sample Body** to test immediately, or upload your own front + side photos.

## How It Works

1. **Segmentation & Landmarks**: Uses **MediaPipe Pose** (`enable_segmentation=True`) when installed for clean masks and joint coordinates, with an automatic pure-OpenCV CIELAB border-subtraction fallback.
2. **Independent Scale Calibration**: Computes `cm/px` separately for front and side photos from full silhouette height so standing slightly closer or farther in the side shot cancels out.
3. **3D Circumference Math**: Measures front width ($2a$) and side depth ($2b$) at chest, waist, and hip slices and computes circumference using **Ramanujan's ellipse perimeter approximation**:
   $$C \approx \pi \left[3(a+b) - \sqrt{(3a+b)(a+3b)}\right]$$
4. **Inseam Detection**: Scans the front silhouette for the crotch leg-split fork down to the ankle level.

## Capture Tips for Best Accuracy

- Wear fitted clothes (t-shirt + slim pants/shorts) so loose fabric doesn't inflate width/depth.
- Stand against a plain, contrasting wall in a slight A-pose (arms slightly away from your torso).
- Keep the camera near waist height and vertical to minimize perspective tilt.

## Run Smoke Test

```bash
python -m tests.test_estimator
```
