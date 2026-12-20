# Computer Vision Projects — CSE381/CSE5635 Portfolio

A structured portfolio repository of classical, geometric, and deep-learning computer vision projects developed for **CSE381/CSE5635 Computer Vision** at **October University for Modern Sciences and Arts (MSA University)**. Each project is packaged as a standalone Jupyter Notebook organized by tier, paired with a shared `utils.py` module and synthetic verification inputs in `sample_inputs/`.

## Repository Structure

```text
Computer-Vision-Projects/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── utils.py                     # Shared image I/O, plotting, and homography helpers
├── generate_sample_inputs.py    # Regenerates all synthetic verification inputs
├── sample_inputs/               # Lightweight test images for immediate verification
├── tier1_foundational/          # Classical Vision Toolkit (Projects 01–05)
├── tier2_intermediate/          # Camera & Image Pipeline Suite (Projects 07–09)
└── tier3_advanced/              # Deep Vision, Motion & Segmentation (Projects 13–16, 18)
```

## Project Catalog

| Tier | Project | Notebook | Sample Input | Status |
| :--- | :--- | :--- | :--- | :--- |
| Tier 1 | 01 — Document & ID Scanner | `tier1_foundational/01_Document_ID_Scanner.ipynb` | `sample_inputs/01_document_id_scan.png` | Complete |
| Tier 1 | 02 — Ring-Road Lane & Vehicle-Edge Detector | `tier1_foundational/02_Ring_Road_Lane_Vehicle_Edge_Detector_COMPLETE.ipynb` | `sample_inputs/02_lane_road.png` | Complete |
| Tier 1 | 03 — Landmark & Campus Panorama Stitcher | `tier1_foundational/03_Landmark_Campus_Panorama_Stitcher_COMPLETE.ipynb` | `sample_inputs/03_panorama_left.png`, `03_panorama_right.png` | Complete |
| Tier 1 | 04 — Egyptian Currency Coin Counter & Sorter | `tier1_foundational/04_Egyptian_Currency_Coin_Counter_Sorter_COMPLETE.ipynb` | `sample_inputs/04_egyptian_coins.png` | Complete |
| Tier 1 | 05 — Automated Bubble-Sheet Exam Grader | `tier1_foundational/05_Automated_Bubble_Sheet_Exam_Grader_COMPLETE.ipynb` | `sample_inputs/05_bubble_sheet.png` | Complete |
| Tier 2 | 07 — Smart Parking Occupancy Counter | `tier2_intermediate/07_smart_parking_system.ipynb` | `sample_inputs/07_parking_lot.png` | Complete |
| Tier 2 | 08 — Photogrammetric Fruit & Produce Sizer | `tier2_intermediate/08_photogrammetric_fruit_sizer.ipynb` | `sample_inputs/08_produce_and_ref.png` | Complete |
| Tier 2 | 09 — Pilgrim ID & Luggage-Tag Rectifier | `tier2_intermediate/09_pilgrim_id_rectifier.ipynb` | `sample_inputs/09_pilgrim_id_card.png` | Complete |
| Tier 3 | 13 — Egyptian Crop Leaf-Disease Classifier | `tier3_advanced/13_Crop_Leaf_Disease_Classifier.ipynb` | `sample_inputs/13_crop_leaf_sample.png` | Complete |
| Tier 3 | 14 — Arabic OCR Character/Word Classifier | `tier3_advanced/14_arabic_ocr_classifier.ipynb` | `sample_inputs/14_arabic_char_sample.png` | Complete |
| Tier 3 | 15 — Deepfake / Face-Swap Frame Detector | `tier3_advanced/15_deepfake_face_swap_detector.ipynb` | `sample_inputs/15_face_frame_sample.png` | Complete |
| Tier 3 | 16 — Cairo Junction Vehicle Counter & Classifier | `tier3_advanced/16_cairo_junction_vehicle_counter_classifier.ipynb` | `sample_inputs/16_cairo_junction.png` | Complete |
| Tier 3 | 18 — Medical Imaging Screening Classifier | `tier3_advanced/18_medical_imaging_screening_classifier.ipynb` | `sample_inputs/18_medical_xray_sample.png` | Complete |

## Result Highlights

All 13 portfolio notebooks contain runnable pipelines spanning homography document rectification, classical edge/Hough detection, SIFT/RANSAC homography stitching, background subtraction, photogrammetric sizing, ISP-style CLAHE enhancement, and transfer-learned CNN classifiers.

![Document scanner before-and-after result](sample_inputs/01_document_id_result.png)

## Key Results

| Project | Demonstration metric |
| :--- | :--- |
| 01 — Document/ID scanner | 4-corner contour detection + perspective rectification |
| 02 — Lane/vehicle-edge detector | Temporal Hough-style lane overlay |
| 03 — Panorama stitcher | SIFT/RANSAC homography inlier visualization |
| 04 — Coin counter | Hough-circle radius-to-denomination mapping |
| 05 — Bubble-sheet grader | Answer-key score and item-level grading |
| 07 — Parking occupancy | MOG2/edge-density per-bay occupancy |
| 08 — Produce sizer | Calibration-plane measurements in millimeters |
| 09 — ID rectifier | Perspective correction + CLAHE enhancement |
| 13 — Leaf classifier | Train/validation/test CNN evaluation |
| 14 — Arabic OCR | Character classifier test metrics |
| 15 — Deepfake detector | Binary real/fake frame classifier |
| 16 — Vehicle counter | MOG2 vehicle count and class estimates |
| 18 — Medical screening | Sensitivity, specificity, and test accuracy |

## Privacy and Reproducibility

- Synthetic verification images are included under `sample_inputs/`; no personal or medical data is required.
- Do not commit API keys, passwords, datasets, model weights, or private personal data.

## How to Run

```bash
git clone https://github.com/mohamedHany2105/Computer-Vision-Projects.git
cd Computer-Vision-Projects
pip install -r requirements.txt
python generate_sample_inputs.py
jupyter notebook
```

## What I Learned

Organizing classical, geometric, and deep-learning vision pipelines under one modular repository highlighted the progression from explainable edge/feature methods (Canny, Hough, SIFT/RANSAC) to calibrated real-world measurement and transfer-learned neural models with reproducible evaluation.

## Built With

Python · OpenCV · NumPy · Matplotlib · Pandas · scikit-learn · scikit-image · PyTorch · TensorFlow · Tesseract OCR · Gradio
