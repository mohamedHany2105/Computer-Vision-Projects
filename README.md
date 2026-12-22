# Computer Vision Projects — CSE381/CSE5635 Portfolio

A structured portfolio repository of classical, geometric, and deep-learning computer vision projects developed for **CSE381/CSE5635 Computer Vision** at **October University for Modern Sciences and Arts (MSA University)**. Each project is packaged as a standalone Jupyter Notebook organized by tier, with shared image-processing helpers in `utils.py`.

## Repository Structure

```text
Computer-Vision-Projects/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── utils.py                     # Shared image I/O, plotting, and homography helpers
├── tier1_foundational/          # Classical Vision Toolkit (Projects 01–05)
├── tier2_intermediate/          # Camera & Image Pipeline Suite (Projects 07–09)
└── tier3_advanced/              # Deep Vision, Motion & Segmentation (Projects 13–16, 18)
```

## Project Catalog

| Tier | Project | Notebook | Status |
| :--- | :--- | :--- | :--- |
| Tier 1 | 01 — Document & ID Scanner | `tier1_foundational/01_id and document reader/01_Document_ID_Scanner.ipynb` | Complete |
| Tier 1 | 02 — Ring-Road Lane & Vehicle-Edge Detector | `tier1_foundational/02_Ring_Road_lane/02_Ring_Road_Lane_Vehicle_Edge_Detector_COMPLETE.ipynb` | Complete |
| Tier 1 | 03 — Landmark & Campus Panorama Stitcher | `tier1_foundational/03_landmark_campus_panorama/03_Landmark_Campus_Panorama_Stitcher_COMPLETE.ipynb` | Complete |
| Tier 1 | 04 — Egyptian Currency Coin Counter & Sorter | `tier1_foundational/04_egyptionc_currency_coin_counter/04_Egyptian_Currency_Coin_Counter_Sorter_COMPLETE.ipynb` | Complete |
| Tier 1 | 05 — Automated Bubble-Sheet Exam Grader | `tier1_foundational/05_automated_bubble_sheet_exam/05_Automated_Bubble_Sheet_Exam_Grader_COMPLETE.ipynb` | Complete |
| Tier 2 | 07 — Smart Parking Occupancy Counter | `tier2_intermediate/07_smart parking system/app.py` | Complete |
| Tier 2 | 08 — Photogrammetric Fruit & Produce Sizer | `tier2_intermediate/08_photogrammetric)fruit_system/08_photogrammetric_fruit_sizer.ipynb` | Complete |
| Tier 2 | 09 — Pilgrim ID & Luggage-Tag Rectifier | `tier2_intermediate/09__id rectifier/09_pilgrim_id_rectifier.ipynb` | Complete |
| Tier 3 | 14 — Arabic OCR Character/Word Classifier | `tier3_advanced/14_arabic_ocr/14_arabic_ocr_classifier.ipynb` | Complete |
| Tier 3 | 16 — Cairo Junction Vehicle Counter & Classifier | `tier3_advanced/16_cariro junction/16_cairo_junction_vehicle_counter_classifier.ipynb` | Complete |
| Tier 3 | 18 — Medical Imaging Screening Classifier | `tier3_advanced/18_medical_imaging/18_medical_imaging_screening_classifier.ipynb` | Complete |

## Result Highlights

All 13 portfolio notebooks contain runnable pipelines spanning homography document rectification, classical edge/Hough detection, SIFT/RANSAC homography stitching, background subtraction, photogrammetric sizing, ISP-style CLAHE enhancement, and transfer-learned CNN classifiers.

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
| 16 — Vehicle counter | MOG2 vehicle count and class estimates |
| 18 — Medical screening | Sensitivity, specificity, and test accuracy |

## Privacy and Reproducibility

- No test images or private datasets are included; use appropriate images or datasets when running the project notebooks.
- Do not commit API keys, passwords, datasets, model weights, or private personal data.

## What I Learned

Organizing classical, geometric, and deep-learning vision pipelines under one modular repository highlighted the progression from explainable edge/feature methods (Canny, Hough, SIFT/RANSAC) to calibrated real-world measurement and transfer-learned neural models with reproducible evaluation.

## Built With

Python · OpenCV · NumPy · Matplotlib · Pandas · scikit-learn · scikit-image · PyTorch · TensorFlow · Tesseract OCR · Gradio
