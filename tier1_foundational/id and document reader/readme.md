# Panorama Stitcher 
Stitches two overlapping photos into a seamless panorama using SIFT 
feature matching, RANSAC homography estimation, and inverse warping. 
![demo](demo.gif) 
## Result 
![alt text](image.png)
## How to run 
```bash 
git clone https://github.com/<username>/panorama-stitcher 
cd panorama-stitcher 
pip install -r requirements.txt 
python stitch.py --img1 photos/left.jpg --img2 photos/right.jpg 
``` 
  
## What I learned 
- read images
- detect edges and corners 
  
## Built with 
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University

