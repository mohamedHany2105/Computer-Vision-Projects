# Landmark and Campus Panorama Stitcher

Combines overlapping campus photographs into a panorama using local features, feature matching, homography estimation, and image warping.

## Result

![alt text](image.png)
![alt text](image-1.png)

## What I Learned

Matching distinctive features between overlapping photos provides the correspondences needed to estimate a homography. Comparing the alignment before and after warping helped me understand how feature-match quality affects the final panorama.

## Built With

Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
