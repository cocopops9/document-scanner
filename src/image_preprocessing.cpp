// src/image_preprocessing.cpp
#include "image_preprocessing.h"

void preprocessImage(const Mat &img, Mat &mag, Mat &eq)
{
    // Convert to grayscale and apply CLAHE
    Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::createCLAHE(3.875, cv::Size(9, 9))->apply(gray, eq);

    // Calculate gradients
    Mat sx, sy;
    cv::Sobel(eq, sx, CV_32F, 1, 0);
    cv::Sobel(eq, sy, CV_32F, 0, 1);
    cv::magnitude(sx, sy, mag);

    // Normalize and threshold
    double mx;
    cv::minMaxLoc(mag, 0, &mx);
    mag.convertTo(mag, CV_8U, 255.0 / (mx + 1e-3));
    cv::threshold(mag, mag, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::morphologyEx(mag, mag, cv::MORPH_CLOSE, Mat(), {-1, -1}, 4);
}
