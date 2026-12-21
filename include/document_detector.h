// include/document_detector.h
#ifndef DOCUMENT_DETECTOR_H_
#define DOCUMENT_DETECTOR_H_

#include <opencv2/opencv.hpp>
#include <vector>

using cv::Mat;
using cv::Point2f;

/**
 * Main document detection function.
 * Returns the four document corners in the input image (clockwise from the
 * top-most one), or an empty vector if the image contains no contour.
 */
std::vector<Point2f> detect(const Mat &img);

#endif // DOCUMENT_DETECTOR_H_