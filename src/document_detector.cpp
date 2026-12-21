// src/document_detector.cpp
#include "document_detector.h"
#include "image_preprocessing.h"
#include "contour_analysis.h"
#include "geometry_utils.h"
#ifdef HAVE_OPENCV_XIMGPROC
#include <opencv2/ximgproc.hpp>
#endif
#include <algorithm>

std::vector<Point2f> detect(const Mat &img)
{
    int W = img.cols, H = img.rows;
    double Aimg = img.total();

    // Preprocess image
    Mat mag, eq;
    preprocessImage(img, mag, eq);

    // Find contours
    std::vector<std::vector<cv::Point>> C;
    cv::findContours(mag, C, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    // Convert to grayscale for scoring functions
    Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    // Edge map used for scoring: a side may be 1 px away from the edge it follows
    Mat edgeMap;
    cv::dilate(mag, edgeMap, Mat());

    std::vector<Cand> list;

    // 1. Polygon approximation with 4 sides
    for (auto &cont : C)
    {
        std::vector<cv::Point> ap;
        cv::approxPolyDP(cont, ap, 0.005 * cv::arcLength(cont, true), true);
        if (ap.size() == 4 && cv::isContourConvex(ap))
        {
            std::vector<Point2f> q(ap.begin(), ap.end());
            orderCCW(q);
            evalQuad(q, list, Aimg, W, H, edgeMap, gray);
        }
    }

    // 2. Minimum area rectangle for each contour
    for (auto &cont : C)
    {
        cv::RotatedRect rr = cv::minAreaRect(cont);
        Point2f r[4];
        rr.points(r);
        std::vector<Point2f> q(r, r + 4);
        orderCCW(q);
        evalQuad(q, list, Aimg, W, H, edgeMap, gray);
    }

#ifdef HAVE_OPENCV_XIMGPROC
    // 3. Rectangle around the four longest line segments (optional)
    {
        Mat edges;
        cv::Canny(eq, edges, 50, 150);
        auto fld = cv::ximgproc::createFastLineDetector();
        std::vector<cv::Vec4f> segs;
        fld->detect(edges, segs);

        if (segs.size() >= 4)
        {
            // Take 4 longest segments
            std::sort(segs.begin(), segs.end(), [](auto &a, auto &b)
                      {
                double la = cv::norm(Point2f(a[0], a[1]) - Point2f(a[2], a[3]));
                double lb = cv::norm(Point2f(b[0], b[1]) - Point2f(b[2], b[3]));
                return la > lb; });

            std::vector<Point2f> pts;
            for (int i = 0; i < 4; i++)
            {
                pts.emplace_back(segs[i][0], segs[i][1]);
                pts.emplace_back(segs[i][2], segs[i][3]);
            }

            cv::RotatedRect rr = cv::minAreaRect(pts);
            Point2f r[4];
            rr.points(r);
            std::vector<Point2f> q(r, r + 4);
            orderCCW(q);
            evalQuad(q, list, Aimg, W, H, edgeMap, gray);
        }
    }
#endif

    // Choose best score
    std::vector<Point2f> best;
    if (!list.empty())
    {
        auto top = *std::max_element(list.begin(), list.end(),
                                     [](auto &a, auto &b)
                                     { return a.sc < b.sc; });
        if (top.sc >= 0.3)
            best = top.q;
    }

    if (best.empty())
    {
        // Nothing to detect, for example in a uniform image
        if (C.empty())
            return {};

        // Minimum area rectangle of largest contour
        auto &big = *std::max_element(C.begin(), C.end(), [](auto &a, auto &b)
                                      { return fabs(cv::contourArea(a)) < fabs(cv::contourArea(b)); });
        cv::RotatedRect rr = cv::minAreaRect(big);
        Point2f r[4];
        rr.points(r);
        best.assign(r, r + 4);
        orderCCW(best);
    }

    for (auto &p : best)
        clipPt(p, W, H);
    return best;
}
