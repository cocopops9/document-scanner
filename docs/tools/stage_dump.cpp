// docs/tools/stage_dump.cpp
//
// Re-runs the detector of src/document_detector.cpp step by step and writes
// every intermediate product to disk, so that the figures in docs/ are made
// from real data. It links the project's own functions (preprocessImage,
// evalQuad, edgeMean, whiteness, borderFrac, orderCCW, IoU, ...). The candidate
// loops of detect() are repeated here only to record where each candidate
// comes from; at the end the result is checked against detect() itself.
//
// Usage: stage_dump IMAGE COORDINATES_TXT OUT_DIR

#include "contour_analysis.h"
#include "document_detector.h"
#include "evaluation.h"
#include "file_io.h"
#include "geometry_utils.h"
#include "image_preprocessing.h"
#ifdef HAVE_OPENCV_XIMGPROC
#include <opencv2/ximgproc.hpp>
#endif
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

struct Record
{
    std::string source;
    std::vector<Point2f> q;
    std::string status; // "scored" or the rejection reason
    double area = 0, areaFit = 0, wFit = 0, gradFit = 0, arFit = 0, score = 0;
};

static std::string quadJson(const std::vector<Point2f> &q)
{
    std::ostringstream o;
    o << '[';
    for (size_t i = 0; i < q.size(); i++)
        o << (i ? "," : "") << '[' << q[i].x << ',' << q[i].y << ']';
    o << ']';
    return o.str();
}

static std::string contourJson(const std::vector<cv::Point> &c)
{
    std::ostringstream o;
    o << '[';
    for (size_t i = 0; i < c.size(); i++)
        o << (i ? "," : "") << '[' << c[i].x << ',' << c[i].y << ']';
    o << ']';
    return o.str();
}

// Mirrors the gates and terms of evalQuad() so that each term can be stored.
static Record describe(const std::string &src, std::vector<Point2f> q, double Aimg, int W, int H,
                       const Mat &eq, const Mat &gray, double medGrad)
{
    Record r{src, q, "scored"};
    if (crossSelf(q))
    {
        r.status = "self-intersecting";
        return r;
    }
    r.area = fabs(cv::contourArea(q));
    if (r.area < 0.029 * Aimg)
    {
        r.status = "area < 2.9%";
        return r;
    }
    if (borderFrac(q, W, H) > 0.476)
    {
        r.status = "border > 47.6%";
        return r;
    }
    r.areaFit = 1 - std::abs(r.area - 0.458 * Aimg) / (0.458 * Aimg);
    double ar = std::max(cv::norm(q[0] - q[1]), cv::norm(q[1] - q[2])) /
                std::min(cv::norm(q[0] - q[1]), cv::norm(q[1] - q[2]));
    r.arFit = 1 - std::min(std::abs(ar - 1.414) / 1.0, 1.0);
    r.gradFit = medGrad > 1 ? std::clamp(edgeMean(q, eq) / (edgeMean(q, eq) + medGrad), 0.0, 1.0) : 0.5;
    r.wFit = whiteness(q, gray);
    r.score = 0.329 * r.areaFit + 0.266 * r.wFit + 0.208 * r.gradFit + 0.197 * r.arFit;

    std::vector<Cand> check;
    evalQuad(q, check, Aimg, W, H, eq, gray, medGrad);
    if (check.size() != 1 || std::abs(check[0].sc - r.score) > 1e-9)
        std::cerr << "WARNING: term decomposition does not reproduce evalQuad\n";
    return r;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        std::cerr << "Usage: stage_dump IMAGE COORDINATES_TXT OUT_DIR\n";
        return 1;
    }
    fs::path imgP = argv[1], coordP = argv[2], out = argv[3];
    fs::create_directories(out);

    Mat src = cv::imread(imgP.string());
    double sc = 600.0 / std::max(src.cols, src.rows);
    Mat img;
    cv::resize(src, img, {}, sc, sc, cv::INTER_AREA);
    int W = img.cols, H = img.rows;
    double Aimg = img.total();
    cv::imwrite((out / "00_input.png").string(), img);

    // Stage products of preprocessImage(), recomputed so they can be saved.
    Mat gray, eq, sx, sy, magF, mag8, otsu;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::createCLAHE(3.875, cv::Size(9, 9))->apply(gray, eq);
    cv::Sobel(eq, sx, CV_32F, 1, 0);
    cv::Sobel(eq, sy, CV_32F, 0, 1);
    cv::magnitude(sx, sy, magF);
    double mx;
    cv::minMaxLoc(magF, 0, &mx);
    magF.convertTo(mag8, CV_8U, 255.0 / (mx + 1e-3));
    double otsuT = cv::threshold(mag8, otsu, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::imwrite((out / "01_gray.png").string(), gray);
    cv::imwrite((out / "02_clahe.png").string(), eq);
    cv::imwrite((out / "03_gradient.png").string(), mag8);
    cv::imwrite((out / "04_otsu.png").string(), otsu);

    // Histograms used by the CLAHE and Otsu figures.
    auto hist = [](const Mat &m) {
        std::vector<int> h(256, 0);
        for (int r = 0; r < m.rows; r++)
            for (int c = 0; c < m.cols; c++)
                h[m.at<uchar>(r, c)]++;
        return h;
    };
    auto hGray = hist(gray), hEq = hist(eq), hMag = hist(mag8);

    // The real preprocessing call; its output must equal Otsu + closing above.
    Mat closed, eq2;
    double medGrad = preprocessImage(img, closed, eq2);
    cv::imwrite((out / "05_closed.png").string(), closed);

    std::vector<std::vector<cv::Point>> C;
    cv::findContours(closed, C, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    Mat vis = img.clone() * 0.35;
    cv::RNG rng(7);
    for (size_t i = 0; i < C.size(); i++)
        cv::drawContours(vis, C, int(i), cv::Scalar(rng.uniform(80, 255), rng.uniform(80, 255), rng.uniform(80, 255)), 1);
    cv::imwrite((out / "06_contours.png").string(), vis);

    std::vector<Record> recs;
    std::vector<std::pair<int, std::string>> polyInfo; // contour index -> approx json
    size_t bigIdx = 0;
    for (size_t i = 1; i < C.size(); i++)
        if (fabs(cv::contourArea(C[i])) > fabs(cv::contourArea(C[bigIdx])))
            bigIdx = i;

    std::string bigApprox;
    for (size_t i = 0; i < C.size(); i++)
    {
        std::vector<cv::Point> ap;
        cv::approxPolyDP(C[i], ap, 0.005 * cv::arcLength(C[i], true), true);
        if (i == bigIdx)
            bigApprox = contourJson(ap);
        if (ap.size() == 4 && cv::isContourConvex(ap))
        {
            std::vector<Point2f> q(ap.begin(), ap.end());
            orderCCW(q);
            recs.push_back(describe("approxPolyDP #" + std::to_string(i), q, Aimg, W, H, eq, gray, medGrad));
        }
    }
    for (size_t i = 0; i < C.size(); i++)
    {
        cv::RotatedRect rr = cv::minAreaRect(C[i]);
        Point2f r[4];
        rr.points(r);
        std::vector<Point2f> q(r, r + 4);
        orderCCW(q);
        recs.push_back(describe("minAreaRect #" + std::to_string(i), q, Aimg, W, H, eq, gray, medGrad));
    }
#ifdef HAVE_OPENCV_XIMGPROC
    {
        Mat edges;
        cv::Canny(eq, edges, 50, 150);
        auto fld = cv::ximgproc::createFastLineDetector();
        std::vector<cv::Vec4f> segs;
        fld->detect(edges, segs);
        if (segs.size() >= 4)
        {
            std::sort(segs.begin(), segs.end(), [](auto &a, auto &b) {
                return cv::norm(Point2f(a[0], a[1]) - Point2f(a[2], a[3])) > cv::norm(Point2f(b[0], b[1]) - Point2f(b[2], b[3]));
            });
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
            recs.push_back(describe("FastLineDetector", q, Aimg, W, H, eq, gray, medGrad));
        }
    }
#endif

    int bestIdx = -1;
    for (size_t i = 0; i < recs.size(); i++)
        if (recs[i].status == "scored" && (bestIdx < 0 || recs[i].score > recs[bestIdx].score))
            bestIdx = int(i);

    std::vector<Point2f> best;
    std::string chosen = "fallback";
    if (bestIdx >= 0 && recs[bestIdx].score >= 0.3)
    {
        best = recs[bestIdx].q;
        chosen = recs[bestIdx].source;
    }
    if (best.empty())
    {
        cv::RotatedRect rr = cv::minAreaRect(C[bigIdx]);
        Point2f r[4];
        rr.points(r);
        best.assign(r, r + 4);
        orderCCW(best);
    }
    std::vector<Point2f> beforeRefine = best;
    double bf = borderFrac(best, W, H);
    if (bf < 0.2)
    {
        for (int i = 0; i < 4; i++)
        {
            auto d = best[(i + 1) & 3] - best[i];
            double L = cv::norm(d);
            if (L > 0)
            {
                cv::Point2f n(d.y / L, -d.x / L);
                best[i] -= 2 * n;
                best[(i + 1) & 3] += 2 * n;
            }
        }
    }
    for (auto &p : best)
        clipPt(p, W, H);

    auto official = detect(img);
    double diff = 0;
    for (int i = 0; i < 4; i++)
        diff += cv::norm(official[i] - best[i]);
    if (diff > 1e-3)
        std::cerr << "WARNING: harness result differs from detect() by " << diff << "\n";

    std::vector<Point2f> gt;
    for (auto &p : readGtFromCoordinatesFile(coordP, imgP.stem().string()))
        gt.emplace_back(p.x * float(sc), p.y * float(sc));
    for (auto &p : gt)
        clipPt(p, W, H);
    double iou = IoU(best, gt);

    // Candidate overlay: scored candidates coloured by score, winner in red.
    Mat cand = img.clone() * 0.45;
    for (auto &r : recs)
    {
        if (r.status != "scored")
            continue;
        std::vector<cv::Point> p(r.q.begin(), r.q.end());
        double t = std::clamp(r.score, 0.0, 1.0);
        cv::polylines(cand, p, true, cv::Scalar(255 * (1 - t), 200 * t, 60), 1, cv::LINE_AA);
    }
    std::vector<cv::Point> bp(beforeRefine.begin(), beforeRefine.end());
    cv::polylines(cand, bp, true, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    cv::imwrite((out / "07_candidates.png").string(), cand);

    std::ofstream j(out / "stages.json");
    j << "{\n  \"image\": \"" << imgP.filename().string() << "\",\n";
    j << "  \"W\": " << W << ", \"H\": " << H << ", \"scale\": " << sc << ",\n";
    j << "  \"otsuThreshold\": " << otsuT << ", \"medGrad\": " << medGrad << ",\n";
    j << "  \"contours\": " << C.size() << ", \"largestContour\": " << bigIdx << ",\n";
    j << "  \"largestContourPoints\": " << contourJson(C[bigIdx]) << ",\n";
    j << "  \"largestContourApprox\": " << bigApprox << ",\n";
    auto arr = [](const std::vector<int> &h) {
        std::ostringstream o;
        o << '[';
        for (size_t i = 0; i < h.size(); i++)
            o << (i ? "," : "") << h[i];
        o << ']';
        return o.str();
    };
    j << "  \"hist\": {\"gray\": " << arr(hGray) << ", \"clahe\": " << arr(hEq) << ", \"gradient\": " << arr(hMag) << "},\n";
    j << "  \"candidates\": [\n";
    for (size_t i = 0; i < recs.size(); i++)
    {
        auto &r = recs[i];
        j << "    {\"source\": \"" << r.source << "\", \"status\": \"" << r.status << "\", \"quad\": " << quadJson(r.q)
          << ", \"area\": " << r.area << ", \"areaFit\": " << r.areaFit << ", \"wFit\": " << r.wFit
          << ", \"gradFit\": " << r.gradFit << ", \"arFit\": " << r.arFit << ", \"score\": " << r.score << "}"
          << (i + 1 < recs.size() ? ",\n" : "\n");
    }
    j << "  ],\n";
    j << "  \"chosen\": \"" << chosen << "\",\n";
    j << "  \"beforeRefine\": " << quadJson(beforeRefine) << ",\n";
    j << "  \"borderFracBest\": " << bf << ",\n";
    j << "  \"final\": " << quadJson(best) << ",\n";
    j << "  \"gt\": " << quadJson(gt) << ",\n";
    j << "  \"iou\": " << iou << "\n}\n";

    std::cout << imgP.filename().string() << ": contours=" << C.size() << " candidates=" << recs.size()
              << " chosen=" << chosen << " IoU=" << iou << " medGrad=" << medGrad << " otsu=" << otsuT << "\n";
    return 0;
}
