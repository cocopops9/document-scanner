// docs/tools/make_scenes.cpp
//
// Renders three synthetic "photographs" of an A4 sheet lying on a surface,
// together with their exact ground-truth corners. The scenes are used only to
// produce the figures in docs/ and the demo inputs of the playground; they are
// not part of the detector.
//
// Output layout (inside the directory passed as argv[1]):
//   input/img_1.png ... input/img_3.png
//   ground_truth/coordinates.txt      (same format as data/ground_truth)

#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

struct Scene
{
    std::string name;
    cv::Size size;
    std::vector<cv::Point2f> corners; // TL, TR, BR, BL of the sheet in the photo
    cv::Scalar surfaceTop, surfaceBottom;
    cv::Scalar paper;
    double noiseSigma;
    bool clutter;
};

// A4 page with a header bar, paragraphs of "text" and a small figure.
static cv::Mat renderPage(cv::RNG &rng, cv::Scalar paper)
{
    cv::Mat page(1754, 1240, CV_8UC3, paper);
    cv::rectangle(page, {110, 120}, {1130, 210}, {70, 70, 70}, cv::FILLED);
    int y = 300;
    for (int para = 0; para < 6; para++)
    {
        int lines = 4 + rng.uniform(0, 4);
        for (int l = 0; l < lines && y < 1650; l++)
        {
            int x = 110;
            int xEnd = (l == lines - 1) ? 450 + rng.uniform(0, 500) : 1130;
            while (x < xEnd)
            {
                int w = 30 + rng.uniform(0, 110);
                cv::rectangle(page, {x, y}, {std::min(x + w, xEnd), y + 18}, {95, 95, 95}, cv::FILLED);
                x += w + 18;
            }
            y += 42;
        }
        y += 40;
        if (para == 2)
        {
            cv::rectangle(page, {110, y}, {620, y + 260}, {180, 150, 120}, cv::FILLED);
            cv::circle(page, {365, y + 130}, 90, {90, 120, 170}, cv::FILLED);
            y += 300;
        }
    }
    return page;
}

static cv::Mat renderSurface(const Scene &s, cv::RNG &rng)
{
    cv::Mat bg(s.size, CV_32FC3);
    for (int r = 0; r < bg.rows; r++)
    {
        double t = double(r) / (bg.rows - 1);
        cv::Vec3f c;
        for (int k = 0; k < 3; k++)
            c[k] = float((1 - t) * s.surfaceTop[k] + t * s.surfaceBottom[k]);
        for (int col = 0; col < bg.cols; col++)
        {
            // Low-frequency grain, similar to a wooden or fabric surface.
            double grain = 10 * std::sin(col * 0.013 + 3 * std::sin(r * 0.004)) + 5 * std::sin(r * 0.09 + col * 0.002);
            bg.at<cv::Vec3f>(r, col) = c + cv::Vec3f(float(grain), float(grain), float(grain));
        }
    }
    return bg;
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: make_scenes OUT_DIR\n";
        return 1;
    }
    fs::path out = argv[1];
    fs::create_directories(out / "input");
    fs::create_directories(out / "ground_truth");

    std::vector<Scene> scenes = {
        {"img_1", {1200, 1600}, {{262, 318}, {948, 262}, {1010, 1290}, {205, 1352}}, {48, 62, 92}, {28, 38, 60}, {236, 240, 242}, 6.0, false},
        {"img_2", {1200, 1600}, {{180, 420}, {890, 250}, {1080, 1180}, {300, 1420}}, {150, 158, 165}, {110, 118, 126}, {225, 232, 236}, 5.0, false},
        {"img_3", {1200, 1600}, {{330, 300}, {1000, 380}, {930, 1340}, {250, 1250}}, {60, 80, 70}, {40, 52, 46}, {238, 240, 240}, 7.0, true},
    };

    std::ofstream gt(out / "ground_truth" / "coordinates.txt");
    cv::RNG rng(20240607);

    for (const auto &s : scenes)
    {
        cv::Mat bg = renderSurface(s, rng);

        if (s.clutter)
        {
            // Distractors: a dark phone and a business card.
            std::vector<cv::Point> phone = {{60, 1380}, {300, 1330}, {350, 1560}, {110, 1600}};
            cv::fillConvexPoly(bg, phone, cv::Scalar(25, 25, 28));
            cv::RotatedRect card({180, 180}, {260, 150}, -12);
            cv::Point2f cp[4];
            card.points(cp);
            std::vector<cv::Point> cardPoly(cp, cp + 4);
            cv::fillConvexPoly(bg, cardPoly, cv::Scalar(200, 215, 225));
        }

        cv::Mat page = renderPage(rng, s.paper);
        cv::Mat pageF;
        page.convertTo(pageF, CV_32FC3);

        std::vector<cv::Point2f> src = {{0, 0}, {1239, 0}, {1239, 1753}, {0, 1753}};
        cv::Mat H = cv::getPerspectiveTransform(src, s.corners);

        // Soft shadow: a blurred, slightly shifted silhouette of the sheet.
        cv::Mat shadow = cv::Mat::zeros(s.size, CV_32F);
        std::vector<cv::Point> sil;
        for (auto &p : s.corners)
            sil.emplace_back(cv::Point(int(p.x + 14), int(p.y + 18)));
        cv::fillConvexPoly(shadow, sil, 1.0);
        cv::GaussianBlur(shadow, shadow, {0, 0}, 18);
        for (int r = 0; r < bg.rows; r++)
            for (int c = 0; c < bg.cols; c++)
                bg.at<cv::Vec3f>(r, c) *= 1.0f - 0.45f * shadow.at<float>(r, c);

        cv::Mat warped, mask;
        cv::warpPerspective(pageF, warped, H, s.size, cv::INTER_LINEAR);
        cv::warpPerspective(cv::Mat(page.size(), CV_32F, cv::Scalar(1.0)), mask, H, s.size, cv::INTER_LINEAR);

        // Illumination falloff across the photo.
        cv::Mat img(s.size, CV_32FC3);
        cv::Point2f light(s.size.width * 0.3f, s.size.height * 0.25f);
        float diag = float(std::hypot(s.size.width, s.size.height));
        for (int r = 0; r < img.rows; r++)
            for (int c = 0; c < img.cols; c++)
            {
                float m = mask.at<float>(r, c);
                cv::Vec3f v = m * warped.at<cv::Vec3f>(r, c) + (1 - m) * bg.at<cv::Vec3f>(r, c);
                float d = float(cv::norm(cv::Point2f(float(c), float(r)) - light)) / diag;
                img.at<cv::Vec3f>(r, c) = v * (1.05f - 0.35f * d);
            }

        cv::Mat noise(s.size, CV_32FC3);
        rng.fill(noise, cv::RNG::NORMAL, 0, s.noiseSigma);
        img += noise;
        cv::GaussianBlur(img, img, {0, 0}, 1.2);

        cv::Mat out8;
        img.convertTo(out8, CV_8UC3);
        cv::imwrite((out / "input" / (s.name + ".png")).string(), out8);

        gt << s.name << ": ";
        // coordinates.txt lists TL, TR, BL, BR; the reader re-orders them anyway.
        const int order[4] = {0, 1, 3, 2};
        for (int k : order)
            gt << '"' << int(s.corners[k].x) << ' ' << int(s.corners[k].y) << "\"\t";
        gt << '\n';
        std::cout << "wrote " << s.name << '\n';
    }
    return 0;
}
