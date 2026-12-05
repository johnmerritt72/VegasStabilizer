// Film stabilizer core: motion analysis, path smoothing and frame warping.
// No OFX dependencies, so it can be tested from the command line (fs_cli)
// and used unchanged inside the Vegas plugin.
//
// Coordinates: "frame px" are pixels of the analysed frame (as stored in the
// image memory, row 0 first). All motion is expressed relative to the centre
// of the film aperture, so rotation/zoom happen about the picture centre.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace fs {

// Used when the host can't tell the clip's frame rate (smoothing is in seconds).
constexpr double kFallbackFps = 24.0;

// Similarity transform parameters: translation (px), angle (rad), log(scale).
struct Sim {
    double tx = 0, ty = 0, a = 0, ls = 0;
};

cv::Matx33d toMatrix(const Sim& s);
Sim toParams(const cv::Matx33d& m);

enum class Source : uint8_t { Start = 0, Track = 1, Phase = 2, Interp = 3, Cut = 4 };

struct Analysis {
    int width = 0, height = 0;       // analysed frame size
    double fps = 0;
    double startTime = 0;            // host time of frame 0
    cv::Rect aperture;               // film picture inside the overscan, frame px
    std::vector<Sim> steps;          // motion frame i-1 -> i (steps[0] = identity)
    std::vector<Source> source;      // how each step was obtained
    std::vector<int> cuts;           // segment starts, always begins with 0

    int frames() const { return (int)steps.size(); }
    bool valid() const { return width > 0 && !steps.empty(); }
    cv::Point2d center() const {
        return {aperture.x + aperture.width / 2.0, aperture.y + aperture.height / 2.0};
    }
    std::string serialize() const;
    static bool deserialize(const std::string& s, Analysis& out);
    std::string summary() const;
};

struct AnalyzerParams {
    double inset = 0.06;        // ignore this fraction of the aperture at each edge
    int minInliers = 15;
    int minCells = 5;
    double cutMad = 3.0;
    double cutMadMin = 40.0;
    double trackScale = 0.5;    // tracking resolution (half res survives blur/grain)
    int apertureThreshold = 40;
    // Joint (Viterbi) choice among candidate motions: favour the candidate
    // covering most of the picture AND continuing the camera motion smoothly.
    double wCover = 1.0;
    double wMotion = 2.0;
    double motionScale = 0.0104;   // fraction of aperture width (10 px at 959 px)
    double motionAngle = 0.5;      // degrees
    double motionCap = 4.0;
};

// Streaming analyser. Usage:
//   Analyzer an(w, h, fps);
//   an.addApertureSample(gray) for a spread of frames (or all of them);
//   an.addFrame(gray) for every frame in order (empty Mat = frame unavailable);
//   Analysis result = an.finish();
class Analyzer {
public:
    Analyzer(int width, int height, double fps, AnalyzerParams p = {});
    void addApertureSample(const cv::Mat& gray8);
    void addFrame(const cv::Mat& gray8);
    Analysis finish();

private:
    void prepareGeometry();

    AnalyzerParams p_;
    int w_, h_;
    double fps_;
    cv::Mat gmax_;
    bool geomReady_ = false;
    cv::Rect aperture_, inner_, innerT_;
    cv::Point2f centerT_;
    cv::Ptr<cv::CLAHE> clahe_;

    // streaming state
    cv::Mat prevT_, prevThumb_;
    bool havePrev_ = false;

    // per-frame results (index = frame)
    struct Cand {
        Sim m;          // full-res px
        int inliers;
        int cells;
    };
    struct Rec {
        std::vector<Cand> cands;  // valid candidate motions (enough inliers/cells)
        bool hasPhase = false;    // phase fallback succeeded (only if no candidates)
        Sim phase;
        int maxInliers = 0;
        double mad = 0;
        bool missing = false;
    };
    std::vector<Rec> recs_;
};

// ---------------------------------------------------------------------------

enum class BorderMode { Show = 0, ZoomToHide = 1 };

struct SmoothParams {
    double smoothSec = 0.5;
    // Largest correction, as a fraction of the picture size (0.15 = the
    // picture never moves more than 15% of its width/height). Where the
    // camera shakes more than that, the picture follows it instead of
    // leaving the screen. <= 0 means unlimited.
    double maxCorrection = 0.15;
    bool rotation = true;
    bool zoom = true;
    BorderMode border = BorderMode::Show;
    double maxAutoZoom = 1.6;
};

struct Warps {
    std::vector<cv::Matx33d> w;   // per frame, centre-relative, frame px
};

Warps computeWarps(const Analysis& an, const SmoothParams& sp);

// Smoothing helpers exposed for tests.
std::vector<Sim> gaussianSmooth(const std::vector<Sim>& x, double sigma);

// Smoothest path S within +-radius of P (per component):
//   min sum|S''|^2 + tau^-4 sum|S-P|^2  s.t. |S-P| <= radius
// solved exactly by projected Newton. Returns the iterations used.
int corridorSmooth(const std::vector<Sim>& P, const Sim& radius, double tau,
                   std::vector<Sim>& S);

struct RenderOptions {
    bool maskOverscan = true;     // black out the gate edges / frame-line strip
    bool clipToAperture = false;  // black outside the aperture in the output
    bool opaque = true;           // borders opaque black (else transparent)
};

// Warp one frame. src and dst: 4-channel images (8U, 16U or 32F), same type.
// kx, ky: current px per analysed px (preview resolution / proxies).
// dstOffset: position of dst(0,0) in src frame px (render window offset).
void warpFrame(const cv::Mat& src, cv::Mat& dst, cv::Point dstOffset,
               const Analysis& an, const cv::Matx33d& warp, double kx, double ky,
               const RenderOptions& opt);

// Grayscale for analysis from a 4-channel image of any supported depth.
// Uses (R + 2G + B) / 4, which is the same for RGBA and BGRA pixel order.
cv::Mat toGray8(const cv::Mat& img4);

}  // namespace fs
