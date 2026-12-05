// Command-line harness for the stabilizer core: decodes with ffmpeg, runs the
// same analysis/render code as the Vegas plugin, encodes with ffmpeg.
//
//   fs_cli in.mp4 out.mp4 [--smooth 0.5] [--border show|zoom] [--no-rot]
//          [--no-zoom] [--keep-overscan] [--dump analysis.txt]
#include "../core/stab_core.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#define popen _popen
#define pclose _pclose
#endif

namespace {

struct Probe {
    int w = 0, h = 0;
    double fps = 0;
};

bool probe(const std::string& path, Probe& p) {
    std::string cmd = "ffprobe -v error -select_streams v:0 -show_entries "
                      "stream=width,height,r_frame_rate -of csv=p=0 \"" + path + "\"";
    FILE* f = popen(cmd.c_str(), "r");
    if (!f) return false;
    char buf[256] = {0};
    bool ok = fgets(buf, sizeof buf, f) != nullptr;
    pclose(f);
    if (!ok) return false;
    int num = 0, den = 1;
    if (std::sscanf(buf, "%d,%d,%d/%d", &p.w, &p.h, &num, &den) < 3) return false;
    p.fps = den ? (double)num / den : num;
    return p.w > 0 && p.h > 0;
}

class Reader {
public:
    Reader(const std::string& path, const Probe& p) : p_(p) {
        std::string cmd = "ffmpeg -v error -i \"" + path + "\" -f rawvideo -pix_fmt bgra -";
        f_ = popen(cmd.c_str(), "rb");
    }
    ~Reader() {
        if (f_) pclose(f_);
    }
    bool read(cv::Mat& bgra) {
        bgra.create(p_.h, p_.w, CV_8UC4);
        const size_t n = bgra.total() * 4;
        return f_ && fread(bgra.data, 1, n, f_) == n;
    }

private:
    Probe p_;
    FILE* f_ = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: fs_cli in.mp4 out.mp4 [--smooth s] [--border show|zoom] [--no-rot]"
                     " [--no-zoom] [--keep-overscan] [--dump file]\n";
        return 2;
    }
    const std::string inPath = argv[1], outPath = argv[2];
    fs::SmoothParams sp;
    fs::RenderOptions ro;
    std::string dump;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--smooth" && i + 1 < argc) sp.smoothSec = std::atof(argv[++i]);
        else if (a == "--max-correction" && i + 1 < argc) {
            const double pct = std::atof(argv[++i]);
            sp.maxCorrection = pct >= 100.0 ? 0.0 : pct / 100.0;
        }
        else if (a == "--border" && i + 1 < argc)
            sp.border = std::string(argv[++i]) == "zoom" ? fs::BorderMode::ZoomToHide
                                                        : fs::BorderMode::Show;
        else if (a == "--no-rot") sp.rotation = false;
        else if (a == "--no-zoom") sp.zoom = false;
        else if (a == "--keep-overscan") ro.maskOverscan = false;
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }
    ro.clipToAperture = sp.border == fs::BorderMode::ZoomToHide;

    Probe p;
    if (!probe(inPath, p)) {
        std::cerr << "cannot probe " << inPath << "\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();

    // decode once, keep grayscale frames (the plugin fetches frames from the host)
    std::vector<cv::Mat> gray;
    {
        Reader r(inPath, p);
        cv::Mat f;
        while (r.read(f)) gray.push_back(fs::toGray8(f));
    }
    const int n = (int)gray.size();
    if (n && std::getenv("FS_DEBUG")) std::fprintf(stderr, "pass1 frame 0 gray mean %.1f\n", cv::mean(gray[0])[0]);
    auto t1 = std::chrono::steady_clock::now();

    fs::Analyzer analyzer(p.w, p.h, p.fps);
    const int samples = std::min(n, 48);  // same sampling as the plugin
    for (int k = 0; k < samples; ++k)
        analyzer.addApertureSample(gray[samples > 1 ? (int)std::lround(k * (n - 1.0) / (samples - 1)) : 0]);
    for (auto& g : gray) analyzer.addFrame(g);
    fs::Analysis an0 = analyzer.finish();
    auto t2 = std::chrono::steady_clock::now();

    // round-trip through the stored text form, exactly like the plugin does
    const std::string text = an0.serialize();
    fs::Analysis an;
    if (!fs::Analysis::deserialize(text, an)) {
        std::cerr << "serialization round-trip failed\n";
        return 1;
    }
    if (!dump.empty()) std::ofstream(dump, std::ios::binary) << text;

    std::printf("frames=%d fps=%.3f aperture=(%d,%d,%d,%d) cuts=[", n, p.fps, an.aperture.x,
                an.aperture.y, an.aperture.br().x, an.aperture.br().y);
    for (size_t i = 0; i < an.cuts.size(); ++i) std::printf(i ? ", %d" : "%d", an.cuts[i]);
    std::printf("]\n%s\nanalysis text %zu bytes\n", an.summary().c_str(), text.size());

    fs::Warps warps = fs::computeWarps(an, sp);
    auto t3 = std::chrono::steady_clock::now();

    std::string cmd = "ffmpeg -y -v error -f rawvideo -pix_fmt bgra -s " + std::to_string(p.w) +
                      "x" + std::to_string(p.h) + " -r " + std::to_string(p.fps) +
                      " -i - -c:v libx264 -crf 16 -preset medium -pix_fmt yuv420p \"" + outPath +
                      "\"";
    {
        // start the decoder before the encoder: with the encoder pipe open
        // first, the second decoder delivered black frames on Windows
        Reader r(inPath, p);
        FILE* out = popen(cmd.c_str(), "wb");
        if (!out) {
            std::cerr << "cannot start ffmpeg encoder\n";
            return 1;
        }
        cv::Mat src, dst(p.h, p.w, CV_8UC4);
        for (int i = 0; i < n && r.read(src); ++i) {
            if (i < 2 && std::getenv("FS_DEBUG"))
                std::fprintf(stderr, "frame %d after read: mean %.1f %.1f %.1f %.1f\n", i,
                             cv::mean(src)[0], cv::mean(src)[1], cv::mean(src)[2], cv::mean(src)[3]);
            fs::warpFrame(src, dst, {0, 0}, an, warps.w[i], 1.0, 1.0, ro);
            if (i < 2 && std::getenv("FS_DEBUG")) {
                const auto& W = warps.w[i];
                std::fprintf(stderr, "frame %d src mean %.1f dst mean %.1f W=[%.4f %.4f %.2f; %.4f %.4f %.2f]\n",
                             i, cv::mean(src)[1], cv::mean(dst)[1], W(0, 0), W(0, 1), W(0, 2),
                             W(1, 0), W(1, 1), W(1, 2));
            }
            fwrite(dst.data, 1, dst.total() * 4, out);
        }
        pclose(out);
    }
    auto t4 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) {
        return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    std::printf("decode %lld ms, analysis %lld ms (%.1f ms/frame), smoothing %lld ms, "
                "render+encode %lld ms\nwrote %s\n",
                ms(t0, t1), ms(t1, t2), n ? (double)ms(t1, t2) / n : 0.0, ms(t2, t3), ms(t3, t4),
                outPath.c_str());
    return 0;
}
