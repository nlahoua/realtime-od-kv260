#include "ui/MaliDashboardRenderer.hpp"
#include "ui/WebDashboardHtml.hpp"

// IMPORTANT: <gbm.h> MUST be included BEFORE EGL headers on Mali-400 (avoids X11 header pull-in)
#include <gbm.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <drm/drm.h>
#include <drm/drm_mode.h>

#if defined(HAS_WAYLAND) && HAS_WAYLAND
#include <wayland-client.h>
#include <wayland-egl.h>
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wconversion"
#define STB_TRUETYPE_IMPLEMENTATION
#include "ui/stb_truetype.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace kv260::ui {

namespace {

#ifndef EGL_PLATFORM_GBM_KHR
#define EGL_PLATFORM_GBM_KHR 0x31D7
#endif
#ifndef EGL_PLATFORM_SURFACELESS_MESA_ID
#define EGL_PLATFORM_SURFACELESS_MESA_ID 0x31DD
#endif

constexpr std::size_t kHudMaxVerts = 131072;
constexpr std::size_t kCardMaxVerts = 16384;
constexpr int kFontAtlasSize = 512;

// Fallback 5x7 font for systems without TTF files
const unsigned char kFallbackFont5x7[95][5] = {
    {0x00,0x00,0x00,0x00,0x00}, {0x00,0x00,0x5F,0x00,0x00}, {0x00,0x07,0x00,0x07,0x00},
    {0x14,0x7F,0x14,0x7F,0x14}, {0x24,0x2A,0x7F,0x2A,0x12}, {0x23,0x13,0x08,0x64,0x62},
    {0x36,0x49,0x55,0x22,0x50}, {0x00,0x05,0x03,0x00,0x00}, {0x00,0x1C,0x22,0x41,0x00},
    {0x00,0x41,0x22,0x1C,0x00}, {0x14,0x08,0x3E,0x08,0x14}, {0x08,0x08,0x3E,0x08,0x08},
    {0x00,0x50,0x30,0x00,0x00}, {0x08,0x08,0x08,0x08,0x08}, {0x00,0x60,0x60,0x00,0x00},
    {0x20,0x10,0x08,0x04,0x02}, {0x3E,0x51,0x49,0x45,0x3E}, {0x00,0x42,0x7F,0x40,0x00},
    {0x42,0x61,0x51,0x49,0x46}, {0x21,0x41,0x45,0x4B,0x31}, {0x18,0x14,0x12,0x7F,0x10},
    {0x27,0x45,0x45,0x45,0x39}, {0x3C,0x4A,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03},
    {0x36,0x49,0x49,0x49,0x36}, {0x06,0x49,0x49,0x29,0x1E}, {0x00,0x36,0x36,0x00,0x00},
    {0x00,0x56,0x36,0x00,0x00}, {0x08,0x14,0x22,0x41,0x00}, {0x14,0x14,0x14,0x14,0x14},
    {0x00,0x41,0x22,0x14,0x08}, {0x02,0x01,0x51,0x09,0x06}, {0x32,0x49,0x79,0x41,0x3E},
    {0x7E,0x11,0x11,0x11,0x7E}, {0x7F,0x49,0x49,0x49,0x36}, {0x3E,0x41,0x41,0x41,0x22},
    {0x7F,0x41,0x41,0x22,0x1C}, {0x7F,0x49,0x49,0x49,0x41}, {0x7F,0x09,0x09,0x09,0x01},
    {0x3E,0x41,0x49,0x49,0x7A}, {0x7F,0x08,0x08,0x08,0x7F}, {0x00,0x41,0x7F,0x41,0x00},
    {0x20,0x40,0x41,0x3F,0x01}, {0x7F,0x08,0x14,0x22,0x41}, {0x7F,0x40,0x40,0x40,0x40},
    {0x7F,0x02,0x0C,0x02,0x7F}, {0x7F,0x04,0x08,0x10,0x7F}, {0x3E,0x41,0x41,0x41,0x3E},
    {0x7F,0x09,0x09,0x09,0x06}, {0x3E,0x41,0x51,0x21,0x5E}, {0x7F,0x09,0x19,0x29,0x46},
    {0x46,0x49,0x49,0x49,0x31}, {0x01,0x01,0x7F,0x01,0x01}, {0x3F,0x40,0x40,0x40,0x3F},
    {0x1F,0x20,0x40,0x20,0x1F}, {0x3F,0x40,0x38,0x40,0x3F}, {0x63,0x14,0x08,0x14,0x63},
    {0x07,0x08,0x70,0x08,0x07}, {0x61,0x51,0x49,0x45,0x43}, {0x00,0x7F,0x41,0x41,0x00},
    {0x02,0x04,0x08,0x10,0x20}, {0x00,0x41,0x41,0x7F,0x00}, {0x04,0x02,0x01,0x02,0x04},
    {0x40,0x40,0x40,0x40,0x40}, {0x00,0x01,0x02,0x04,0x00}, {0x20,0x54,0x54,0x54,0x78},
    {0x7F,0x48,0x44,0x44,0x38}, {0x38,0x44,0x44,0x44,0x20}, {0x38,0x44,0x44,0x48,0x7F},
    {0x38,0x54,0x54,0x54,0x18}, {0x08,0x7E,0x09,0x01,0x02}, {0x0C,0x52,0x52,0x52,0x3E},
    {0x7F,0x08,0x04,0x04,0x78}, {0x00,0x44,0x7D,0x40,0x00}, {0x20,0x40,0x44,0x3D,0x00},
    {0x7F,0x10,0x28,0x44,0x00}, {0x00,0x41,0x7F,0x40,0x00}, {0x7C,0x04,0x18,0x04,0x78},
    {0x7C,0x08,0x04,0x04,0x78}, {0x38,0x44,0x44,0x44,0x38}, {0x7C,0x14,0x14,0x14,0x08},
    {0x08,0x14,0x14,0x18,0x7C}, {0x7C,0x08,0x04,0x04,0x08}, {0x48,0x54,0x54,0x54,0x20},
    {0x04,0x3F,0x44,0x40,0x20}, {0x3C,0x40,0x40,0x20,0x7C}, {0x1C,0x20,0x40,0x20,0x1C},
    {0x3C,0x40,0x30,0x40,0x3C}, {0x44,0x28,0x10,0x28,0x44}, {0x0C,0x50,0x50,0x50,0x3C},
    {0x44,0x64,0x54,0x4C,0x44}, {0x00,0x08,0x36,0x41,0x00}, {0x00,0x00,0x7F,0x00,0x00},
    {0x00,0x41,0x36,0x08,0x00}, {0x08,0x04,0x08,0x10,0x08}
};

struct HudVert {
    float x, y, u, v;
    float r, g, b, a;
};

struct CardVert {
    float x, y;
    float lx, ly, hw, hh;
    float radius, border, ty, spec;
    float r0, g0, b0, a0;
    float r1, g1, b1, a1;
    float br, bg, bb, ba;
};

struct VideoVert {
    float x, y, u, v;
};

const char* kHudVs =
    "precision highp float;\n"
    "attribute vec2 aPos;\n"
    "attribute vec2 aUV;\n"
    "attribute vec4 aCol;\n"
    "varying vec2 vUV;\n"
    "varying vec4 vCol;\n"
    "void main() {\n"
    "    vUV = aUV;\n"
    "    vCol = aCol;\n"
    "    gl_Position = vec4(aPos, 0.0, 1.0);\n"
    "}\n";

const char* kHudFs =
    "precision mediump float;\n"
    "uniform sampler2D uTex;\n"
    "varying vec2 vUV;\n"
    "varying vec4 vCol;\n"
    "void main() {\n"
    "    gl_FragColor = texture2D(uTex, vUV) * vCol;\n"
    "}\n";

const char* kCardVs =
    "precision highp float;\n"
    "attribute vec2 aPos;\n"
    "attribute vec4 aGeom;\n"
    "attribute vec4 aStyle;\n"
    "attribute vec4 aColTop;\n"
    "attribute vec4 aColBot;\n"
    "attribute vec4 aBorderCol;\n"
    "varying vec4 vGeom;\n"
    "varying vec4 vStyle;\n"
    "varying vec4 vColTop;\n"
    "varying vec4 vColBot;\n"
    "varying vec4 vBorderCol;\n"
    "void main() {\n"
    "    vGeom = aGeom;\n"
    "    vStyle = aStyle;\n"
    "    vColTop = aColTop;\n"
    "    vColBot = aColBot;\n"
    "    vBorderCol = aBorderCol;\n"
    "    gl_Position = vec4(aPos, 0.0, 1.0);\n"
    "}\n";

const char* kCardFs =
    "precision mediump float;\n"
    "varying vec4 vGeom;\n"
    "varying vec4 vStyle;\n"
    "varying vec4 vColTop;\n"
    "varying vec4 vColBot;\n"
    "varying vec4 vBorderCol;\n"
    "void main() {\n"
    "    vec2 p = vGeom.xy;\n"
    "    vec2 b = vGeom.zw;\n"
    "    float r = min(vStyle.x, min(b.x, b.y));\n"
    "    float bw = vStyle.y;\n"
    "    vec2 q = abs(p) - (b - vec2(r));\n"
    "    float dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;\n"
    "    float aa = 1.0 - smoothstep(-0.75, 0.75, dist);\n"
    "    if (aa <= 0.004) discard;\n"
    "    float t = clamp(vStyle.z, 0.0, 1.0);\n"
    "    vec4 fill = mix(vColTop, vColBot, t);\n"
    "    fill.rgb += vec3(vStyle.w) * (1.0 - smoothstep(0.0, 0.22, t));\n"
    "    float bmask = smoothstep(-bw - 0.75, -bw + 0.75, dist) * step(0.01, bw);\n"
    "    vec4 col = mix(fill, vBorderCol, bmask * vBorderCol.a);\n"
    "    col.a *= aa;\n"
    "    gl_FragColor = col;\n"
    "}\n";

const char* kVidVs =
    "precision highp float;\n"
    "attribute vec2 aPos;\n"
    "attribute vec2 aUV;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    vUV = aUV;\n"
    "    gl_Position = vec4(aPos, 0.0, 1.0);\n"
    "}\n";

const char* kVidFs =
    "precision mediump float;\n"
    "uniform sampler2D uTex;\n"
    "varying vec2 vUV;\n"
    "void main() {\n"
    "    gl_FragColor = texture2D(uTex, vUV);\n"
    "}\n";

GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::cerr << "[GLES2] Shader compile error: " << log << "\n";
        glDeleteShader(s);
        return 0;
    }
    return s;
}

GLuint linkProgram(const char* vs_src, const char* fs_src,
                   const std::vector<const char*>& attribs) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    for (GLuint i = 0; i < static_cast<GLuint>(attribs.size()); ++i) {
        if (attribs[i]) glBindAttribLocation(prog, i, attribs[i]);
    }
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::cerr << "[GLES2] Program link error: " << log << "\n";
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

struct FontSlice {
    bool baked = false;
    float pixel_height = 18.0f;
    stbtt_bakedchar chars[96]{};
};

struct ModernBatch {
    std::vector<CardVert> cards;
    std::vector<HudVert> hud;
    std::array<FontSlice, 3> fonts{};
    int win_w = 1280;
    int win_h = 720;

    void reset(int w, int h) {
        cards.clear();
        hud.clear();
        win_w = w;
        win_h = h;
    }

    float toNx(float sx) const noexcept { return (sx / static_cast<float>(win_w)) * 2.0f - 1.0f; }
    float toNy(float sy) const noexcept { return 1.0f - (sy / static_cast<float>(win_h)) * 2.0f; }

    void drawCard(float x, float y, float w, float h, float radius, float border, float spec,
                  float r0, float g0, float b0, float a0,
                  float r1, float g1, float b1, float a1,
                  float br, float bg, float bb, float ba) {
        if (cards.size() + 6U > kCardMaxVerts || w <= 0.0f || h <= 0.0f) return;
        const float hw = w * 0.5f;
        const float hh = h * 0.5f;
        const float nx0 = toNx(x), nx1 = toNx(x + w);
        const float ny0 = toNy(y), ny1 = toNy(y + h);

        const CardVert tl{nx0, ny0, -hw, -hh, hw, hh, radius, border, 0.0f, spec, r0, g0, b0, a0, r1, g1, b1, a1, br, bg, bb, ba};
        const CardVert bl{nx0, ny1, -hw,  hh, hw, hh, radius, border, 1.0f, spec, r0, g0, b0, a0, r1, g1, b1, a1, br, bg, bb, ba};
        const CardVert brc{nx1, ny1, hw,  hh, hw, hh, radius, border, 1.0f, spec, r0, g0, b0, a0, r1, g1, b1, a1, br, bg, bb, ba};
        const CardVert tr{nx1, ny0,  hw, -hh, hw, hh, radius, border, 0.0f, spec, r0, g0, b0, a0, r1, g1, b1, a1, br, bg, bb, ba};

        cards.push_back(tl);
        cards.push_back(bl);
        cards.push_back(brc);
        cards.push_back(tl);
        cards.push_back(brc);
        cards.push_back(tr);
    }

    void drawGlassPanel(float x, float y, float w, float h, float ar, float ag, float ab) {
        drawCard(x, y, w, h, 13.0f, 1.3f, 0.042f,
                 0.058f, 0.090f, 0.162f, 0.94f,
                 0.032f, 0.052f, 0.100f, 0.96f,
                 ar, ag, ab, 0.42f);
        drawCard(x + 14.0f, y, w - 28.0f, 2.5f, 1.2f, 0.0f, 0.0f,
                 ar, ag, ab, 0.95f, ar * 0.4f, ag * 0.4f, ab * 0.4f, 0.25f,
                 0.0f, 0.0f, 0.0f, 0.0f);
    }

    void drawPill(float x, float y, float w, float h, float r, float g, float b, float fill_a, float border_a) {
        drawCard(x, y, w, h, h * 0.48f, 1.2f, 0.03f,
                 r * 0.24f, g * 0.24f, b * 0.24f, fill_a,
                 r * 0.14f, g * 0.14f, b * 0.14f, fill_a,
                 r, g, b, border_a);
    }

    void pushHudQuad(float x0, float y0, float x1, float y1,
                     float u0, float v0, float u1, float v1,
                     float r, float g, float b, float a) {
        if (hud.size() + 6U > kHudMaxVerts) return;
        const float nx0 = toNx(x0), nx1 = toNx(x1);
        const float ny0 = toNy(y0), ny1 = toNy(y1);
        hud.push_back({nx0, ny0, u0, v0, r, g, b, a});
        hud.push_back({nx0, ny1, u0, v1, r, g, b, a});
        hud.push_back({nx1, ny1, u1, v1, r, g, b, a});
        hud.push_back({nx0, ny0, u0, v0, r, g, b, a});
        hud.push_back({nx1, ny1, u1, v1, r, g, b, a});
        hud.push_back({nx1, ny0, u1, v0, r, g, b, a});
    }

    void drawLine(float x0, float y0, float x1, float y1, float thick,
                  float r, float g, float b, float a) {
        if (hud.size() + 6U > kHudMaxVerts) return;
        const float dx = x1 - x0;
        const float dy = y1 - y0;
        const float len = std::hypot(dx, dy);
        if (len < 0.1f) return;
        const float px = (-dy / len) * (thick * 0.5f);
        const float py = (dx / len) * (thick * 0.5f);
        constexpr float u = 508.5f / static_cast<float>(kFontAtlasSize);
        constexpr float v = 508.5f / static_cast<float>(kFontAtlasSize);

        const float ax = toNx(x0 + px), ay = toNy(y0 + py);
        const float bx = toNx(x0 - px), by = toNy(y0 - py);
        const float cx = toNx(x1 - px), cy = toNy(y1 - py);
        const float dxn = toNx(x1 + px), dyn = toNy(y1 + py);

        hud.push_back({ax, ay, u, v, r, g, b, a});
        hud.push_back({bx, by, u, v, r, g, b, a});
        hud.push_back({cx, cy, u, v, r, g, b, a});
        hud.push_back({ax, ay, u, v, r, g, b, a});
        hud.push_back({cx, cy, u, v, r, g, b, a});
        hud.push_back({dxn, dyn, u, v, r, g, b, a});
    }

    void drawAreaFillQuad(float x0, float y0, float x1, float y1, float base_y,
                          float r, float g, float b, float a_top) {
        if (hud.size() + 6U > kHudMaxVerts) return;
        constexpr float u = 508.5f / static_cast<float>(kFontAtlasSize);
        constexpr float v = 508.5f / static_cast<float>(kFontAtlasSize);
        const float nx0 = toNx(x0), nx1 = toNx(x1);
        const float ny0 = toNy(y0), ny1 = toNy(y1), nyb = toNy(base_y);
        hud.push_back({nx0, ny0, u, v, r, g, b, a_top});
        hud.push_back({nx0, nyb, u, v, r, g, b, 0.0f});
        hud.push_back({nx1, nyb, u, v, r, g, b, 0.0f});
        hud.push_back({nx0, ny0, u, v, r, g, b, a_top});
        hud.push_back({nx1, nyb, u, v, r, g, b, 0.0f});
        hud.push_back({nx1, ny1, u, v, r, g, b, a_top});
    }

    void drawCornerBrackets(float x, float y, float w, float h, float len, float thick,
                            float r, float g, float b, float a) {
        const float cl = std::min({len, w * 0.35f, h * 0.35f});
        drawLine(x, y, x + cl, y, thick, r, g, b, a);
        drawLine(x, y, x, y + cl, thick, r, g, b, a);
        drawLine(x + w - cl, y, x + w, y, thick, r, g, b, a);
        drawLine(x + w, y, x + w, y + cl, thick, r, g, b, a);
        drawLine(x, y + h, x + cl, y + h, thick, r, g, b, a);
        drawLine(x, y + h - cl, x, y + h, thick, r, g, b, a);
        drawLine(x + w - cl, y + h, x + w, y + h, thick, r, g, b, a);
        drawLine(x + w, y + h - cl, x + w, y + h, thick, r, g, b, a);
    }

    // font_id: 0 = Bold, 1 = Regular, 2 = Mono
    void drawText(int font_id, float x, float y_baseline, float scale,
                  float r, float g, float b, float a, const char* s) {
        if (!s || font_id < 0 || font_id >= 3) return;
        const auto& fs = fonts[static_cast<std::size_t>(font_id)];
        if (fs.baked) {
            float xpos = x;
            const float ypos = y_baseline;
            for (const char* p = s; *p; ++p) {
                const unsigned char uc = static_cast<unsigned char>(*p);
                if (uc >= 32 && uc < 128) {
                    stbtt_aligned_quad q{};
                    float next_x = 0.0f, next_y = 0.0f;
                    stbtt_GetBakedQuad(fs.chars, kFontAtlasSize, kFontAtlasSize,
                                       static_cast<int>(uc) - 32, &next_x, &next_y, &q, 1);
                    const float x0 = xpos + q.x0 * scale;
                    const float y0 = ypos + q.y0 * scale;
                    const float x1 = xpos + q.x1 * scale;
                    const float y1 = ypos + q.y1 * scale;
                    if (uc != ' ') {
                        pushHudQuad(x0, y0, x1, y1, q.s0, q.t0, q.s1, q.t1, r, g, b, a);
                    }
                    xpos += next_x * scale;
                }
            }
            return;
        }
        float cx = x;
        const float sc = scale * 1.8f;
        const float top_y = y_baseline - 7.0f * sc;
        for (const char* p = s; *p; ++p) {
            unsigned char uc = static_cast<unsigned char>(*p);
            if (uc < 32 || uc > 126) uc = ' ';
            if (uc != ' ') {
                const int idx = static_cast<int>(uc) - 32;
                for (int col = 0; col < 5; ++col) {
                    const unsigned char bits = kFallbackFont5x7[idx][col];
                    for (int row = 0; row < 7; ++row) {
                        if (bits & (1U << row)) {
                            const float px = cx + static_cast<float>(col) * sc;
                            const float py = top_y + static_cast<float>(row) * sc;
                            constexpr float u = 508.5f / static_cast<float>(kFontAtlasSize);
                            pushHudQuad(px, py, px + sc, py + sc, u, u, u, u, r, g, b, a);
                        }
                    }
                }
            }
            cx += 6.0f * sc;
        }
    }
};

struct BoFb {
    uint32_t fb_id = 0;
    int drm_fd = -1;
};

int drmIoctl(int fd, unsigned long req, void* arg) {
    int ret = 0;
    do {
        ret = ::ioctl(fd, req, arg);
    } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
    return ret;
}

void boDestroyCb(struct gbm_bo* /*bo*/, void* data) {
    auto* bf = static_cast<BoFb*>(data);
    if (bf) {
        if (bf->fb_id != 0 && bf->drm_fd >= 0) {
            uint32_t id = bf->fb_id;
            drmIoctl(bf->drm_fd, DRM_IOCTL_MODE_RMFB, &id);
        }
        delete bf;
    }
}

int findDisplayPipeline(int fd, int req_w, int req_h,
                        uint32_t* out_conn_id, uint32_t* out_crtc_id,
                        struct drm_mode_modeinfo* out_mode) {
    struct drm_mode_card_res res{};
    if (drmIoctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) < 0) return -1;
    std::vector<uint32_t> fbs(res.count_fbs), crtcs(res.count_crtcs),
                          conns(res.count_connectors), encs(res.count_encoders);
    if (res.count_fbs > 0) res.fb_id_ptr = reinterpret_cast<uint64_t>(fbs.data());
    if (res.count_crtcs > 0) res.crtc_id_ptr = reinterpret_cast<uint64_t>(crtcs.data());
    if (res.count_connectors > 0) res.connector_id_ptr = reinterpret_cast<uint64_t>(conns.data());
    if (res.count_encoders > 0) res.encoder_id_ptr = reinterpret_cast<uint64_t>(encs.data());
    if (drmIoctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &res) < 0) return -1;

    for (uint32_t i = 0; i < res.count_connectors; ++i) {
        struct drm_mode_get_connector conn{};
        conn.connector_id = conns[i];
        if (drmIoctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) < 0) continue;
        if (conn.connection != 1 || conn.count_modes == 0) continue;

        std::vector<struct drm_mode_modeinfo> modes(conn.count_modes);
        std::vector<uint32_t> conn_encs(conn.count_encoders);
        conn.modes_ptr = reinterpret_cast<uint64_t>(modes.data());
        conn.encoders_ptr = conn.count_encoders ? reinterpret_cast<uint64_t>(conn_encs.data()) : 0;
        conn.count_props = 0; conn.props_ptr = 0; conn.prop_values_ptr = 0;
        if (drmIoctl(fd, DRM_IOCTL_MODE_GETCONNECTOR, &conn) < 0) continue;
        if (conn.connection != 1 || conn.count_modes == 0) continue;

        uint32_t enc_id = conn.encoder_id ? conn.encoder_id : (conn.count_encoders ? conn_encs[0] : 0);
        if (!enc_id) continue;
        struct drm_mode_get_encoder enc{};
        enc.encoder_id = enc_id;
        if (drmIoctl(fd, DRM_IOCTL_MODE_GETENCODER, &enc) < 0) continue;

        uint32_t crtc_id = enc.crtc_id;
        if (!crtc_id) {
            for (uint32_t j = 0; j < res.count_crtcs && j < 32U; ++j) {
                if (enc.possible_crtcs & (1U << j)) { crtc_id = crtcs[j]; break; }
            }
        }
        if (!crtc_id) continue;

        int chosen = -1;
        for (uint32_t m = 0; m < conn.count_modes; ++m) {
            if (static_cast<int>(modes[m].hdisplay) == req_w &&
                static_cast<int>(modes[m].vdisplay) == req_h &&
                !(modes[m].flags & DRM_MODE_FLAG_INTERLACE)) {
                chosen = static_cast<int>(m);
                break;
            }
        }
        if (chosen < 0) {
            for (uint32_t m = 0; m < conn.count_modes; ++m) {
                if (modes[m].type & DRM_MODE_TYPE_PREFERRED) { chosen = static_cast<int>(m); break; }
            }
        }
        if (chosen < 0) chosen = 0;

        *out_conn_id = conn.connector_id;
        *out_crtc_id = crtc_id;
        *out_mode = modes[static_cast<std::size_t>(chosen)];
        return 0;
    }
    return -1;
}

void classRgb(std::uint16_t cls, const char* label, float& r, float& g, float& b) noexcept {
    if (label) {
        if (std::strcmp(label, "person") == 0 || cls == 15U) { r = 0.98f; g = 0.75f; b = 0.14f; return; }
        if (std::strcmp(label, "car") == 0 || cls == 7U) { r = 0.22f; g = 0.74f; b = 0.97f; return; }
        if (std::strcmp(label, "bus") == 0 || cls == 6U) { r = 0.65f; g = 0.55f; b = 0.98f; return; }
        if (std::strcmp(label, "bicycle") == 0 || cls == 2U) { r = 0.20f; g = 0.85f; b = 0.60f; return; }
        if (std::strcmp(label, "motorbike") == 0 || std::strcmp(label, "motorcycle") == 0 || cls == 14U) {
            r = 0.96f; g = 0.25f; b = 0.37f; return;
        }
    }
    switch (cls % 5U) {
        case 0: r = 0.22f; g = 0.74f; b = 0.97f; break;
        case 1: r = 0.20f; g = 0.85f; b = 0.60f; break;
        case 2: r = 0.98f; g = 0.75f; b = 0.14f; break;
        case 3: r = 0.65f; g = 0.55f; b = 0.98f; break;
        default: r = 0.96f; g = 0.25f; b = 0.37f; break;
    }
}

const char* backendShortLabel(kv260::core::BackendId id) noexcept {
    switch (id) {
        case kv260::core::BackendId::FpgaDual:        return "DUAL FPGA";
        case kv260::core::BackendId::FpgaSingle:      return "1x FPGA";
        case kv260::core::BackendId::CpuNeonInt8:     return "NEON INT8";
        case kv260::core::BackendId::CpuSsdFp32:      return "CPU SSD";
        case kv260::core::BackendId::CpuYoloxFp32:    return "CPU YOLOX";
        case kv260::core::BackendId::FpgaDualTracked: return "DUAL+MOT";
        default:                                      return "UNKNOWN";
    }
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4U);
    for (char ch : s) {
        switch (ch) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) >= 0x20U) {
                    out.push_back(ch);
                }
                break;
        }
    }
    return out;
}

std::string extractQueryParam(const std::string& target, const std::string& key) {
    const std::size_t qpos = target.find('?');
    if (qpos == std::string::npos) return "";
    const std::string qs = target.substr(qpos + 1U);
    std::size_t start = 0;
    while (start < qs.size()) {
        const std::size_t amp = qs.find('&', start);
        const std::string pair = (amp == std::string::npos) ? qs.substr(start) : qs.substr(start, amp - start);
        const std::size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key) {
            return pair.substr(eq + 1U);
        }
        if (amp == std::string::npos) break;
        start = amp + 1U;
    }
    return "";
}

class DualHttpServer {
public:
    ~DualHttpServer() { stop(); }

    bool start(int port) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
            ::listen(listen_fd_, 16) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        html_page_ = std::string(kWebDashboardHtmlPart1) + kWebDashboardHtmlPart2 + kWebDashboardHtmlPart3;
        running_.store(true, std::memory_order_release);
        thread_ = std::thread(&DualHttpServer::serveLoop, this);
        return true;
    }

    void setBackendSwitchCallback(std::function<void(const std::string&, int)> cb) {
        std::lock_guard<std::mutex> lk(mu_);
        backend_switch_cb_ = std::move(cb);
    }

    void setBackendQueryCallback(std::function<std::pair<std::string, int>()> cb) {
        std::lock_guard<std::mutex> lk(mu_);
        backend_query_cb_ = std::move(cb);
    }

    void setUncappedCallback(std::function<void(bool)> cb) {
        std::lock_guard<std::mutex> lk(mu_);
        uncapped_cb_ = std::move(cb);
    }

    void setUncappedState(bool uncapped) noexcept {
        uncapped_state_.store(uncapped, std::memory_order_relaxed);
    }

    [[nodiscard]] bool uncappedState() const noexcept {
        return uncapped_state_.load(std::memory_order_relaxed);
    }

    void setCurrentBackendFallback(std::string backend, int res) {
        std::lock_guard<std::mutex> lk(mu_);
        cur_backend_ = std::move(backend);
        cur_res_ = res;
    }

    void publishMaliJpeg(const std::vector<uchar>& jpeg) {
        std::lock_guard<std::mutex> lk(mu_);
        mali_jpeg_ = jpeg;
        mali_seq_++;
    }

    void publishVideoJpeg(const std::vector<uchar>& jpeg) {
        std::lock_guard<std::mutex> lk(mu_);
        video_jpeg_ = jpeg;
        video_seq_++;
    }

    void publishTelemetryJson(std::string json) {
        std::lock_guard<std::mutex> lk(mu_);
        telemetry_json_ = std::move(json);
    }

    [[nodiscard]] bool hasMaliClients() const noexcept {
        return mali_clients_.load(std::memory_order_relaxed) > 0;
    }

    [[nodiscard]] bool hasVideoClients() const noexcept {
        return video_clients_.load(std::memory_order_relaxed) > 0;
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    void serveLoop() {
        while (running_.load(std::memory_order_acquire)) {
            struct pollfd pfd{listen_fd_, POLLIN, 0};
            if (::poll(&pfd, 1, 200) <= 0) continue;
            sockaddr_in cli_addr{};
            socklen_t cli_len = sizeof(cli_addr);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
            if (cfd < 0) continue;
            std::thread(&DualHttpServer::handleClient, this, cfd).detach();
        }
    }

    void sendAll(int cfd, const char* data, std::size_t len) {
        std::size_t sent = 0;
        while (sent < len) {
            const ssize_t rc = ::send(cfd, data + sent, len - sent, MSG_NOSIGNAL);
            if (rc <= 0) break;
            sent += static_cast<std::size_t>(rc);
        }
    }

    void streamMjpeg(int cfd, bool is_mali) {
        auto& counter = is_mali ? mali_clients_ : video_clients_;
        counter.fetch_add(1, std::memory_order_relaxed);

        const char* hdr =
            "HTTP/1.1 200 OK\r\n"
            "Connection: close\r\n"
            "Cache-Control: no-cache, private\r\n"
            "Pragma: no-cache\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        if (::send(cfd, hdr, std::strlen(hdr), MSG_NOSIGNAL) >= 0) {
            std::uint64_t last_seq = 0;
            while (running_.load(std::memory_order_acquire)) {
                std::vector<uchar> frame;
                std::uint64_t cur_seq = 0;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    cur_seq = is_mali ? mali_seq_ : video_seq_;
                    if (cur_seq != last_seq) {
                        frame = is_mali ? mali_jpeg_ : video_jpeg_;
                    }
                }
                if (frame.empty() || cur_seq == last_seq) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    continue;
                }
                last_seq = cur_seq;
                char part[128];
                const int hlen = std::snprintf(
                    part, sizeof(part),
                    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                    frame.size());
                if (::send(cfd, part, static_cast<std::size_t>(hlen), MSG_NOSIGNAL) < 0 ||
                    ::send(cfd, frame.data(), frame.size(), MSG_NOSIGNAL) < 0 ||
                    ::send(cfd, "\r\n", 2, MSG_NOSIGNAL) < 0) {
                    break;
                }
            }
        }
        counter.fetch_sub(1, std::memory_order_relaxed);
    }

    std::pair<std::string, int> queryActiveBackendLocked() const {
        if (backend_query_cb_) {
            return backend_query_cb_();
        }
        return {cur_backend_, cur_res_};
    }

    void handleClient(int cfd) {
        char req_buf[2048]{};
        const ssize_t n = ::recv(cfd, req_buf, sizeof(req_buf) - 1U, 0);
        if (n <= 0) { ::close(cfd); return; }
        const std::string req(req_buf, static_cast<std::size_t>(n));

        const std::size_t sp1 = req.find(' ');
        const std::size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1U) : std::string::npos;
        const std::string target = (sp1 != std::string::npos && sp2 != std::string::npos)
            ? req.substr(sp1 + 1U, sp2 - sp1 - 1U)
            : "/";

        if (target.rfind("/stream.mjpg", 0) == 0) {
            streamMjpeg(cfd, true);
        } else if (target.rfind("/video.mjpg", 0) == 0) {
            streamMjpeg(cfd, false);
        } else if (target.rfind("/api/uncapped", 0) == 0) {
            const std::string en = extractQueryParam(target, "enable");
            const bool uncapped = (en != "0" && en != "false");
            std::function<void(bool)> ucb;
            {
                std::lock_guard<std::mutex> lk(mu_);
                ucb = uncapped_cb_;
            }
            uncapped_state_.store(uncapped, std::memory_order_relaxed);
            if (ucb) {
                ucb(uncapped);
            }
            const std::string body = std::string("{\"ok\":true,\"uncapped\":") + (uncapped ? "true}" : "false}");
            char hdr[320];
            const int hlen = std::snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                body.size());
            sendAll(cfd, hdr, static_cast<std::size_t>(hlen));
            sendAll(cfd, body.data(), body.size());
        } else if (target.rfind("/api/backend", 0) == 0 || target.rfind("/api/dpu", 0) == 0) {
            std::function<void(const std::string&, int)> cb;
            std::pair<std::string, int> cur{"fpga_dual", 300};
            {
                std::lock_guard<std::mutex> lk(mu_);
                cb = backend_switch_cb_;
                cur = queryActiveBackendLocked();
            }

            std::string next_mode = cur.first;
            int next_res = cur.second;
            bool ok = true;

            if (target.rfind("/api/dpu", 0) == 0) {
                const std::string en = extractQueryParam(target, "enable");
                const bool enable = (en != "0" && en != "false");
                next_mode = enable ? "fpga_dual" : "cpu_ssd_fp32";
            } else {
                std::string mode_param = extractQueryParam(target, "mode");
                if (mode_param == "neon_int8") {
                    mode_param = "cpu_neon_int8";
                }
                if (!mode_param.empty()) {
                    kv260::core::BackendId bid = kv260::core::BackendId::FpgaDual;
                    if (kv260::core::backendIdFromString(mode_param, bid)) {
                        next_mode = mode_param;
                    } else {
                        ok = false;
                    }
                }
                const std::string res_param = extractQueryParam(target, "res");
                if (!res_param.empty()) {
                    char* endp = nullptr;
                    const long parsed = std::strtol(res_param.c_str(), &endp, 10);
                    if (endp != res_param.c_str() && *endp == '\0' &&
                        kv260::core::isValidDpuResolution(static_cast<int>(parsed))) {
                        next_res = static_cast<int>(parsed);
                    } else {
                        ok = false;
                    }
                }
            }

            if (ok && cb) {
                cb(next_mode, next_res);
            }

            std::ostringstream os;
            os << "{\"ok\":" << (ok ? "true" : "false")
               << ",\"backend\":\"" << jsonEscape(next_mode) << "\""
               << ",\"res\":" << next_res << "}";
            const std::string body = os.str();
            char hdr[320];
            const int hlen = std::snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 %s\r\nContent-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                ok ? "200 OK" : "400 Bad Request", body.size());
            sendAll(cfd, hdr, static_cast<std::size_t>(hlen));
            sendAll(cfd, body.data(), body.size());
        } else if (target.rfind("/api/telemetry", 0) == 0) {
            std::string body;
            {
                std::lock_guard<std::mutex> lk(mu_);
                body = telemetry_json_.empty() ? "{}" : telemetry_json_;
            }
            char hdr[320];
            const int hlen = std::snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                body.size());
            sendAll(cfd, hdr, static_cast<std::size_t>(hlen));
            sendAll(cfd, body.data(), body.size());
        } else {
            char hdr[256];
            const int hlen = std::snprintf(
                hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                html_page_.size());
            sendAll(cfd, hdr, static_cast<std::size_t>(hlen));
            sendAll(cfd, html_page_.data(), html_page_.size());
        }
        ::close(cfd);
    }

    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<int> mali_clients_{0};
    std::atomic<int> video_clients_{0};
    std::thread thread_;
    std::mutex mu_;
    std::string html_page_;
    std::string telemetry_json_;
    std::string cur_backend_ = "fpga_dual";
    int cur_res_ = 300;
    std::vector<uchar> mali_jpeg_;
    std::vector<uchar> video_jpeg_;
    std::uint64_t mali_seq_ = 0;
    std::uint64_t video_seq_ = 0;
    std::function<void(const std::string&, int)> backend_switch_cb_;
    std::function<std::pair<std::string, int>()> backend_query_cb_;
    std::function<void(bool)> uncapped_cb_;
    std::atomic<bool> uncapped_state_{false};
};

} // namespace

struct MaliDashboardRenderer::Impl {
    int drm_fd = -1;
    uint32_t conn_id = 0;
    uint32_t crtc_id = 0;
    struct drm_mode_crtc saved_crtc{};
    bool saved_crtc_valid = false;
    struct drm_mode_modeinfo mode{};
    struct gbm_device* gbm = nullptr;
    struct gbm_surface* gbm_surf = nullptr;
    struct gbm_bo* prev_bo = nullptr;
    struct gbm_bo* pending_bo = nullptr;
    bool flip_pending = false;
    bool mode_set = false;

    EGLDisplay egl_dpy = EGL_NO_DISPLAY;
    EGLContext egl_ctx = EGL_NO_CONTEXT;
    EGLSurface egl_surf = EGL_NO_SURFACE;
    int width = 1280;
    int height = 720;

    GLuint hud_prog = 0;
    GLint hud_u_tex = -1;
    GLuint hud_vbo = 0;
    GLuint font_tex = 0;

    GLuint card_prog = 0;
    GLuint card_vbo = 0;

    GLuint vid_prog = 0;
    GLint vid_u_tex = -1;
    GLuint vid_vbo = 0;
    GLuint vid_tex = 0;
    int vid_tex_w = 0;
    int vid_tex_h = 0;

    ModernBatch batch;
    DualHttpServer http_server;
    std::vector<uint8_t> readback_rgba;
    cv::Mat readback_bgr;
    std::vector<uchar> mali_jpeg_buf;
    std::vector<uchar> video_jpeg_buf;
};

MaliDashboardRenderer::MaliDashboardRenderer(const kv260::core::SystemConfig& cfg,
                                             kv260::ingestion::FrameBufferPool& pool,
                                             kv260::processing::DpuToUiQueue& dpu_queue,
                                             kv260::core::TelemetryCollector& telemetry,
                                             std::string screenshot_path)
    : cfg_(cfg),
      pool_(pool),
      dpu_queue_(dpu_queue),
      telemetry_(telemetry),
      screenshot_path_(std::move(screenshot_path)),
      impl_(std::make_unique<Impl>()) {}

MaliDashboardRenderer::~MaliDashboardRenderer() {
    if (has_infer_ && latest_infer_.slot_index >= 0) {
        pool_.release(latest_infer_.slot_index);
        latest_infer_.slot_index = -1;
    }
    impl_->http_server.stop();

    if (impl_->egl_dpy != EGL_NO_DISPLAY) {
        eglMakeCurrent(impl_->egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (impl_->hud_vbo) glDeleteBuffers(1, &impl_->hud_vbo);
        if (impl_->card_vbo) glDeleteBuffers(1, &impl_->card_vbo);
        if (impl_->vid_vbo) glDeleteBuffers(1, &impl_->vid_vbo);
        if (impl_->font_tex) glDeleteTextures(1, &impl_->font_tex);
        if (impl_->vid_tex) glDeleteTextures(1, &impl_->vid_tex);
        if (impl_->hud_prog) glDeleteProgram(impl_->hud_prog);
        if (impl_->card_prog) glDeleteProgram(impl_->card_prog);
        if (impl_->vid_prog) glDeleteProgram(impl_->vid_prog);
        if (impl_->egl_surf != EGL_NO_SURFACE) eglDestroySurface(impl_->egl_dpy, impl_->egl_surf);
        if (impl_->egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(impl_->egl_dpy, impl_->egl_ctx);
        eglTerminate(impl_->egl_dpy);
        impl_->egl_dpy = EGL_NO_DISPLAY;
    }

    if (impl_->prev_bo && impl_->gbm_surf) {
        gbm_surface_release_buffer(impl_->gbm_surf, impl_->prev_bo);
        impl_->prev_bo = nullptr;
    }
    if (impl_->pending_bo && impl_->gbm_surf) {
        gbm_surface_release_buffer(impl_->gbm_surf, impl_->pending_bo);
        impl_->pending_bo = nullptr;
    }
    if (impl_->mode_set && impl_->saved_crtc_valid && impl_->saved_crtc.mode_valid && impl_->drm_fd >= 0) {
        struct drm_mode_crtc restore = impl_->saved_crtc;
        restore.set_connectors_ptr = reinterpret_cast<uint64_t>(&impl_->conn_id);
        restore.count_connectors = 1;
        drmIoctl(impl_->drm_fd, DRM_IOCTL_MODE_SETCRTC, &restore);
    }
    if (impl_->gbm_surf) gbm_surface_destroy(impl_->gbm_surf);
    if (impl_->gbm) gbm_device_destroy(impl_->gbm);
    if (impl_->drm_fd >= 0) ::close(impl_->drm_fd);
}

void MaliDashboardRenderer::setBackendSwitchCallback(
    std::function<void(const std::string& backend, int resolution)> cb) {
    backend_switch_cb_ = std::move(cb);
    impl_->http_server.setBackendSwitchCallback(backend_switch_cb_);
}

void MaliDashboardRenderer::setBackendResolutionCallback(
    std::function<void(const std::string& backend, int resolution)> cb) {
    setBackendSwitchCallback(std::move(cb));
}

void MaliDashboardRenderer::setBackendQueryCallback(
    std::function<std::pair<std::string, int>()> cb) {
    backend_query_cb_ = std::move(cb);
    impl_->http_server.setBackendQueryCallback(backend_query_cb_);
}

void MaliDashboardRenderer::setUncappedCallback(std::function<void(bool uncapped)> cb) {
    uncapped_cb_ = std::move(cb);
    impl_->http_server.setUncappedCallback(uncapped_cb_);
}

void MaliDashboardRenderer::drainQueues() {
    kv260::processing::InferenceResult res{};
    while (dpu_queue_.tryPop(res)) {
        if (has_infer_ && latest_infer_.slot_index >= 0) {
            pool_.release(latest_infer_.slot_index);
        }
        latest_infer_ = res;
        has_infer_ = true;
    }
}

std::string MaliDashboardRenderer::buildTelemetryJson(const kv260::core::TelemetrySnapshot& snap) const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);

    std::string active_be = snap.active_backend;
    int active_res = snap.active_resolution;
    if (backend_query_cb_) {
        const auto q = backend_query_cb_();
        if (!q.first.empty()) active_be = q.first;
        if (kv260::core::isValidDpuResolution(q.second)) active_res = q.second;
    }

    const double jitter_ms = (snap.e2e_p99_ms > snap.e2e_p50_ms)
        ? (snap.e2e_p99_ms - snap.e2e_p50_ms) : 0.0;

    const bool hw_dpu = (active_be == "fpga_dual" || active_be == "fpga_dual_tracked" || active_be == "fpga_single");
    const std::uint64_t fpga_cyc = !hw_dpu ? 0ULL
        : ((snap.fpga.core0_cycles > 0ULL && snap.fpga.core1_cycles > 0ULL)
               ? ((snap.fpga.core0_cycles + snap.fpga.core1_cycles) / 2ULL)
               : (snap.fpga.core0_cycles + snap.fpga.core1_cycles));
    const double infer_pl_ms_out = hw_dpu ? snap.stages.infer_pl_ms : 0.0;
    const double c0_gops_out = hw_dpu ? snap.fpga.core0_gops : 0.0;
    const double c1_gops_out = hw_dpu ? snap.fpga.core1_gops : 0.0;
    const double c0_ms_out = hw_dpu ? snap.fpga.core0_ms : 0.0;
    const double c1_ms_out = hw_dpu ? snap.fpga.core1_ms : 0.0;
    const std::uint64_t c0_cyc_out = hw_dpu ? snap.fpga.core0_cycles : 0ULL;
    const std::uint64_t c1_cyc_out = hw_dpu ? snap.fpga.core1_cycles : 0ULL;
    const std::uint32_t active_trks_top = has_infer_ ? latest_infer_.active_tracks : 0U;

    os << "{\"backend\":\"" << jsonEscape(active_be) << "\""
       << ",\"res\":" << active_res
       << ",\"resolution\":" << active_res
       << ",\"uncapped\":" << (impl_->http_server.uncappedState() ? "true" : "false")
       << ",\"gl_renderer\":\"" << jsonEscape(gl_renderer_) << "\""
       << ",\"ui_backend\":\"" << jsonEscape(active_backend_) << "\""
       << ",\"fps\":" << snap.pipeline_fps
       << ",\"e2e_mean_ms\":" << snap.e2e_mean_ms
       << ",\"p50\":" << snap.e2e_p50_ms
       << ",\"p95\":" << snap.e2e_p95_ms
       << ",\"p99\":" << snap.e2e_p99_ms
       << ",\"e2e_max_ms\":" << snap.e2e_max_ms
       << ",\"dpu_avg_ms\":" << snap.dpu_avg_ms
       << ",\"preproc_ms\":" << snap.stages.preproc_neon_ms
       << ",\"infer_pl_ms\":" << infer_pl_ms_out
       << ",\"infer_wall_ms\":" << snap.dpu_avg_ms
       << ",\"fpga_cycles\":" << fpga_cyc
       << ",\"decode_ms\":" << snap.stages.decode_nms_ms
       << ",\"mot_ms\":" << snap.stages.mot_ms
       << ",\"core0_gops\":" << c0_gops_out
       << ",\"core1_gops\":" << c1_gops_out
       << ",\"active_tracks\":" << active_trks_top
       << ",\"max_jitter_ms\":" << jitter_ms
       << ",\"hist_max_ms\":" << snap.histogram_max_ms
       << ",\"ps_temp_c\":" << (snap.sys.has_ps_temp ? snap.sys.ps_temp_c : 0.0f)
       << ",\"pl_temp_c\":" << (snap.sys.has_pl_temp ? snap.sys.pl_temp_c : 0.0f)
       << ",\"som_power_w\":" << (snap.sys.has_power ? snap.sys.som_power_w : 0.0f)
       << ",\"fps_per_w\":" << snap.sys.fps_per_watt
       << ",\"mj_per_frame\":" << snap.sys.mj_per_frame
       << ",\"cpu\":[" << snap.sys.core_cpu_pct[0] << "," << snap.sys.core_cpu_pct[1]
       << "," << snap.sys.core_cpu_pct[2] << "," << snap.sys.core_cpu_pct[3] << "]"
       << ",\"stages\":{\"preproc_ms\":" << snap.stages.preproc_neon_ms
       << ",\"infer_ms\":" << infer_pl_ms_out
       << ",\"decode_ms\":" << snap.stages.decode_nms_ms
       << ",\"mot_ms\":" << snap.stages.mot_ms << "}"
       << ",\"fpga\":{\"avail\":" << (snap.fpga.available ? "true" : "false")
       << ",\"clock_mhz\":" << snap.fpga.clock_mhz
       << ",\"lut_pct\":" << snap.fpga.lut_pct
       << ",\"dsp_pct\":" << snap.fpga.dsp_pct
       << ",\"bram_pct\":" << snap.fpga.bram_pct
       << ",\"uram_pct\":" << snap.fpga.uram_pct
       << ",\"core0_ms\":" << c0_ms_out
       << ",\"core0_gops\":" << c0_gops_out
       << ",\"core0_cyc\":" << c0_cyc_out
       << ",\"core1_ms\":" << c1_ms_out
       << ",\"core1_gops\":" << c1_gops_out
       << ",\"core1_cyc\":" << c1_cyc_out << "}"
       << ",\"cmp\":[";

    for (std::size_t i = 0; i < snap.cmp.size(); ++i) {
        const auto& b = snap.cmp[i];
        if (i > 0U) os << ",";
        os << "{\"id\":\"" << jsonEscape(b.id) << "\""
           << ",\"label\":\"" << backendShortLabel(b.backend_id) << "\""
           << ",\"ms\":" << b.wall_ms
           << ",\"gops\":" << b.gops
           << ",\"fps\":" << b.fps
           << ",\"active\":" << ((b.backend_id == snap.active_backend_id) ? "true" : "false") << "}";
    }
    os << "],\"hist\":[";
    for (std::size_t i = 0; i < snap.latency_histogram.size(); ++i) {
        if (i > 0U) os << ",";
        os << snap.latency_histogram[i];
    }
    os << "],\"fps_hist\":[";
    for (std::size_t i = 0; i < snap.fps_history.size(); ++i) {
        if (i > 0U) os << ",";
        os << snap.fps_history[i];
    }
    os << "],\"gops_hist\":[";
    for (std::size_t i = 0; i < snap.gops_history.size(); ++i) {
        if (i > 0U) os << ",";
        os << snap.gops_history[i];
    }

    const std::uint32_t active_trks = has_infer_ ? latest_infer_.active_tracks : 0U;
    const std::uint32_t total_xing = has_infer_ ? latest_infer_.total_crossings : 0U;
    const float line_y = has_infer_ ? latest_infer_.counting_line_y : cfg_.mot.counting_line_y;
    const std::uint32_t c_car = has_infer_ ? latest_infer_.class_counts.car : 0U;
    const std::uint32_t c_per = has_infer_ ? latest_infer_.class_counts.person : 0U;
    const std::uint32_t c_bus = has_infer_ ? latest_infer_.class_counts.bus : 0U;
    const std::uint32_t c_bic = has_infer_ ? latest_infer_.class_counts.bicycle : 0U;
    const std::uint32_t c_mot = has_infer_ ? latest_infer_.class_counts.motorbike : 0U;

    os << "],\"mot\":{\"active_tracks\":" << active_trks
       << ",\"total_crossings\":" << total_xing
       << ",\"counting_line_y\":" << line_y
       << ",\"class_counts\":{\"car\":" << c_car
       << ",\"person\":" << c_per
       << ",\"bus\":" << c_bus
       << ",\"bicycle\":" << c_bic
       << ",\"motorbike\":" << c_mot << "}"
       << ",\"tracks\":[";

    if (has_infer_) {
        const std::size_t n = std::min<std::size_t>(
            static_cast<std::size_t>(latest_infer_.detection_count),
            latest_infer_.detections.size());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& t = latest_infer_.detections[i];
            if (i > 0U) os << ",";
            os << "{\"id\":" << t.track_id
               << ",\"cls\":" << t.class_id
               << ",\"label\":\"" << jsonEscape(t.label.data()) << "\""
               << ",\"conf\":" << t.confidence
               << ",\"x0\":" << t.x_min
               << ",\"y0\":" << t.y_min
               << ",\"x1\":" << t.x_max
               << ",\"y1\":" << t.y_max
               << ",\"vx\":" << t.vx
               << ",\"vy\":" << t.vy
               << ",\"trail\":[";
            const std::size_t tlen = std::min<std::size_t>(
                static_cast<std::size_t>(t.trail_len), t.trail.size());
            for (std::size_t k = 0; k < tlen; ++k) {
                if (k > 0U) os << ",";
                os << "[" << t.trail[k][0] << "," << t.trail[k][1] << "]";
            }
            os << "]}";
        }
    }
    os << "]}}";
    return os.str();
}

void MaliDashboardRenderer::run(const std::atomic<bool>& stop_flag) {
    if (cfg_.ui.mode == "cli") {
        active_backend_ = "cli";
        runCliMode(stop_flag);
        return;
    }
    runGpuMode(stop_flag);
}

void MaliDashboardRenderer::runCliMode(const std::atomic<bool>& stop_flag) {
    const auto period = std::chrono::milliseconds(250);
    auto next_tick = std::chrono::steady_clock::now();

    while (!stop_flag.load(std::memory_order_relaxed)) {
        drainQueues();
        const auto snap = telemetry_.snapshot(
            cfg_.ui.histogram_max_ms, static_cast<std::size_t>(cfg_.ui.histogram_bins));

        std::printf("\n[KV260 OD TELEMETRY] Backend:%s (%dx%d) | FPS:%5.1f | E2E p50:%5.2fms p95:%5.2fms p99:%5.2fms | Infer:%5.2fms\n",
                    snap.active_backend.c_str(), snap.active_resolution, snap.active_resolution,
                    snap.pipeline_fps, snap.e2e_p50_ms, snap.e2e_p95_ms, snap.e2e_p99_ms, snap.dpu_avg_ms);
        std::printf("  Stages  : pre=%4.2fms | infer=%4.2fms | decode=%4.2fms | mot=%4.2fms\n",
                    snap.stages.preproc_neon_ms, snap.stages.infer_pl_ms,
                    snap.stages.decode_nms_ms, snap.stages.mot_ms);
        std::printf("  CPU/Pwr : C0=%4.1f%% C1=%4.1f%% C2=%4.1f%% C3=%4.1f%% | RSS=%5.1fMB | PS=%4.1fC PL=%4.1fC | SOM=%4.2fW (%.2f FPS/W)\n",
                    snap.sys.core_cpu_pct[0], snap.sys.core_cpu_pct[1],
                    snap.sys.core_cpu_pct[2], snap.sys.core_cpu_pct[3],
                    snap.sys.rss_mb,
                    snap.sys.has_ps_temp ? snap.sys.ps_temp_c : 0.0f,
                    snap.sys.has_pl_temp ? snap.sys.pl_temp_c : 0.0f,
                    snap.sys.has_power ? snap.sys.som_power_w : 0.0f,
                    snap.sys.fps_per_watt);
        if (has_infer_) {
            std::printf("  MOT     : tracks=%u | crossings=%u | car=%u person=%u bus=%u bike=%u moto=%u\n",
                        static_cast<unsigned int>(latest_infer_.active_tracks),
                        static_cast<unsigned int>(latest_infer_.total_crossings),
                        static_cast<unsigned int>(latest_infer_.class_counts.car),
                        static_cast<unsigned int>(latest_infer_.class_counts.person),
                        static_cast<unsigned int>(latest_infer_.class_counts.bus),
                        static_cast<unsigned int>(latest_infer_.class_counts.bicycle),
                        static_cast<unsigned int>(latest_infer_.class_counts.motorbike));
        }
        std::fflush(stdout);
        frames_rendered_.fetch_add(1U, std::memory_order_relaxed);

        next_tick += period;
        std::this_thread::sleep_until(next_tick);
    }
}

void MaliDashboardRenderer::runGpuMode(const std::atomic<bool>& stop_flag) {
    bool use_offscreen = (cfg_.ui.mode == "mjpeg_web");
    impl_->width = cfg_.ui.width;
    impl_->height = cfg_.ui.height;

    if (cfg_.ui.mode == "wayland") {
        std::cout << "[MaliDashboardRenderer] Wayland mode requested; falling back to native DRM/KMS (or Mali PBuffer) on libMali.\n";
    }

    auto initEglOnGbm = [&](bool offscreen) -> bool {
        impl_->drm_fd = ::open(cfg_.ui.drm_device.c_str(), O_RDWR | O_CLOEXEC);
        if (impl_->drm_fd >= 0) impl_->gbm = gbm_create_device(impl_->drm_fd);

        if (!offscreen && impl_->drm_fd >= 0 && impl_->gbm) {
            if (findDisplayPipeline(impl_->drm_fd, cfg_.ui.width, cfg_.ui.height,
                                    &impl_->conn_id, &impl_->crtc_id, &impl_->mode) == 0) {
                impl_->saved_crtc.crtc_id = impl_->crtc_id;
                if (drmIoctl(impl_->drm_fd, DRM_IOCTL_MODE_GETCRTC, &impl_->saved_crtc) == 0) {
                    impl_->saved_crtc_valid = true;
                }
                impl_->width = static_cast<int>(impl_->mode.hdisplay);
                impl_->height = static_cast<int>(impl_->mode.vdisplay);
                impl_->gbm_surf = gbm_surface_create(
                    impl_->gbm, static_cast<uint32_t>(impl_->width), static_cast<uint32_t>(impl_->height),
                    GBM_FORMAT_ARGB8888, GBM_BO_USE_SCANOUT | GBM_BO_USE_RENDERING);
                if (!impl_->gbm_surf) return false;
            } else {
                return false;
            }
        }

        PFNEGLGETPLATFORMDISPLAYEXTPROC get_platform_dpy = nullptr;
        {
            const auto raw_proc = eglGetProcAddress("eglGetPlatformDisplayEXT");
            static_assert(sizeof(raw_proc) == sizeof(get_platform_dpy), "Function pointer size mismatch");
            std::memcpy(&get_platform_dpy, &raw_proc, sizeof(get_platform_dpy));
        }
        if (impl_->gbm) {
            if (get_platform_dpy) impl_->egl_dpy = get_platform_dpy(EGL_PLATFORM_GBM_KHR, impl_->gbm, nullptr);
            if (impl_->egl_dpy == EGL_NO_DISPLAY) impl_->egl_dpy = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(impl_->gbm));
        } else if (offscreen) {
            if (get_platform_dpy) impl_->egl_dpy = get_platform_dpy(EGL_PLATFORM_SURFACELESS_MESA_ID, EGL_DEFAULT_DISPLAY, nullptr);
            if (impl_->egl_dpy == EGL_NO_DISPLAY) impl_->egl_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        }

        if (impl_->egl_dpy == EGL_NO_DISPLAY) return false;
        EGLint maj = 0, min = 0;
        if (!eglInitialize(impl_->egl_dpy, &maj, &min) || !eglBindAPI(EGL_OPENGL_ES_API)) return false;

        EGLint num_cfgs = 0;
        if (!eglGetConfigs(impl_->egl_dpy, nullptr, 0, &num_cfgs) || num_cfgs <= 0) return false;
        std::vector<EGLConfig> cfgs(static_cast<std::size_t>(num_cfgs));
        if (!eglGetConfigs(impl_->egl_dpy, cfgs.data(), num_cfgs, &num_cfgs)) return false;

        EGLConfig chosen_cfg = nullptr;
        const EGLint req_surf = offscreen ? EGL_PBUFFER_BIT : EGL_WINDOW_BIT;
        auto pickConfig = [&](int target_samples) -> bool {
            for (EGLConfig c : cfgs) {
                EGLint st = 0, rt = 0, r = 0, g = 0, b = 0, a = 0, d = 0, s = 0, samp = 0, vis = 0;
                if (!eglGetConfigAttrib(impl_->egl_dpy, c, EGL_SURFACE_TYPE, &st) || (st & req_surf) != req_surf) continue;
                if (!eglGetConfigAttrib(impl_->egl_dpy, c, EGL_RENDERABLE_TYPE, &rt) || !(rt & EGL_OPENGL_ES2_BIT)) continue;
                if (!offscreen && (!eglGetConfigAttrib(impl_->egl_dpy, c, EGL_NATIVE_VISUAL_ID, &vis) ||
                                   vis != static_cast<EGLint>(GBM_FORMAT_ARGB8888))) continue;
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_RED_SIZE, &r);
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_GREEN_SIZE, &g);
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_BLUE_SIZE, &b);
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_ALPHA_SIZE, &a);
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_DEPTH_SIZE, &d);
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_STENCIL_SIZE, &s);
                eglGetConfigAttrib(impl_->egl_dpy, c, EGL_SAMPLES, &samp);
                if (r == 8 && g == 8 && b == 8 && a == 8 && d >= 24 && s >= 8 && samp == target_samples) {
                    chosen_cfg = c;
                    return true;
                }
            }
            return false;
        };

        if (!(cfg_.ui.msaa_samples > 0 && pickConfig(cfg_.ui.msaa_samples)) && !pickConfig(0)) return false;
        if (offscreen) {
            const EGLint pb_attr[] = {EGL_WIDTH, impl_->width, EGL_HEIGHT, impl_->height, EGL_NONE};
            impl_->egl_surf = eglCreatePbufferSurface(impl_->egl_dpy, chosen_cfg, pb_attr);
        } else {
            impl_->egl_surf = eglCreateWindowSurface(
                impl_->egl_dpy, chosen_cfg, reinterpret_cast<EGLNativeWindowType>(impl_->gbm_surf), nullptr);
        }
        if (impl_->egl_surf == EGL_NO_SURFACE) return false;
        const EGLint ctx_attr[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
        impl_->egl_ctx = eglCreateContext(impl_->egl_dpy, chosen_cfg, EGL_NO_CONTEXT, ctx_attr);
        if (impl_->egl_ctx == EGL_NO_CONTEXT) return false;
        return eglMakeCurrent(impl_->egl_dpy, impl_->egl_surf, impl_->egl_surf, impl_->egl_ctx) == EGL_TRUE;
    };

    if (!initEglOnGbm(use_offscreen)) {
        if (!use_offscreen) {
            std::cerr << "[MaliDashboardRenderer] DRM/KMS init failed; falling back to Mali PBuffer MJPEG mode.\n";
            use_offscreen = true;
            if (impl_->egl_dpy != EGL_NO_DISPLAY) { eglTerminate(impl_->egl_dpy); impl_->egl_dpy = EGL_NO_DISPLAY; }
            if (impl_->gbm_surf) { gbm_surface_destroy(impl_->gbm_surf); impl_->gbm_surf = nullptr; }
            if (impl_->gbm) { gbm_device_destroy(impl_->gbm); impl_->gbm = nullptr; }
            if (impl_->drm_fd >= 0) { ::close(impl_->drm_fd); impl_->drm_fd = -1; }
            if (!initEglOnGbm(true)) {
                active_backend_ = "cli";
                runCliMode(stop_flag);
                return;
            }
        } else {
            active_backend_ = "cli";
            runCliMode(stop_flag);
            return;
        }
    }

    const char* renderer_cstr = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    gl_renderer_ = renderer_cstr ? renderer_cstr : "Unknown";
    active_backend_ = use_offscreen ? "mjpeg_web" : "drm";
    std::cout << "[MaliDashboardRenderer] GL_VENDOR: "
              << (glGetString(GL_VENDOR) ? reinterpret_cast<const char*>(glGetString(GL_VENDOR)) : "?")
              << " | GL_RENDERER: " << gl_renderer_
              << " | Mode: " << (use_offscreen ? "PBuffer/Web" : "DRM/KMS HDMI")
              << " (" << impl_->width << "x" << impl_->height << ")\n";

    impl_->hud_prog = linkProgram(kHudVs, kHudFs, {"aPos", "aUV", "aCol"});
    impl_->card_prog = linkProgram(kCardVs, kCardFs, {"aPos", "aGeom", "aStyle", "aColTop", "aColBot", "aBorderCol"});
    impl_->vid_prog = linkProgram(kVidVs, kVidFs, {"aPos", "aUV"});

    if (!impl_->hud_prog || !impl_->card_prog || !impl_->vid_prog) {
        std::cerr << "[MaliDashboardRenderer] Failed to build GLES2 shaders; switching to CLI.\n";
        active_backend_ = "cli";
        runCliMode(stop_flag);
        return;
    }

    impl_->hud_u_tex = glGetUniformLocation(impl_->hud_prog, "uTex");
    impl_->vid_u_tex = glGetUniformLocation(impl_->vid_prog, "uTex");

    {
        std::vector<unsigned char> alpha(static_cast<std::size_t>(kFontAtlasSize) * kFontAtlasSize, 0U);
        struct FontReq { const std::string* path; float px; int y_off; int slice_h; };
        const std::array<FontReq, 3> reqs{{
            {&cfg_.ui.font_bold_path, 24.0f, 0, 190},
            {&cfg_.ui.font_regular_path, 17.0f, 190, 150},
            {&cfg_.ui.font_mono_path, 14.0f, 340, 150},
        }};

        for (std::size_t i = 0; i < 3; ++i) {
            std::ifstream f(*reqs[i].path, std::ios::binary);
            if (f.is_open()) {
                std::vector<unsigned char> ttf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                if (!ttf.empty()) {
                    const int res = stbtt_BakeFontBitmap(
                        ttf.data(), 0, reqs[i].px,
                        alpha.data() + static_cast<std::size_t>(reqs[i].y_off) * kFontAtlasSize,
                        kFontAtlasSize, reqs[i].slice_h, 32, 96, impl_->batch.fonts[i].chars);
                    if (res > 0) {
                        for (int c = 0; c < 96; ++c) {
                            impl_->batch.fonts[i].chars[c].y0 += static_cast<unsigned short>(reqs[i].y_off);
                            impl_->batch.fonts[i].chars[c].y1 += static_cast<unsigned short>(reqs[i].y_off);
                        }
                        impl_->batch.fonts[i].baked = true;
                        impl_->batch.fonts[i].pixel_height = reqs[i].px;
                    }
                }
            }
        }

        std::vector<unsigned char> rgba(static_cast<std::size_t>(kFontAtlasSize) * kFontAtlasSize * 4U, 0U);
        for (std::size_t p = 0; p < alpha.size(); ++p) {
            rgba[p * 4U + 0] = 255;
            rgba[p * 4U + 1] = 255;
            rgba[p * 4U + 2] = 255;
            rgba[p * 4U + 3] = alpha[p];
        }
        for (int y = kFontAtlasSize - 8; y < kFontAtlasSize; ++y) {
            for (int x = kFontAtlasSize - 8; x < kFontAtlasSize; ++x) {
                const std::size_t off = (static_cast<std::size_t>(y) * kFontAtlasSize + static_cast<std::size_t>(x)) * 4U;
                rgba[off + 0] = 255; rgba[off + 1] = 255; rgba[off + 2] = 255; rgba[off + 3] = 255;
            }
        }

        glGenTextures(1, &impl_->font_tex);
        glBindTexture(GL_TEXTURE_2D, impl_->font_tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, kFontAtlasSize, kFontAtlasSize, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    }

    glGenBuffers(1, &impl_->hud_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, impl_->hud_vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(kHudMaxVerts * sizeof(HudVert)), nullptr, GL_DYNAMIC_DRAW);

    glGenBuffers(1, &impl_->card_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, impl_->card_vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(kCardMaxVerts * sizeof(CardVert)), nullptr, GL_DYNAMIC_DRAW);

    glGenBuffers(1, &impl_->vid_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, impl_->vid_vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(6U * sizeof(VideoVert)), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGenTextures(1, &impl_->vid_tex);
    glBindTexture(GL_TEXTURE_2D, impl_->vid_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    impl_->readback_rgba.resize(static_cast<std::size_t>(impl_->width) * static_cast<std::size_t>(impl_->height) * 4U);
    impl_->readback_bgr.create(impl_->height, impl_->width, CV_8UC3);

    impl_->http_server.setUncappedState(cfg_.video.uncapped_mode);
    impl_->http_server.setCurrentBackendFallback(cfg_.dpu.default_backend, cfg_.dpu.default_resolution);
    if (cfg_.ui.enable_web_server || use_offscreen) {
        if (impl_->http_server.start(cfg_.ui.mjpeg_port)) {
            std::cout << "[MaliDashboardRenderer] K26C Silicon Command Center active at http://0.0.0.0:"
                      << cfg_.ui.mjpeg_port << "/\n";
        }
    }

    const auto frame_period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / static_cast<double>(cfg_.ui.target_fps)));
    const auto start_tp = std::chrono::steady_clock::now();
    auto next_tick = start_tp;
    bool screenshot_saved = false;
    std::uint64_t last_uploaded_frame_id = UINT64_MAX;
    auto last_json_tp = start_tp;

    auto waitDrmFlip = [&]() -> bool {
        if (!impl_->flip_pending) return true;
        bool done = false;
        while (!done) {
            struct pollfd pfd{impl_->drm_fd, POLLIN, 0};
            if (::poll(&pfd, 1, 1000) <= 0) break;
            char buf[512];
            const ssize_t len = ::read(impl_->drm_fd, buf, sizeof(buf));
            ssize_t off = 0;
            while (off + static_cast<ssize_t>(sizeof(struct drm_event)) <= len) {
                struct drm_event ev{};
                std::memcpy(&ev, buf + off, sizeof(ev));
                if (ev.type == DRM_EVENT_FLIP_COMPLETE) done = true;
                if (ev.length < sizeof(struct drm_event)) break;
                off += static_cast<ssize_t>(ev.length);
            }
        }
        if (impl_->prev_bo && impl_->gbm_surf) {
            gbm_surface_release_buffer(impl_->gbm_surf, impl_->prev_bo);
        }
        impl_->prev_bo = impl_->pending_bo;
        impl_->pending_bo = nullptr;
        impl_->flip_pending = false;
        return done;
    };

    auto presentDrm = [&]() -> bool {
        if (!eglSwapBuffers(impl_->egl_dpy, impl_->egl_surf)) return false;
        if (!waitDrmFlip()) return false;
        struct gbm_bo* bo = gbm_surface_lock_front_buffer(impl_->gbm_surf);
        if (!bo) return false;

        auto* bf = static_cast<BoFb*>(gbm_bo_get_user_data(bo));
        if (!bf) {
            uint32_t fb_id = 0;
            struct drm_mode_fb_cmd2 fb2{};
            fb2.width = static_cast<uint32_t>(impl_->width);
            fb2.height = static_cast<uint32_t>(impl_->height);
            fb2.pixel_format = gbm_bo_get_format(bo);
            fb2.handles[0] = gbm_bo_get_handle(bo).u32;
            fb2.pitches[0] = gbm_bo_get_stride(bo);
            if (drmIoctl(impl_->drm_fd, DRM_IOCTL_MODE_ADDFB2, &fb2) == 0) {
                fb_id = fb2.fb_id;
            } else {
                struct drm_mode_fb_cmd fbc{};
                fbc.width = fb2.width; fbc.height = fb2.height; fbc.pitch = fb2.pitches[0];
                fbc.bpp = 32; fbc.depth = 24; fbc.handle = fb2.handles[0];
                if (drmIoctl(impl_->drm_fd, DRM_IOCTL_MODE_ADDFB, &fbc) < 0) {
                    gbm_surface_release_buffer(impl_->gbm_surf, bo);
                    return false;
                }
                fb_id = fbc.fb_id;
            }
            bf = new BoFb{fb_id, impl_->drm_fd};
            gbm_bo_set_user_data(bo, bf, boDestroyCb);
        }

        if (!impl_->mode_set) {
            struct drm_mode_crtc crtc{};
            crtc.crtc_id = impl_->crtc_id;
            crtc.fb_id = bf->fb_id;
            crtc.set_connectors_ptr = reinterpret_cast<uint64_t>(&impl_->conn_id);
            crtc.count_connectors = 1;
            crtc.mode = impl_->mode;
            crtc.mode_valid = 1;
            if (drmIoctl(impl_->drm_fd, DRM_IOCTL_MODE_SETCRTC, &crtc) < 0) {
                std::cerr << "[MaliDashboardRenderer] DRM_IOCTL_MODE_SETCRTC failed: "
                          << std::strerror(errno) << "\n";
                gbm_surface_release_buffer(impl_->gbm_surf, bo);
                return false;
            }
            impl_->mode_set = true;
            impl_->prev_bo = bo;
        } else {
            struct drm_mode_crtc_page_flip flip{};
            flip.crtc_id = impl_->crtc_id;
            flip.fb_id = bf->fb_id;
            flip.flags = DRM_MODE_PAGE_FLIP_EVENT;
            flip.user_data = 1;
            if (drmIoctl(impl_->drm_fd, DRM_IOCTL_MODE_PAGE_FLIP, &flip) < 0) {
                std::cerr << "[MaliDashboardRenderer] DRM_IOCTL_MODE_PAGE_FLIP failed: "
                          << std::strerror(errno) << "\n";
                gbm_surface_release_buffer(impl_->gbm_surf, bo);
                return false;
            }
            impl_->pending_bo = bo;
            impl_->flip_pending = true;
        }
        return true;
    };

    while (!stop_flag.load(std::memory_order_relaxed)) {
        drainQueues();

        const int W = impl_->width;
        const int H = impl_->height;
        const float sc = std::clamp(static_cast<float>(H) / 720.0f, 0.75f, 1.6f);
        const auto snap = telemetry_.snapshot(
            cfg_.ui.histogram_max_ms, static_cast<std::size_t>(cfg_.ui.histogram_bins));
        impl_->http_server.setCurrentBackendFallback(snap.active_backend, snap.active_resolution);

        const auto now_tp = std::chrono::steady_clock::now();
        if ((cfg_.ui.enable_web_server || use_offscreen) &&
            (now_tp - last_json_tp) >= std::chrono::milliseconds(80)) {
            last_json_tp = now_tp;
            impl_->http_server.publishTelemetryJson(buildTelemetryJson(snap));
        }

        if (has_infer_ && latest_infer_.slot_index >= 0 && latest_infer_.frame_id != last_uploaded_frame_id) {
            last_uploaded_frame_id = latest_infer_.frame_id;
            const std::uint8_t* rgb = pool_.data(latest_infer_.slot_index);

            glBindTexture(GL_TEXTURE_2D, impl_->vid_tex);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            if (impl_->vid_tex_w != latest_infer_.width || impl_->vid_tex_h != latest_infer_.height) {
                impl_->vid_tex_w = latest_infer_.width;
                impl_->vid_tex_h = latest_infer_.height;
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, impl_->vid_tex_w, impl_->vid_tex_h, 0,
                             GL_RGB, GL_UNSIGNED_BYTE, rgb);
            } else {
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, impl_->vid_tex_w, impl_->vid_tex_h,
                                GL_RGB, GL_UNSIGNED_BYTE, rgb);
            }
            glBindTexture(GL_TEXTURE_2D, 0);

            if (impl_->http_server.hasVideoClients()) {
                cv::Mat rgb_view(latest_infer_.height, latest_infer_.width, CV_8UC3, const_cast<std::uint8_t*>(rgb));
                cv::Mat bgr;
                cv::cvtColor(rgb_view, bgr, cv::COLOR_RGB2BGR);
                const std::vector<int> jpg_params{cv::IMWRITE_JPEG_QUALITY, cfg_.ui.mjpeg_quality};
                cv::imencode(".jpg", bgr, impl_->video_jpeg_buf, jpg_params);
                impl_->http_server.publishVideoJpeg(impl_->video_jpeg_buf);
            }
        }

        glViewport(0, 0, W, H);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glClearColor(0.016f, 0.027f, 0.063f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        const float pad = 11.0f * sc;
        const float hdr_h = 48.0f * sc;
        const float qw = (static_cast<float>(W) - 3.0f * pad) * 0.5f;
        const float qh = (static_cast<float>(H) - hdr_h - 3.0f * pad) * 0.5f;
        const float q1x = pad, q1y = hdr_h + pad * 1.35f;
        const float q2x = pad * 2.0f + qw, q2y = q1y;
        const float q3x = pad, q3y = q1y + qh + pad;
        const float q4x = q2x, q4y = q3y;

        const float vid_x = q1x + 12.0f * sc;
        const float vid_y = q1y + 36.0f * sc;
        const float vid_w = qw * 0.67f;
        const float vid_h = vid_w * (9.0f / 16.0f);

        auto& b = impl_->batch;
        b.reset(W, H);
        char line[224];

        // Top Bar Glass Card
        b.drawCard(pad, 6.0f * sc, static_cast<float>(W) - 2.0f * pad, hdr_h - 6.0f * sc,
                   12.0f, 1.2f, 0.04f,
                   0.065f, 0.102f, 0.184f, 0.96f,
                   0.040f, 0.062f, 0.118f, 0.96f,
                   0.22f, 0.74f, 0.97f, 0.35f);
        b.drawCard(pad + 12.0f * sc, 21.0f * sc, 9.0f * sc, 9.0f * sc, 4.5f * sc, 0.0f, 0.0f,
                   0.20f, 0.85f, 0.60f, 1.0f, 0.10f, 0.70f, 0.45f, 1.0f, 0, 0, 0, 0);
        b.drawText(0, pad + 28.0f * sc, 30.0f * sc, 0.80f * sc, 0.95f, 0.97f, 1.00f, 1.0f,
                   "KV260 REAL-TIME OD · K26C SILICON");

        float be_r = 0.20f, be_g = 0.85f, be_b = 0.60f;
        if (snap.active_backend_id == kv260::core::BackendId::CpuNeonInt8) {
            be_r = 0.98f; be_g = 0.75f; be_b = 0.14f;
        } else if (snap.active_backend_id == kv260::core::BackendId::CpuSsdFp32 ||
                   snap.active_backend_id == kv260::core::BackendId::CpuYoloxFp32) {
            be_r = 0.96f; be_g = 0.25f; be_b = 0.37f;
        }

        const float px_start = static_cast<float>(W) - 670.0f * sc;
        auto drawHeaderPill = [&](float px, float pw, const char* txt, float pr, float pg, float pb) {
            b.drawPill(px, 13.0f * sc, pw, 25.0f * sc, pr, pg, pb, 0.90f, 0.50f);
            b.drawText(2, px + 9.0f * sc, 29.5f * sc, 0.86f * sc, pr, pg, pb, 1.0f, txt);
        };
        std::snprintf(line, sizeof(line), "%s", backendShortLabel(snap.active_backend_id));
        drawHeaderPill(px_start, 98.0f * sc, line, be_r, be_g, be_b);
        std::snprintf(line, sizeof(line), "%dx%d", snap.active_resolution, snap.active_resolution);
        drawHeaderPill(px_start + 104.0f * sc, 72.0f * sc, line, 0.51f, 0.55f, 0.97f);
        std::snprintf(line, sizeof(line), "Mali-400");
        drawHeaderPill(px_start + 182.0f * sc, 86.0f * sc, line, 0.65f, 0.55f, 0.98f);
        std::snprintf(line, sizeof(line), "%4.1f FPS", snap.pipeline_fps);
        drawHeaderPill(px_start + 274.0f * sc, 86.0f * sc, line, 0.20f, 0.85f, 0.60f);
        std::snprintf(line, sizeof(line), "P50 %4.1fms", snap.e2e_p50_ms);
        drawHeaderPill(px_start + 366.0f * sc, 102.0f * sc, line, 0.22f, 0.74f, 0.97f);
        std::snprintf(line, sizeof(line), "%4.2fW  %2.0f/%2.0fC",
                      snap.sys.has_power ? snap.sys.som_power_w : 0.0f,
                      snap.sys.has_ps_temp ? snap.sys.ps_temp_c : 0.0f,
                      snap.sys.has_pl_temp ? snap.sys.pl_temp_c : 0.0f);
        drawHeaderPill(px_start + 474.0f * sc, 138.0f * sc, line, 0.98f, 0.75f, 0.14f);

        // 4 Quadrant Glass Panels
        b.drawGlassPanel(q1x, q1y, qw, qh, 0.22f, 0.74f, 0.97f);
        b.drawGlassPanel(q2x, q2y, qw, qh, 0.20f, 0.85f, 0.60f);
        b.drawGlassPanel(q3x, q3y, qw, qh, 0.98f, 0.75f, 0.14f);
        b.drawGlassPanel(q4x, q4y, qw, qh, 0.65f, 0.55f, 0.98f);

        // Q1: Live Urban Object Detection & ByteTrack MOT
        b.drawText(0, q1x + 14.0f * sc, q1y + 23.0f * sc, 0.64f * sc, 0.22f, 0.74f, 0.97f, 1.0f,
                   "01 // LIVE DETECTION & BYTETRACK MOT");
        const std::uint32_t act_trk = has_infer_ ? latest_infer_.active_tracks : 0U;
        const std::uint32_t tot_xing = has_infer_ ? latest_infer_.total_crossings : 0U;
        b.drawPill(q1x + qw - 146.0f * sc, q1y + 7.5f * sc, 134.0f * sc, 22.0f * sc,
                   0.22f, 0.74f, 0.97f, 0.92f, 0.60f);
        std::snprintf(line, sizeof(line), "TRK %u  |  XING %u",
                      static_cast<unsigned int>(act_trk), static_cast<unsigned int>(tot_xing));
        b.drawText(2, q1x + qw - 136.0f * sc, q1y + 22.5f * sc, 0.82f * sc, 0.22f, 0.74f, 0.97f, 1.0f, line);

        const float det_x = vid_x + vid_w + 10.0f * sc;
        const float det_w = q1x + qw - det_x - 12.0f * sc;
        b.drawText(1, det_x, q1y + 50.0f * sc, 0.80f * sc, 0.58f, 0.64f, 0.72f, 1.0f, "ACTIVE TRACKS");
        if (has_infer_) {
            const std::size_t show_n = std::min<std::size_t>(
                static_cast<std::size_t>(latest_infer_.detection_count), 6U);
            for (std::size_t i = 0; i < show_n; ++i) {
                const auto& t = latest_infer_.detections[i];
                float r = 0.22f, g = 0.74f, bl = 0.97f;
                classRgb(t.class_id, t.label.data(), r, g, bl);
                const float cy = q1y + (58.0f + static_cast<float>(i) * 35.0f) * sc;
                b.drawCard(det_x, cy, det_w, 29.0f * sc, 8.0f, 1.0f, 0.02f,
                           0.08f, 0.12f, 0.22f, 0.92f, 0.05f, 0.08f, 0.15f, 0.92f, r, g, bl, 0.45f);
                std::snprintf(line, sizeof(line), "#%-2u %-7.7s %2.0f%%",
                              static_cast<unsigned int>(t.track_id), t.label.data(),
                              static_cast<double>(t.confidence * 100.0f));
                b.drawText(2, det_x + 8.0f * sc, cy + 19.0f * sc, 0.84f * sc, r, g, bl, 1.0f, line);
            }
        }

        // Q2: Dual-Core K26C FPGA Silicon & Roofline Monitor
        b.drawText(0, q2x + 14.0f * sc, q2y + 23.0f * sc, 0.64f * sc, 0.20f, 0.85f, 0.60f, 1.0f,
                   "02 // DUAL-CORE K26C FPGA & BENCHMARK");
        b.drawPill(q2x + qw - 122.0f * sc, q2y + 7.5f * sc, 110.0f * sc, 22.0f * sc,
                   0.20f, 0.85f, 0.60f, 0.92f, 0.60f);
        std::snprintf(line, sizeof(line), "%s %.0fMHz",
                      snap.fpga.available ? "PL" : "SIM", snap.fpga.clock_mhz);
        b.drawText(2, q2x + qw - 110.0f * sc, q2y + 22.5f * sc, 0.82f * sc, 0.25f, 0.95f, 0.72f, 1.0f, line);

        // Core 0 & Core 1 cards
        const float core_w = (qw - 30.0f * sc) * 0.5f;
        const float core_y = q2y + 35.0f * sc;
        const float core_h = 46.0f * sc;
        const double max_core_ms = std::max({1.0, snap.fpga.core0_ms, snap.fpga.core1_ms, 12.0});
        for (int c = 0; c < 2; ++c) {
            const float cx = q2x + 12.0f * sc + static_cast<float>(c) * (core_w + 6.0f * sc);
            const double cms = (c == 0) ? snap.fpga.core0_ms : snap.fpga.core1_ms;
            const double cgops = (c == 0) ? snap.fpga.core0_gops : snap.fpga.core1_gops;
            const std::uint64_t cyc = (c == 0) ? snap.fpga.core0_cycles : snap.fpga.core1_cycles;
            const float cr = (c == 0) ? 0.20f : 0.22f;
            const float cg = (c == 0) ? 0.85f : 0.74f;
            const float cb = (c == 0) ? 0.60f : 0.97f;
            b.drawCard(cx, core_y, core_w, core_h, 9.0f, 1.0f, 0.02f,
                       0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, cr, cg, cb, 0.35f);
            std::snprintf(line, sizeof(line), "CORE %d (%s)  %4.1fms | %4.1fG",
                          c, (c == 0) ? "HP0/1" : "HP2/3", cms, cgops);
            b.drawText(2, cx + 8.0f * sc, core_y + 15.0f * sc, 0.76f * sc, cr, cg, cb, 1.0f, line);
            const float bw = core_w - 16.0f * sc;
            b.drawCard(cx + 8.0f * sc, core_y + 21.0f * sc, bw, 7.0f * sc, 3.5f, 0.0f, 0.0f,
                       0.14f, 0.18f, 0.28f, 1.0f, 0.14f, 0.18f, 0.28f, 1.0f, 0, 0, 0, 0);
            const float frac = std::clamp(static_cast<float>(cms / max_core_ms), 0.04f, 1.0f);
            b.drawCard(cx + 8.0f * sc, core_y + 21.0f * sc, bw * frac, 7.0f * sc, 3.5f, 0.0f, 0.0f,
                       cr, cg, cb, 1.0f, cr * 0.6f, cg * 0.6f, cb * 0.6f, 1.0f, 0, 0, 0, 0);
            std::snprintf(line, sizeof(line), "%llu cyc", static_cast<unsigned long long>(cyc));
            b.drawText(2, cx + 8.0f * sc, core_y + 40.0f * sc, 0.72f * sc, 0.58f, 0.64f, 0.72f, 1.0f, line);
        }

        // LUT / DSP / BRAM / URAM pills
        const float util_y = core_y + core_h + 6.0f * sc;
        const float util_w = (qw - 24.0f * sc - 18.0f * sc) / 4.0f;
        struct UtilItem { const char* lbl; float pct; float r, g, b; };
        const UtilItem utils[4] = {
            {"LUT", snap.fpga.lut_pct, 0.20f, 0.85f, 0.60f},
            {"DSP", snap.fpga.dsp_pct, 0.22f, 0.74f, 0.97f},
            {"BRAM", snap.fpga.bram_pct, 0.98f, 0.75f, 0.14f},
            {"URAM", snap.fpga.uram_pct, 0.65f, 0.55f, 0.98f},
        };
        for (int i = 0; i < 4; ++i) {
            const float ux = q2x + 12.0f * sc + static_cast<float>(i) * (util_w + 6.0f * sc);
            b.drawCard(ux, util_y, util_w, 24.0f * sc, 7.0f, 1.0f, 0.02f,
                       0.07f, 0.11f, 0.19f, 0.95f, 0.05f, 0.08f, 0.14f, 0.95f, utils[i].r, utils[i].g, utils[i].b, 0.35f);
            std::snprintf(line, sizeof(line), "%s %3.0f%%", utils[i].lbl, utils[i].pct);
            b.drawText(2, ux + 10.0f * sc, util_y + 16.0f * sc, 0.80f * sc, utils[i].r, utils[i].g, utils[i].b, 1.0f, line);
        }

        // 6-Backend Speedup Comparison Bars
        const float cmp_y = util_y + 30.0f * sc;
        const float cmp_h = q2y + qh - cmp_y - 10.0f * sc;
        const float cmp_w = qw - 24.0f * sc;
        b.drawCard(q2x + 12.0f * sc, cmp_y, cmp_w, cmp_h, 10.0f, 1.0f, 0.0f,
                   0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, 0.58f, 0.64f, 0.72f, 0.25f);
        b.drawText(1, q2x + 22.0f * sc, cmp_y + 16.0f * sc, 0.74f * sc, 0.82f, 0.88f, 0.95f, 1.0f,
                   "BACKEND COMPARISON (FPS & WALL LATENCY)");

        double max_cmp_fps = 1.0;
        for (const auto& entry : snap.cmp) {
            max_cmp_fps = std::max(max_cmp_fps, entry.fps);
        }
        const float bar_x = q2x + 132.0f * sc;
        const float bar_max_w = std::max(60.0f * sc, cmp_w - 280.0f * sc);
        const float val_x = bar_x + bar_max_w + 10.0f * sc;
        const float row_step = std::min(22.0f * sc, (cmp_h - 26.0f * sc) / static_cast<float>(snap.cmp.size()));
        for (std::size_t i = 0; i < snap.cmp.size(); ++i) {
            const auto& entry = snap.cmp[i];
            const bool is_act = (entry.backend_id == snap.active_backend_id);
            const bool is_fpga = (entry.backend_id == kv260::core::BackendId::FpgaDual ||
                                  entry.backend_id == kv260::core::BackendId::FpgaSingle ||
                                  entry.backend_id == kv260::core::BackendId::FpgaDualTracked);
            const bool is_neon = (entry.backend_id == kv260::core::BackendId::CpuNeonInt8);
            const float rr = is_fpga ? 0.20f : (is_neon ? 0.98f : 0.96f);
            const float rg = is_fpga ? 0.85f : (is_neon ? 0.75f : 0.25f);
            const float rb = is_fpga ? 0.60f : (is_neon ? 0.14f : 0.37f);
            const float ry = cmp_y + 24.0f * sc + static_cast<float>(i) * row_step;

            std::snprintf(line, sizeof(line), "%s%s", backendShortLabel(entry.backend_id), is_act ? " *" : "");
            b.drawText(2, q2x + 22.0f * sc, ry + 11.0f * sc, 0.76f * sc,
                       is_act ? rr : 0.78f, is_act ? rg : 0.84f, is_act ? rb : 0.92f, 1.0f, line);

            b.drawCard(bar_x, ry + 2.0f * sc, bar_max_w, 9.5f * sc, 4.5f, 0.0f, 0.0f,
                       0.12f, 0.16f, 0.25f, 1.0f, 0.12f, 0.16f, 0.25f, 1.0f, 0, 0, 0, 0);
            const float frac = std::clamp(static_cast<float>(entry.fps / max_cmp_fps), 0.03f, 1.0f);
            b.drawCard(bar_x, ry + 2.0f * sc, bar_max_w * frac, 9.5f * sc, 4.5f, 0.0f, 0.0f,
                       rr, rg, rb, is_act ? 1.0f : 0.78f, rr * 0.6f, rg * 0.6f, rb * 0.6f, 0.90f, 0, 0, 0, 0);

            std::snprintf(line, sizeof(line), "%5.1fms | %4.1ffps", entry.wall_ms, entry.fps);
            b.drawText(2, val_x, ry + 11.0f * sc, 0.74f * sc, rr, rg, rb, 1.0f, line);
        }

        // Q3: Scene Analytics, Tracking & Throughput Timeline
        b.drawText(0, q3x + 14.0f * sc, q3y + 23.0f * sc, 0.64f * sc, 0.98f, 0.75f, 0.14f, 1.0f,
                   "03 // SCENE ANALYTICS & THROUGHPUT TIMELINE");
        b.drawPill(q3x + qw - 140.0f * sc, q3y + 7.5f * sc, 128.0f * sc, 22.0f * sc,
                   0.98f, 0.75f, 0.14f, 0.92f, 0.60f);
        std::snprintf(line, sizeof(line), "CROSSINGS: %u", static_cast<unsigned int>(tot_xing));
        b.drawText(2, q3x + qw - 130.0f * sc, q3y + 22.5f * sc, 0.80f * sc, 0.98f, 0.75f, 0.14f, 1.0f, line);

        // 5 Class Counter Cards
        const float cls_y = q3y + 36.0f * sc;
        const float cls_w = (qw - 24.0f * sc - 24.0f * sc) / 5.0f;
        struct ClsCard { const char* name; std::uint32_t cnt; float r, g, b; };
        const ClsCard cls_cards[5] = {
            {"CAR", has_infer_ ? latest_infer_.class_counts.car : 0U, 0.22f, 0.74f, 0.97f},
            {"PERSON", has_infer_ ? latest_infer_.class_counts.person : 0U, 0.98f, 0.75f, 0.14f},
            {"BUS", has_infer_ ? latest_infer_.class_counts.bus : 0U, 0.65f, 0.55f, 0.98f},
            {"BICYCLE", has_infer_ ? latest_infer_.class_counts.bicycle : 0U, 0.20f, 0.85f, 0.60f},
            {"MOTO", has_infer_ ? latest_infer_.class_counts.motorbike : 0U, 0.96f, 0.25f, 0.37f},
        };
        for (int i = 0; i < 5; ++i) {
            const float cx = q3x + 12.0f * sc + static_cast<float>(i) * (cls_w + 6.0f * sc);
            b.drawCard(cx, cls_y, cls_w, 44.0f * sc, 8.0f, 1.0f, 0.02f,
                       0.075f, 0.115f, 0.20f, 0.95f, 0.048f, 0.075f, 0.14f, 0.95f,
                       cls_cards[i].r, cls_cards[i].g, cls_cards[i].b, 0.42f);
            std::snprintf(line, sizeof(line), "%u", static_cast<unsigned int>(cls_cards[i].cnt));
            b.drawText(0, cx + 10.0f * sc, cls_y + 23.0f * sc, 0.82f * sc,
                       cls_cards[i].r, cls_cards[i].g, cls_cards[i].b, 1.0f, line);
            b.drawText(1, cx + 10.0f * sc, cls_y + 38.0f * sc, 0.65f * sc, 0.58f, 0.64f, 0.72f, 1.0f, cls_cards[i].name);
        }

        // Active ByteTrack IDs summary bar
        const float trk_y = cls_y + 50.0f * sc;
        b.drawCard(q3x + 12.0f * sc, trk_y, qw - 24.0f * sc, 28.0f * sc, 8.0f, 1.0f, 0.0f,
                   0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, 0.58f, 0.64f, 0.72f, 0.20f);
        if (has_infer_ && latest_infer_.detection_count > 0U) {
            std::string ids_str = "IDS: ";
            const std::size_t n_ids = std::min<std::size_t>(
                static_cast<std::size_t>(latest_infer_.detection_count), 6U);
            for (std::size_t i = 0; i < n_ids; ++i) {
                const auto& t = latest_infer_.detections[i];
                if (i > 0U) ids_str += "  ";
                ids_str += "#" + std::to_string(t.track_id) + " " + std::string(t.label.data());
            }
            b.drawText(2, q3x + 20.0f * sc, trk_y + 18.0f * sc, 0.78f * sc, 0.84f, 0.91f, 0.97f, 1.0f, ids_str.c_str());
        } else {
            b.drawText(2, q3x + 20.0f * sc, trk_y + 18.0f * sc, 0.78f * sc, 0.58f, 0.64f, 0.72f, 1.0f, "IDS: awaiting tracks...");
        }

        // Rolling FPS + GOPS Dual-Trace Sparkline Box
        const float sp_x = q3x + 12.0f * sc;
        const float sp_y = trk_y + 34.0f * sc;
        const float sp_w = qw - 24.0f * sc;
        const float sp_h = q3y + qh - sp_y - 10.0f * sc;
        b.drawCard(sp_x, sp_y, sp_w, sp_h, 10.0f, 1.0f, 0.0f,
                   0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, 0.58f, 0.64f, 0.72f, 0.22f);
        b.drawText(1, sp_x + 10.0f * sc, sp_y + 17.0f * sc, 0.74f * sc, 0.85f, 0.90f, 0.96f, 1.0f,
                   "THROUGHPUT & SILICON TIMELINE");
        std::snprintf(line, sizeof(line), "FPS:%4.1f (Green)  |  GOPS:%5.1f (Cyan)",
                      snap.pipeline_fps, snap.active_gops);
        b.drawText(2, sp_x + sp_w - 270.0f * sc, sp_y + 17.0f * sc, 0.76f * sc, 0.22f, 0.74f, 0.97f, 1.0f, line);

        if (snap.fps_history.size() >= 2U) {
            const std::size_t sn = snap.fps_history.size();
            float max_fps = 10.0f;
            float max_gops = 10.0f;
            for (std::size_t i = 0; i < sn; ++i) {
                max_fps = std::max(max_fps, snap.fps_history[i]);
                if (i < snap.gops_history.size()) {
                    max_gops = std::max(max_gops, snap.gops_history[i]);
                }
            }
            max_fps *= 1.15f;
            max_gops *= 1.15f;
            const float dx = (sp_w - 20.0f * sc) / static_cast<float>(sn - 1U);
            const float base_y = sp_y + sp_h - 8.0f * sc;
            const float top_y = sp_y + 24.0f * sc;
            const float plot_h = std::max(10.0f, base_y - top_y);
            for (std::size_t i = 0; i + 1U < sn; ++i) {
                const float x0 = sp_x + 10.0f * sc + static_cast<float>(i) * dx;
                const float x1 = sp_x + 10.0f * sc + static_cast<float>(i + 1U) * dx;
                const float fy0 = base_y - std::clamp(snap.fps_history[i] / max_fps, 0.0f, 1.0f) * plot_h;
                const float fy1 = base_y - std::clamp(snap.fps_history[i + 1U] / max_fps, 0.0f, 1.0f) * plot_h;
                b.drawAreaFillQuad(x0, fy0, x1, fy1, base_y, 0.20f, 0.85f, 0.60f, 0.20f);
                b.drawLine(x0, fy0, x1, fy1, 2.0f, 0.20f, 0.85f, 0.60f, 0.95f);

                if (i + 1U < snap.gops_history.size()) {
                    const float gy0 = base_y - std::clamp(snap.gops_history[i] / max_gops, 0.0f, 1.0f) * plot_h;
                    const float gy1 = base_y - std::clamp(snap.gops_history[i + 1U] / max_gops, 0.0f, 1.0f) * plot_h;
                    b.drawLine(x0, gy0, x1, gy1, 1.8f, 0.22f, 0.74f, 0.97f, 0.90f);
                }
            }
        }

        // Q4: Real-Time Latency Breakdown & Silicon Efficiency
        b.drawText(0, q4x + 14.0f * sc, q4y + 23.0f * sc, 0.64f * sc, 0.65f, 0.55f, 0.98f, 1.0f,
                   "04 // LATENCY BREAKDOWN & SILICON EFFICIENCY");
        const double jitter_ms = (snap.e2e_p99_ms > snap.e2e_p50_ms) ? (snap.e2e_p99_ms - snap.e2e_p50_ms) : 0.0;
        b.drawPill(q4x + qw - 134.0f * sc, q4y + 7.5f * sc, 122.0f * sc, 22.0f * sc, 0.65f, 0.55f, 0.98f, 0.92f, 0.55f);
        std::snprintf(line, sizeof(line), "JIT %4.2f ms", jitter_ms);
        b.drawText(2, q4x + qw - 122.0f * sc, q4y + 22.5f * sc, 0.82f * sc, 0.78f, 0.70f, 1.0f, 1.0f, line);

        // 4 KPI Cards
        const float kpi_y = q4y + 35.0f * sc;
        const float kpi_h = 40.0f * sc;
        const float kpi_w = (qw - 24.0f * sc - 18.0f * sc) / 4.0f;
        char b0[32], b1[32], b2[32], b3[32];
        std::snprintf(b0, sizeof(b0), "%4.1f", snap.pipeline_fps);
        std::snprintf(b1, sizeof(b1), "%5.2fms", snap.e2e_p50_ms);
        std::snprintf(b2, sizeof(b2), "%5.2fms", snap.e2e_p99_ms);
        std::snprintf(b3, sizeof(b3), "%5.2f", snap.sys.fps_per_watt);
        struct KpiItem { const char* lbl; const char* val; float r, g, b; };
        const KpiItem kpis[4] = {
            {"PIPELINE FPS", b0, 0.20f, 0.85f, 0.60f},
            {"E2E P50", b1, 0.22f, 0.74f, 0.97f},
            {"E2E P99", b2, 0.98f, 0.75f, 0.14f},
            {"FPS / WATT", b3, 0.65f, 0.55f, 0.98f},
        };
        for (int i = 0; i < 4; ++i) {
            const float kx = q4x + 12.0f * sc + static_cast<float>(i) * (kpi_w + 6.0f * sc);
            b.drawCard(kx, kpi_y, kpi_w, kpi_h, 9.0f, 1.0f, 0.025f,
                       0.075f, 0.115f, 0.20f, 0.95f, 0.048f, 0.075f, 0.14f, 0.95f,
                       kpis[i].r, kpis[i].g, kpis[i].b, 0.45f);
            b.drawText(1, kx + 9.0f * sc, kpi_y + 14.0f * sc, 0.65f * sc, 0.58f, 0.64f, 0.72f, 1.0f, kpis[i].lbl);
            b.drawText(0, kx + 9.0f * sc, kpi_y + 33.5f * sc, 0.76f * sc, kpis[i].r, kpis[i].g, kpis[i].b, 1.0f, kpis[i].val);
        }

        // Stacked Stage Latency Breakdown Bar
        const float stg_y = kpi_y + kpi_h + 6.0f * sc;
        const float stg_h = 44.0f * sc;
        const float stg_w = qw - 24.0f * sc;
        b.drawCard(q4x + 12.0f * sc, stg_y, stg_w, stg_h, 9.0f, 1.0f, 0.0f,
                   0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, 0.58f, 0.64f, 0.72f, 0.20f);
        const double s_pre = snap.stages.preproc_neon_ms;
        const double s_inf = snap.stages.infer_pl_ms;
        const double s_dec = snap.stages.decode_nms_ms;
        const double s_mot = snap.stages.mot_ms;
        const double s_tot = std::max(0.01, s_pre + s_inf + s_dec + s_mot);
        std::snprintf(line, sizeof(line), "PRE %4.2f | PL %4.2f | DEC %4.2f | MOT %4.2f (TOT %4.2fms)",
                      s_pre, s_inf, s_dec, s_mot, s_tot);
        b.drawText(2, q4x + 20.0f * sc, stg_y + 15.0f * sc, 0.74f * sc, 0.85f, 0.90f, 0.96f, 1.0f, line);

        const float sb_x = q4x + 20.0f * sc;
        const float sb_y = stg_y + 23.0f * sc;
        const float sb_w = stg_w - 16.0f * sc;
        b.drawCard(sb_x, sb_y, sb_w, 11.0f * sc, 5.0f, 0.0f, 0.0f,
                   0.12f, 0.16f, 0.25f, 1.0f, 0.12f, 0.16f, 0.25f, 1.0f, 0, 0, 0, 0);
        const float w_pre = sb_w * static_cast<float>(s_pre / s_tot);
        const float w_inf = sb_w * static_cast<float>(s_inf / s_tot);
        const float w_dec = sb_w * static_cast<float>(s_dec / s_tot);
        const float w_mot = std::max(0.0f, sb_w - w_pre - w_inf - w_dec);
        float cur_sx = sb_x;
        auto drawStageSeg = [&](float seg_w, float r, float g, float bl) {
            if (seg_w >= 2.0f) {
                b.drawCard(cur_sx, sb_y, seg_w, 11.0f * sc, 3.0f, 0.0f, 0.0f, r, g, bl, 1.0f, r * 0.7f, g * 0.7f, bl * 0.7f, 1.0f, 0, 0, 0, 0);
            }
            cur_sx += seg_w;
        };
        drawStageSeg(w_pre, 0.22f, 0.74f, 0.97f);
        drawStageSeg(w_inf, 0.20f, 0.85f, 0.60f);
        drawStageSeg(w_dec, 0.98f, 0.75f, 0.14f);
        drawStageSeg(w_mot, 0.65f, 0.55f, 0.98f);

        // Cortex-A53 Per-Core CPU Bars + INA260 / AMS Sensors
        const float cpu_y = stg_y + stg_h + 6.0f * sc;
        const float cpu_w = (qw - 24.0f * sc) * 0.62f;
        const float pwr_x = q4x + 12.0f * sc + cpu_w + 6.0f * sc;
        const float pwr_w = q4x + qw - pwr_x - 12.0f * sc;
        b.drawCard(q4x + 12.0f * sc, cpu_y, cpu_w, 38.0f * sc, 9.0f, 1.0f, 0.0f,
                   0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, 0.58f, 0.64f, 0.72f, 0.20f);
        for (int c = 0; c < 4; ++c) {
            const float cw = (cpu_w - 16.0f * sc) / 4.0f;
            const float cx = q4x + 20.0f * sc + static_cast<float>(c) * cw;
            const float bw = cw - 8.0f * sc;
            const float pct = snap.sys.core_cpu_pct[static_cast<std::size_t>(c)];
            std::snprintf(line, sizeof(line), "C%d %2.0f%%", c, pct);
            b.drawText(2, cx, cpu_y + 15.0f * sc, 0.76f * sc, 0.88f, 0.93f, 0.98f, 1.0f, line);
            b.drawCard(cx, cpu_y + 22.0f * sc, bw, 7.0f * sc, 3.5f, 0.0f, 0.0f,
                       0.14f, 0.18f, 0.28f, 1.0f, 0.14f, 0.18f, 0.28f, 1.0f, 0, 0, 0, 0);
            b.drawCard(cx, cpu_y + 22.0f * sc, bw * std::clamp(pct / 100.0f, 0.03f, 1.0f), 7.0f * sc, 3.5f, 0.0f, 0.0f,
                       0.22f, 0.74f, 0.97f, 1.0f, 0.39f, 0.40f, 0.95f, 1.0f, 0, 0, 0, 0);
        }

        b.drawCard(pwr_x, cpu_y, pwr_w, 38.0f * sc, 9.0f, 1.0f, 0.0f,
                   0.024f, 0.039f, 0.078f, 0.95f, 0.018f, 0.028f, 0.058f, 0.95f, 0.20f, 0.85f, 0.60f, 0.28f);
        std::snprintf(line, sizeof(line), "%4.1f mJ/frm | %4.2fW",
                      snap.sys.mj_per_frame, snap.sys.has_power ? snap.sys.som_power_w : 0.0f);
        b.drawText(2, pwr_x + 8.0f * sc, cpu_y + 15.0f * sc, 0.74f * sc, 0.98f, 0.75f, 0.14f, 1.0f, line);
        std::snprintf(line, sizeof(line), "PS %4.1fC  | PL %4.1fC",
                      snap.sys.has_ps_temp ? snap.sys.ps_temp_c : 0.0f,
                      snap.sys.has_pl_temp ? snap.sys.pl_temp_c : 0.0f);
        b.drawText(2, pwr_x + 8.0f * sc, cpu_y + 31.0f * sc, 0.74f * sc, 0.22f, 0.74f, 0.97f, 1.0f, line);

        // Latency Histogram Box
        const float hx = q4x + 12.0f * sc;
        const float hy = cpu_y + 44.0f * sc;
        const float hw = qw - 24.0f * sc;
        const float hh = q4y + qh - hy - 10.0f * sc;
        b.drawCard(hx, hy, hw, hh, 10.0f, 1.0f, 0.0f, 0.024f, 0.039f, 0.078f, 0.95f,
                   0.018f, 0.028f, 0.058f, 0.95f, 0.58f, 0.64f, 0.72f, 0.20f);
        std::snprintf(line, sizeof(line), "E2E LATENCY HISTOGRAM (0-%.0fms)   p50:%4.2f  p95:%4.2f  p99:%4.2f",
                      snap.histogram_max_ms, snap.e2e_p50_ms, snap.e2e_p95_ms, snap.e2e_p99_ms);
        b.drawText(2, hx + 10.0f * sc, hy + 17.0f * sc, 0.78f * sc, 0.88f, 0.93f, 0.98f, 1.0f, line);

        if (!snap.latency_histogram.empty()) {
            const std::uint32_t max_bin = std::max<std::uint32_t>(
                1U, *std::max_element(snap.latency_histogram.begin(), snap.latency_histogram.end()));
            const float bar_w = (hw - 20.0f * sc) / static_cast<float>(snap.latency_histogram.size());
            const float plot_h = std::max(8.0f, hh - 30.0f * sc);
            for (std::size_t i = 0; i < snap.latency_histogram.size(); ++i) {
                const float frac = static_cast<float>(snap.latency_histogram[i]) / static_cast<float>(max_bin);
                const float bh = std::max(2.0f, frac * plot_h);
                const float bin_ms = (static_cast<float>(i) / static_cast<float>(snap.latency_histogram.size())) *
                                     static_cast<float>(snap.histogram_max_ms);
                float br = 0.22f, bg = 0.74f, bb = 0.97f;
                if (bin_ms > snap.e2e_p95_ms) { br = 0.96f; bg = 0.25f; bb = 0.37f; }
                else if (bin_ms > snap.e2e_p50_ms) { br = 0.98f; bg = 0.75f; bb = 0.14f; }
                b.drawCard(hx + 10.0f * sc + static_cast<float>(i) * bar_w + 1.5f,
                           hy + hh - 6.0f * sc - bh, std::max(3.0f, bar_w - 3.0f), bh,
                           3.0f, 0.0f, 0.0f, br, bg, bb, 0.95f, br * 0.45f, bg * 0.45f, bb * 0.45f, 0.80f, 0, 0, 0, 0);
            }
        }

        // Pass 1: Flush SDF Rounded Glass Cards & Bars
        if (!b.cards.empty()) {
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glUseProgram(impl_->card_prog);
            glBindBuffer(GL_ARRAY_BUFFER, impl_->card_vbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0,
                            static_cast<GLsizeiptr>(b.cards.size() * sizeof(CardVert)), b.cards.data());
            for (GLuint a = 0; a < 6; ++a) glEnableVertexAttribArray(a);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(CardVert), reinterpret_cast<const void*>(offsetof(CardVert, x)));
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(CardVert), reinterpret_cast<const void*>(offsetof(CardVert, lx)));
            glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(CardVert), reinterpret_cast<const void*>(offsetof(CardVert, radius)));
            glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(CardVert), reinterpret_cast<const void*>(offsetof(CardVert, r0)));
            glVertexAttribPointer(4, 4, GL_FLOAT, GL_FALSE, sizeof(CardVert), reinterpret_cast<const void*>(offsetof(CardVert, r1)));
            glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(CardVert), reinterpret_cast<const void*>(offsetof(CardVert, br)));
            glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(b.cards.size()));
            for (GLuint a = 2; a < 6; ++a) glDisableVertexAttribArray(a);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
        }

        // Pass 2: Draw Q1 Live Video Texture
        if (impl_->vid_tex_w > 0) {
            const float x0 = b.toNx(vid_x), x1 = b.toNx(vid_x + vid_w);
            const float y0 = b.toNy(vid_y), y1 = b.toNy(vid_y + vid_h);
            const VideoVert vq[6] = {
                {x0, y0, 0.0f, 0.0f}, {x0, y1, 0.0f, 1.0f}, {x1, y1, 1.0f, 1.0f},
                {x0, y0, 0.0f, 0.0f}, {x1, y1, 1.0f, 1.0f}, {x1, y0, 1.0f, 0.0f}
            };
            glDisable(GL_BLEND);
            glUseProgram(impl_->vid_prog);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, impl_->vid_tex);
            if (impl_->vid_u_tex >= 0) glUniform1i(impl_->vid_u_tex, 0);
            glBindBuffer(GL_ARRAY_BUFFER, impl_->vid_vbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(vq), vq);
            glEnableVertexAttribArray(0);
            glEnableVertexAttribArray(1);
            glDisableVertexAttribArray(2);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(VideoVert), nullptr);
            glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(VideoVert),
                                  reinterpret_cast<const void*>(2 * sizeof(float)));
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
        }

        // Pass 3: Add Q1 Video Overlays (Virtual Counting Line + 16-pt Trails + Corner-Bracket Boxes + #id Labels)
        {
            const float line_y_norm = has_infer_ ? latest_infer_.counting_line_y : cfg_.mot.counting_line_y;
            const float cy_px = vid_y + std::clamp(line_y_norm, 0.05f, 0.95f) * vid_h;
            for (float dx = 0.0f; dx < vid_w - 8.0f; dx += 16.0f * sc) {
                const float seg = std::min(10.0f * sc, vid_w - dx);
                b.drawLine(vid_x + dx, cy_px, vid_x + dx + seg, cy_px, 2.0f, 0.98f, 0.75f, 0.14f, 0.85f);
            }
            std::snprintf(line, sizeof(line), "LINE COUNT: %u", static_cast<unsigned int>(tot_xing));
            b.drawAreaFillQuad(vid_x + 6.0f * sc, cy_px - 15.0f * sc, vid_x + 118.0f * sc, cy_px - 15.0f * sc, cy_px - 2.0f * sc,
                               0.02f, 0.04f, 0.08f, 0.85f);
            b.drawText(2, vid_x + 10.0f * sc, cy_px - 4.0f * sc, 0.75f * sc, 0.98f, 0.75f, 0.14f, 1.0f, line);

            if (has_infer_) {
                const std::size_t show_n = std::min<std::size_t>(
                    static_cast<std::size_t>(latest_infer_.detection_count), 12U);
                for (std::size_t i = 0; i < show_n; ++i) {
                    const auto& t = latest_infer_.detections[i];
                    float r = 0.22f, g = 0.74f, bl = 0.97f;
                    classRgb(t.class_id, t.label.data(), r, g, bl);

                    const std::size_t tlen = std::min<std::size_t>(
                        static_cast<std::size_t>(t.trail_len), t.trail.size());
                    for (std::size_t k = 0; k + 1U < tlen; ++k) {
                        const float tx0 = vid_x + std::clamp(t.trail[k][0], 0.0f, 1.0f) * vid_w;
                        const float ty0 = vid_y + std::clamp(t.trail[k][1], 0.0f, 1.0f) * vid_h;
                        const float tx1 = vid_x + std::clamp(t.trail[k + 1U][0], 0.0f, 1.0f) * vid_w;
                        const float ty1 = vid_y + std::clamp(t.trail[k + 1U][1], 0.0f, 1.0f) * vid_h;
                        b.drawLine(tx0, ty0, tx1, ty1, 2.2f, r, g, bl, 0.80f);
                    }

                    const float bx = vid_x + std::clamp(t.x_min, 0.0f, 1.0f) * vid_w;
                    const float by = vid_y + std::clamp(t.y_min, 0.0f, 1.0f) * vid_h;
                    const float bw = std::max(6.0f, (std::clamp(t.x_max, 0.0f, 1.0f) - std::clamp(t.x_min, 0.0f, 1.0f)) * vid_w);
                    const float bh = std::max(6.0f, (std::clamp(t.y_max, 0.0f, 1.0f) - std::clamp(t.y_min, 0.0f, 1.0f)) * vid_h);
                    b.drawAreaFillQuad(bx, by, bx + bw, by, by + bh, r, g, bl, 0.10f);
                    b.drawCornerBrackets(bx, by, bw, bh, 13.0f * sc, 2.5f, r, g, bl, 0.98f);
                    std::snprintf(line, sizeof(line), "#%u %s %2.0f%%",
                                  static_cast<unsigned int>(t.track_id), t.label.data(),
                                  static_cast<double>(t.confidence * 100.0f));
                    const float lbl_y = std::max(vid_y + 14.0f * sc, by - 4.0f * sc);
                    b.drawAreaFillQuad(bx, lbl_y - 13.0f * sc, bx + 110.0f * sc, lbl_y - 13.0f * sc, lbl_y + 2.0f * sc,
                                       0.02f, 0.04f, 0.08f, 0.86f);
                    b.drawText(2, bx + 4.0f * sc, lbl_y - 2.0f * sc, 0.78f * sc, r, g, bl, 1.0f, line);
                }
            }
        }

        // Pass 4: Flush Single Batched TrueType Text + Sparkline + MOT Overlay Draw Call
        if (!b.hud.empty()) {
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glUseProgram(impl_->hud_prog);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, impl_->font_tex);
            if (impl_->hud_u_tex >= 0) glUniform1i(impl_->hud_u_tex, 0);

            glBindBuffer(GL_ARRAY_BUFFER, impl_->hud_vbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0,
                            static_cast<GLsizeiptr>(b.hud.size() * sizeof(HudVert)), b.hud.data());
            glEnableVertexAttribArray(0);
            glEnableVertexAttribArray(1);
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(HudVert), nullptr);
            glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(HudVert),
                                  reinterpret_cast<const void*>(2 * sizeof(float)));
            glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(HudVert),
                                  reinterpret_cast<const void*>(4 * sizeof(float)));
            glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(b.hud.size()));
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glDisable(GL_BLEND);
        }

        const std::uint64_t fidx = frames_rendered_.load(std::memory_order_relaxed);
        const bool need_shot = (!screenshot_path_.empty() && !screenshot_saved &&
                                (now_tp - start_tp) >= std::chrono::milliseconds(5500));
        const bool need_mali_mjpeg = (use_offscreen || impl_->http_server.hasMaliClients()) && ((fidx % 2U) == 0U);

        if (need_shot || need_mali_mjpeg) {
            glFinish();
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, impl_->readback_rgba.data());
            cv::Mat rgba_view(H, W, CV_8UC4, impl_->readback_rgba.data());
            cv::Mat flipped;
            cv::flip(rgba_view, flipped, 0);
            cv::cvtColor(flipped, impl_->readback_bgr, cv::COLOR_RGBA2BGR);

            if (need_shot) {
                if (cv::imwrite(screenshot_path_, impl_->readback_bgr)) {
                    screenshot_saved = true;
                    std::cout << "[MaliDashboardRenderer] Saved GPU verification screenshot: "
                              << screenshot_path_ << "\n";
                }
            }
            if (need_mali_mjpeg) {
                const std::vector<int> jpg_params{cv::IMWRITE_JPEG_QUALITY, cfg_.ui.mjpeg_quality};
                cv::imencode(".jpg", impl_->readback_bgr, impl_->mali_jpeg_buf, jpg_params);
                impl_->http_server.publishMaliJpeg(impl_->mali_jpeg_buf);
            }
        }

        if (!use_offscreen) {
            if (!presentDrm()) {
                std::cerr << "[MaliDashboardRenderer] DRM present error; exiting render loop.\n";
                break;
            }
        }

        frames_rendered_.fetch_add(1U, std::memory_order_relaxed);
        next_tick += frame_period;
        const auto after = std::chrono::steady_clock::now();
        if (next_tick < after) next_tick = after + frame_period;
        std::this_thread::sleep_until(next_tick);
    }
}

} // namespace kv260::ui
