#include "gfx.h"
#include <math.h>
#include <string.h>

uint32_t *gfx_cv;
Rect gfx_dirty[MAX_DIRTY];
int gfx_ndirty;

static int clip0 = 0, clip1 = GH;
void gfx_clip(int y0, int y1) { clip0 = y0 < 0 ? 0 : y0; clip1 = y1 > GH ? GH : y1; }
void gfx_init(uint32_t *canvas) { gfx_cv = canvas; gfx_ndirty = 0; }

void gfx_mark(int x, int y, int w, int h) {
    Rect r = {x, y, x + w, y + h};
    if (r.x0 < 0) r.x0 = 0;
    if (r.y0 < 0) r.y0 = 0;
    if (r.x1 > GW) r.x1 = GW;
    if (r.y1 > GH) r.y1 = GH;
    if (r.x0 >= r.x1 || r.y0 >= r.y1) return;
    r.x0 &= ~1;
    r.x1 = (r.x1 + 1) & ~1;  // YUYV pairs
    for (int i = 0; i < gfx_ndirty; i++) {  // merge with an overlapping rect
        Rect *d = &gfx_dirty[i];
        if (r.x0 <= d->x1 && d->x0 <= r.x1 && r.y0 <= d->y1 && d->y0 <= r.y1) {
            if (r.x0 < d->x0) d->x0 = r.x0;
            if (r.y0 < d->y0) d->y0 = r.y0;
            if (r.x1 > d->x1) d->x1 = r.x1;
            if (r.y1 > d->y1) d->y1 = r.y1;
            return;
        }
    }
    if (gfx_ndirty == MAX_DIRTY) { gfx_mark_all(); return; }
    gfx_dirty[gfx_ndirty++] = r;
}

void gfx_mark_all(void) {
    gfx_ndirty = 1;
    gfx_dirty[0] = (Rect){0, 0, GW, GH};
}

uint32_t mix(uint32_t a, uint32_t b, int t) {
    uint32_t rb = ((a & 0xff00ff) * (256 - t) + (b & 0xff00ff) * t) >> 8;
    uint32_t g = ((a & 0x00ff00) * (256 - t) + (b & 0x00ff00) * t) >> 8;
    return (rb & 0xff00ff) | (g & 0x00ff00);
}

static inline void blend(int x, int y, uint32_t c, int a) {
    if ((unsigned)x >= GW || y < clip0 || y >= clip1 || a <= 0) return;
    uint32_t *p = &gfx_cv[y * GW + x];
    *p = a >= 255 ? c : mix(*p, c, a + (a >> 7));
}

void fill_rect(int x, int y, int w, int h, uint32_t c) {
    if (x < 0) { w += x; x = 0; }
    if (y < 0) { h += y; y = 0; }
    if (x + w > GW) w = GW - x;
    if (y < clip0) { h -= clip0 - y; y = clip0; }
    if (y + h > clip1) h = clip1 - y;
    if (w <= 0 || h <= 0) return;
    for (int j = 0; j < h; j++) {
        uint32_t *p = &gfx_cv[(y + j) * GW + x];
        for (int i = 0; i < w; i++) p[i] = c;
    }
    gfx_mark(x, y, w, h);
}

// signed distance from pixel center to a rounded box
static inline float sd_rbox(float px, float py, float cx, float cy, float hw, float hh, float r) {
    float qx = fabsf(px - cx) - (hw - r), qy = fabsf(py - cy) - (hh - r);
    float out;
    if (qx > 0 && qy > 0) out = sqrtf(qx * qx + qy * qy);
    else out = (qx > qy ? qx : qy) > 0 ? (qx > qy ? qx : qy) : 0;
    float in = qx > qy ? qx : qy;
    if (in > 0) in = 0;
    return out + in - r;
}

static inline float clamp01(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

enum { SH_FILL, SH_STROKE, SH_SHADOW };

static void shape(int mode, float x, float y, float w, float h, float r, float p, uint32_t c0, uint32_t c1,
                  int a0, int a1) {
    float pad = mode == SH_SHADOW ? p + 1 : 1;
    int bx0 = (int)floorf(x - pad), by0 = (int)floorf(y - pad);
    int bx1 = (int)ceilf(x + w + pad), by1 = (int)ceilf(y + h + pad);
    if (bx0 < 0) bx0 = 0;
    if (by0 < 0) by0 = 0;
    if (bx1 > GW) bx1 = GW;
    if (by0 < clip0) by0 = clip0;
    if (by1 > clip1) by1 = clip1;
    float cx = x + w * 0.5f, cy = y + h * 0.5f, hw = w * 0.5f, hh = h * 0.5f;
    if (r > hw) r = hw;
    if (r > hh) r = hh;
    for (int j = by0; j < by1; j++) {
        float t = h > 0 ? clamp01((j + 0.5f - y) / h) : 0;
        uint32_t c = mix(c0, c1, (int)(t * 255));
        float ra = a0 + (a1 - a0) * t;
        float py = j + 0.5f;
        float qy = fabsf(py - cy) - (hh - r);
        for (int i = bx0; i < bx1; i++) {
            float px = i + 0.5f, cov;
            // fast path: deep inside the straight part of a filled box
            if (mode == SH_FILL && qy < -1 && fabsf(px - cx) < hw - 1) { cov = 1; }
            else {
                float d = sd_rbox(px, py, cx, cy, hw, hh, r);
                if (mode == SH_FILL) cov = clamp01(0.5f - d);
                else if (mode == SH_STROKE) cov = clamp01(0.5f - d) - clamp01(0.5f - (d + p));
                else { float s = clamp01(0.5f - d / p); cov = s * s * (3 - 2 * s); }
            }
            if (cov > 0) blend(i, j, c, (int)(cov * ra));
        }
    }
    gfx_mark(bx0, by0, bx1 - bx0, by1 - by0);
}

void rrect(float x, float y, float w, float h, float r, uint32_t c0, uint32_t c1, int a0, int a1) {
    shape(SH_FILL, x, y, w, h, r, 0, c0, c1, a0, a1);
}
void rrect_stroke(float x, float y, float w, float h, float r, float th, uint32_t c, int a) {
    shape(SH_STROKE, x, y, w, h, r, th, c, c, a, a);
}
void rshadow(float x, float y, float w, float h, float r, float blur, uint32_t c, int a) {
    shape(SH_SHADOW, x, y, w, h, r, blur, c, c, a, a);
}
void circle(float cx, float cy, float r, uint32_t c0, uint32_t c1, int a) {
    shape(SH_FILL, cx - r, cy - r, 2 * r, 2 * r, r, 0, c0, c1, a, a);
}

static const Glyph *glyph(const Font *f, unsigned char ch) {
    if (ch < 32 || ch > 126) ch = '?';
    return &f->g[ch - 32];
}

int text_w(const Font *f, const char *s) {
    int w16 = 0;
    for (; *s; s++) w16 += glyph(f, *s)->adv16;
    return (w16 + 8) >> 4;
}

int draw_textn(const Font *f, int x, int base, uint32_t c, int a, const char *s, int n) {
    int x16 = x << 4, minx = GW, maxx = 0;
    for (int k = 0; k < n && s[k]; k++) {
        const Glyph *g = glyph(f, s[k]);
        int gx = ((x16 + 8) >> 4) + g->xoff, gy = base + g->yoff;
        const uint8_t *px = f->px + g->off;
        for (int j = 0; j < g->h; j++)
            for (int i = 0; i < g->w; i++) {
                int v = px[j * g->w + i];
                if (v) blend(gx + i, gy + j, c, v * a / 255);
            }
        if (gx < minx) minx = gx;
        if (gx + g->w > maxx) maxx = gx + g->w;
        x16 += g->adv16;
    }
    if (maxx > minx) gfx_mark(minx, base - f->ascent - 2, maxx - minx + 1, f->ascent + f->descent + 4);
    return (x16 >> 4) - x;
}

int draw_text(const Font *f, int x, int base, uint32_t c, int a, const char *s) {
    return draw_textn(f, x, base, c, a, s, 1 << 30);
}

void draw_text_c(const Font *f, int cx, int base, uint32_t c, const char *s) {
    draw_text(f, cx - text_w(f, s) / 2, base, c, 255, s);
}
