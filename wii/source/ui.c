#include "ui.h"
#include "gfx.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const ui_story_prompts[NPROMPTS] = {
    "Once upon a time", "", "The little robot", "Lily wanted a puppy",
    "One day, a dragon", "Tom and his mom went to the park", "The magic box", "Ben found a shiny rock",
};
const char *const ui_chat_prompts[NPROMPTS] = {
    "Hi Llami! Who are you?", "Tell me a fun fact", "How do computers work?", "Write a short poem about the sea",
    "Give me tips to sleep better", "What should I cook for dinner?", "Explain gravity simply", "How can I learn to code?",
};
const char *const *ui_prompts = ui_story_prompts;
static int g_chat_mode, g_has_chat;
static const uint32_t tile_c0[NPROMPTS + 1] = {0x5DB4F5, 0x45D0BC, 0xA697F5, 0xFFBA66, 0x79D166, 0xFF97BE, 0xF7D452, 0x9AADC2, 0x6FD4F8};
static const uint32_t tile_c1[NPROMPTS + 1] = {0x1F5FC6, 0x12897A, 0x5B46C8, 0xE46B1C, 0x2B8A2E, 0xD3437A, 0xD49512, 0x4C6178, 0x1E8FCB};

#define ACCENT 0x34BEED
#define ACCENT_D 0x1E9FD6
#define INK 0x3A3F45
#define GRAYTXT 0x7A7F86

enum { SCR_LOADING, SCR_HOME, SCR_STORY, SCR_INPUT, SCR_CHAT };
static int scr;

// ------------------------------------------------------------------ background + bottom bar
static float edge_y[GW], edge_k[GW];  // bar top edge and 1/len for perpendicular distance

static float smooth(float a, float b, float x) {
    float t = (x - a) / (b - a);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    return t * t * (3 - 2 * t);
}

static void set_edge(int wavy, float base) {
    for (int x = 0; x < GW; x++) {
        float fx = x + 0.5f;
        float bump = wavy ? smooth(158, 100, fx) + smooth(482, 540, fx) : 0;
        edge_y[x] = base - 34 * bump;
    }
    for (int x = 0; x < GW; x++) {
        float k = (edge_y[x < GW - 1 ? x + 1 : x] - edge_y[x > 0 ? x - 1 : x]) * 0.5f;
        edge_k[x] = 1.0f / sqrtf(1 + k * k);
    }
}

static uint32_t stripe(int y) { return (y & 3) == 0 ? 0xECEDEF : 0xF7F8F9; }

static void paint_bg(int x0, int y0, int x1, int y1) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > GW) x1 = GW;
    if (y1 > GH) y1 = GH;
    for (int y = y0; y < y1; y++) {
        uint32_t s = stripe(y);
        uint32_t bar = mix(0xF4F5F6, 0xD3D5D8, (int)(smooth(350, GH, y) * 255));
        uint32_t *row = gfx_cv + y * GW;
        for (int x = x0; x < x1; x++) {
            if (scr == SCR_LOADING) { row[x] = s; continue; }
            float d = (y + 0.5f - edge_y[x]) * edge_k[x];  // + below edge
            uint32_t c;
            if (d < -12) c = s;
            else if (d < -2.5f) c = mix(s, 0xA9ADB3, (int)((1 - (-2.5f - d) / 9.5f) * 70));  // soft shadow
            else {
                float cov = d + 0.5f;
                cov = cov < 0 ? 0 : cov > 1 ? 1 : cov;
                c = mix(s, bar, (int)(cov * 255));
                float hl = (d > -2.5f && d < -0.5f) ? 1 : 0;  // white highlight above stroke
                if (hl) c = mix(c, 0xFFFFFF, 200);
                // blue stroke band, roughly d in [-0.5, 2.5]
                float sc = (d + 1.0f < 0 ? 0 : d + 1.0f > 1 ? 1 : d + 1.0f) - (d - 2.0f < 0 ? 0 : d - 2.0f > 1 ? 1 : d - 2.0f);
                if (sc > 0) c = mix(c, ACCENT, (int)(sc * 255));
            }
            row[x] = c;
        }
    }
    gfx_mark(x0, y0, x1 - x0, y1 - y0);
}

// ------------------------------------------------------------------ widgets
static int wrap(const Font *f, const char *s, int maxw, char out[][64], int maxlines) {
    int n = 0;
    char line[64] = "";
    while (*s && n < maxlines) {
        const char *e = s;
        while (*e && *e != ' ') e++;
        char cand[64];
        snprintf(cand, sizeof cand, "%s%s%.*s", line, line[0] ? " " : "", (int)(e - s), s);
        if (line[0] && text_w(f, cand) > maxw) {
            strcpy(out[n++], line);
            snprintf(line, sizeof line, "%.*s", (int)(e - s), s);
        } else strcpy(line, cand);
        s = *e ? e + 1 : e;
    }
    if (line[0] && n < maxlines) strcpy(out[n++], line);
    return n;
}

static void text_shadowed(const Font *f, int x, int base, const char *s) {
    draw_text(f, x + 1, base + 1, 0x000000, 70, s);
    draw_text(f, x, base, 0xFFFFFF, 255, s);
}

static void gloss(float x, float y, float w, float h, float r) {
    rrect(x, y, w, h * 0.48f, r, 0xFFFFFF, 0xFFFFFF, 95, 18);
}

// pill / round button with a lettered badge
static void pill(float x, float y, float w, float h, const char *badge, const char *label, int primary, int hot) {
    rshadow(x, y + 2, w, h, h / 2, 5, 0x000000, 60);
    if (primary) rrect(x, y, w, h, h / 2, 0x6FD4F8, ACCENT_D, 255, 255);
    else rrect(x, y, w, h, h / 2, 0xFFFFFF, 0xE6E8EB, 255, 255);
    gloss(x + 2, y + 2, w - 4, h - 4, h / 2 - 2);
    rrect_stroke(x, y, w, h, h / 2, hot ? 3 : 1.5f, hot ? ACCENT : (primary ? 0x1784B5 : 0xB3B8BE), 255);
    float bc = y + h / 2;
    circle(x + h / 2 + 2, bc, h / 2 - 7, primary ? 0xFFFFFF : 0x8D939A, primary ? 0xE9F7FD : 0x6E747B, 255);
    draw_text_c(&font_btn, (int)(x + h / 2 + 2), (int)(bc + 6), primary ? ACCENT_D : 0xFFFFFF, badge);
    int lw = text_w(&font_btn, label);
    int lx = (int)(x + h + (w - h - 10 - lw) / 2);
    draw_text(&font_btn, lx, (int)(bc + 6), primary ? 0xFFFFFF : INK, 255, label);
}

// ------------------------------------------------------------------ cursor
static uint32_t cursor_px[CURSOR_SIZE * CURSOR_SIZE];

const uint32_t *ui_cursor(void) {
    static int made = 0;
    if (made) return cursor_px;
    made = 1;
    float c = CURSOR_SIZE / 2.0f;
    for (int j = 0; j < CURSOR_SIZE; j++)
        for (int i = 0; i < CURSOR_SIZE; i++) {
            float dx = i + 0.5f - c, dy = j + 0.5f - c, d = sqrtf(dx * dx + dy * dy);
            float sd = sqrtf((dx - 1.5f) * (dx - 1.5f) + (dy - 2.5f) * (dy - 2.5f));
            float a_sh = sd < 16 ? (1 - sd / 16) * 0.35f : 0;  // drop shadow
            float a_ring = fminf(fmaxf(13.5f - d, 0), 1);    // outer edge (r=13)
            float in_ring = fminf(fmaxf(9.5f - d, 0), 1);     // inner fill (r=9)
            float a_dot = fminf(fmaxf(3.5f - d, 0), 1);
            uint32_t col = mix(ACCENT_D, 0xFFFFFF, (int)(in_ring * 255));
            col = mix(col, ACCENT, (int)(a_dot * 255));
            float a = a_ring + (1 - a_ring) * a_sh;
            float inner_a = in_ring * 0.80f + a_dot * 0.2f;  // translucent white center
            float alpha = a_ring > 0 ? (in_ring > 0 ? a_ring * (inner_a + (1 - in_ring)) : a_ring) : a;
            if (a_ring <= 0) col = 0x000000;
            int ai = (int)(fminf(alpha, 1) * 255);
            cursor_px[j * CURSOR_SIZE + i] = ((uint32_t)ai << 24) | col;
        }
    return cursor_px;
}

// ------------------------------------------------------------------ loading
void ui_init(uint32_t *canvas) {
    gfx_init(canvas);
    ui_cursor();
}

void ui_loading(const char *title, const char *sub, float frac) {
    static int drawn = 0;
    const float cx = 140, cy = 170, cw = 360, ch = 150;
    if (scr != SCR_LOADING || !drawn) {
        scr = SCR_LOADING;
        drawn = 1;
        paint_bg(0, 0, GW, GH);
        draw_text_c(&font_title, GW / 2, 120, 0x9AA0A7, "WiiLlama");
        rshadow(cx, cy + 3, cw, ch, 22, 12, 0x000000, 70);
        rrect(cx, cy, cw, ch, 22, 0xFFFFFF, 0xF1F2F4, 255, 255);
        rrect_stroke(cx, cy, cw, ch, 22, 1.5f, 0xC9CDD2, 255);
    }
    rrect(cx + 10, cy + 10, cw - 20, 60, 12, 0xFFFFFF, 0xF6F7F8, 255, 255);  // repaint text zone
    draw_text_c(&font_big, GW / 2, (int)cy + 48, INK, title);
    if (sub) draw_text_c(&font_small, GW / 2, (int)cy + 70, GRAYTXT, sub);
    float tx = cx + 36, ty = cy + 96, tw = cw - 72, th = 20;
    rrect(tx, ty, tw, th, th / 2, 0xD4D7DB, 0xE9EBEE, 255, 255);
    rrect_stroke(tx, ty, tw, th, th / 2, 1, 0xBFC4CA, 255);
    if (frac > 0) {
        float fw = th + (tw - th) * (frac > 1 ? 1 : frac);
        rrect(tx, ty, fw, th, th / 2, 0x7CDBFA, ACCENT_D, 255, 255);
        gloss(tx + 1, ty + 1, fw - 2, th - 2, th / 2 - 1);
    }
}

// ------------------------------------------------------------------ home (channel grid)
#define TW 136
#define TH 86
#define TGAP 16
#define TX0 24
#define TY0 22
static void tile_rect(int i, int *x, int *y) {
    *x = TX0 + (i % 4) * (TW + TGAP);
    *y = TY0 + (i / 4) * (TH + TGAP);
}

static void draw_tile(int i, int selected) {
    int x, y;
    tile_rect(i, &x, &y);
    paint_bg(x - 8, y - 8, x + TW + 8, y + TH + 8);
    if (selected) rshadow(x - 2, y - 2, TW + 4, TH + 4, 18, 7, ACCENT, 150);
    else rshadow(x, y + 2, TW, TH, 16, 5, 0x000000, 55);
    // frame
    rrect(x, y, TW, TH, 16, 0xFFFFFF, 0xEDEEF0, 255, 255);
    rrect_stroke(x, y, TW, TH, 16, 1, 0xB9BEC4, 255);
    float ix = x + 4, iy = y + 4, iw = TW - 8, ih = TH - 8;
    if (i < NPROMPTS) {
        rrect(ix, iy, iw, ih, 12, tile_c0[i], tile_c1[i], 255, 255);
        // decorative bubbles
        unsigned s = i * 2654435761u + 7;
        for (int b = 0; b < 3; b++) {
            s = s * 1103515245u + 12345;
            float bx = ix + 14 + (s >> 8) % (int)(iw - 28);
            s = s * 1103515245u + 12345;
            float by = iy + 12 + (s >> 8) % (int)(ih - 24);
            float br = 7 + (s >> 20) % 14;
            circle(bx, by, br, 0xFFFFFF, 0xFFFFFF, 34);
        }
        gloss(ix, iy, iw, ih, 12);
        char lines[3][64];
        const char *label = ui_prompts[i][0] ? ui_prompts[i] : "Surprise me!";
        int n = wrap(&font_tile, label, (int)iw - 16, lines, 3);
        int lh = 19, top = (int)(iy + ih / 2 - n * lh / 2.0f + 14);
        for (int k = 0; k < n; k++)
            text_shadowed(&font_tile, (int)(ix + iw / 2 - text_w(&font_tile, lines[k]) / 2.0f), top + k * lh, lines[k]);
    } else if (i == TILE_CONT && g_chat_mode && g_has_chat) {
        rrect(ix, iy, iw, ih, 12, 0xFFFFFF, 0xE4F5FC, 255, 255);
        float bx = ix + iw / 2 - 26, by = iy + 10;  // two little speech bubbles
        rrect(bx, by, 34, 20, 9, 0xFFFFFF, 0xE9EBEE, 255, 255);
        rrect_stroke(bx, by, 34, 20, 9, 1.2f, 0x9AA3AD, 255);
        rrect(bx + 20, by + 13, 34, 20, 9, 0x7CDBFA, ACCENT_D, 255, 255);
        gloss(ix, iy, iw, ih, 12);
        draw_text_c(&font_tile, (int)(ix + iw / 2), (int)(iy + ih - 13), ACCENT_D, "Continue chat");
    } else if (i == TILE_TYPE) {
        // "type your own" tile: light face with a little keyboard drawing
        rrect(ix, iy, iw, ih, 12, 0xFFFFFF, 0xE4F5FC, 255, 255);
        float kx = ix + iw / 2 - 34, ky = iy + 12;
        rrect(kx, ky, 68, 30, 6, 0x9AA3AD, 0x6F7882, 255, 255);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < (r == 2 ? 1 : 7); c++) {
                float kw = r == 2 ? 36 : 6.5f, kx2 = r == 2 ? kx + 16 : kx + 4 + c * 8.8f;
                rrect(kx2, ky + 4 + r * 8, kw, 6, 1.5f, 0xFFFFFF, 0xE3E6EA, 255, 255);
            }
        gloss(ix, iy, iw, ih, 12);
        draw_text_c(&font_tile, (int)(ix + iw / 2), (int)(iy + ih - 13), ACCENT_D, g_chat_mode ? "Ask Llami" : "Type a prompt");
    } else {
        rrect(ix, iy, iw, ih, 12, 0xE9EAEC, 0xDADCDF, 255, 255);
        for (int k = 0; k < 4; k++) rrect(ix + 6, iy + 10 + k * 18, iw - 12, 1, 0, 0xFFFFFF, 0xFFFFFF, 110, 110);
    }
    if (selected) rrect_stroke(x - 3, y - 3, TW + 6, TH + 6, 19, 4, ACCENT, 255);
}

#define BUB_R 40
#define BUB_Y 430
static const float bub_x[2] = {66, GW - 66};

static void draw_bubble(UI *u, int which, int hot) {
    float bx = bub_x[which];
    paint_bg((int)bx - BUB_R - 10, BUB_Y - BUB_R - 10, (int)bx + BUB_R + 10, BUB_Y + BUB_R + 12);
    rshadow(bx - BUB_R, BUB_Y - BUB_R + 3, 2 * BUB_R, 2 * BUB_R, BUB_R, 7, 0x000000, 70);
    circle(bx, BUB_Y, BUB_R, 0xFFFFFF, 0xE3E5E8, 255);
    circle(bx, BUB_Y, BUB_R - 6, 0xF0F1F3, 0xFFFFFF, 255);
    rrect(bx - BUB_R + 10, BUB_Y - BUB_R + 6, 2 * BUB_R - 20, BUB_R - 4, BUB_R, 0xFFFFFF, 0xFFFFFF, 160, 0);
    rrect_stroke(bx - BUB_R, BUB_Y - BUB_R, 2 * BUB_R, 2 * BUB_R, BUB_R, hot ? 3.5f : 1.5f, hot ? ACCENT : 0xAEB3BA, 255);
    char big[16];
    if (which == 0) snprintf(big, sizeof big, "%.1f", u->temp);
    else snprintf(big, sizeof big, "%s", u->model_badge);
    draw_text_c(&font_big, (int)bx, BUB_Y + 5, hot ? ACCENT_D : 0x6B7178, big);
    draw_text_c(&font_small, (int)bx, BUB_Y + 23, 0x9AA0A7, which == 0 ? "TEMP" : "MODEL");
}

// seven-segment clock digits made of rounded bars
static void seg_digit(float x, float y, float w, float h, float t, int dgt, uint32_t c) {
    static const uint8_t m[10] = {0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F};
    float hh = h / 2;
    float sx[7][4] = {
        {x + t, y, w - 2 * t, t}, {x + w - t, y + t * 0.6f, t, hh - t * 0.6f}, {x + w - t, y + hh, t, hh - t * 0.6f},
        {x + t, y + h - t, w - 2 * t, t}, {x, y + hh, t, hh - t * 0.6f}, {x, y + t * 0.6f, t, hh - t * 0.6f},
        {x + t, y + hh - t / 2, w - 2 * t, t}};
    for (int s = 0; s < 7; s++)
        if (m[dgt] >> s & 1) rrect(sx[s][0], sx[s][1], sx[s][2], sx[s][3], t / 2, c, mix(c, 0x000000, 30), 255, 255);
}

static void draw_clock(UI *u) {
    paint_bg(200, 398, 440, 476);
    int h12 = u->hour % 12 == 0 ? 12 : u->hour % 12;
    float dw = 17, dh = 32, t = 3.6f, gap = 7, y = 404;
    float total = (h12 >= 10 ? 2 : 1) * (dw + gap) + 10 + 2 * (dw + gap) - gap;
    float x = GW / 2 - total / 2 - 12;
    uint32_t c = 0x8C9096;
    if (h12 >= 10) { seg_digit(x, y, dw, dh, t, 1, c); x += dw + gap; }
    seg_digit(x, y, dw, dh, t, h12 % 10, c);
    x += dw + gap;
    circle(x + 1.5f, y + dh * 0.32f, 2.3f, c, c, 255);
    circle(x + 1.5f, y + dh * 0.72f, 2.3f, c, c, 255);
    x += 10;
    seg_digit(x, y, dw, dh, t, u->min / 10, c);
    x += dw + gap;
    seg_digit(x, y, dw, dh, t, u->min % 10, c);
    x += dw + 6;
    draw_text(&font_small, (int)x, (int)(y + dh), c, 255, u->hour < 12 ? "AM" : "PM");
    static const char *wd[7] = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    char date[32];
    snprintf(date, sizeof date, "%s %d/%d", wd[u->wday % 7], u->mon, u->mday);
    draw_text_c(&font_btn, GW / 2, 464, 0x6E737A, date);
}

void ui_home(UI *u) {
    scr = SCR_HOME;
    g_chat_mode = u->chat_mode;
    g_has_chat = u->has_chat;
    ui_prompts = g_chat_mode ? ui_chat_prompts : ui_story_prompts;
    set_edge(1, 396);
    paint_bg(0, 0, GW, GH);
    for (int i = 0; i < NTILES; i++) draw_tile(i, i == u->sel);
    char hint[160];
    snprintf(hint, sizeof hint, "%s   |   Point or D-Pad + A   |   +/- temp   |   Or just start typing", u->model_desc);
    draw_text_c(&font_small, GW / 2, 336, 0x8E949B, hint);
    draw_bubble(u, 0, u->hover == H_TEMP);
    draw_bubble(u, 1, u->hover == H_MODEL);
    draw_clock(u);
}

void ui_home_set(UI *u, int sel, int hover) {
    if (sel != u->sel) {
        int old = u->sel;
        u->sel = sel;
        draw_tile(old, 0);
        draw_tile(sel, 1);
    }
    if (hover != u->hover) {
        int old = u->hover;
        u->hover = hover;
        if (old == H_TEMP || hover == H_TEMP) draw_bubble(u, 0, hover == H_TEMP);
        if (old == H_MODEL || hover == H_MODEL) draw_bubble(u, 1, hover == H_MODEL);
    }
}

void ui_home_temp(UI *u) { draw_bubble(u, 0, u->hover == H_TEMP); }
void ui_home_clock(UI *u) { draw_clock(u); }

// ------------------------------------------------------------------ story view
#define CX 20
#define CY 14
#define CW 600
#define CH 384
#define BAND 56
#define TXL 46
#define TXR 594
#define TYT (CY + BAND + 8)
#define TYB (CY + CH - 10)
#define LH 23
#define STORY_BAR 414
static int tx, tbase;
static char word[96];
static int wlen;
static int story_prompt;
static char story[6144];
static int slen, scroll_off, scroll_max;

static void story_bar_buttons(UI *u, int generating) {
    paint_bg(24, STORY_BAR + 6, 216, GH);
    paint_bg(424, STORY_BAR + 6, 616, GH);
    pill(34, 430, 170, 38, "B", "Back", 0, u->hover == H_BACK);
    if (generating) pill(436, 430, 170, 38, "B", "Stop", 0, u->hover == H_ACTION);
    else pill(436, 430, 170, 38, "A", "Again", 1, u->hover == H_ACTION);
}

// card with a colored header band; title is shortened with "..." to fit
static void card(uint32_t c0, uint32_t c1, const char *title, const char *info) {
    set_edge(0, STORY_BAR);
    paint_bg(0, 0, GW, GH);
    rshadow(CX, CY + 3, CW, CH, 18, 10, 0x000000, 70);
    rrect(CX, CY, CW, CH, 18, 0xFFFFFF, 0xFFFFFF, 255, 255);
    rrect(CX, CY, CW, BAND + 18, 18, c0, c1, 255, 255);
    fill_rect(CX + 1, CY + BAND, CW - 2, 18, 0xFFFFFF);
    gloss(CX, CY, CW, BAND, 18);
    rrect(CX, CY + BAND - 1, CW, 2, 0, 0x000000, 0x000000, 40, 40);
    rrect_stroke(CX, CY, CW, CH, 18, 1.2f, 0xC4C9CF, 255);
    int infow = text_w(&font_small, info);
    int maxw = CW - 48 - infow - 24;
    char t[160];
    snprintf(t, sizeof t, "%s", title);
    if (text_w(&font_title, t) > maxw) {
        int n = strlen(t);
        while (n > 0) {
            snprintf(t, sizeof t, "%.*s...", n, title);
            if (text_w(&font_title, t) <= maxw) break;
            n--;
        }
    }
    text_shadowed(&font_title, CX + 24, CY + 37, t);
    draw_text(&font_small, CX + CW - 24 - infow, CY + 35, 0xFFFFFF, 210, info);
}

void ui_story_begin(UI *u, int color, const char *prompt) {
    scr = SCR_STORY;
    story_prompt = color;
    char info[48];
    snprintf(info, sizeof info, "temperature %.1f", u->temp);
    card(tile_c0[color], tile_c1[color], prompt[0] ? prompt : "A brand-new story", info);
    tx = TXL;
    tbase = TYT + 17;
    wlen = 0;
    slen = 0;
    story[0] = 0;
    scroll_off = scroll_max = 0;
    u->hover = H_NONE;
    story_bar_buttons(u, 1);
}

static void scroll_text(void) {
    int top = TYT, bot = TYB, dy = LH;
    for (int y = top; y < bot - dy; y++)
        memcpy(gfx_cv + y * GW + TXL - 4, gfx_cv + (y + dy) * GW + TXL - 4, (TXR - TXL + 8) * 4);
    for (int y = bot - dy; y < bot; y++)
        for (int x = TXL - 4; x < TXR + 4; x++) gfx_cv[y * GW + x] = 0xFFFFFF;
    gfx_mark(TXL - 4, top, TXR - TXL + 8, bot - top);
    tbase -= dy;
}

static void newline(void) {
    tx = TXL;
    tbase += LH;
    while (tbase + font_body.descent > TYB) scroll_text();
}

void ui_story_flush(void) {
    if (!wlen) return;
    word[wlen] = 0;
    int w = text_w(&font_body, word);
    if (tx > TXL && tx + w > TXR) newline();
    tx += draw_text(&font_body, tx, tbase, 0x2C3136, 255, word);
    wlen = 0;
}

void ui_story_emit(const char *s) {
    int n = strlen(s);
    if (slen + n < (int)sizeof(story) - 1) { memcpy(story + slen, s, n); slen += n; story[slen] = 0; }
    for (; *s; s++) {
        if (*s == ' ' || *s == '\n') {
            ui_story_flush();
            if (*s == '\n') { newline(); tbase += 4; while (tbase + font_body.descent > TYB) scroll_text(); }
            else if (tx > TXL) tx += font_body.g[0].adv16 >> 4;
        } else {
            if (wlen >= (int)sizeof(word) - 1) ui_story_flush();
            word[wlen++] = *s;
        }
    }
}

void ui_story_status(UI *u, int ntok, int maxtok, float tps, int generating) {
    paint_bg(216, STORY_BAR + 6, 424, GH);
    char s[64];
    if (generating) snprintf(s, sizeof s, "Writing...  %.1f tok/s", tps);
    else snprintf(s, sizeof s, "Done!  %d tokens  |  %.1f tok/s", ntok, tps);
    draw_text_c(&font_small, GW / 2, 444, generating ? ACCENT_D : 0x5E646B, s);
    float bx = 236, by = 454, bw = 168, bh = 9;
    rrect(bx, by, bw, bh, bh / 2, 0xD2D5D9, 0xE6E8EB, 255, 255);
    float f = maxtok ? (float)ntok / maxtok : 0;
    if (!generating) f = 1;
    if (f > 0) rrect(bx, by, bh + (bw - bh) * (f > 1 ? 1 : f), bh, bh / 2, 0x7CDBFA, ACCENT_D, 255, 255);
    if (!generating) story_bar_buttons(u, 0);
}

void ui_story_set_hover(UI *u, int hover, int generating) {
    if (hover == u->hover) return;
    u->hover = hover;
    story_bar_buttons(u, generating);
}

// Re-lay out the whole story at a pixel offset (same wrapping rules as the streaming path).
static int layout(int off, int draw) {
    int x = TXL, base = TYT + 17;
    const char *p = story;
    char w[96];
    while (*p) {
        if (*p == ' ') { if (x > TXL) x += font_body.g[0].adv16 >> 4; p++; continue; }
        if (*p == '\n') { x = TXL; base += LH + 4; p++; continue; }
        int n = 0;
        while (p[n] && p[n] != ' ' && p[n] != '\n' && n < 95) n++;
        memcpy(w, p, n);
        w[n] = 0;
        int ww = text_w(&font_body, w);
        if (x > TXL && x + ww > TXR) { x = TXL; base += LH; }
        int sb = base - off;
        if (draw && sb - font_body.ascent >= TYT - 2 && sb + font_body.descent <= TYB)
            draw_text(&font_body, x, sb, 0x2C3136, 255, w);
        x += ww;
        p += n;
    }
    return base + font_body.descent - (TYT + 17) + 17 + 8;  // content height
}

static void draw_scrollbar(void) {
    int view = TYB - TYT;
    for (int y = TYT; y < TYB; y++)
        for (int x = TXR + 6; x < TXR + 18; x++) gfx_cv[y * GW + x] = 0xFFFFFF;
    gfx_mark(TXR + 6, TYT, 12, view);
    if (scroll_max <= 0) return;
    float total = view + scroll_max, th = view * view / total;
    if (th < 24) th = 24;
    float ty = TYT + (view - th) * scroll_off / (float)scroll_max;
    rrect(TXR + 9, TYT, 6, view, 3, 0xE6E8EB, 0xE6E8EB, 255, 255);
    rrect(TXR + 9, ty, 6, th, 3, 0x7CDBFA, ACCENT_D, 255, 255);
}

int ui_story_scroll(int lines) {
    int view = TYB - TYT;
    int h = layout(0, 0);
    scroll_max = h > view ? h - view : 0;
    int prev = scroll_off;
    if (lines == 99999) scroll_off = scroll_max;
    else scroll_off += lines * LH;
    if (scroll_off < 0) scroll_off = 0;
    if (scroll_off > scroll_max) scroll_off = scroll_max;
    if (scroll_off == prev && lines != 99999) return 0;
    for (int y = TYT; y < TYB; y++)
        for (int x = TXL - 4; x < TXR + 4; x++) gfx_cv[y * GW + x] = 0xFFFFFF;
    gfx_mark(TXL - 4, TYT, TXR - TXL + 8, TYB - TYT);
    layout(scroll_off, 1);
    draw_scrollbar();
    return 1;
}

// ------------------------------------------------------------------ prompt entry (on-screen + USB keyboard)
#define FX 44
#define FY 98
#define FW 552
#define FH 78
#define FLH 27
static int in_kb = -1;
static const char *in_go = "Start", *in_placeholder = "";

static void input_buttons(UI *u, int can_start) {
    paint_bg(24, STORY_BAR + 6, 216, GH);
    paint_bg(424, STORY_BAR + 6, 616, GH);
    pill(34, 430, 170, 38, "B", "Cancel", 0, u->hover == H_BACK);
    pill(436, 430, 170, 38, "A", in_go, can_start, u->hover == H_ACTION);
}

// on-screen keyboard: 11-column grid, 4 rows
typedef struct { int8_t col, row, span; char ch; } Key;
static const Key keys[] = {
    {0,0,1,'q'},{1,0,1,'w'},{2,0,1,'e'},{3,0,1,'r'},{4,0,1,'t'},{5,0,1,'y'},{6,0,1,'u'},{7,0,1,'i'},{8,0,1,'o'},{9,0,1,'p'},{10,0,1,OSK_DEL},
    {0,1,1,'a'},{1,1,1,'s'},{2,1,1,'d'},{3,1,1,'f'},{4,1,1,'g'},{5,1,1,'h'},{6,1,1,'j'},{7,1,1,'k'},{8,1,1,'l'},{9,1,1,'\''},{10,1,1,'?'},
    {0,2,1,OSK_SHIFT},{1,2,1,'z'},{2,2,1,'x'},{3,2,1,'c'},{4,2,1,'v'},{5,2,1,'b'},{6,2,1,'n'},{7,2,1,'m'},{8,2,1,','},{9,2,1,'.'},{10,2,1,'!'},
    {0,3,2,OSK_CLEAR},{2,3,7,' '},{9,3,2,OSK_START},
};
#define NK ((int)(sizeof(keys) / sizeof(keys[0])))
#define KY0 214
#define KH 36
#define KGAP 6
static const float KW = (FW - 10 * KGAP) / 11.0f;
static int osk_focus = -1, osk_shift = 0, osk_start_ok = 0;

static void key_rect(int i, float *x, float *y, float *w) {
    *x = FX + keys[i].col * (KW + KGAP);
    *y = KY0 + keys[i].row * (KH + KGAP);
    *w = keys[i].span * KW + (keys[i].span - 1) * KGAP;
}

static void draw_key(int i) {
    float x, y, w;
    key_rect(i, &x, &y, &w);
    for (int yy = (int)y - 4; yy < (int)(y + KH) + 5; yy++)
        for (int xx = (int)x - 4; xx < (int)(x + w) + 5; xx++) gfx_cv[yy * GW + xx] = 0xFFFFFF;
    gfx_mark((int)x - 4, (int)y - 4, (int)w + 9, KH + 9);
    char ch = keys[i].ch;
    int hot = i == osk_focus;
    int special = ch == OSK_DEL || ch == OSK_SHIFT || ch == OSK_CLEAR || ch == OSK_START;
    int blue = (ch == OSK_START && osk_start_ok) || (ch == OSK_SHIFT && osk_shift);
    rshadow(x, y + 1.5f, w, KH, 9, 3, 0x000000, 45);
    if (blue) rrect(x, y, w, KH, 9, 0x7CDBFA, ACCENT_D, 255, 255);
    else if (special) rrect(x, y, w, KH, 9, 0xEEF0F3, 0xD9DCE0, 255, 255);
    else rrect(x, y, w, KH, 9, 0xFFFFFF, 0xEBEDF0, 255, 255);
    rrect(x + 1.5f, y + 1.5f, w - 3, KH * 0.45f, 8, 0xFFFFFF, 0xFFFFFF, blue ? 90 : 150, 0);
    rrect_stroke(x, y, w, KH, 9, hot ? 3 : 1, hot ? ACCENT : 0xB9BEC5, 255);
    char lab[8] = {0};
    const Font *f = &font_btn;
    if (ch == OSK_DEL) strcpy(lab, "Del");
    else if (ch == OSK_SHIFT) strcpy(lab, "Aa");
    else if (ch == OSK_CLEAR) strcpy(lab, "Clear");
    else if (ch == OSK_START) snprintf(lab, sizeof lab, "%s", in_go);
    else if (ch == ' ') strcpy(lab, "space");
    else { lab[0] = (osk_shift && ch >= 'a' && ch <= 'z') ? ch - 32 : ch; f = &font_big; }
    if (ch == ' ') f = &font_small;
    uint32_t tc = blue ? 0xFFFFFF : (hot ? ACCENT_D : INK);
    int tw = text_w(f, lab);
    draw_text(f, (int)(x + w / 2 - tw / 2.0f), (int)(y + KH / 2 + (f == &font_big ? 8 : 6)), tc, 255, lab);
}

void ui_osk_set(int focus, int shift, int start_ok) {
    int old = osk_focus;
    int redraw_all = shift != osk_shift;
    int start_changed = start_ok != osk_start_ok;
    osk_focus = focus;
    osk_shift = shift;
    osk_start_ok = start_ok;
    for (int i = 0; i < NK; i++)
        if (redraw_all || i == old || i == focus || (start_changed && keys[i].ch == OSK_START)) {
            if (!redraw_all && i == old && old == focus && !(start_changed && keys[i].ch == OSK_START)) continue;
            draw_key(i);
        }
}

char ui_osk_char(int idx) { return (idx >= 0 && idx < NK) ? keys[idx].ch : 0; }

// D-pad navigation: nearest key in a direction
int ui_osk_move(int idx, int dx, int dy) {
    if (idx < 0) return 0;
    float x, y, w;
    key_rect(idx, &x, &y, &w);
    float cx = x + w / 2, cy = y + KH / 2;
    int best = idx;
    float bd = 1e9f;
    for (int i = 0; i < NK; i++) {
        if (i == idx) continue;
        float x2, y2, w2;
        key_rect(i, &x2, &y2, &w2);
        float ex = x2 + w2 / 2 - cx, ey = y2 + KH / 2 - cy;
        if (dx && (ex * dx <= 1 || fabsf(ey) > 1)) continue;   // same row only
        if (dy && (ey * dy <= 1)) continue;
        float d = dy ? fabsf(ey) * 1000 + fabsf(ex) : fabsf(ex);
        if (d < bd) { bd = d; best = i; }
    }
    if (best == idx && dx) {  // wrap around within the row
        for (int i = 0; i < NK; i++)
            if (keys[i].row == keys[idx].row && (dx > 0 ? keys[i].col == 0 : keys[i].col + keys[i].span == 11)) best = i;
    }
    return best;
}

void ui_input_begin(UI *u, const char *title, const char *info, const char *placeholder, const char *go_label) {
    scr = SCR_INPUT;
    u->hover = H_NONE;
    in_go = go_label;
    in_placeholder = placeholder;
    card(tile_c0[NPROMPTS], tile_c1[NPROMPTS], title, "point + A to type");
    draw_text(&font_btn, FX, FY - 10, INK, 255, info);
    in_kb = -1;
    osk_shift = 1;
    osk_start_ok = 0;
    for (int i = 0; i < NK; i++) draw_key(i);
    paint_bg(216, STORY_BAR + 6, 424, GH);
    input_buttons(u, 0);
}

// lay out text into lines that fit the field: break at spaces, hard-break very long words
static int field_lines(const char *s, int maxw, int starts[], int lens[], int maxl) {
    int n = 0, st = 0, len = strlen(s);
    char tmp[256];
    while (st <= len && n < maxl) {
        int end = st, last_sp = -1;
        while (end < len) {
            memcpy(tmp, s + st, end - st + 1);
            tmp[end - st + 1] = 0;
            if (text_w(&font_big, tmp) > maxw) break;
            if (s[end] == ' ') last_sp = end;
            end++;
        }
        if (end >= len) { starts[n] = st; lens[n] = len - st; n++; break; }
        int brk = last_sp >= st ? last_sp + 1 : (end > st ? end : st + 1);
        starts[n] = st;
        lens[n] = brk - st;
        n++;
        st = brk;
    }
    return n;
}

void ui_input_field(UI *u, const char *text, int maxlen, int caret_on, int kb_connected) {
    for (int y = FY - 4; y < FY + FH + 6; y++)
        for (int x = FX - 6; x < FX + FW + 6; x++) gfx_cv[y * GW + x] = 0xFFFFFF;
    gfx_mark(FX - 6, FY - 4, FW + 12, FH + 10);
    rrect(FX, FY, FW, FH, 14, 0xEEF0F2, 0xFFFFFF, 255, 255);
    rrect(FX + 1, FY + 1, FW - 2, 8, 13, 0x000000, 0x000000, 22, 0);  // inset shadow
    rrect_stroke(FX, FY, FW, FH, 14, 2.5f, ACCENT, 255);
    int starts[8], lens[8];
    int n = field_lines(text, FW - 36, starts, lens, 8);
    int first = n > 2 ? n - 2 : 0;  // show the last two lines (caret line visible)
    int base = FY + 32, cx = FX + 16, cy = base;
    if (!text[0]) draw_text(&font_big, FX + 18, base, 0xB7BCC2, 255, in_placeholder);
    for (int i = first; i < n; i++) {
        int b = base + (i - first) * FLH;
        int w = draw_textn(&font_big, FX + 16, b, INK, 255, text + starts[i], lens[i]);
        cx = FX + 16 + w;
        cy = b;
    }
    if (caret_on) rrect(cx + 1, cy - 19, 2.5f, 24, 1, ACCENT_D, ACCENT_D, 255, 255);
    int sy = FY + FH + 22;
    for (int y = sy - 15; y < sy + 6; y++)
        for (int x = FX - 6; x < FX + FW + 6; x++) gfx_cv[y * GW + x] = 0xFFFFFF;
    gfx_mark(FX - 6, sy - 15, FW + 12, 21);
    circle(FX + 6, sy - 5, 5, kb_connected ? 0x6CD45A : 0x8FD8F5, kb_connected ? 0x3BA52E : ACCENT_D, 255);
    draw_text(&font_small, FX + 18, sy, kb_connected ? 0x3E8F33 : GRAYTXT, 255,
              kb_connected ? "USB keyboard connected - type away!"
                           : "Point at a key and press A.  B deletes.  A USB keyboard works too.");
    char cnt[24];
    int len = strlen(text);
    snprintf(cnt, sizeof cnt, "%d / %d", len, maxlen);
    draw_text(&font_small, FX + FW - text_w(&font_small, cnt), sy, len >= maxlen ? 0xD3437A : GRAYTXT, 255, cnt);
    int can = text[0] != 0;
    if (in_kb != can) { in_kb = can; input_buttons(u, can); }
}

void ui_input_set_hover(UI *u, int hover, int can_start) {
    if (hover == u->hover) return;
    u->hover = hover;
    input_buttons(u, can_start);
}

// ------------------------------------------------------------------ chat
#define MAXMSG 48
#define CHAT_TOP (CY + BAND + 4)
#define CHAT_BOT (CY + CH - 6)
#define BUBW 400
#define CLH 22
typedef struct { int role; char *text; int len, cap; } Msg;
static Msg msgs[MAXMSG];
static int nmsg, chat_off, chat_total;

void ui_chat_clear(void) {
    for (int i = 0; i < nmsg; i++) free(msgs[i].text);
    nmsg = 0;
    chat_off = 0;
}
int ui_chat_count(void) { return nmsg; }

static void msg_append(Msg *m, const char *s) {
    for (; *s; s++) {
        char ch = *s;
        if (ch == '*' || ch == '#' || ch == '\r') continue;   // drop markdown markers
        if ((unsigned char)ch >= 0x80) continue;              // font is ASCII only
        if (ch == '\n' && (m->len == 0 || m->text[m->len - 1] == '\n')) continue;  // no blank lines
        if (ch == ' ' && (m->len == 0 || m->text[m->len - 1] == '\n')) continue;  // no leading spaces
        if (m->len + 2 > m->cap) {
            m->cap = m->cap ? m->cap * 2 : 128;
            m->text = realloc(m->text, m->cap);
        }
        m->text[m->len++] = ch;
        m->text[m->len] = 0;
    }
}

void ui_chat_add(int role, const char *text) {
    if (nmsg == MAXMSG) {  // drop the oldest message
        free(msgs[0].text);
        memmove(msgs, msgs + 1, sizeof(Msg) * (MAXMSG - 1));
        nmsg--;
    }
    Msg *m = &msgs[nmsg++];
    memset(m, 0, sizeof *m);
    m->role = role;
    m->text = malloc(1);
    m->text[0] = 0;
    m->cap = 1;
    msg_append(m, text);
}

// wrap a message into lines (honouring newlines); returns line count
static int msg_lines(const Msg *m, int maxw, int *st, int *ln, int maxl) {
    int n = 0, i = 0, len = m->len;
    const char *t = m->text;
    while (i <= len && n < maxl) {
        int line_start = i, last_sp = -1, w16 = 0, j = i;
        while (j < len && t[j] != '\n') {
            unsigned char c = t[j];
            w16 += font_body.g[(c < 32 || c > 126 ? '?' : c) - 32].adv16;
            if ((w16 >> 4) > maxw && j > line_start) break;
            if (t[j] == ' ') last_sp = j;
            j++;
        }
        if (j >= len || t[j] == '\n') { st[n] = line_start; ln[n] = j - line_start; n++; i = j + 1; if (j >= len) break; continue; }
        int brk = last_sp > line_start ? last_sp : j;
        st[n] = line_start;
        ln[n] = brk - line_start;
        n++;
        i = brk + (t[brk] == ' ' ? 1 : 0);
    }
    if (n == 0) { st[0] = 0; ln[0] = 0; n = 1; }
    return n;
}

static int msg_height(const Msg *m, int nl) { return m->role == 2 ? 24 : nl * CLH + 18; }

// draw message i whose top is at content-y `y`; returns its height
static int draw_msg(int i, int y, int draw) {
    Msg *m = &msgs[i];
    static int st[128], ln[128];
    int nl = msg_lines(m, BUBW - 24, st, ln, 128);
    int h = msg_height(m, nl);
    if (!draw) return h;
    int sy = CHAT_TOP + 8 + y - chat_off;
    if (sy > CHAT_BOT || sy + h < CHAT_TOP) return h;
    if (m->role == 2) {  // centered notice
        draw_text_c(&font_small, GW / 2, sy + 16, 0x9AA0A7, m->text);
        return h;
    }
    int maxw = 0;
    for (int k = 0; k < nl; k++) {
        int w = 0;
        for (int c = 0; c < ln[k]; c++) {
            unsigned char ch = m->text[st[k] + c];
            w += font_body.g[(ch < 32 || ch > 126 ? '?' : ch) - 32].adv16;
        }
        if ((w >> 4) > maxw) maxw = w >> 4;
    }
    int bw = maxw + 26;
    if (m->len == 0) bw = 64;  // "thinking" bubble
    int bx = m->role == 0 ? CX + CW - 22 - bw : CX + 52;
    if (m->role == 1) {
        circle(CX + 32, sy + 16, 14, 0x7CDBFA, ACCENT_D, 255);
        draw_text_c(&font_btn, CX + 32, sy + 22, 0xFFFFFF, "L");
        rshadow(bx, sy + 1.5f, bw, h, 14, 4, 0x000000, 40);
        rrect(bx, sy, bw, h, 14, 0xFFFFFF, 0xF2F4F6, 255, 255);
        rrect_stroke(bx, sy, bw, h, 14, 1, 0xC9CED4, 255);
    } else {
        rshadow(bx, sy + 1.5f, bw, h, 14, 4, 0x000000, 50);
        rrect(bx, sy, bw, h, 14, 0x6FD4F8, ACCENT_D, 255, 255);
        rrect(bx + 2, sy + 2, bw - 4, h * 0.45f, 12, 0xFFFFFF, 0xFFFFFF, 70, 0);
    }
    uint32_t tc = m->role == 0 ? 0xFFFFFF : 0x2C3136;
    if (m->len == 0) {
        for (int d = 0; d < 3; d++) circle(bx + 20 + d * 12, sy + h / 2, 3.5f, 0xA9AFB6, 0xA9AFB6, 255);
    }
    for (int k = 0; k < nl; k++)
        draw_textn(&font_body, bx + 13, sy + 9 + 16 + k * CLH, tc, 255, m->text + st[k], ln[k]);
    return h;
}

static int content_height(void) {
    int y = 0;
    for (int i = 0; i < nmsg; i++) y += draw_msg(i, y, 0) + 12;
    return y + 8;
}

static void chat_redraw(void) {
    for (int y = CHAT_TOP; y < CHAT_BOT; y++)
        for (int x = CX + 2; x < CX + CW - 2; x++) gfx_cv[y * GW + x] = 0xFFFFFF;
    gfx_mark(CX + 2, CHAT_TOP, CW - 4, CHAT_BOT - CHAT_TOP);
    gfx_clip(CHAT_TOP, CHAT_BOT);
    int y = 0;
    for (int i = 0; i < nmsg; i++) y += draw_msg(i, y, 1) + 12;
    chat_total = y + 8;
    gfx_clip(0, GH);
    if (nmsg == 0) {
        draw_text_c(&font_big, GW / 2, 200, 0xB0B6BD, "Hi, I'm Llami! Ask me anything.");
        draw_text_c(&font_small, GW / 2, 226, 0xB0B6BD, "Press A to type a message.");
    }
}

static int chat_view(void) { return CHAT_BOT - CHAT_TOP - 8; }

static void chat_follow(void) {  // keep the newest line in view
    int over = chat_total - chat_view();
    chat_off = over > 0 ? over : 0;
}

static int chat_busy;
static void chat_buttons(UI *u) {
    paint_bg(24, STORY_BAR + 6, 216, GH);
    paint_bg(424, STORY_BAR + 6, 616, GH);
    pill(34, 430, 170, 38, "B", chat_busy ? "Stop" : "Menu", 0, u->hover == H_BACK);
    pill(436, 430, 170, 38, "A", "Message", !chat_busy, u->hover == H_ACTION);
}

void ui_chat_begin(UI *u) {
    scr = SCR_CHAT;
    u->hover = H_NONE;
    chat_busy = 0;
    card(0x6FD4F8, 0x1E8FCB, "Chat with Llami", "Minueza-32M  |  on your Wii");
    chat_total = content_height();
    chat_follow();
    chat_redraw();
    chat_buttons(u);
}

void ui_chat_stream(const char *piece) {
    if (!nmsg) return;
    Msg *m = &msgs[nmsg - 1];
    msg_append(m, piece);
    int total = content_height();
    if (total != chat_total || CHAT_TOP + 8 + total - chat_off > CHAT_BOT) {
        chat_total = total;
        int old = chat_off;
        chat_follow();
        if (chat_off != old) { chat_redraw(); return; }
    }
    // redraw just the last bubble
    int y = 0;
    for (int i = 0; i < nmsg - 1; i++) y += draw_msg(i, y, 0) + 12;
    int top = CHAT_TOP + 8 + y - chat_off - 4;
    if (top < CHAT_TOP) top = CHAT_TOP;
    for (int yy = top; yy < CHAT_BOT; yy++)
        for (int x = CX + 2; x < CX + CW - 2; x++) gfx_cv[yy * GW + x] = 0xFFFFFF;
    gfx_mark(CX + 2, top, CW - 4, CHAT_BOT - top);
    gfx_clip(CHAT_TOP, CHAT_BOT);
    draw_msg(nmsg - 1, y, 1);
    gfx_clip(0, GH);
}

void ui_chat_status(UI *u, const char *text, float mem_frac) {
    paint_bg(216, STORY_BAR + 6, 424, GH);
    draw_text_c(&font_small, GW / 2, 444, ACCENT_D, text);
    float bx = 236, by = 454, bw = 168, bh = 9;
    rrect(bx, by, bw, bh, bh / 2, 0xD2D5D9, 0xE6E8EB, 255, 255);
    if (mem_frac > 0) rrect(bx, by, bh + (bw - bh) * (mem_frac > 1 ? 1 : mem_frac), bh, bh / 2,
                            mem_frac > 0.8f ? 0xFFC46B : 0x7CDBFA, mem_frac > 0.8f ? 0xE8890F : ACCENT_D, 255, 255);
    (void)u;
}

void ui_chat_set_hover(UI *u, int hover, int busy) {
    if (hover == u->hover && busy == chat_busy) return;
    u->hover = hover;
    chat_busy = busy;
    chat_buttons(u);
}

int ui_chat_scroll(int lines) {
    int maxo = chat_total - chat_view();
    if (maxo < 0) maxo = 0;
    int o = chat_off + lines * CLH;
    if (o < 0) o = 0;
    if (o > maxo) o = maxo;
    if (o == chat_off) return 0;
    chat_off = o;
    chat_redraw();
    return 1;
}

int ui_hit(int x, int y) {
    if (scr == SCR_HOME) {
        int last = (g_chat_mode && g_has_chat) ? TILE_CONT : TILE_TYPE;
        for (int i = 0; i <= last; i++) {
            int tx0, ty0;
            tile_rect(i, &tx0, &ty0);
            if (x >= tx0 && x < tx0 + TW && y >= ty0 && y < ty0 + TH) return i;
        }
        for (int b = 0; b < 2; b++) {
            float dx = x - bub_x[b], dy = y - BUB_Y;
            if (dx * dx + dy * dy < BUB_R * BUB_R) return b ? H_MODEL : H_TEMP;
        }
    } else if (scr == SCR_STORY || scr == SCR_INPUT || scr == SCR_CHAT) {
        if (y >= 430 && y < 468) {
            if (x >= 34 && x < 204) return H_BACK;
            if (x >= 436 && x < 606) return H_ACTION;
        }
        if (scr == SCR_INPUT)
            for (int i = 0; i < NK; i++) {
                float kx, ky, kw;
                key_rect(i, &kx, &ky, &kw);
                if (x >= kx && x < kx + kw && y >= ky && y < ky + KH) return H_KEY + i;
            }
    }
    return H_NONE;
}
