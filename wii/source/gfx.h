// Tiny software renderer: 640x480 0x00RRGGBB canvas, anti-aliased rounded shapes, AA text.
#ifndef WIILLAMA_GFX_H
#define WIILLAMA_GFX_H
#include <stdint.h>

#define GW 640
#define GH 480

typedef struct { int8_t w, h, xoff, yoff; int16_t adv16; uint32_t off; } Glyph;
typedef struct { int ascent, descent; const Glyph *g; const uint8_t *px; } Font;

extern const Font font_body, font_small, font_tile, font_title, font_btn, font_big;
extern uint32_t *gfx_cv;  // canvas

typedef struct { int x0, y0, x1, y1; } Rect;  // half-open
#define MAX_DIRTY 24
extern Rect gfx_dirty[MAX_DIRTY];
extern int gfx_ndirty;

void gfx_init(uint32_t *canvas);
void gfx_mark(int x, int y, int w, int h);
void gfx_mark_all(void);
void gfx_clip(int y0, int y1);  // restrict drawing to rows [y0, y1); gfx_clip(0, GH) resets

uint32_t mix(uint32_t a, uint32_t b, int t);  // t: 0..255 (0 = a)
void fill_rect(int x, int y, int w, int h, uint32_t c);
// AA rounded rect, vertical gradient c0->c1, alpha a0->a1 (0..255)
void rrect(float x, float y, float w, float h, float r, uint32_t c0, uint32_t c1, int a0, int a1);
void rrect_stroke(float x, float y, float w, float h, float r, float th, uint32_t c, int a);
void rshadow(float x, float y, float w, float h, float r, float blur, uint32_t c, int a);
void circle(float cx, float cy, float r, uint32_t c0, uint32_t c1, int a);

int text_w(const Font *f, const char *s);  // pixels
int draw_text(const Font *f, int x, int base, uint32_t c, int a, const char *s);
int draw_textn(const Font *f, int x, int base, uint32_t c, int a, const char *s, int n);
void draw_text_c(const Font *f, int cx, int base, uint32_t c, const char *s);  // centered
#endif
