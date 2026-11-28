// WiiLlama UI: console-menu-inspired channel grid, story view, loading screen.
#ifndef WIILLAMA_UI_H
#define WIILLAMA_UI_H
#include <stdint.h>

#define NPROMPTS 8
#define NTILES 12
#define TILE_TYPE NPROMPTS      // the 'type your own prompt' / 'ask anything' tile
#define TILE_CONT (NPROMPTS + 1) // 'continue chat' tile (chat mode, when a conversation exists)
extern const char *const *ui_prompts;
extern const char *const ui_story_prompts[NPROMPTS], *const ui_chat_prompts[NPROMPTS];

// hit/hover targets
enum { H_NONE = -1, H_TEMP = 100, H_MODEL = 101, H_BACK = 200, H_ACTION = 201, H_KEY = 300 };

// on-screen keyboard special keys
enum { OSK_DEL = 1, OSK_SHIFT = 2, OSK_CLEAR = 3, OSK_START = 4 };

typedef struct {
    int sel;      // selected tile (0..NPROMPTS-1)
    int hover;    // H_* or tile index
    float temp;
    const char *model_badge;  // e.g. "15M"
    const char *model_desc;   // shown under the grid
    int chat_mode;            // chat model loaded: chat UI instead of stories
    int has_chat;             // a conversation exists (shows 'Continue chat')
    int hour, min, wday, mon, mday;  // clock
} UI;

void ui_init(uint32_t *canvas);

void ui_loading(const char *title, const char *sub, float frac);

void ui_home(UI *u);                  // full redraw
void ui_home_set(UI *u, int sel, int hover);  // partial redraw of changed tiles/bubbles
void ui_home_temp(UI *u);             // temperature bubble changed
void ui_home_clock(UI *u);            // clock changed

void ui_story_begin(UI *u, int color, const char *prompt);  // color: tile index (NPROMPTS = custom)
void ui_story_emit(const char *piece);  // stream a token piece (word-wrapped, auto-scroll)
void ui_story_flush(void);
void ui_story_status(UI *u, int ntok, int maxtok, float tps, int generating);
int ui_story_scroll(int lines);  // after generation: +down/-up; 99999 = jump to end
void ui_story_set_hover(UI *u, int hover, int generating);

void ui_input_begin(UI *u, const char *title, const char *info, const char *placeholder, const char *go_label);
void ui_input_field(UI *u, const char *text, int maxlen, int caret_on, int kb_connected);
void ui_input_set_hover(UI *u, int hover, int can_start);
void ui_osk_set(int focus, int shift, int start_ok);  // focused key (-1 none), shift state
char ui_osk_char(int idx);                           // key -> char or OSK_* code
int ui_osk_move(int idx, int dx, int dy);            // D-pad navigation

// chat screen
void ui_chat_begin(UI *u);                         // draw screen + whole transcript
void ui_chat_clear(void);                          // forget all messages
void ui_chat_add(int role, const char *text);      // role 0 = user, 1 = assistant, 2 = notice
void ui_chat_stream(const char *piece);            // append to the last (assistant) message, redraw it
void ui_chat_status(UI *u, const char *text, float mem_frac);
void ui_chat_set_hover(UI *u, int hover, int busy);
int ui_chat_scroll(int lines);
int ui_chat_count(void);

int ui_hit(int x, int y);  // target under pointer on the current screen

// pointer sprite (ARGB, 0xAARRGGBB), size x size, hotspot at center
#define CURSOR_SIZE 36
const uint32_t *ui_cursor(void);
#endif
