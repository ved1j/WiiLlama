#include "skills.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- text
// Lowercase into space-separated words: apostrophes and commas inside numbers vanish, and every
// operator becomes its own word.
static void normalize(const char *s, char *out, size_t cap) {
    size_t n = 0;
    for (; *s && n + 4 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '\'') continue;
        if (c == ',' && n && isdigit((unsigned char)out[n - 1]) && isdigit((unsigned char)s[1])) continue;
        if (strchr("+-*/^()%", c)) {
            if (n && out[n - 1] != ' ') out[n++] = ' ';
            out[n++] = (char)c;
            out[n++] = ' ';
        } else if (isalnum(c) || (c == '.' && isdigit((unsigned char)s[1]))) {
            // "3x4" -> "3 x 4"
            if (n && out[n - 1] != ' ' && !isalpha(c) != !isalpha((unsigned char)out[n - 1])) out[n++] = ' ';
            out[n++] = (char)tolower(c);
        } else if (n && out[n - 1] != ' ') out[n++] = ' ';
    }
    while (n && out[n - 1] == ' ') n--;
    out[n] = 0;
}

// if s starts with the whole word(s) w, return what follows, else NULL
static const char *after(const char *s, const char *w) {
    size_t n = strlen(w);
    if (strncmp(s, w, n) || (s[n] && s[n] != ' ')) return NULL;
    s += n;
    while (*s == ' ') s++;
    return s;
}

static const char *skip_any(const char *s, const char *const *words) {
    for (int i = 0; words[i];) {
        const char *r = after(s, words[i]);
        if (r) { s = r; i = 0; } else i++;
    }
    return s;
}

// ---------------------------------------------------------------- calculator
typedef struct { const char *p; int ops, bad, div0, depth; } Calc;

static double expr(Calc *c);

static int eat(Calc *c, const char *w) {
    const char *r = after(c->p, w);
    if (!r) return 0;
    c->p = r;
    return 1;
}

static double atom(Calc *c) {
    static const char *const names[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"};
    if (++c->depth > 40) { c->bad = 1; return 0; }
    double v = 0;
    if (eat(c, "-")) v = -atom(c);
    else if (eat(c, "(")) { v = expr(c); if (!eat(c, ")")) c->bad = 1; }
    else if (eat(c, "square root of") || eat(c, "sqrt")) {
        v = atom(c);
        c->ops++;
        if (v < 0) c->bad = 1; else v = sqrt(v);
    } else if (isdigit((unsigned char)*c->p) || *c->p == '.') {
        char *end;
        v = strtod(c->p, &end);
        if (*end && *end != ' ') c->bad = 1;
        while (*end == ' ') end++;
        c->p = end;
    } else {
        int i = 0;
        while (i <= 20 && !eat(c, names[i])) i++;
        if (i <= 20) v = i; else c->bad = 1;
    }
    c->depth--;
    return v;
}

static double power(Calc *c) {
    double v = atom(c);
    if (c->bad) return 0;
    if (eat(c, "squared")) { c->ops++; return v * v; }
    if (eat(c, "cubed")) { c->ops++; return v * v * v; }
    if (eat(c, "^") || eat(c, "to the power of")) {
        c->ops++;
        if (++c->depth > 40) { c->bad = 1; return 0; }
        v = pow(v, power(c));
        c->depth--;
    }
    return v;
}

static double term(Calc *c) {
    double v = power(c);
    while (!c->bad) {
        if (eat(c, "*") || eat(c, "x") || eat(c, "times") || eat(c, "multiplied by")) { c->ops++; v *= power(c); }
        else if (eat(c, "% of") || eat(c, "%  of") || eat(c, "percent of")) { c->ops++; v = v / 100 * power(c); }
        else if (eat(c, "/") || eat(c, "divided by") || eat(c, "over")) {
            c->ops++;
            double d = power(c);
            if (d == 0) { c->div0 = 1; v = 0; } else v /= d;
        } else break;
    }
    return v;
}

static double expr(Calc *c) {
    double v = term(c);
    while (!c->bad) {
        if (eat(c, "+") || eat(c, "plus")) { c->ops++; v += term(c); }
        else if (eat(c, "-") || eat(c, "minus")) { c->ops++; v -= term(c); }
        else break;
    }
    return v;
}

static int calculate(const char *s, char *out, size_t cap) {
    static const char *const lead[] = {"hey", "hi", "llami", "please", "can you", "could you", "tell me", "what is", "whats",
        "what does", "how much is", "calculate", "compute", "solve", "the", "answer to", NULL};
    static const char *const tail[] = {"equal", "equals", "please", "llami", NULL};
    Calc c = {skip_any(s, lead), 0, 0, 0, 0};
    double v = expr(&c);
    if (c.bad || !c.ops || *skip_any(c.p, tail)) return 0;  // not (only) a calculation
    if (c.div0) snprintf(out, cap, "You can't divide by zero!");
    else if (!(fabs(v) < 1e300)) snprintf(out, cap, "That number is too big for me!");
    else {
        if (fabs(v) < 1e-12) v = 0;
        snprintf(out, cap, fabs(v) < 1e15 && v == floor(v) ? "That's %.0f." : "That's %.8g.", v);
    }
    return 1;
}

// ---------------------------------------------------------------- clock
static int is_one_of(const char *s, const char *const *list) {
    for (; *list; list++) if (!strcmp(s, *list)) return 1;
    return 0;
}

// does the normalized message contain one of these (space-padded) phrases?
static int has_phrase(const char *s, const char *const *phrases) {
    char padded[260];
    if (strlen(s) > 60) return 0;  // a longer message is probably about something else
    snprintf(padded, sizeof padded, " %s ", s);
    for (; *phrases; phrases++) if (strstr(padded, *phrases)) return 1;
    return 0;
}

int skill_answer(const char *msg, const struct tm *now, char *out, size_t cap) {
    static const char *const lead[] = {"hey", "hi", "llami", "please", "can you", "could you", "do you know", "tell me", NULL};
    static const char *const time_q[] = {"what time is it", "what time is it now", "what time is it right now", "whats the time",
        "what is the time", "the time", "what the time is", "what time it is", NULL};
    static const char *const date_q[] = {"what day is it", "what day is it today", "what day is today", "whats the date",
        "what is the date", "whats the date today", "what is the date today", "whats todays date", "what is todays date",
        "todays date", "the date", "what is today", "what year is it", "what month is it", NULL};
    static const char *const days[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
    static const char *const months[] = {"January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December"};
    char s[256];
    static const char *const home_q[] = {" what console are you ", " which console are you ", " what system are you ",
        " what system do you ", " what computer are you ", " what are you running ", " you running on ", " do you run on ",
        " where are you ", " where do you live ", " are you on a wii ", NULL};
    normalize(msg, s, sizeof s);
    if (has_phrase(s, home_q)) {
        snprintf(out, cap, "I'm running right here on your Nintendo Wii, on its little PowerPC processor!");
        return 1;
    }
    if (now) {
        const char *q = skip_any(s, lead);
        if (is_one_of(q, time_q)) {
            int h = now->tm_hour % 12;
            snprintf(out, cap, "My clock says it's %d:%02d %s.", h ? h : 12, now->tm_min, now->tm_hour < 12 ? "AM" : "PM");
            return 1;
        }
        if (is_one_of(q, date_q)) {
            snprintf(out, cap, "My calendar says it's %s, %s %d, %d.", days[now->tm_wday % 7], months[now->tm_mon % 12],
                     now->tm_mday, now->tm_year + 1900);
            return 1;
        }
    }
    return calculate(s, out, cap);
}

int asks_about_self(const char *msg) {
    static const char *const self_q[] = {" who are you ", " your name ", " who r u ", " are you an ai ", " are you a robot ",
        " about yourself ", NULL};
    char s[256];
    normalize(msg, s, sizeof s);
    return has_phrase(s, self_q);
}
