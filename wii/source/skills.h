// Small built-in skills. A 32M-parameter model cannot do arithmetic, has no clock, and
// rarely remembers which console it is on, so messages that are clearly one of those questions are
// answered by ordinary code instead.
#ifndef WIILLAMA_SKILLS_H
#define WIILLAMA_SKILLS_H
#include <stddef.h>
#include <time.h>

// Writes an answer to `out` and returns 1, or returns 0 when the message is for the model.
// now may be NULL if the clock is unknown.
int skill_answer(const char *msg, const struct tm *now, char *out, size_t cap);

// Is the user asking Llami about itself (its name, what it is)?
int asks_about_self(const char *msg);
#endif
