// cc -o /tmp/skills_test tools/skills_test.c wii/source/skills.c -lm && /tmp/skills_test
#include "../wii/source/skills.h"
#include <stdio.h>
#include <string.h>
static const struct { const char *msg, *want; } T[] = {  // want NULL = leave it to the model
    {"What is 12 times 7?", "That's 84."}, {"2+2", "That's 4."}, {"what's 2 + 2 * 3", "That's 8."},
    {"(2+2)*3 =", "That's 12."}, {"10/4", "That's 2.5."}, {"3x4", "That's 12."}, {"7 - 11", "That's -4."},
    {"-3 + 5", "That's 2."}, {"1,000 * 3", "That's 3000."}, {"what is 5 divided by 0?", "You can't divide by zero!"},
    {"What's the square root of 144?", "That's 12."}, {"2^10", "That's 1024."}, {"9 squared", "That's 81."},
    {"20% of 50", "That's 10."}, {"15 percent of 200", "That's 30."}, {"two plus two", "That's 4."},
    {"Hey Llami, what does 6 x 7 equal?", "That's 42."}, {".5 + .25", "That's 0.75."}, {"1.5*2", "That's 3."},
    {"0.1+0.2", "That's 0.3."}, {"9^9^9^9", "That number is too big for me!"}, {"10 - 2 - 3", "That's 5."},
    {"what time is it?", "My clock says it's 12:05 AM."}, {"What's today's date?", "My calendar says it's Friday, December 18, 2026."},
    {"What console are you on?", "I'm running right here on your Nintendo Wii, on its little PowerPC processor!"}, {"What are you running on?", "I'm running right here on your Nintendo Wii, on its little PowerPC processor!"}, {"Where are you?", "I'm running right here on your Nintendo Wii, on its little PowerPC processor!"},
    {"What console should I buy?", NULL}, {"Where are your parents?", NULL}, {"Hi! Who are you?", NULL}, {"What is 2024?", NULL}, {"42", NULL}, {"", NULL}, {"?", NULL}, {"((((", NULL}, {"1 +", NULL},
    {"What is the sun made of?", NULL}, {"Why is 7 x 6 equal to 42?", NULL}, {"Tell me about World War 2 - the end", NULL},
    {"one", NULL}, {"What is love times infinity", NULL}, {"What time is it in Japan?", NULL}, {"sqrt -4", NULL},
    {"((((((((((((((((((((((((((((((((((((((((((((((((((((1+1", NULL}, {"1..2+3", NULL},
    {"What is one way to learn 3 things", NULL},
};
int main(void) {
    struct tm now = {.tm_hour = 0, .tm_min = 5, .tm_mday = 18, .tm_mon = 11, .tm_year = 126, .tm_wday = 5};
    int bad = 0, n = sizeof T / sizeof *T;
    for (int i = 0; i < n; i++) {
        char out[96] = "";
        int r = skill_answer(T[i].msg, &now, out, sizeof out);
        if (r != (T[i].want != NULL) || (r && strcmp(out, T[i].want))) { bad++; printf("FAIL '%s' -> %d '%s'\n", T[i].msg, r, out); }
    }
    static const struct { const char *msg; int want; } S[] = {
        {"Hi Llami! Who are you?", 1}, {"What's your name?", 1}, {"What console are you on?", 0},
        {"tell me about yourself", 1}, {"What are you thinking about?", 0}, {"What is the moon?", 0}, {"Who is Mario?", 0}, {"", 0}};
    for (int i = 0; i < (int)(sizeof S / sizeof *S); i++, n++)
        if (asks_about_self(S[i].msg) != S[i].want) { bad++; printf("FAIL self '%s'\n", S[i].msg); }
    printf("%d/%d passed\n", n - bad, n);
    return bad != 0;
}
