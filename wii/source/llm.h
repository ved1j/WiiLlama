// WiiLlama: a tiny Llama-architecture language model engine.
// Int8 (Q8, grouped) weights, float activations, KV cache. Endian-portable.
// Inference math follows Andrej Karpathy's llama2.c (MIT) runq.c.
#ifndef WIILLAMA_LLM_H
#define WIILLAMA_LLM_H
#include <stddef.h>
#include <stdint.h>

typedef struct { int8_t *q; float *s; } QTensor;

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, gs, shared, flags;
    float rope_theta, norm_eps;
} Config;
#define LLM_FLAG_CHAT 1

typedef struct {
    Config c;
    float *rms_att, *rms_ffn, *rms_final;
    QTensor tok, wcls;
    QTensor *wq, *wk, *wv, *wo, *w1, *w2, *w3;
    // run state
    float *x, *xb, *xb2, *hb, *hb2, *q, *att, *logits, *key_cache, *value_cache;
    QTensor xq, hq;
} Model;

typedef struct { char *str; int id; } TokenIndex;

typedef struct {
    char **vocab;
    float *scores;
    TokenIndex *sorted;
    int vocab_size, n_sorted;
    unsigned max_token_length;
    unsigned char byte_pieces[512];
} Tokenizer;

typedef struct { float prob; int index; } ProbIndex;

typedef struct {
    int vocab_size;
    ProbIndex *probindex;
    float temperature, topp;
    int topk;            // 0 = off
    float minp;          // 0 = off; drop tokens with p < minp * p_max
    float rep_penalty;   // 1 = off; applied to tokens in `hist`
    const int *hist;
    int nhist;
    uint8_t *seen;
    uint64_t rng;
} Sampler;

// Multi-turn chat in ChatML (<|im_start|>role\n...<|im_end|>), keeping the KV cache across turns.
typedef struct {
    int pos;           // tokens already in the KV cache
    int *hist;         // every token fed so far (for repetition penalty)
    int im_start, im_end;
    const char *system;
    int prefix_len;    // tokens of system prompt + example turns, computed once and reused
    int soft_max;      // after this many reply tokens, stop at the next sentence end (0 = off)
    int *turns;        // cache position where each remembered exchange starts
    int nturns, turn_cap;
    int forgotten;     // exchanges dropped by the last chat_send to make room
    void (*progress)(int done, int total);  // optional, called while reading (priming or a message)
} Chat;

// alloc: allocator for large buffers (KV cache etc). NULL => malloc.
typedef void *(*llm_alloc_fn)(size_t);

// buf must stay alive; on little-endian hosts it is byte-swapped in place.
const char *llm_load(Model *m, uint8_t *buf, size_t len, llm_alloc_fn alloc);
const char *tok_load(Tokenizer *t, uint8_t *buf, size_t len);
void sampler_init(Sampler *s, int vocab_size, float temperature, float topp, uint64_t seed);

float *llm_forward(Model *m, int token, int pos);  // returns the logits for the next token
void llm_feed(Model *m, int token, int pos);       // same, but skips the (expensive) logits
// Remove positions [from, to) from the KV cache, sliding [to, end) down to `from`.
void llm_forget(Model *m, int from, int to, int end);
void tok_encode(Tokenizer *t, const char *text, int bos, int eos, int *tokens, int *n);
const char *tok_decode(Tokenizer *t, int prev, int token);
int sample(Sampler *s, float *logits);

// Generate text. emit() receives each printable piece; stop() returning nonzero aborts.
// Returns number of generated tokens (excluding prompt).
int llm_generate(Model *m, Tokenizer *t, Sampler *s, const char *prompt, int steps,
                 void (*emit)(const char *piece, void *ud), int (*stop)(void *ud), void *ud);

void chat_init(Chat *c, Model *m, Tokenizer *t, const char *system);
void chat_reset(Chat *c);
// Prime the conversation with the system prompt and example exchanges (pairs of user, assistant
// strings, NULL-terminated). Runs the model over them once; chat_reset() then rewinds to this
// point for free because the KV cache for these positions is kept.
void chat_prime(Chat *c, Model *m, Tokenizer *t, const char *const *examples);
// Send a user message and stream the reply. When the context is full the oldest exchanges are
// forgotten (see Chat.forgotten). Returns tokens generated, 0 if stopped while still reading the
// message (which is then not remembered), or -1 if the message can never fit.
int chat_send(Chat *c, Model *m, Tokenizer *t, Sampler *s, const char *msg, int max_new,
              void (*emit)(const char *piece, void *ud), int (*stop)(void *ud), void *ud);
#ifdef AUTOTEST
void llm_selftest(void);
#endif

#endif
