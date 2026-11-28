// WiiLlama engine. See llm.h. Inference math adapted from llama2.c (MIT, Andrej Karpathy).
#include "llm.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

// ---------------------------------------------------------------- endian
static int host_is_le(void) { uint32_t x = 1; return *(uint8_t *)&x == 1; }
static uint32_t bswap32(uint32_t v) {
    return (v >> 24) | ((v >> 8) & 0xff00) | ((v << 8) & 0xff0000) | (v << 24);
}
// read a big-endian int32 (no alignment assumption)
static int32_t rd_be32(const uint8_t *p) {
    return (int32_t)((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]);
}
static float *fix_floats(uint8_t *p, size_t n) {
    if (host_is_le()) {
        uint32_t *u = (uint32_t *)p;
        for (size_t i = 0; i < n; i++) u[i] = bswap32(u[i]);
    }
    return (float *)p;
}

// ---------------------------------------------------------------- loading
static void *xalloc(llm_alloc_fn a, size_t n) {
    void *p = a ? a(n) : malloc(n);
    if (p) memset(p, 0, n);
    return p;
}

typedef struct { uint8_t *p, *end; } Cursor;

static float *take_floats(Cursor *c, size_t n) {
    if (c->p + n * 4 > c->end) return NULL;
    float *f = fix_floats(c->p, n);
    c->p += n * 4;
    return f;
}

static int take_q(Cursor *c, QTensor *t, size_t n, int gs) {
    size_t pad = (4 - (n % 4)) % 4;
    if (c->p + n + pad > c->end) return 0;
    t->q = (int8_t *)c->p;
    c->p += n + pad;
    t->s = take_floats(c, n / gs);
    return t->s != NULL;
}

static QTensor *take_layers(Cursor *c, int L, size_t n, int gs) {
    QTensor *t = malloc(sizeof(QTensor) * L);
    for (int l = 0; l < L; l++)
        if (!take_q(c, &t[l], n, gs)) return NULL;
    return t;
}

const char *llm_load(Model *m, uint8_t *buf, size_t len, llm_alloc_fn alloc) {
    memset(m, 0, sizeof(*m));
    int v2 = len >= 52 && !memcmp(buf, "WLM2", 4);
    if (len < 44 || (!v2 && memcmp(buf, "WLM1", 4))) return "not a WiiLlama model (bad magic)";
    int *ci = (int *)&m->c;
    for (int i = 0; i < 10; i++) ci[i] = rd_be32(buf + 4 + 4 * i);
    Config *c = &m->c;
    c->rope_theta = 10000.0f;
    c->norm_eps = 1e-5f;
    if (v2) {
        uint32_t a = (uint32_t)rd_be32(buf + 44), b = (uint32_t)rd_be32(buf + 48);
        memcpy(&c->rope_theta, &a, 4);
        memcpy(&c->norm_eps, &b, 4);
    } else c->flags = 0;
    int kv_dim = c->dim * c->n_kv_heads / c->n_heads;
    Cursor cur = {buf + (v2 ? 52 : 44), buf + len};
    int L = c->n_layers, gs = c->gs;
    if (!(m->rms_att = take_floats(&cur, (size_t)L * c->dim))) return "truncated model";
    if (!(m->rms_ffn = take_floats(&cur, (size_t)L * c->dim))) return "truncated model";
    if (!(m->rms_final = take_floats(&cur, c->dim))) return "truncated model";
    if (!take_q(&cur, &m->tok, (size_t)c->vocab_size * c->dim, gs)) return "truncated model";
    size_t dd = (size_t)c->dim * c->dim, dk = (size_t)c->dim * kv_dim, dh = (size_t)c->dim * c->hidden_dim;
    if (!(m->wq = take_layers(&cur, L, dd, gs))) return "truncated model";
    if (!(m->wk = take_layers(&cur, L, dk, gs))) return "truncated model";
    if (!(m->wv = take_layers(&cur, L, dk, gs))) return "truncated model";
    if (!(m->wo = take_layers(&cur, L, dd, gs))) return "truncated model";
    if (!(m->w1 = take_layers(&cur, L, dh, gs))) return "truncated model";
    if (!(m->w2 = take_layers(&cur, L, dh, gs))) return "truncated model";
    if (!(m->w3 = take_layers(&cur, L, dh, gs))) return "truncated model";
    if (c->shared) m->wcls = m->tok;
    else if (!take_q(&cur, &m->wcls, (size_t)c->vocab_size * c->dim, gs)) return "truncated model";

    // run state
    int D = c->dim, H = c->hidden_dim;
    m->x = xalloc(alloc, D * 4);
    m->xb = xalloc(alloc, D * 4);
    m->xb2 = xalloc(alloc, D * 4);
    m->hb = xalloc(alloc, H * 4);
    m->hb2 = xalloc(alloc, H * 4);
    m->q = xalloc(alloc, D * 4);
    m->att = xalloc(alloc, (size_t)c->n_heads * c->seq_len * 4);
    m->logits = xalloc(alloc, (size_t)c->vocab_size * 4);
    m->key_cache = xalloc(alloc, (size_t)L * c->seq_len * kv_dim * 4);
    m->value_cache = xalloc(alloc, (size_t)L * c->seq_len * kv_dim * 4);
    m->xq.q = xalloc(alloc, D);
    m->xq.s = xalloc(alloc, D / gs * 4 + 4);
    m->hq.q = xalloc(alloc, H);
    m->hq.s = xalloc(alloc, H / gs * 4 + 4);
    if (!m->value_cache || !m->hq.s || !m->logits) return "out of memory for run state";
    return NULL;
}

// ---------------------------------------------------------------- math
static float g_eps = 1e-5f;
static void rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int j = 0; j < n; j++) ss += x[j] * x[j];
    ss = 1.0f / sqrtf(ss / n + g_eps);
    for (int j = 0; j < n; j++) o[j] = w[j] * (ss * x[j]);
}

static void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static void quantize(QTensor *qx, const float *x, int n, int gs) {
    for (int g = 0; g < n / gs; g++) {
        float wmax = 0.0f;
        for (int i = 0; i < gs; i++) { float v = fabsf(x[g * gs + i]); if (v > wmax) wmax = v; }
        float scale = wmax / 127.0f;
        qx->s[g] = scale;
        float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = 0; i < gs; i++) qx->q[g * gs + i] = (int8_t)roundf(x[g * gs + i] * inv);
    }
}

#ifdef GEKKO
// Broadway paired-single kernel (matmul_ps.S): int8 weights x float activations, gs == 32.
void matmul_q8_ps(float *xout, const float *x, const int8_t *w, const float *ws, int n, int d);
void matmul_q8_ps_g4(float *xout, const float *x, const int8_t *w, const float *ws, int n, int d, int gs);
#endif

// W (d,n) @ x (n,) -> xout (d,). Int8 x int8 dot products per group, scaled in float.
// xf is the unquantized activation, used by the Wii paired-single fast path.
static void matmul(float *xout, const QTensor *x, const float *xf, const QTensor *w, int n, int d, int gs) {
#ifdef GEKKO
    if (gs == 32) { matmul_q8_ps(xout, xf, w->q, w->s, n, d); return; }
    if ((gs & 3) == 0) { matmul_q8_ps_g4(xout, xf, w->q, w->s, n, d, gs); return; }
#endif
    (void)xf;
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        const int8_t *wr = w->q + (size_t)i * n;
        const float *ws = w->s + (size_t)i * n / gs;
        const int8_t *xq = x->q;
        for (int j = 0, g = 0; j < n; j += gs, g++) {
            int32_t iv = 0;
            for (int k = 0; k < gs; k += 4) {
                iv += (int32_t)xq[j + k] * wr[j + k] + (int32_t)xq[j + k + 1] * wr[j + k + 1]
                    + (int32_t)xq[j + k + 2] * wr[j + k + 2] + (int32_t)xq[j + k + 3] * wr[j + k + 3];
            }
            val += (float)iv * ws[g] * x->s[g];
        }
        xout[i] = val;
    }
}

float *llm_forward(Model *m, int token, int pos) {
    Config *c = &m->c;
    int D = c->dim, H = c->hidden_dim, gs = c->gs;
    int kv_dim = D * c->n_kv_heads / c->n_heads, kv_mul = c->n_heads / c->n_kv_heads;
    int hs = D / c->n_heads;
    float *x = m->x;
    g_eps = c->norm_eps;

    for (int i = 0; i < D; i++) {
        size_t k = (size_t)token * D + i;
        x[i] = m->tok.q[k] * m->tok.s[k / gs];
    }

    for (int l = 0; l < c->n_layers; l++) {
        rmsnorm(m->xb, x, m->rms_att + l * D, D);
        size_t loff = (size_t)l * c->seq_len * kv_dim;
        float *k = m->key_cache + loff + (size_t)pos * kv_dim;
        float *v = m->value_cache + loff + (size_t)pos * kv_dim;
        quantize(&m->xq, m->xb, D, gs);
        matmul(m->q, &m->xq, m->xb, &m->wq[l], D, D, gs);
        matmul(k, &m->xq, m->xb, &m->wk[l], D, kv_dim, gs);
        matmul(v, &m->xq, m->xb, &m->wv[l], D, kv_dim, gs);

        // RoPE
        for (int i = 0; i < D; i += 2) {
            int hd = i % hs;
            float freq = 1.0f / powf(c->rope_theta, hd / (float)hs);
            float val = pos * freq, fcr = cosf(val), fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1;
            for (int r = 0; r < rotn; r++) {
                float *vec = r == 0 ? m->q : k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i] = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        // multi-head attention
        float isq = 1.0f / sqrtf((float)hs);
        for (int h = 0; h < c->n_heads; h++) {
            float *q = m->q + h * hs;
            float *att = m->att + (size_t)h * c->seq_len;
            for (int t = 0; t <= pos; t++) {
                float *kt = m->key_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * hs;
                float score = 0.0f;
                for (int i = 0; i < hs; i++) score += q[i] * kt[i];
                att[t] = score * isq;
            }
            softmax(att, pos + 1);
            float *xb = m->xb + h * hs;
            memset(xb, 0, hs * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *vt = m->value_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * hs;
                float a = att[t];
                for (int i = 0; i < hs; i++) xb[i] += a * vt[i];
            }
        }
        quantize(&m->xq, m->xb, D, gs);
        matmul(m->xb2, &m->xq, m->xb, &m->wo[l], D, D, gs);
        for (int i = 0; i < D; i++) x[i] += m->xb2[i];

        // FFN (SwiGLU)
        rmsnorm(m->xb, x, m->rms_ffn + l * D, D);
        quantize(&m->xq, m->xb, D, gs);
        matmul(m->hb, &m->xq, m->xb, &m->w1[l], D, H, gs);
        matmul(m->hb2, &m->xq, m->xb, &m->w3[l], D, H, gs);
        for (int i = 0; i < H; i++) {
            float a = m->hb[i];
            m->hb[i] = a * (1.0f / (1.0f + expf(-a))) * m->hb2[i];
        }
        quantize(&m->hq, m->hb, H, gs);
        matmul(m->xb, &m->hq, m->hb, &m->w2[l], H, D, gs);
        for (int i = 0; i < D; i++) x[i] += m->xb[i];
    }

    rmsnorm(x, x, m->rms_final, D);
    quantize(&m->xq, x, D, gs);
    matmul(m->logits, &m->xq, x, &m->wcls, D, c->vocab_size, gs);
    return m->logits;
}

// ---------------------------------------------------------------- tokenizer
static int cmp_tok(const void *a, const void *b) {
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

const char *tok_load(Tokenizer *t, uint8_t *buf, size_t len) {
    memset(t, 0, sizeof(*t));
    if (len < 12 || memcmp(buf, "WTK1", 4)) return "bad tokenizer";
    t->max_token_length = rd_be32(buf + 4);
    t->vocab_size = rd_be32(buf + 8);
    for (int i = 0; i < 256; i++) { t->byte_pieces[i * 2] = (unsigned char)i; t->byte_pieces[i * 2 + 1] = 0; }
    t->vocab = malloc(sizeof(char *) * t->vocab_size);
    t->scores = malloc(sizeof(float) * t->vocab_size);
    t->sorted = malloc(sizeof(TokenIndex) * t->vocab_size);
    if (!t->vocab || !t->scores || !t->sorted) return "out of memory (tokenizer)";
    const uint8_t *p = buf + 12, *end = buf + len;
    for (int i = 0; i < t->vocab_size; i++) {
        if (p + 8 > end) return "truncated tokenizer";
        uint32_t sb = (uint32_t)rd_be32(p);
        memcpy(&t->scores[i], &sb, 4);
        int n = rd_be32(p + 4);
        p += 8;
        if (p + n > end) return "truncated tokenizer";
        t->vocab[i] = malloc(n + 1);
        memcpy(t->vocab[i], p, n);
        t->vocab[i][n] = 0;
        p += n;
        if (t->scores[i] > -1e20f) {  // control/special tokens never come from plain text
            t->sorted[t->n_sorted].str = t->vocab[i];
            t->sorted[t->n_sorted].id = i;
            t->n_sorted++;
        }
    }
    qsort(t->sorted, t->n_sorted, sizeof(TokenIndex), cmp_tok);
    return NULL;
}

static int str_lookup(const char *s, Tokenizer *t) {
    TokenIndex key = {(char *)s, 0};
    TokenIndex *r = bsearch(&key, t->sorted, t->n_sorted, sizeof(TokenIndex), cmp_tok);
    return r ? r->id : -1;
}

static int hexval(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    return -1;
}

const char *tok_decode(Tokenizer *t, int prev, int token) {
    const char *piece = t->vocab[token];
    if (prev == 1 && piece[0] == ' ') piece++;  // BOS strips leading space
    // raw byte tokens look like <0x0A>
    if (piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>' && piece[6] == 0) {
        int hi = hexval(piece[3]), lo = hexval(piece[4]);
        if (hi >= 0 && lo >= 0) piece = (const char *)t->byte_pieces + (hi * 16 + lo) * 2;
    }
    return piece;
}

void tok_encode(Tokenizer *t, const char *text, int bos, int eos, int *tokens, int *n) {
    char *buf = malloc(t->max_token_length * 2 + 3);
    size_t len = 0;
    *n = 0;
    if (bos) tokens[(*n)++] = 1;
    if (text[0] != '\0') {
        int sp = str_lookup(" ", t);
        if (sp >= 0) tokens[(*n)++] = sp;
    }
    for (const char *c = text; *c; c++) {
        if ((*c & 0xC0) != 0x80) len = 0;
        buf[len++] = *c;
        buf[len] = 0;
        if ((*(c + 1) & 0xC0) == 0x80 && len < 4) continue;
        int id = str_lookup(buf, t);
        if (id != -1) tokens[(*n)++] = id;
        else for (size_t i = 0; i < len; i++) tokens[(*n)++] = (unsigned char)buf[i] + 3;
        len = 0;
    }
    // greedy BPE merges by score
    for (;;) {
        float best = -1e10f;
        int best_id = -1, best_idx = -1;
        for (int i = 0; i < *n - 1; i++) {
            snprintf(buf, t->max_token_length * 2 + 3, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(buf, t);
            if (id != -1 && t->scores[id] > best) { best = t->scores[id]; best_id = id; best_idx = i; }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < *n - 1; i++) tokens[i] = tokens[i + 1];
        (*n)--;
    }
    if (eos) tokens[(*n)++] = 2;
    free(buf);
}

// ---------------------------------------------------------------- sampler
void sampler_init(Sampler *s, int vocab_size, float temperature, float topp, uint64_t seed) {
    s->vocab_size = vocab_size;
    s->temperature = temperature;
    s->topp = topp;
    s->rng = seed ? seed : 0x2545F4914F6CDD1DULL;
    s->topk = 0;
    s->minp = 0.0f;
    s->rep_penalty = 1.0f;
    s->hist = NULL;
    s->nhist = 0;
    if (!s->probindex) s->probindex = malloc(sizeof(ProbIndex) * vocab_size);
    if (!s->seen) s->seen = malloc(vocab_size);
}

static uint32_t rnd_u32(uint64_t *st) {
    *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27;
    return (uint32_t)((*st * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rnd_f32(uint64_t *st) { return (rnd_u32(st) >> 8) / 16777216.0f; }

static int cmp_prob(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob, pb = ((const ProbIndex *)b)->prob;
    return pa > pb ? -1 : pa < pb ? 1 : 0;
}

int sample(Sampler *s, float *logits) {
    int n = s->vocab_size;
    if (s->rep_penalty != 1.0f && s->hist && s->nhist) {  // HF-style repetition penalty
        memset(s->seen, 0, n);
        for (int i = 0; i < s->nhist; i++) {
            int id = s->hist[i];
            if (id < 0 || id >= n || s->seen[id]) continue;
            s->seen[id] = 1;
            logits[id] = logits[id] > 0 ? logits[id] / s->rep_penalty : logits[id] * s->rep_penalty;
        }
    }
    if (s->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    if (s->topk > 0 && s->topk < n) {  // keep only the k largest logits
        float *tk = (float *)s->probindex;  // scratch: a min-heap would be faster; k is small
        int k = s->topk;
        for (int i = 0; i < k; i++) tk[i] = -1e30f;
        for (int i = 0; i < n; i++) {
            float v = logits[i];
            if (v <= tk[k - 1]) continue;
            int j = k - 1;
            while (j > 0 && tk[j - 1] < v) { tk[j] = tk[j - 1]; j--; }
            tk[j] = v;
        }
        float kth = tk[k - 1];
        for (int i = 0; i < n; i++) if (logits[i] < kth) logits[i] = -1e30f;
    }
    for (int i = 0; i < n; i++) logits[i] /= s->temperature;
    softmax(logits, n);
    if (s->minp > 0) {  // min-p: renormalize over tokens with p >= minp * max
        float mx = 0, sum = 0;
        for (int i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
        float cut = s->minp * mx;
        for (int i = 0; i < n; i++) { if (logits[i] < cut) logits[i] = 0; sum += logits[i]; }
        for (int i = 0; i < n; i++) logits[i] /= sum;
    }
    float coin = rnd_f32(&s->rng);
    if (s->topp <= 0.0f || s->topp >= 1.0f) {
        float cdf = 0.0f;
        for (int i = 0; i < n; i++) { cdf += logits[i]; if (coin < cdf) return i; }
        return n - 1;
    }
    // top-p (nucleus): only sort candidates that could possibly be in the nucleus
    float cutoff = (1.0f - s->topp) / (n - 1);
    int n0 = 0;
    for (int i = 0; i < n; i++)
        if (logits[i] >= cutoff) { s->probindex[n0].index = i; s->probindex[n0].prob = logits[i]; n0++; }
    qsort(s->probindex, n0, sizeof(ProbIndex), cmp_prob);
    float cum = 0.0f;
    int last = n0 - 1;
    for (int i = 0; i < n0; i++) { cum += s->probindex[i].prob; if (cum > s->topp) { last = i; break; } }
    float r = coin * cum, cdf = 0.0f;
    for (int i = 0; i <= last; i++) { cdf += s->probindex[i].prob; if (r < cdf) return s->probindex[i].index; }
    return s->probindex[last].index;
}

// ---------------------------------------------------------------- generation
int llm_generate(Model *m, Tokenizer *t, Sampler *s, const char *prompt, int steps,
                 void (*emit)(const char *, void *), int (*stop)(void *), void *ud) {
    if (steps <= 0 || steps > m->c.seq_len) steps = m->c.seq_len;
    int *ptoks = malloc(sizeof(int) * (strlen(prompt) + 3));
    int np = 0;
    tok_encode(t, prompt, 1, 0, ptoks, &np);
    int token = ptoks[0], pos = 0, generated = 0;
    while (pos < steps) {
        float *logits = llm_forward(m, token, pos);
        int next = pos < np - 1 ? ptoks[pos + 1] : sample(s, logits);
        if (pos >= np - 1) generated++;
        pos++;
        if (next == 1) break;  // BOS = end of story
        const char *piece = tok_decode(t, token, next);
        if (piece[0] && !(piece[1] == 0 && !isprint((unsigned char)piece[0]) && !isspace((unsigned char)piece[0])))
            emit(piece, ud);
        token = next;
        if (stop && stop(ud)) break;
    }
    free(ptoks);
    return generated;
}

// ---------------------------------------------------------------- chat (ChatML)
void chat_init(Chat *c, Model *m, Tokenizer *t, const char *system) {
    memset(c, 0, sizeof(*c));
    c->hist = malloc(sizeof(int) * m->c.seq_len);
    c->im_end = t->vocab_size - 2;
    c->im_start = t->vocab_size - 1;
    for (int i = 0; i < t->vocab_size; i++) {  // look the specials up by name if present
        if (!strcmp(t->vocab[i], "<|im_end|>")) c->im_end = i;
        if (!strcmp(t->vocab[i], "<|im_start|>")) c->im_start = i;
    }
    c->system = system;
    c->pending = -1;
}

void chat_reset(Chat *c) {
    c->pos = c->prefix_len;
    c->pending = -1;
}

// append an encoded text segment (gets the sentencepiece dummy-prefix space, like HF does per segment)
static int seg(Tokenizer *t, const char *text, int *out) {
    int n = 0;
    tok_encode(t, text, 0, 0, out, &n);
    return n;
}

static int fits(Chat *c, Model *m, int n) { return c->pos + n < m->c.seq_len; }

static int feed_total;
static int feed(Chat *c, Model *m, const int *toks, int n) {
    if (!fits(c, m, n)) return 0;
    for (int i = 0; i < n; i++) {
        c->hist[c->pos] = toks[i];
        llm_forward(m, toks[i], c->pos++);
        if (c->progress && feed_total) c->progress(c->pos, feed_total);
    }
    return 1;
}

void chat_prime(Chat *c, Model *m, Tokenizer *t, const char *const *ex) {
    char buf[1024];
    int toks[512], n;
    // count tokens first so progress can be reported
    feed_total = 0;
    if (c->system) { snprintf(buf, sizeof buf, "system\n%s", c->system); feed_total += seg(t, buf, toks) + 4; }
    for (int i = 0; ex && ex[i] && ex[i + 1]; i += 2) {
        snprintf(buf, sizeof buf, "user\n%s", ex[i]); feed_total += seg(t, buf, toks) + 4;
        snprintf(buf, sizeof buf, "assistant\n%s", ex[i + 1]); feed_total += seg(t, buf, toks) + 4;
    }
    c->pos = 0;
    c->prefix_len = 0;
    if (c->system) {
        n = 0;
        toks[n++] = c->im_start;
        snprintf(buf, sizeof buf, "system\n%s", c->system);
        n += seg(t, buf, toks + n);
        toks[n++] = c->im_end;
        n += seg(t, "\n", toks + n);
        feed(c, m, toks, n);
    }
    for (int i = 0; ex && ex[i] && ex[i + 1]; i += 2) {
        n = 0;
        toks[n++] = c->im_start;
        snprintf(buf, sizeof buf, "user\n%s", ex[i]);
        n += seg(t, buf, toks + n);
        toks[n++] = c->im_end;
        n += seg(t, "\n", toks + n);
        toks[n++] = c->im_start;
        snprintf(buf, sizeof buf, "assistant\n%s", ex[i + 1]);
        n += seg(t, buf, toks + n);
        toks[n++] = c->im_end;
        n += seg(t, "\n", toks + n);
        feed(c, m, toks, n);
    }
    c->prefix_len = c->pos;
    feed_total = 0;
}

int chat_send(Chat *c, Model *m, Tokenizer *t, Sampler *s, const char *msg, int max_new,
              void (*emit)(const char *, void *), int (*stop)(void *), void *ud) {
    size_t cap = strlen(msg) + strlen(c->system ? c->system : "") + 64;
    int *toks = malloc(sizeof(int) * cap);
    char *buf = malloc(strlen(msg) + strlen(c->system ? c->system : "") + 32);
    int n = 0;
    if (c->pos == 0 && c->system && !c->prefix_len) {
        toks[n++] = c->im_start;
        sprintf(buf, "system\n%s", c->system);
        n += seg(t, buf, toks + n);
        toks[n++] = c->im_end;
        n += seg(t, "\n", toks + n);
    } else if (c->pos > c->prefix_len) {  // close the previous assistant turn
        toks[n++] = c->im_end;
        n += seg(t, "\n", toks + n);
    }
    toks[n++] = c->im_start;
    sprintf(buf, "user\n%s", msg);
    n += seg(t, buf, toks + n);
    toks[n++] = c->im_end;
    n += seg(t, "\n", toks + n);
    toks[n++] = c->im_start;
    n += seg(t, "assistant\n", toks + n);
    free(buf);
    // need room for the prompt plus a reasonable reply
    if (!fits(c, m, n + 48)) { free(toks); return -1; }
    // forward all but the last prompt token; the last one produces the first reply logits
    feed(c, m, toks, n - 1);
    int token = toks[n - 1], generated = 0, prev = -1;
    int reply_start = c->pos;  // first position of the reply (for n-gram blocking)
    free(toks);
    c->pending = -1;
    while (generated < max_new && fits(c, m, 2)) {
        c->hist[c->pos] = token;
        float *logits = llm_forward(m, token, c->pos++);
        s->hist = c->hist + c->prefix_len;
        s->nhist = c->pos - c->prefix_len;
        // no-repeat-ngram (size 4) within the reply: ban tokens that would repeat an earlier 4-gram
        int *h = c->hist, p = c->pos;
        if (p - reply_start >= 4)
            for (int i = reply_start; i + 3 < p; i++)
                if (h[i] == h[p - 3] && h[i + 1] == h[p - 2] && h[i + 2] == h[p - 1]) logits[h[i + 3]] = -1e30f;
        int next = sample(s, logits);
        if (next == c->im_end || next == 2 || next == c->im_start) break;
        generated++;
        const char *piece = tok_decode(t, prev < 0 ? 1 : prev, next);  // first piece: drop leading space
        prev = next;
        if (piece[0] && !(piece[1] == 0 && (unsigned char)piece[0] >= 0x80)) emit(piece, ud);
        token = next;
        if (stop && stop(ud)) { token = -1; break; }
        if (c->soft_max && generated >= c->soft_max) {  // wrap up at the end of a sentence
            size_t pl = strlen(piece);
            char last = pl ? piece[pl - 1] : 0;
            if (last == '.' || last == '!' || last == '?') {
                c->hist[c->pos] = token;
                llm_forward(m, token, c->pos++);
                token = -1;  // already in the cache
                break;
            }
        }
    }
    // the last sampled content token still needs to go into the KV cache for the next turn
    if (token >= 0 && generated > 0 && fits(c, m, 1)) {
        c->hist[c->pos] = token;
        llm_forward(m, token, c->pos++);
    }
    return generated;
}
