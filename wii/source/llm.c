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
    if (D / c->n_heads > 2 * 128) return "model heads are too large";
    if (!m->key_cache || !m->value_cache || !m->hq.s || !m->logits) return "out of memory for run state";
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
#ifdef GEKKO
    if ((gs & 3) == 0) return;  // the paired-single kernels read the float activations directly
#endif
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
void matmul_q8_ps_x4(float *xout, const float *x, const int8_t *w, const float *ws, int n, int d, int gs);
void att_dot_ps(float *out, const float *q, const float *k, int stride_bytes, int hs, int count);
void att_mix_ps(float *out, const float *a, const float *v, int stride_bytes, int hs, int count);
#endif

// W (d,n) @ x (n,) -> xout (d,). Int8 x int8 dot products per group, scaled in float.
// xf is the unquantized activation, used by the Wii paired-single fast path.
static void matmul(float *xout, const QTensor *x, const float *xf, const QTensor *w, int n, int d, int gs) {
#ifdef GEKKO
    if ((gs & 3) == 0) {
        int d4 = d & ~3;  // four rows at a time, then any leftovers one by one
        matmul_q8_ps_x4(xout, xf, w->q, w->s, n, d4, gs);
        if (d4 < d) {
            const int8_t *wq = w->q + (size_t)d4 * n;
            const float *ws = w->s + (size_t)d4 * (n / gs);
            if (gs == 32) matmul_q8_ps(xout + d4, xf, wq, ws, n, d - d4);
            else matmul_q8_ps_g4(xout + d4, xf, wq, ws, n, d - d4, gs);
        }
        return;
    }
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

// out[t] = dot(q, k[t]) * scale for t < count
static void att_dot(float *out, const float *q, const float *k, int stride, int hs, int count) {
#ifdef GEKKO
    att_dot_ps(out, q, k, stride * 4, hs, count);
#else
    for (int t = 0; t < count; t++, k += stride) {
        float score = 0.0f;
        for (int i = 0; i < hs; i++) score += q[i] * k[i];
        out[t] = score;
    }
#endif
}

// out += sum_t a[t] * v[t]
static void att_mix(float *out, const float *a, const float *v, int stride, int hs, int count) {
#ifdef GEKKO
    att_mix_ps(out, a, v, stride * 4, hs, count);
#else
    for (int t = 0; t < count; t++, v += stride)
        for (int i = 0; i < hs; i++) out[i] += a[t] * v[i];
#endif
}

// cos/sin of the rotary angle of each pair of a head, for a (possibly negative) position offset
#define MAX_HEAD_PAIRS 128
static void rope_table(const Config *c, int pos, float *cs, float *sn) {
    int hs = c->dim / c->n_heads;
    for (int j = 0; j < hs / 2; j++) {
        float a = pos * (1.0f / powf(c->rope_theta, 2 * j / (float)hs));
        cs[j] = cosf(a);
        sn[j] = sinf(a);
    }
}
static void rope_apply(float *vec, int n, int hs, const float *cs, const float *sn) {
    for (int h = 0; h < n; h += hs)
        for (int j = 0; j < hs / 2; j++) {
            float *p = vec + h + 2 * j, v0 = p[0], v1 = p[1];
            p[0] = v0 * cs[j] - v1 * sn[j];
            p[1] = v0 * sn[j] + v1 * cs[j];
        }
}

static float *forward(Model *m, int token, int pos, int want_logits) {
    Config *c = &m->c;
    int D = c->dim, H = c->hidden_dim, gs = c->gs;
    int kv_dim = D * c->n_kv_heads / c->n_heads, kv_mul = c->n_heads / c->n_kv_heads;
    int hs = D / c->n_heads;
    float *x = m->x;
    g_eps = c->norm_eps;
    float rcos[MAX_HEAD_PAIRS], rsin[MAX_HEAD_PAIRS];
    rope_table(c, pos, rcos, rsin);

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

        rope_apply(m->q, D, hs, rcos, rsin);
        rope_apply(k, kv_dim, hs, rcos, rsin);

        // multi-head attention
        float isq = 1.0f / sqrtf((float)hs);
        for (int h = 0; h < c->n_heads; h++) {
            float *q = m->q + h * hs;
            float *att = m->att + (size_t)h * c->seq_len;
            size_t hoff = loff + (h / kv_mul) * hs;
            att_dot(att, q, m->key_cache + hoff, kv_dim, hs, pos + 1);
            for (int t = 0; t <= pos; t++) att[t] *= isq;
            softmax(att, pos + 1);
            float *xb = m->xb + h * hs;
            memset(xb, 0, hs * sizeof(float));
            att_mix(xb, att, m->value_cache + hoff, kv_dim, hs, pos + 1);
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

    if (!want_logits) return NULL;  // reading a prompt: the output layer is ~40% of the work
    rmsnorm(x, x, m->rms_final, D);
    quantize(&m->xq, x, D, gs);
    matmul(m->logits, &m->xq, x, &m->wcls, D, c->vocab_size, gs);
    return m->logits;
}
float *llm_forward(Model *m, int token, int pos) { return forward(m, token, pos, 1); }
void llm_feed(Model *m, int token, int pos) { forward(m, token, pos, 0); }

void llm_forget(Model *m, int from, int to, int end) {
    Config *c = &m->c;
    int kv_dim = c->dim * c->n_kv_heads / c->n_heads, hs = c->dim / c->n_heads, n = end - to;
    float cs[MAX_HEAD_PAIRS], sn[MAX_HEAD_PAIRS];
    rope_table(c, from - to, cs, sn);  // keys carry their position: rotate them back to the new one
    for (int l = 0; l < c->n_layers; l++) {
        float *k = m->key_cache + (size_t)l * c->seq_len * kv_dim, *v = m->value_cache + (size_t)l * c->seq_len * kv_dim;
        memmove(k + (size_t)from * kv_dim, k + (size_t)to * kv_dim, (size_t)n * kv_dim * sizeof(float));
        memmove(v + (size_t)from * kv_dim, v + (size_t)to * kv_dim, (size_t)n * kv_dim * sizeof(float));
        for (int t = from; t < from + n; t++) rope_apply(k + (size_t)t * kv_dim, kv_dim, hs, cs, sn);
    }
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

// Temperature + min-p + top-p over the k largest logits. Never touches the rest of the vocabulary
// again, which saves a 32k-entry softmax per token.
static int sample_topk(Sampler *s, const float *logits) {
    ProbIndex *c = s->probindex;  // sorted, largest first
    int n = s->vocab_size, k = 0;
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (k == s->topk && v <= c[k - 1].prob) continue;
        int j = k < s->topk ? k++ : k - 1;
        while (j > 0 && c[j - 1].prob < v) { c[j] = c[j - 1]; j--; }
        c[j].prob = v;
        c[j].index = i;
    }
    float mx = c[0].prob, sum = 0.0f;
    for (int i = 0; i < k; i++) { c[i].prob = expf((c[i].prob - mx) / s->temperature); sum += c[i].prob; }
    if (s->minp > 0)  // relative to the best token, whose weight is 1 here
        while (k > 1 && c[k - 1].prob < s->minp) sum -= c[--k].prob;
    float keep = s->topp > 0.0f && s->topp < 1.0f ? s->topp * sum : sum, cum = 0.0f;
    int last = k - 1;
    for (int i = 0; i < k; i++) { cum += c[i].prob; if (cum > keep) { last = i; break; } }
    float r = rnd_f32(&s->rng) * cum, cdf = 0.0f;
    for (int i = 0; i <= last; i++) { cdf += c[i].prob; if (r < cdf) return c[i].index; }
    return c[last].index;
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
    if (s->topk > 0 && s->topk < n) return sample_topk(s, logits);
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
        int next;
        if (pos < np - 1) { llm_feed(m, token, pos); next = ptoks[pos + 1]; }
        else next = sample(s, llm_forward(m, token, pos));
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
    c->turn_cap = m->c.seq_len / 8 + 1;
    c->turns = malloc(sizeof(int) * c->turn_cap);
    c->im_end = t->vocab_size - 2;
    c->im_start = t->vocab_size - 1;
    for (int i = 0; i < t->vocab_size; i++) {  // look the specials up by name if present
        if (!strcmp(t->vocab[i], "<|im_end|>")) c->im_end = i;
        if (!strcmp(t->vocab[i], "<|im_start|>")) c->im_start = i;
    }
    c->system = system;
}

void chat_reset(Chat *c) {
    c->pos = c->prefix_len;
    c->nturns = 0;
}

// append an encoded text segment (gets the sentencepiece dummy-prefix space, like HF does per segment)
static int seg(Tokenizer *t, const char *text, int *out) {
    int n = 0;
    tok_encode(t, text, 0, 0, out, &n);
    return n;
}

// <|im_start|>role\ntext<|im_end|>\n   (the closing part is left out when `open`)
static int block(Chat *c, Tokenizer *t, const char *role, const char *text, int open, int *out) {
    char *buf = malloc(strlen(role) + strlen(text) + 2);
    int n = 0;
    sprintf(buf, "%s\n%s", role, text);
    out[n++] = c->im_start;
    n += seg(t, buf, out + n);
    if (!open) {
        out[n++] = c->im_end;
        n += seg(t, "\n", out + n);
    }
    free(buf);
    return n;
}
// upper bound on the tokens block() writes
static size_t block_cap(const char *text) { return strlen(text) + 32; }

static int fits(Chat *c, Model *m, int n) { return c->pos + n < m->c.seq_len; }

// Read tokens into the KV cache. If stop() asks to abort, rewinds and returns 0.
static int feed(Chat *c, Model *m, const int *toks, int n, int (*stop)(void *), void *ud) {
    int start = c->pos;
    if (!fits(c, m, n)) return 0;
    for (int i = 0; i < n; i++) {
        c->hist[c->pos] = toks[i];
        llm_feed(m, toks[i], c->pos++);
        if (c->progress) c->progress(i + 1, n);
        if (stop && stop(ud)) { c->pos = start; return 0; }
    }
    return 1;
}

void chat_prime(Chat *c, Model *m, Tokenizer *t, const char *const *ex) {
    size_t cap = block_cap(c->system ? c->system : "");
    for (int i = 0; ex && ex[i]; i++) cap += block_cap(ex[i]);
    int *toks = malloc(sizeof(int) * cap), n = 0;
    if (c->system) n += block(c, t, "system", c->system, 0, toks);
    for (int i = 0; ex && ex[i] && ex[i + 1]; i += 2) {
        n += block(c, t, "user", ex[i], 0, toks + n);
        n += block(c, t, "assistant", ex[i + 1], 0, toks + n);
    }
    c->pos = 0;
    feed(c, m, toks, n, NULL, NULL);
    c->prefix_len = c->pos;
    c->nturns = 0;
    free(toks);
}

// Forget the oldest exchange, sliding everything after it down.
static void forget_oldest(Chat *c, Model *m) {
    int from = c->turns[0];
    if (c->nturns == 1) {
        c->pos = from;
    } else {
        int d = c->turns[1] - from;
        llm_forget(m, from, from + d, c->pos);
        memmove(c->hist + from, c->hist + from + d, sizeof(int) * (c->pos - from - d));
        c->pos -= d;
        for (int i = 1; i < c->nturns; i++) c->turns[i - 1] = c->turns[i] - d;
    }
    c->nturns--;
    c->forgotten++;
}

// Start a new exchange: make room for `need` tokens, close the previous reply, then read `toks`.
static int begin_turn(Chat *c, Model *m, Tokenizer *t, const int *toks, int n, int need,
                      int (*stop)(void *), void *ud) {
    int close[8], nc = 0;
    close[nc++] = c->im_end;
    nc += seg(t, "\n", close + nc);
    c->forgotten = 0;
    if (c->prefix_len + nc + need >= m->c.seq_len) return -1;
    while (c->nturns && (!fits(c, m, nc + need) || c->nturns == c->turn_cap)) forget_oldest(c, m);
    int start = c->pos;
    void (*progress)(int, int) = c->progress;
    c->progress = NULL;
    if (c->nturns) feed(c, m, close, nc, NULL, NULL);
    c->progress = progress;
    c->turns[c->nturns++] = c->pos;
    if (feed(c, m, toks, n, stop, ud)) return 1;
    c->pos = start;
    c->nturns--;
    return 0;
}

int chat_send(Chat *c, Model *m, Tokenizer *t, Sampler *s, const char *msg, int max_new,
              void (*emit)(const char *, void *), int (*stop)(void *), void *ud) {
    int *toks = malloc(sizeof(int) * (block_cap(msg) + block_cap("")));
    int n = block(c, t, "user", msg, 0, toks);
    n += block(c, t, "assistant", "", 1, toks + n);
    // read all but the last prompt token; the last one produces the first reply logits
    int token = toks[n - 1];
    int r = begin_turn(c, m, t, toks, n - 1, n + max_new + 2, stop, ud);
    free(toks);
    if (r <= 0) return r;
    int generated = 0, prev = -1;
    int reply_start = c->pos;  // first position of the reply (for n-gram blocking)
    while (generated < max_new && fits(c, m, 2)) {
        c->hist[c->pos] = token;
        float *logits = llm_forward(m, token, c->pos++);
        token = -1;  // in the cache now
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
        prev = token = next;
        if (piece[0] && !(piece[1] == 0 && (unsigned char)piece[0] >= 0x80)) emit(piece, ud);
        if (stop && stop(ud)) break;
        if (c->soft_max && generated >= c->soft_max) {  // wrap up at the end of a sentence
            size_t pl = strlen(piece);
            char last = pl ? piece[pl - 1] : 0;
            if (last == '.' || last == '!' || last == '?') break;
        }
    }
    // the last sampled token still needs to go into the KV cache for the next turn
    if (token >= 0 && fits(c, m, 1)) {
        c->hist[c->pos] = token;
        llm_feed(m, token, c->pos++);
    }
    return generated;
}

#if defined(AUTOTEST) && defined(GEKKO)
// Check every assembly kernel against plain C, including odd row/timestep counts and guard values.
void llm_selftest(void) {
    enum { N = 416, R = 11 };
    static float x[N] __attribute__((aligned(32))), ws[N * R / 4], out[R + 1], kv[R * 104 + 8], mix[64];
    static int8_t w[N * R];
    unsigned r = 1;
    float worst = 0;
    int bad = 0;
    for (int i = 0; i < N; i++) { r = r * 1103515245 + 12345; x[i] = ((int)(r >> 16 & 1023) - 512) / 100.0f; }
    for (int i = 0; i < N * R; i++) { r = r * 1103515245 + 12345; w[i] = (int8_t)(r >> 16); }
    for (int i = 0; i < N * R / 4; i++) { r = r * 1103515245 + 12345; ws[i] = (r >> 16 & 1023) / 5000.0f; }
    for (int i = 0; i < R * 104 + 8; i++) { r = r * 1103515245 + 12345; kv[i] = ((int)(r >> 16 & 1023) - 512) / 300.0f; }
#define CHECK(a, b, scale) do { float e = fabsf((a) - (b)) / (scale); if (e > worst) worst = e; if (!(e < 1e-4f)) bad++; } while (0)
    static const int gss[] = {32, 52, 8, 4};
    for (int g = 0; g < 4; g++)
        for (int d = 1; d <= R; d++) {
            int gs = gss[g];
            QTensor q = {w, ws};
            out[d] = 1234.5f;
            matmul(out, &q, x, &q, N, d, gs);
            if (out[d] != 1234.5f) bad++;
            for (int i = 0; i < d; i++) {
                float v = 0, mag = 1;
                for (int j = 0; j < N; j++) { float p = w[i * N + j] * x[j] * ws[(i * N + j) / gs]; v += p; mag += fabsf(p); }
                CHECK(out[i], v, mag);
            }
        }
    for (int hs = 2; hs <= 48; hs += 2)
        for (int n = 1; n <= R; n++) {
            out[n] = 1234.5f;
            att_dot(out, x, kv, 104, hs, n);
            if (out[n] != 1234.5f) bad++;
            for (int i = 0; i < 64; i++) mix[i] = i;
            att_mix(mix, x, kv, 104, hs, n);
            for (int t = 0; t < n; t++) { float v = 0; for (int i = 0; i < hs; i++) v += x[i] * kv[t * 104 + i]; CHECK(out[t], v, 50.0f); }
            for (int i = 0; i < 64; i++) { float v = i; if (i < hs) for (int t = 0; t < n; t++) v += x[t] * kv[t * 104 + i]; CHECK(mix[i], v, 50.0f); }
        }
    printf("kernel selftest: %s (worst relative error %g)\n", bad ? "FAILED" : "ok", worst);
}
#endif
