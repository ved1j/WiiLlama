#!/usr/bin/env python3
"""Convert llama2.c checkpoints/tokenizers into WiiLlama's big-endian formats.

  convert.py model  <llama2c_model.bin> <out.bin>   -> int8 (Q8, grouped) model, big-endian
  convert.py tok    <llama2c_tokenizer.bin> <out.bin> -> tokenizer, big-endian
  convert.py hf     <hf_model_dir> <out_model.bin> <out_tok.bin> [ctx]
                    -> Llama/Mistral-architecture Hugging Face chat model (safetensors + tokenizer.model)

The Wii's Broadway CPU is big-endian PowerPC, so everything is pre-swapped here
and the Wii reads it in place with zero conversion. (Little-endian hosts swap at load.)
"""
import struct, sys
import numpy as np


def pick_group_size(*dims):
    for gs in (64, 32, 16, 8, 4, 2, 1):
        if all(d % gs == 0 for d in dims):
            return gs


def q8(w, gs):
    w = w.reshape(-1, gs).astype(np.float32)
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.round(w / scale[:, None]).clip(-127, 127).astype(np.int8)
    err = np.abs(q * scale[:, None] - w).max()
    return q.reshape(-1), scale.astype(np.float32), err


def convert_model(src, dst):
    raw = open(src, "rb").read()
    dim, hidden, L, nh, nkv, vocab, seq = struct.unpack("<7i", raw[:28])
    shared = vocab > 0
    vocab = abs(vocab)
    hs = dim // nh
    kv_dim = dim * nkv // nh
    f = np.frombuffer(raw, dtype="<f4", offset=28)
    off = 0

    def take(n, shape=None):
        nonlocal off
        a = f[off:off + n]
        off += n
        return a

    tok = take(vocab * dim)
    rms_att = take(L * dim)
    wq = take(L * dim * dim)
    wk = take(L * dim * kv_dim)
    wv = take(L * dim * kv_dim)
    wo = take(L * dim * dim)
    rms_ffn = take(L * dim)
    w1 = take(L * hidden * dim)
    w2 = take(L * dim * hidden)
    w3 = take(L * hidden * dim)
    rms_final = take(dim)
    take(seq * hs)  # legacy freq_cis_real + freq_cis_imag (seq*hs/2 each)
    wcls = None if shared else take(vocab * dim)

    gs = pick_group_size(dim, hidden, kv_dim)
    out = open(dst, "wb")
    out.write(b"WLM1")
    out.write(struct.pack(">10i", dim, hidden, L, nh, nkv, vocab, seq, gs, int(shared), 0))
    for a in (rms_att, rms_ffn, rms_final):
        out.write(a.astype(">f4").tobytes())

    worst = 0.0

    def wq8(a):
        nonlocal worst
        q, s, e = q8(a, gs)
        worst = max(worst, e)
        out.write(q.tobytes())
        pad = (-len(q)) % 4
        out.write(b"\0" * pad)
        out.write(s.astype(">f4").tobytes())

    wq8(tok)
    for big, per in ((wq, dim * dim), (wk, dim * kv_dim), (wv, dim * kv_dim), (wo, dim * dim),
                     (w1, hidden * dim), (w2, dim * hidden), (w3, hidden * dim)):
        for l in range(L):
            wq8(big[l * per:(l + 1) * per])
    if wcls is not None:
        wq8(wcls)
    size = out.tell()
    out.close()
    nparams = off - seq * hs
    print(f"{src}: dim={dim} hidden={hidden} layers={L} heads={nh}/{nkv} vocab={vocab} seq={seq}")
    print(f"  ~{nparams/1e6:.2f}M params, group={gs}, max quant err={worst:.5f} -> {dst} ({size/1e6:.1f} MB)")


def convert_tok(src, dst):
    raw = open(src, "rb").read()
    # vocab size is not stored; count entries
    p = 4
    entries = []
    while p < len(raw):
        score, n = struct.unpack("<fi", raw[p:p + 8])
        p += 8
        entries.append((score, raw[p:p + n]))
        p += n
    out = open(dst, "wb")
    out.write(b"WTK1")
    out.write(struct.pack(">ii", struct.unpack("<i", raw[:4])[0], len(entries)))
    for score, b in entries:
        out.write(struct.pack(">fi", score, len(b)))
        out.write(b)
    print(f"{src}: {len(entries)} tokens -> {dst}")


def read_safetensors(path):
    import json
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    out = {}
    dt = {"F32": "<f4", "F16": "<f2", "BF16": None}
    for k, v in hdr.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        buf = raw[8 + n + a: 8 + n + b]
        if v["dtype"] == "BF16":
            u = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
            arr = u.view(np.float32)
        else:
            arr = np.frombuffer(buf, dtype=dt[v["dtype"]]).astype(np.float32)
        out[k] = arr.reshape(v["shape"])
    return out


def convert_hf_tokenizer_json(d, tokdst, vocab):
    """HF 'fast' BPE with sentencepiece-style pieces (U+2581 spaces, <0xNN> byte fallback).
    BPE merges lowest rank first; scoring each merged token by -rank makes the greedy
    best-score merge loop in llm.c produce identical tokenizations."""
    import json
    t = json.load(open(f"{d}/tokenizer.json"))
    v = t["model"]["vocab"]
    special = {a["id"] for a in t.get("added_tokens", []) if a.get("special")}
    score = {}
    for r, mg in enumerate(t["model"]["merges"]):
        a, b = mg.split(" ") if isinstance(mg, str) else mg
        tok = a + b
        if tok in v and tok not in score: score[tok] = -float(r)
    inv = sorted(v.items(), key=lambda kv: kv[1])
    assert len(inv) == vocab and inv[-1][1] == vocab - 1
    toks = []
    for piece, i in inv:
        sc = -1e30 if i in special else score.get(piece, 0.0)
        toks.append((sc, piece.replace("\u2581", " ").encode("utf-8")))
    o = open(tokdst, "wb")
    o.write(b"WTK1"); o.write(struct.pack(">ii", max(len(b) for _, b in toks), len(toks)))
    for sc, b in toks: o.write(struct.pack(">fi", sc, len(b))); o.write(b)
    print(f"  tokenizer.json: {len(toks)} tokens, {len(score)} merge-scored, specials {sorted(special)} -> {tokdst}")


def convert_hf(d, dst, tokdst, ctx="512"):
    import json, math
    cfg = json.load(open(f"{d}/config.json")) if __import__("os").path.exists(f"{d}/config.json") else None
    W = read_safetensors(f"{d}/model.safetensors")
    dim = W["model.embed_tokens.weight"].shape[1]
    vocab = W["model.embed_tokens.weight"].shape[0]
    L = 1 + max(int(k.split(".")[2]) for k in W if k.startswith("model.layers."))
    hidden = W["model.layers.0.mlp.gate_proj.weight"].shape[0]
    kv_dim = W["model.layers.0.self_attn.k_proj.weight"].shape[0]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    theta = float(cfg.get("rope_theta", 10000.0))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    seq = int(ctx)
    shared = "lm_head.weight" not in W
    # group size: largest multiple of 4 (<=64) dividing every matmul input dimension
    g = math.gcd(dim, hidden)
    gs = max(x for x in range(4, 65, 4) if g % x == 0)

    def perm(w, heads, rows):  # HF rotate_half layout -> interleaved pairs (as llama2.c export does)
        return w.reshape(heads, 2, rows // heads // 2, dim).transpose(0, 2, 1, 3).reshape(rows, dim)

    lay = lambda name: [W[f"model.layers.{l}.{name}.weight"] for l in range(L)]
    out = open(dst, "wb")
    out.write(b"WLM2")
    out.write(struct.pack(">10i", dim, hidden, L, nh, nkv, vocab, seq, gs, int(shared), 1))  # flags: 1 = chat
    out.write(struct.pack(">2f", theta, eps))
    out.write(np.concatenate([w.reshape(-1) for w in lay("input_layernorm")]).astype(">f4").tobytes())
    out.write(np.concatenate([w.reshape(-1) for w in lay("post_attention_layernorm")]).astype(">f4").tobytes())
    out.write(W["model.norm.weight"].astype(">f4").tobytes())
    worst = 0.0

    def wq8(a):
        nonlocal worst
        q, s_, e = q8(a.reshape(-1), gs)
        worst = max(worst, e)
        out.write(q.tobytes()); out.write(b"\0" * ((-len(q)) % 4)); out.write(s_.astype(">f4").tobytes())

    wq8(W["model.embed_tokens.weight"])
    for w in lay("self_attn.q_proj"): wq8(perm(w, nh, dim))
    for w in lay("self_attn.k_proj"): wq8(perm(w, nkv, kv_dim))
    for w in lay("self_attn.v_proj"): wq8(w)
    for w in lay("self_attn.o_proj"): wq8(w)
    for w in lay("mlp.gate_proj"): wq8(w)
    for w in lay("mlp.down_proj"): wq8(w)
    for w in lay("mlp.up_proj"): wq8(w)
    if not shared: wq8(W["lm_head.weight"])
    size = out.tell(); out.close()
    nparams = sum(v.size for v in W.values())
    print(f"{d}: dim={dim} hidden={hidden} layers={L} heads={nh}/{nkv} vocab={vocab} theta={theta} eps={eps} ctx={seq}")
    print(f"  {nparams/1e6:.1f}M params, group={gs}, max quant err={worst:.5f} -> {dst} ({size/1e6:.1f} MB)")

    if not __import__("os").path.exists(f"{d}/tokenizer.model"):
        return convert_hf_tokenizer_json(d, tokdst, vocab)
    # tokenizer: sentencepiece pieces + added special tokens (excluded from text merges via score sentinel)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=f"{d}/tokenizer.model")
    added = json.load(open(f"{d}/added_tokens.json")) if __import__("os").path.exists(f"{d}/added_tokens.json") else {}
    toks = []
    for i in range(sp.get_piece_size()):
        t = sp.id_to_piece(i).replace("\u2581", " ")
        sc = sp.get_score(i)
        if i in (sp.bos_id(), sp.eos_id(), sp.unk_id()): sc = -1e30
        toks.append((sc, t.encode("utf-8")))
    for name, idx in sorted(added.items(), key=lambda kv: kv[1]):
        assert idx == len(toks)
        toks.append((-1e30, name.encode()))
    assert len(toks) == vocab, (len(toks), vocab)
    o = open(tokdst, "wb")
    o.write(b"WTK1"); o.write(struct.pack(">ii", max(len(b) for _, b in toks), len(toks)))
    for sc, b in toks: o.write(struct.pack(">fi", sc, len(b))); o.write(b)
    print(f"  tokenizer: {len(toks)} tokens -> {tokdst}  specials: {added}")


if __name__ == "__main__":
    {"model": convert_model, "tok": convert_tok, "hf": convert_hf}[sys.argv[1]](*sys.argv[2:])
