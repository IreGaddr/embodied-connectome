"""The corpus: FineWeb-Edu (HuggingFaceFW/fineweb-edu, sample/10BT, ODC-BY), streamed.

Nothing is held whole in memory. A parquet shard is read a record batch at a time; the word
pieces are a byte-level BPE learnt from the first documents; every document is written as its
pieces followed by the end-of-text piece into flat uint16 files read later through memory maps:

  data/corpus/tokenizer.json     the word pieces (shared by the Embodied Connectome and the
                                 transformer, so their bits are counted over the same pieces)
  data/corpus/train.bin          the training stream
  data/corpus/val.bin            documents held out (one in a hundred, by a hash of the text)
  data/corpus/meta.json          counts: documents, pieces and UTF-8 bytes of each split

    python -m ec.data tokenizer --shard data/corpus/raw/sample/10BT/000_00000.parquet
    python -m ec.data tokenize  --shard data/corpus/raw/sample/10BT/000_00000.parquet
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
VOCAB = 16384
END = "<|endoftext|>"


def documents(shard, batch_rows=2048):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(shard)
    for batch in f.iter_batches(batch_size=batch_rows, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if text:
                yield text


def held_out(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()[0] % 100 == 0


def train_tokenizer(shard, out, text_bytes=400_000_000):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[END], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)

    def sample():
        seen = 0
        for text in documents(shard):
            if held_out(text):
                continue
            seen += len(text.encode("utf-8"))
            yield text
            if seen >= text_bytes:
                return

    tok.train_from_iterator(sample(), trainer=trainer)
    tok.save(str(out))
    print(f"wrote {out}: {tok.get_vocab_size()} pieces")


def load_tokenizer(path=None):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path or CORPUS / "tokenizer.json"))


def tokenize(shard, out_dir, max_train_tokens=None, batch_docs=4096):
    tok = load_tokenizer(out_dir / "tokenizer.json")
    end = tok.token_to_id(END)
    files = {s: open(out_dir / f"{s}.bin.part", "wb") for s in ("train", "val")}
    counts = {s: {"documents": 0, "tokens": 0, "bytes": 0} for s in files}
    pending = []

    def flush():
        enc = tok.encode_batch([t for t, _ in pending])
        for (text, split), e in zip(pending, enc):
            ids = np.asarray(e.ids + [end], dtype=np.uint16)
            files[split].write(ids.tobytes())
            c = counts[split]
            c["documents"] += 1
            c["tokens"] += len(ids)
            c["bytes"] += len(text.encode("utf-8"))
        pending.clear()

    for text in documents(shard):
        pending.append((text, "val" if held_out(text) else "train"))
        if len(pending) >= batch_docs:
            flush()
            if counts["train"]["documents"] % (batch_docs * 25) < batch_docs:
                print(f"  {counts['train']['tokens'] / 1e6:.0f} M training pieces", flush=True)
            if max_train_tokens and counts["train"]["tokens"] >= max_train_tokens:
                break
    if pending:
        flush()
    for s, f in files.items():
        f.close()
        os.replace(out_dir / f"{s}.bin.part", out_dir / f"{s}.bin")
    meta = {"shard": str(shard), "vocab": tok.get_vocab_size(), "end": end, "splits": counts}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def tokenize_more(shard, out_dir, batch_docs=4096):
    """Another shard's documents added to the training stream (its one-in-a-hundred held-out
    documents are left out, so nothing of the held-out set's kind is trained on twice)."""
    tok = load_tokenizer(out_dir / "tokenizer.json")
    end = tok.token_to_id(END)
    m = json.loads((out_dir / "meta.json").read_text())
    if str(shard) in m.get("more_shards", []):
        print(f"{shard} is in already")
        return
    added = {"documents": 0, "tokens": 0, "bytes": 0}
    pending = []
    with open(out_dir / "train.bin", "ab") as f:
        def flush():
            for text, e in zip(pending, tok.encode_batch(pending)):
                ids = np.asarray(e.ids + [end], dtype=np.uint16)
                f.write(ids.tobytes())
                added["documents"] += 1
                added["tokens"] += len(ids)
                added["bytes"] += len(text.encode("utf-8"))
            pending.clear()
        for text in documents(shard):
            if held_out(text):
                continue
            pending.append(text)
            if len(pending) >= batch_docs:
                flush()
        if pending:
            flush()
    for k in added:
        m["splits"]["train"][k] += added[k]
    m.setdefault("more_shards", []).append(str(shard))
    (out_dir / "meta.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


def stream(split="train"):
    return np.memmap(CORPUS / f"{split}.bin", dtype=np.uint16, mode="r")


def meta():
    return json.loads((CORPUS / "meta.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tokenizer", "tokenize", "more", "align"])
    ap.add_argument("--shard", default="")
    ap.add_argument("--max-train-tokens", type=int, default=0)
    a = ap.parse_args()
    CORPUS.mkdir(parents=True, exist_ok=True)
    if a.what == "tokenizer":
        train_tokenizer(a.shard, CORPUS / "tokenizer.json")
    elif a.what == "tokenize":
        tokenize(Path(a.shard), CORPUS, a.max_train_tokens or None)
    elif a.what == "more":
        tokenize_more(Path(a.shard), CORPUS)
    else:
        align("val")
        align("train")



# --- thought-aligned streams ---
#
# Both models are taught from (and scored on) a stream in which every document starts a new
# thought: after a document's end piece, end pieces fill out its last thought. The fill is
# fixed by the rule (everything after the first end piece in a 24-piece thought is fill), so it
# carries no information and is never scored or counted.

THOUGHT = 24


def align(split, chunk=50_000_000):
    src = stream(split)
    end = meta()["end"]
    out_path = CORPUS / f"{split}_aligned.bin"
    written = 0
    with open(str(out_path) + ".part", "wb") as f:
        carry = np.zeros(0, np.uint16)
        for at in range(0, len(src), chunk):
            block = np.concatenate([carry, np.asarray(src[at:at + chunk])])
            ends = np.nonzero(block == end)[0]
            if len(ends) == 0:
                carry = block
                continue
            last = ends[-1] + 1
            docs, carry = block[:last], block[last:]
            starts = np.concatenate([[0], ends[:-1] + 1])
            lengths = ends + 1 - starts
            padded = ((lengths + THOUGHT - 1) // THOUGHT) * THOUGHT
            out = np.full(int(padded.sum()), end, np.uint16)
            dest = np.concatenate([[0], np.cumsum(padded)[:-1]])
            # place each document at its destination
            idx = np.repeat(dest - starts, lengths) + np.arange(len(docs))
            out[idx] = docs
            f.write(out.tobytes())
            written += len(out)
        if len(carry):
            n = ((len(carry) + 1 + THOUGHT - 1) // THOUGHT) * THOUGHT
            out = np.full(n, end, np.uint16)
            out[:len(carry)] = carry
            f.write(out.tobytes())
            written += n
    os.replace(str(out_path) + ".part", out_path)
    print(f"{split}: {len(src)} pieces -> {written} aligned ({100.0 * (written / len(src) - 1):.2f} % fill)")


def fill_mask(tokens, end=0):
    """True where a piece is fill (after the first end piece of its thought). tokens [..., n*24]."""
    t = tokens.reshape(*tokens.shape[:-1], -1, THOUGHT)
    is_end = t == end
    seen = is_end.cumsum(-1)
    fill = (seen - is_end.to(seen.dtype)) > 0
    return fill.reshape(tokens.shape)


def aligned(split="train"):
    return np.memmap(CORPUS / f"{split}_aligned.bin", dtype=np.uint16, mode="r")


if __name__ == "__main__":
    sys.exit(main())
