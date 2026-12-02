"""A small corpus-trained byte-level BPE tokenizer for education.

This intentionally demonstrates the merge algorithm; it is not GPT-2's
pretrained tokenizer or a drop-in replacement for tiktoken.
"""
from collections import Counter


def train_byte_bpe(text: str, vocab_size: int = 300) -> dict:
    if not isinstance(text, str) or not text or len(text) > 4000:
        raise ValueError("Enter non-empty text containing at most 4000 characters.")
    if not 257 <= vocab_size <= 512:
        raise ValueError("Vocabulary size must be between 257 and 512.")
    original = text.encode("utf-8")
    sequence = list(original)
    vocabulary = {index: bytes([index]) for index in range(256)}
    merges = []

    while len(vocabulary) < vocab_size and len(sequence) > 1:
        counts = Counter(zip(sequence, sequence[1:]))
        if not counts:
            break
        pair, frequency = max(counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1]))
        if frequency < 2:
            break
        new_id = len(vocabulary)
        vocabulary[new_id] = vocabulary[pair[0]] + vocabulary[pair[1]]
        merged = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(sequence[index])
                index += 1
        sequence = merged
        merges.append({
            "merge_number": len(merges) + 1,
            "left_id": pair[0],
            "right_id": pair[1],
            "new_token_id": new_id,
            "frequency": int(frequency),
            "token_hex": vocabulary[new_id].hex(),
            "token_preview": vocabulary[new_id].decode("utf-8", errors="replace"),
        })

    decoded_bytes = b"".join(vocabulary[token_id] for token_id in sequence)
    try:
        decoded_text = decoded_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError("The byte-level tokenizer produced invalid UTF-8.") from exc
    tokens = []
    for position, token_id in enumerate(sequence):
        token_bytes = vocabulary[token_id]
        preview = token_bytes.decode("utf-8", errors="replace")
        if "\ufffd" in preview:
            preview = "0x" + token_bytes.hex()
        tokens.append({
            "position": position,
            "token_id": token_id,
            "token": preview,
            "bytes_hex": token_bytes.hex(),
            "byte_length": len(token_bytes),
        })
    return {
        "input_text": text,
        "decoded_text": decoded_text,
        "round_trip_exact": decoded_text == text,
        "original_byte_count": len(original),
        "token_count": len(sequence),
        "vocabulary_size": len(vocabulary),
        "requested_vocabulary_size": vocab_size,
        "merge_count": len(merges),
        "compression_ratio": round(len(original) / max(1, len(sequence)), 4),
        "tokens": tokens,
        "merges": merges,
        "method": "Corpus-trained byte-level Byte Pair Encoding (BPE)",
        "note": "This tokenizer learns merges from the supplied text and round-trips its UTF-8 bytes. It is an educational BPE implementation, not GPT-2's pretrained vocabulary, regex pre-tokenizer, merge ranks or token IDs.",
    }
