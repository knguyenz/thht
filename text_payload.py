"""UTF-8 text framing for Demo 2, independent of the NR coding algorithms.

Only messages shorter than the supported 640-bit minimum receive explicit
application padding. The byte count is known framing metadata in this demo;
it is not inferred from, or corrected using, the original message contents.
"""
from pathlib import Path
import numpy as np

MIN_PAYLOAD_BITS = 640
MAX_TEXT_BYTES = 16384


def load_sample_text():
    """Read the meaningful 1,250-byte sample without adding a trailing newline."""
    return Path(__file__).with_name('sample_message.txt').read_text(encoding='utf-8')


def text_to_payload(text):
    """Preserve exact UTF-8 bytes and report any short-message padding."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Enter a nonempty message containing visible text.')
    try:
        raw = text.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise ValueError('The message must be valid UTF-8 text.') from exc
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError(f'The message exceeds the {MAX_TEXT_BYTES:,}-byte limit.')
    content = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    payload = np.pad(content, (0, max(0, MIN_PAYLOAD_BITS-len(content))))
    return payload, dict(original=text, encoding='UTF-8', text_bytes=len(raw),
                         text_bits=len(content), payload_bits=len(payload),
                         padding_bits=len(payload)-len(content),
                         framing='UTF-8 byte count is known receiver framing metadata; '
                                 'short-message zero padding is part of the payload, not LDPC filler.')


def payload_to_text(payload, byte_length):
    """Decode only received bits; invalid UTF-8 is visibly replaced and flagged."""
    bits = np.asarray(payload)
    if not isinstance(byte_length, int) or not 0 < byte_length <= MAX_TEXT_BYTES:
        raise ValueError('Invalid message byte count.')
    if bits.ndim != 1 or len(bits) < byte_length*8 or not np.all((bits == 0) | (bits == 1)):
        raise ValueError('The recovered payload is too short or is not binary.')
    raw = np.packbits(bits[:byte_length*8].astype(np.uint8)).tobytes()
    try:
        text = raw.decode('utf-8')
        valid = True
    except UnicodeDecodeError:
        text = raw.decode('utf-8', errors='replace')
        valid = False
    return dict(text=text, valid_utf8=valid, bytes_hex=raw.hex())
