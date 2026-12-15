"""Convert exact UTF-8 messages to payload bits and decode received bytes.

Messages below the supported 640-bit minimum receive disclosed application
padding. This padding differs from LDPC filler. The receiver knows the byte
count as framing metadata; it never uses the original text to repair bits.
"""

from pathlib import Path

import numpy as np

MIN_PAYLOAD_BITS = 640
MAX_TEXT_BYTES = 16384


def load_sample_text():
    """Load the meaningful 1,250-byte example from the examples folder.

    Returns:
        str: Sample text representing exactly 10,000 bits without padding.
    """
    return (
        Path(__file__).resolve().parent.parent / "examples" / "message_10000_bits.txt"
    ).read_text(encoding="utf-8")


def text_to_payload(text):
    """Encode exact UTF-8 bytes and disclose short-message zero padding.

    Args:
        text (str): Nonempty message, at most MAX_TEXT_BYTES UTF-8 bytes.

    Returns:
        tuple: Binary payload and metadata with original text, byte count,
            text-bit count, payload-bit count, and application-padding count.

    Raises:
        ValueError: If the text is empty, invalid UTF-8, or too large.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a nonempty message containing visible text.")
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("The message must be valid UTF-8 text.") from exc
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError(f"The message exceeds the {MAX_TEXT_BYTES:,}-byte limit.")
    content = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    payload = np.pad(content, (0, max(0, MIN_PAYLOAD_BITS - len(content))))
    return payload, dict(
        original=text,
        encoding="UTF-8",
        text_bytes=len(raw),
        text_bits=len(content),
        payload_bits=len(payload),
        padding_bits=len(payload) - len(content),
        framing="UTF-8 byte count is known receiver framing metadata; "
        "short-message zero padding is part of the payload, not LDPC filler.",
    )


def payload_to_text(payload, byte_length):
    """Decode received payload bytes without repairing corrupted text.

    Args:
        payload (np.ndarray): Binary received payload, including any padding.
        byte_length (int): Known message length from the framing metadata.

    Returns:
        dict: Text, UTF-8 validity, and actual received bytes as hexadecimal.
            Invalid UTF-8 uses replacement characters and valid_utf8=False.
    """
    bits = np.asarray(payload)
    if not isinstance(byte_length, int) or not 0 < byte_length <= MAX_TEXT_BYTES:
        raise ValueError("Invalid message byte count.")
    if (
        bits.ndim != 1
        or len(bits) < byte_length * 8
        or not np.all((bits == 0) | (bits == 1))
    ):
        raise ValueError("The recovered payload is too short or is not binary.")
    raw = np.packbits(bits[: byte_length * 8].astype(np.uint8)).tobytes()
    try:
        text = raw.decode("utf-8")
        valid = True
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        valid = False
    return dict(text=text, valid_utf8=valid, bytes_hex=raw.hex())
