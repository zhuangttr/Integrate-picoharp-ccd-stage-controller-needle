"""Pure-Python ISO/IEC 18004 QR Code encoder (Byte mode, ECC Level L, Versions 1..10).

Zero third-party dependencies — returns a boolean module matrix or grayscale uint8 image
directly usable by QImage / PIL / OpenCV.
"""

from __future__ import annotations

import numpy as np

# Version table for ECC Level L (versions 1..10):
# (total_codewords, ec_per_block, num_blocks_g1, data_cw_g1, num_blocks_g2, data_cw_g2, align_centers)
_VERSION_TABLE: dict[int, tuple[int, int, int, int, int, int, tuple[int, ...]]] = {
    1: (26, 7, 1, 19, 0, 0, ()),
    2: (44, 10, 1, 34, 0, 0, (6, 18)),
    3: (70, 15, 1, 55, 0, 0, (6, 22)),
    4: (100, 20, 1, 80, 0, 0, (6, 26)),
    5: (134, 26, 1, 108, 0, 0, (6, 30)),
    6: (172, 18, 2, 68, 0, 0, (6, 34)),
    7: (196, 20, 2, 78, 0, 0, (6, 22, 38)),
    8: (242, 24, 2, 97, 0, 0, (6, 24, 42)),
    9: (292, 30, 2, 116, 0, 0, (6, 26, 46)),
    10: (346, 18, 2, 68, 2, 69, (6, 28, 50)),
}

# GF(256) with primitive polynomial 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_compute_ec(data: list[int], ec_count: int) -> list[int]:
    gen = _rs_generator_poly(ec_count)
    rem = [0] * ec_count
    for b in data:
        factor = b ^ rem[0]
        rem = rem[1:] + [0]
        if factor != 0:
            for i in range(ec_count):
                rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def _format_bits_l(mask: int) -> int:
    # ECC L format indicator = 01 (bits 4..3), mask = 3 bits (bits 2..0)
    data = (0b01 << 3) | (mask & 0x7)
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    bits = ((data << 10) | rem) ^ 0x5412
    return bits & 0x7FFF


def _version_bits(version: int) -> int:
    rem = version
    for _ in range(12):
        rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
    return (version << 12) | rem


def _select_version(byte_len: int) -> int:
    for v in range(1, 11):
        _tot, _ec, nb1, dc1, nb2, dc2, _al = _VERSION_TABLE[v]
        cap_cw = nb1 * dc1 + nb2 * dc2
        len_bits = 8 if v <= 9 else 16
        avail_bytes = (cap_cw * 8 - 4 - len_bits) // 8
        if byte_len <= avail_bytes:
            return v
    raise ValueError(f"Payload too long for QR v1..10 ({byte_len} bytes).")


def encode_qr_matrix(text: str) -> np.ndarray:
    """Encode UTF-8 text into a boolean QR matrix (True = dark module, without quiet zone)."""
    raw = text.encode("utf-8")
    ver = _select_version(len(raw))
    _tot, ec_len, nb1, dc1, nb2, dc2, align = _VERSION_TABLE[ver]
    data_cw_total = nb1 * dc1 + nb2 * dc2

    bits: list[int] = []

    def _push(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    _push(0b0100, 4)  # Byte mode
    _push(len(raw), 8 if ver <= 9 else 16)
    for b in raw:
        _push(b, 8)

    cap_bits = data_cw_total * 8
    term = min(4, cap_bits - len(bits))
    _push(0, term)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes = [
        sum(bits[i + k] << (7 - k) for k in range(8))
        for i in range(0, len(bits), 8)
    ]
    pad_cycle = (0xEC, 0x11)
    pi = 0
    while len(data_bytes) < data_cw_total:
        data_bytes.append(pad_cycle[pi & 1])
        pi += 1

    # Split into RS blocks and interleave
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    offset = 0
    for _ in range(nb1):
        blk = data_bytes[offset : offset + dc1]
        offset += dc1
        data_blocks.append(blk)
        ec_blocks.append(_rs_compute_ec(blk, ec_len))
    for _ in range(nb2):
        blk = data_bytes[offset : offset + dc2]
        offset += dc2
        data_blocks.append(blk)
        ec_blocks.append(_rs_compute_ec(blk, ec_len))

    codewords: list[int] = []
    max_dc = max(len(b) for b in data_blocks)
    for i in range(max_dc):
        for blk in data_blocks:
            if i < len(blk):
                codewords.append(blk[i])
    for i in range(ec_len):
        for ec in ec_blocks:
            codewords.append(ec[i])

    # Build function-pattern grid
    size = 17 + 4 * ver
    grid = np.zeros((size, size), dtype=np.bool_)
    is_func = np.zeros((size, size), dtype=np.bool_)

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r, c] = val
            is_func[r, c] = True

    def _draw_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < size and 0 <= cc < size:
                    d = max(abs(dr - 3), abs(dc - 3))
                    _set_func(rr, cc, d != 2 and d != 4)

    _draw_finder(0, 0)
    _draw_finder(0, size - 7)
    _draw_finder(size - 7, 0)

    # Timing patterns
    for i in range(8, size - 8):
        _set_func(6, i, (i % 2) == 0)
        _set_func(i, 6, (i % 2) == 0)

    # Alignment patterns
    for r in align:
        for c in align:
            if (r == 6 and c == 6) or (r == 6 and c == size - 7) or (r == size - 7 and c == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    _set_func(r + dr, c + dc, max(abs(dr), abs(dc)) != 1)

    # Reserve format info & dark module
    for i in range(9):
        if i != 6:
            _set_func(8, i, False)
            _set_func(i, 8, False)
    for i in range(8):
        _set_func(8, size - 1 - i, False)
        _set_func(size - 1 - i, 8, False)
    _set_func(size - 8, 8, True)

    # Version info (v >= 7)
    if ver >= 7:
        vb = _version_bits(ver)
        for i in range(18):
            bit = bool((vb >> i) & 1)
            a = size - 11 + (i % 3)
            b = i // 3
            _set_func(a, b, bit)
            _set_func(b, a, bit)

    # Place data bits in zigzag columns
    stream_bits: list[bool] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            stream_bits.append(bool((cw >> shift) & 1))

    bit_idx = 0
    col = size - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r, c]:
                    val = stream_bits[bit_idx] if bit_idx < len(stream_bits) else False
                    grid[r, c] = val
                    bit_idx += 1
        upward = not upward
        col -= 2

    # Choose lowest-penalty mask (0..7)
    def _mask_cond(m: int, r: int, c: int) -> bool:
        if m == 0:
            return (r + c) % 2 == 0
        if m == 1:
            return r % 2 == 0
        if m == 2:
            return c % 3 == 0
        if m == 3:
            return (r + c) % 3 == 0
        if m == 4:
            return ((r // 2) + (c // 3)) % 2 == 0
        if m == 5:
            return ((r * c) % 2) + ((r * c) % 3) == 0
        if m == 6:
            return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
        return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0

    def _apply_format(mat: np.ndarray, mask: int) -> None:
        fb = _format_bits_l(mask)
        # Around top-left finder
        coords1 = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
                   (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
        coords2 = [(size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
                   (size - 5, 8), (size - 6, 8), (size - 7, 8),
                   (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
                   (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1)]
        for i in range(15):
            bit = bool((fb >> (14 - i)) & 1)
            r1, c1 = coords1[i]
            r2, c2 = coords2[i]
            mat[r1, c1] = bit
            mat[r2, c2] = bit

    best_mat: np.ndarray | None = None
    best_pen = 1 << 30
    for m in range(8):
        cand = grid.copy()
        for r in range(size):
            for c in range(size):
                if not is_func[r, c] and _mask_cond(m, r, c):
                    cand[r, c] = not cand[r, c]
        _apply_format(cand, m)
        # Fast balance + 2x2 block penalty heuristic
        dark = int(np.sum(cand))
        ratio_pen = abs(dark * 20 - size * size * 10)
        blk = (cand[:-1, :-1] == cand[:-1, 1:]) & (cand[:-1, :-1] == cand[1:, :-1]) & (cand[:-1, :-1] == cand[1:, 1:])
        pen = ratio_pen + int(np.sum(blk)) * 3
        if pen < best_pen:
            best_pen = pen
            best_mat = cand

    assert best_mat is not None
    return best_mat


def render_qr_grayscale(text: str, module_px: int = 8, border_modules: int = 4) -> np.ndarray:
    """Render QR code as a uint8 grayscale image (0=black, 255=white) with quiet zone."""
    mat = encode_qr_matrix(text)
    padded = np.pad(mat, pad_width=border_modules, mode="constant", constant_values=False)
    img = np.where(padded, np.uint8(0), np.uint8(255))
    scale = max(1, int(module_px))
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
