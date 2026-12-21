#!/usr/bin/env python3
"""Generate the teeth atlas used by RealisticPortraitStage's WebGL shader.

Pure standard-library PNG encoder (no PIL/numpy needed).

Layout (1024x512, top-down V, matching UNPACK_FLIP_Y_WEBGL=0):
  - upper arch: V in [0.07, 0.40]
  - open gap  : V in [0.40, 0.60]  (transparent — space between upper/lower teeth)
  - lower arch: V in [0.60, 0.93]

Tweak the constants below to change tooth count, height or density.
"""
import math
import struct
import zlib

W, H = 1024, 512
N_TEETH = 12                  # density: more teeth per arch
MARGIN_X = 26                 # horizontal padding (px)
FILL = 0.975                  # fraction of a slot occupied by a tooth (rest = interproximal gap)
UPPER_TOP, UPPER_BOT = 0.15, 0.35   # upper arch vertical band (normalized)
LOWER_TOP, LOWER_BOT = 0.65, 0.85   # lower arch vertical band (normalized)


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def tooth_params(d):
    """(width weight, taper, cusp) by distance from arch centre."""
    if d < 1.0:
        return 1.00, 0.10, 0.02   # central incisor: wide, flat incisal edge
    if d < 2.0:
        return 0.88, 0.14, 0.06   # lateral incisor
    if d < 3.0:
        return 0.78, 0.22, 0.18   # canine: narrower, pointed
    if d < 4.0:
        return 0.85, 0.12, 0.10   # premolar
    return 0.95, 0.06, 0.04       # molar: square


def build_arch(height, slot_px, flip=False):
    """Return (rows, total_width) for one full arch, teeth centred in each slot."""
    tw = N_TEETH * slot_px
    th = int(round(height))
    centre = (N_TEETH - 1) / 2.0
    rows = []
    for iy in range(th):
        row = bytearray(tw * 4)
        row_v = (iy + 0.5) / th
        v = 1.0 - row_v if flip else row_v  # v: 0 = gum end, 1 = incisal edge
        for i in range(N_TEETH):
            d = abs(i - centre)
            width_w, taper, cusp = tooth_params(d)
            seed = i * 7 + 3
            x0 = i * slot_px
            for px in range(slot_px):
                u = (px + 0.5) / slot_px
                half = 0.5 * width_w * FILL * (1.0 - taper * v)
                vlim = 1.0 - cusp * (abs(u - 0.5) * 2.0) ** 1.5
                du = abs(u - 0.5)
                edge = half - du
                if edge <= 0 or v > vlim:
                    continue
                a = min(1.0, edge / 0.02)
                a *= min(1.0, (vlim - v) / 0.03)
                a *= min(1.0, v / 0.02)
                if a <= 0:
                    continue
                r, g, b = 192.0, 176.0, 158.0
                gs = (1.0 - v) ** 2 * 0.20
                r -= 34 * gs; g -= 42 * gs; b -= 38 * gs
                inc = v ** 3 * 0.10
                r += 10 * inc; g += 11 * inc; b += 14 * inc
                hi = math.exp(-((u - 0.42) / 0.18) ** 2) * 0.10
                r += 16 * hi; g += 16 * hi; b += 13 * hi
                prox = max(0.0, 1.0 - min(u, 1.0 - u) / 0.12) ** 2 * 0.14
                r -= 34 * prox; g -= 34 * prox; b -= 30 * prox
                jitter = ((seed * 37) % 7 - 3) * 0.006
                r *= 1.0 + jitter; g *= 1.0 + jitter; b *= 1.0 + jitter
                di = (x0 + px) * 4
                row[di] = int(clamp(r / 255.0, 0, 1) * 255)
                row[di + 1] = int(clamp(g / 255.0, 0, 1) * 255)
                row[di + 2] = int(clamp(b / 255.0, 0, 1) * 255)
                row[di + 3] = int(a * 255)
        rows.append(bytes(row))
    return rows, tw


def paste(buf, rows, x0, y0):
    tw = len(rows[0]) // 4
    for iy, src in enumerate(rows):
        y = y0 + iy
        if y < 0 or y >= H:
            continue
        for ix in range(tw):
            x = x0 + ix
            if x < 0 or x >= W:
                continue
            s = src[ix * 4:ix * 4 + 4]
            sa = s[3]
            if sa == 0:
                continue
            d = (y * W + x) * 4
            da = buf[d + 3]
            if da == 0:
                buf[d:d + 4] = s
            else:
                outa = sa + da * (255 - sa) / 255.0
                for c in range(3):
                    buf[d + c] = int((s[c] * sa + buf[d + c] * da * (255 - sa) / 255.0) / outa)
                buf[d + 3] = int(outa)


def write_png(path, buf):
    raw = b''.join(b'\x00' + buf[y * W * 4:(y + 1) * W * 4] for y in range(H))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 6, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 9))
    png += chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


def main(path='public/teeth-atlas.png'):
    buf = bytearray(W * H * 4)
    slot_px = int(round((W - 2 * MARGIN_X) / N_TEETH))
    upper_h = (UPPER_BOT - UPPER_TOP) * H
    lower_h = (LOWER_BOT - LOWER_TOP) * H

    upper, uw = build_arch(upper_h, slot_px, flip=False)   # gum at top, incisal at bottom
    lower, lw = build_arch(lower_h, slot_px, flip=True)    # incisal at top, gum at bottom
    x0 = (W - uw) // 2
    paste(buf, upper, x0, int(UPPER_TOP * H))
    paste(buf, lower, x0, int(LOWER_TOP * H))
    write_png(path, buf)
    print(f'wrote {path}: upper V[{UPPER_TOP},{UPPER_BOT}] lower V[{LOWER_TOP},{LOWER_BOT}] N={N_TEETH} slot={slot_px}px')


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else 'public/teeth-atlas.png')
