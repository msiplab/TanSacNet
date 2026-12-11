"""Generate the logo of TanSacNet

A sphere, standing for a manifold, with three tangent planes floating over
their points of tangency.

This script saves the following files to docs/images:

    tansacnet_icon.png       640x640 icon (e.g., for File Exchange)
    tansacnet_logo.png       horizontal logo for light backgrounds
    tansacnet_logo_dark.png  horizontal logo for dark backgrounds

Usage:

    python3 docs/tansacnet_logo.py

Requirements: Python 3.10, NumPy, Google Chrome or Chromium (headless, with
access to Google Fonts for the typeface Old Standard TT)

Copyright (c) 2026, Shogo MURAMATSU, All rights reserved.
"""
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np

COLOR = {'z': (0x2F, 0x79, 0xBD), 'x': (0x4B, 0x8A, 0x3A), 'y': (0xC8, 0x5A, 0x18)}
BACKGROUND = {False: '#FFFFFF', True: '#161A22'}
FOREGROUND = {False: '#111111', True: '#F4F4F2'}
FONT = "'Old Standard TT', 'Latin Modern Roman', Georgia, serif"
PAGE = ('<!doctype html><html><head><meta charset="utf-8">'
        '<link href="https://fonts.googleapis.com/css2?family=Old+Standard+TT&display=swap" rel="stylesheet">'
        '<style>body{{margin:0;background:transparent}}svg{{display:block}}</style></head>'
        '<body>{}</body></html>')


def hexcolor(c):
    return '#%02X%02X%02X' % tuple(c)


def view(direction):
    """Orthographic projection onto the screen seen from the direction"""
    v = np.array(direction, float)
    v /= np.linalg.norm(v)
    r = np.cross([0, 0, 1], v)
    r /= np.linalg.norm(r)
    u = np.cross(v, r)
    return v, (lambda p: np.array([p @ r, -(p @ u)]))


def polygon(points, fill, opacity, extra=''):
    pts = ' '.join(f'{a:.4f},{b:.4f}' for a, b in points)
    return f'<polygon points="{pts}" fill="{fill}" fill-opacity="{opacity:.2f}" {extra}/>'


NAME = 'TanSacNet'
ICON = (154, 170, 98)   # position and scale of the graphic in the icon
LOGO = (106, 106, 66)   # position and scale of the graphic in the logo
NTHETA, NPHI = 9, 16    # numbers of tiles in latitude and longitude
GAP = 0.84              # size of a tile relative to its cell
# colatitude and longitude (deg) of the point of tangency, height and half size of the plane
PLANES = [('x', (82, 0), 1.20, 0.30), ('z', (30, 20), 1.24, 0.33), ('y', (60, 74), 1.18, 0.28)]


def sphere(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def graphic(dark=False):
    direction, proj = view([1.0, 0.68, 0.95])
    thetas = np.linspace(0, np.pi, NTHETA + 1)
    phis = np.linspace(0, 2 * np.pi, NPHI + 1)
    opacity = 0.22 if dark else 0.18
    # tiles of the visible hemisphere from back to front, colored by the dominant axis
    tiles = []
    for i in range(1, NTHETA):
        for j in range(NPHI):
            corners = [sphere(thetas[a], phis[b]) for a, b in [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]]
            center = sum(corners) / 4
            normal = center / np.linalg.norm(center)
            if normal @ direction < 0.02:
                continue
            corners = [center + GAP * (p - center) for p in corners]
            tiles.append((normal @ direction, [proj(p) for p in corners], COLOR['xyz'[int(np.argmax(normal))]]))
    tiles.sort(key=lambda t: t[0])
    shapes = [polygon(points, hexcolor(color), opacity) for _, points, color in tiles]
    # polar cap
    center = np.array([0, 0, np.cos(thetas[1])])
    cap = [sphere(thetas[1], phi) for phi in np.linspace(0, 2 * np.pi, 48, endpoint=False)]
    shapes.append(polygon([proj(center + 0.8 * (p - center)) for p in cap], hexcolor(COLOR['z']), opacity))
    # tangent planes with their shadows on the sphere
    for axis, (theta, phi), height, halfsize in PLANES:
        point = sphere(np.deg2rad(theta), np.deg2rad(phi))
        e1 = np.cross([0, 0, 1], point)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(point, e1)

        def square(h, r):
            return [proj(h * point + r * (a * e1 + b * e2)) for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]

        shapes.append(polygon(square(1.0, 0.92 * halfsize), '#0E1420', 0.45 if dark else 0.22))
        shapes.append(polygon(square(height, halfsize), hexcolor(COLOR[axis]), 1,
                              f'stroke="{BACKGROUND[dark]}" stroke-width="0.03" stroke-linejoin="round"'))
        x, y = proj(height * point)
        shapes.append(f'<circle cx="{x:.4f}" cy="{y:.4f}" r="0.05" fill="#2B2F36" '
                      f'stroke="#ffffff" stroke-width="0.018"/>')
    return '\n'.join(shapes)


def icon_svg(dark):
    return (f'<svg viewBox="0 0 320 320" width="320" height="320">'
            f'<rect width="320" height="320" rx="40" fill="{BACKGROUND[dark]}"/>'
            f'<g transform="translate({ICON[0]} {ICON[1]}) scale({ICON[2]})">{graphic(dark)}</g></svg>')


def logo_svg(dark):
    return (f'<svg viewBox="0 0 680 200" width="680" height="200">'
            f'<rect width="680" height="200" rx="24" fill="{BACKGROUND[dark]}"/>'
            f'<g transform="translate({LOGO[0]} {LOGO[1]}) scale({LOGO[2]})">{graphic(dark)}</g>'
            f'<text x="215" y="128" font-size="86" style="font-family: {FONT}" '
            f'fill="{FOREGROUND[dark]}">{NAME}</text></svg>')


def render(svg, width, height, pngfile):
    """Render the SVG to a PNG file of twice the size with headless Chrome"""
    chrome = next((c for c in ('google-chrome', 'chromium', 'chromium-browser') if shutil.which(c)), None)
    if chrome is None:
        raise RuntimeError('Google Chrome or Chromium is required')
    with tempfile.TemporaryDirectory() as tmpdir:
        page = pathlib.Path(tmpdir) / 'logo.html'
        page.write_text(PAGE.format(svg), encoding='utf-8')
        subprocess.run([chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars',
                        '--default-background-color=00000000', '--force-device-scale-factor=2',
                        f'--window-size={width},{height}', '--virtual-time-budget=5000',
                        f'--screenshot={pngfile}', page.as_uri()],
                       check=True, capture_output=True)


if __name__ == '__main__':
    imgdir = pathlib.Path(__file__).resolve().parent / 'images'
    stem = NAME.lower()
    render(icon_svg(False), 320, 320, imgdir / f'{stem}_icon.png')
    render(logo_svg(False), 680, 200, imgdir / f'{stem}_logo.png')
    render(logo_svg(True), 680, 200, imgdir / f'{stem}_logo_dark.png')
