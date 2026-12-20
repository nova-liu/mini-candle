from PIL import Image, ImageDraw, ImageFont


W, H = 1600, 2760

BG = "#F4F1EA"
CARD = "#FFFFFF"
INK = "#172033"
MUTED = "#5B6572"
LINE = "#DDE3EA"
SHADOW = "#E6DFD4"

BLUE = "#1D4ED8"
BLUE_BG = "#EAF2FF"
ORANGE = "#C2410C"
ORANGE_BG = "#FFF1E6"
GREEN = "#047857"
GREEN_BG = "#E7F7EF"
PURPLE = "#6D28D9"
PURPLE_BG = "#F3ECFF"

FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size, index=2 if bold else 0)


img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)


def card(x, y, w, h, fill=CARD, outline=LINE, radius=24):
    d.rounded_rectangle((x + 5, y + 8, x + w + 5, y + h + 8), radius=radius, fill=SHADOW)
    d.rounded_rectangle((x, y, x + w, y + h), radius=radius, fill=fill, outline=outline, width=2)


def section_header(num, title, y, color):
    d.rounded_rectangle((70, y, 118, y + 46), radius=12, fill=color)
    d.text((94, y + 23), num, font=font(28, True), fill="#FFFFFF", anchor="mm")
    d.text((136, y + 22), title, font=font(38, True), fill=INK, anchor="lm")


def text(box, xy, s, size, color=INK, bold=False, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=color, anchor=anchor)


def cell(x, y, w, h, value, fill, outline, size=32, color=INK):
    d.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=fill, outline=outline, width=2)
    d.text((x + w / 2, y + h / 2), str(value), font=font(size, True), fill=color, anchor="mm")


# ---------------- header ----------------
d.text((70, 44), "MINI-CANDLE 学习图解", font=font(22, True), fill=BLUE)
d.text((70, 86), "Shape 到底是什么？", font=font(62, True), fill=INK)
d.text(
    (70, 170),
    "shape 里的每个数字 = 一个轴的长度；同一批数，改变 shape 只是改变“怎么解释”",
    font=font(28),
    fill=MUTED,
)

# ---------------- section 1 ----------------
section_header("1", "只存 1 个数，形状也有三种", 250, BLUE)

cards_top = 315
card_h = 435
gap = 28
card_w = (W - 70 * 2 - gap * 2) // 3

card_specs = [
    ("shape = []", "rank 0 · 标量", GREEN, GREEN_BG),
    ("shape = [1]", "rank 1 · 长度 1 的向量", BLUE, BLUE_BG),
    ("shape = [1, 1]", "rank 2 · 1x1 矩阵", ORANGE, ORANGE_BG),
]

for idx, (title, subtitle, accent, accent_bg) in enumerate(card_specs):
    x = 70 + idx * (card_w + gap)
    y = cards_top
    card(x, y, card_w, card_h)
    text(None, (x + 24, y + 20), title, 32, INK, True)
    text(None, (x + 24, y + 62), subtitle, 22, accent)

    cx = x + card_w // 2
    if idx == 0:
        # scalar: one value, no axes
        text(None, (cx, y + 128), "没有坐标轴", 20, accent, False, "mm")
        cell(cx - 95, y + 150, 190, 100, "3.14", accent_bg, accent, 36)
        text(None, (cx, y + 285), "index = ()", 26, INK, True, "mm")
    elif idx == 1:
        text(None, (cx, y + 128), "axis 0（长度 1）", 20, accent, False, "mm")
        cell(cx - 75, y + 155, 150, 90, "3.14", accent_bg, accent, 34)
        text(None, (cx, y + 285), "index = [0]", 26, INK, True, "mm")
    else:
        text(None, (cx, y + 108), "axis 1（列）", 20, accent, False, "mm")
        cell(cx - 70, y + 155, 140, 90, "3.14", accent_bg, accent, 34)
        d.text((cx - 86, y + 200), "i=0", font=font(20, True), fill=accent, anchor="rm")
        d.text((cx, y + 136), "j=0", font=font(20, True), fill=accent, anchor="mm")
        text(None, (cx, y + 285), "index = [0, 0]", 26, INK, True, "mm")

    note = ["0 根轴 · 1 个元素", "1 根轴 · 1 个元素", "2 根轴 · 1 个元素"][idx]
    text(None, (cx, y + 345), note, 22, accent, True, "mm")

text(
    None,
    (W // 2, 775),
    "元素数都是 1 —— 但定位这个数需要的坐标个数分别是 0 / 1 / 2",
    27,
    INK,
    True,
    "mm",
)

# ---------------- section 2 ----------------
section_header("2", "二维 shape = [2, 3]：两行三列", 830, BLUE)
card(70, 890, 1460, 660)

# grid [2, 3]
gx, gy = 240, 1040
gw, gh, cgap = 130, 90, 6

d.text((gx, 948), "axis 1（列 j）→", font=font(21, True), fill=BLUE)
d.text((120, 982), "axis 0（行 i）↓", font=font(21, True), fill=ORANGE)

for j in range(3):
    d.text(
        (gx + j * (gw + cgap) + gw / 2, 1024),
        f"j={j}",
        font=font(22, True),
        fill=BLUE,
        anchor="mm",
    )

values = [[1, 2, 3], [4, 5, 6]]
for i in range(2):
    d.text(
        (gx - 18, gy + i * (gh + cgap) + gh / 2),
        f"i={i}",
        font=font(22, True),
        fill=ORANGE,
        anchor="rm",
    )
    for j in range(3):
        cell(
            gx + j * (gw + cgap),
            gy + i * (gh + cgap),
            gw,
            gh,
            values[i][j],
            BLUE_BG if i == 0 else "#DCE9FF",
            "#7BA7F5",
            32,
        )

ix = 720
text(None, (ix, 925), "rank = 2", 30, INK, True)
text(None, (ix, 968), "elem_count = 2 x 3 = 6", 27, INK)
text(None, (ix, 1010), "strides = [3, 1]", 28, BLUE, True)
text(None, (ix, 1066), "列坐标 j +1  ->  内存偏移 +1", 24, BLUE)
text(None, (ix, 1106), "行坐标 i +1  ->  内存偏移 +3", 24, ORANGE)
text(None, (ix, 1162), "offset([i, j]) = i x 3 + j x 1", 27, INK, True)
text(None, (ix, 1208), "例：[1, 2] -> 1x3 + 2x1 = 5", 24, INK)
text(None, (ix, 1248), "data[5] = 6.0", 24, GREEN, True)

text(
    None,
    (120, 1292),
    "一维存储 Vec<f32>：这 6 个数按行优先摊平",
    24,
    MUTED,
)

sx, sy = 150, 1340
sw, sh, sgap = 185, 72, 8
for k in range(6):
    x = sx + k * (sw + sgap)
    cell(x, sy, sw, sh, k + 1, "#F1F5F9", "#CBD5E1", 30)
    d.text((x + sw / 2, sy + sh + 27), str(k), font=font(21), fill=MUTED, anchor="mm")

# ---------------- section 3 ----------------
section_header("3", "三维 shape = [2, 3, 4]：2 块 3x4 表格", 1590, PURPLE)
card(70, 1650, 1460, 690)

legend_y = 1690
d.rectangle((110, legend_y, 124, legend_y + 14), fill=PURPLE)
text(None, (134, legend_y - 4), "axis 0 = 块 k", 22, PURPLE, True)
d.rectangle((380, legend_y, 394, legend_y + 14), fill=ORANGE)
text(None, (404, legend_y - 4), "axis 1 = 行 i", 22, ORANGE, True)
d.rectangle((650, legend_y, 664, legend_y + 14), fill=BLUE)
text(None, (674, legend_y - 4), "axis 2 = 列 j", 22, BLUE, True)


def draw_block(bx, by, k):
    bw, bh, bgap = 64, 50, 5
    d.text((bx + (4 * bw + 3 * bgap) / 2, by - 70), f"k = {k}", font=font(26, True), fill=INK, anchor="mm")
    for j in range(4):
        d.text(
            (bx + j * (bw + bgap) + bw / 2, by - 28),
            f"j={j}",
            font=font(19, True),
            fill=BLUE,
            anchor="mm",
        )
    for i in range(3):
        d.text(
            (bx - 16, by + i * (bh + bgap) + bh / 2),
            f"i={i}",
            font=font(19, True),
            fill=ORANGE,
            anchor="rm",
        )
        for j in range(4):
            n = k * 12 + i * 4 + j
            cell(
                bx + j * (bw + bgap),
                by + i * (bh + bgap),
                bw,
                bh,
                n,
                PURPLE_BG if k == 0 else BLUE_BG,
                "#B9A4F0" if k == 0 else "#8FB3F4",
                23,
            )


draw_block(170, 1830, 0)
draw_block(530, 1830, 1)

ix = 830
text(None, (ix, 1752), "rank = 3", 30, INK, True)
text(None, (ix, 1795), "elem_count = 2 x 3 x 4 = 24", 26, INK)
text(None, (ix, 1838), "strides = [12, 4, 1]", 28, PURPLE, True)
text(None, (ix, 1892), "块 k +1  ->  偏移 +12", 24, PURPLE)
text(None, (ix, 1930), "行 i +1  ->  偏移 +4", 24, ORANGE)
text(None, (ix, 1968), "列 j +1  ->  偏移 +1", 24, BLUE)
text(None, (ix, 2024), "offset([k, i, j]) = 12k + 4i + j", 26, INK, True)
text(None, (ix, 2068), "例：[1, 2, 3] -> 12 + 8 + 3 = 23", 23, INK)
text(None, (ix, 2106), "data[23]", 23, GREEN, True)

text(
    None,
    (110, 2180),
    "不用把三维、四维想成几何体：shape 只是每根坐标轴的长度，",
    26,
    MUTED,
)
text(
    None,
    (110, 2224),
    "strides 只是“坐标 -> 扁平下标”的系数。最后一个轴变化最快。",
    26,
    MUTED,
)

# ---------------- section 4 ----------------
section_header("4", "记住这三句话", 2385, GREEN)
card(70, 2445, 1460, 235, fill="#0F172A", outline="#0F172A")

summary_lines = [
    ("1", "shape 里每个数字 = 该轴长度；rank = 轴的个数，不是元素数"),
    ("2", "元素数 = 各轴长度相乘；shape = [] 表示标量，有 1 个元素"),
    ("3", "strides = 某个坐标 +1 时跳过的元素数；最后一个轴变化最快"),
]

for idx, (num, line) in enumerate(summary_lines):
    yy = 2488 + idx * 56
    d.text((112, yy), num, font=font(28, True), fill="#FBBF24", anchor="la")
    d.text((152, yy), line, font=font(27, True), fill="#F8FAFC", anchor="la")

d.text(
    (W // 2, 2720),
    "mini-candle 学习笔记  ·  Shape  ->  Layout  ->  Tensor",
    font=font(20),
    fill=MUTED,
    anchor="mm",
)

out = "/Users/nova/code/nova/rapi/docs/shape-explained.png"
img.save(out)
print(out)
