import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
SS = 2

FUNDO = (20, 19, 26)
PAINEL = (30, 28, 39)
BORDA = (70, 63, 82)
BRANCO = (244, 241, 244)
ROSA = (217, 160, 184)
ROSA_FORTE = (201, 138, 166)
CINZA = (190, 182, 194)
CINZA_2 = (140, 131, 146)

PASTA = Path(__file__).resolve().parents[1] / "apresentacao_f"
ORIGINAL = PASTA / "tela_inicial_f.gif"
LOGO = PASTA / "logo_utfpr_f.png"
FONTES = Path("C:/Windows/Fonts")
REG = str(FONTES / "NotoSans-Regular.ttf")
BOLD = str(FONTES / "NotoSans-Bold.ttf")


def ajustada(caminho, texto, largura, tamanho):
    while True:
        f = ImageFont.truetype(caminho, tamanho * SS)
        if f.getlength(texto) <= largura * SS or tamanho <= 12:
            return f
        tamanho -= 1


def logo_claro(largura, altura):
    a = np.asarray(Image.open(LOGO).convert("RGB")).astype(np.float32)
    alfa = 255 - a.min(axis=2)
    amarelo = (a[..., 0] > 170) & (a[..., 2] < 140)
    cor = np.empty_like(a)
    cor[:] = BRANCO
    cor[amarelo] = (255, 204, 41)
    rgba = np.dstack([cor, alfa]).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA")
    im = im.crop(im.getbbox())
    esc = min(largura * SS / im.width, altura * SS / im.height)
    return im.resize((round(im.width * esc), round(im.height * esc)), Image.LANCZOS)


CAIXA = (600, 483, 1319, 611)


def fundo(original):
    im = Image.new("RGB", (W * SS, H * SS), FUNDO)
    d = ImageDraw.Draw(im)

    def ret(x0, y0, x1, y1, **k):
        d.rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], **k)

    def centro(y, s, f, cor):
        d.text((W * SS / 2, y * SS), s, font=f, fill=cor, anchor="mm")

    ret(420, 266, 1500, 810, fill=BORDA)
    ret(420, 266, 1497, 807, fill=PAINEL)

    l1 = "APLICAÇÃO DE SVM DE UMA CLASSE E FLORESTA DE ISOLAÇÃO"
    l2 = "PARA DETECÇÃO DE BOTS EM CAPTCHA COMPORTAMENTAL"
    ft = ajustada(BOLD, l1, 940, 31)
    centro(355, l1, ft, BRANCO)
    centro(407, l2, ft, BRANCO)

    t1 = "Trabalho de Conclusão de Curso"
    t2 = "Graduação em Engenharia de Computação"
    centro(681, t1, ajustada(REG, t1, 556, 38), CINZA)
    centro(739, t2, ajustada(REG, t2, 623, 32), CINZA_2)
    im = im.resize((W, H), Image.LANCZOS)
    # caixa do captcha: copiada do GIF original, sem alteracao
    im.paste(original.crop(CAIXA), CAIXA[:2])
    return im


def trajetoria():
    im = Image.open(ORIGINAL)
    quadros, tempos = [], []
    for i in range(im.n_frames):
        im.seek(i)
        quadros.append(np.asarray(im.convert("RGB")).astype(np.int16))
        tempos.append(im.info.get("duration", 40))
    base = np.median(np.stack(quadros[::6]), axis=0)
    pontos = []
    for q in quadros:
        ys, xs = np.nonzero(np.abs(q - base).sum(axis=2) > 60)
        pontos.append((int(xs.min()), int(ys.min())))
    return pontos, tempos, Image.fromarray(base.astype(np.uint8))


def fundo_painel(original):
    """Painel identico ao do GIF original; so as cores dos textos mudam."""
    a = np.asarray(original.convert("RGB")).astype(np.float32)
    saida = np.empty_like(a)
    saida[:] = FUNDO
    x0, y0, x1, y1 = 420, 266, 1500, 810
    saida[y0:y1, x0:x1] = a[y0:y1, x0:x1]
    # sombra do painel (borda direita e inferior) em tom escuro
    saida[y0:y1, 1496:x1] = BORDA
    saida[806:y1, x0:x1] = BORDA

    def recolorir(caixa, canal, nova, g0=0):
        xa, ya, xb, yb = caixa
        reg = a[ya:yb, xa:xb]
        g = reg[..., canal] if canal is not None else reg.mean(axis=2)
        alfa = np.clip((255 - g) / float(255 - g0), 0, 1)[..., None]
        saida[ya:yb, xa:xb] = 255 - alfa * (255 - np.array(nova, np.float32))

    recolorir((480, 335, 1440, 430), None, T_TITULO, 51)
    recolorir((625, 525, 672, 572), None, T_TITULO, 51)      # quadradinho
    recolorir((680, 525, 1060, 572), 1, T_ROTULO)        # "Começar apresentação"
    recolorir((640, 655, 1290, 705), None, T_SUB1, 102)
    recolorir((640, 718, 1290, 765), None, T_SUB2, 153)
    return Image.fromarray(np.clip(saida, 0, 255).astype(np.uint8))


T_TITULO = (38, 24, 44)
T_ROTULO = (138, 21, 56)
T_SUB1 = (96, 82, 106)
T_SUB2 = (128, 116, 138)


def cursor():
    forma = [(0, 0), (0, 34), (8, 27), (14, 40), (20, 37), (14, 25), (25, 25)]
    k = 1.65 * SS
    m = 3 * SS
    im = Image.new("RGBA", (int(25 * k) + 2 * m, int(40 * k) + 2 * m), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    p = [(a * k + m, b * k + m) for a, b in forma]
    d.line(p + [p[0], p[1]], fill=FUNDO + (255,), width=3 * SS, joint="curve")
    d.polygon(p, fill=BRANCO + (255,))
    im = im.resize((im.width // SS, im.height // SS), Image.LANCZOS)
    return im, m // SS


def main(saida):
    pontos, tempos, original = trajetoria()
    base = fundo_painel(original)
    seta, margem = cursor()
    quadros = []
    for x, y in pontos:
        q = base.copy()
        q.paste(seta, (x - margem, y - margem), seta)
        quadros.append(q)
    ref = quadros[len(quadros) // 2].quantize(colors=255, dither=Image.Dither.NONE)
    pal = [q.quantize(palette=ref, dither=Image.Dither.NONE) for q in quadros]
    pal[0].save(saida, save_all=True, append_images=pal[1:], duration=tempos,
                loop=0, optimize=False, disposal=1)
    print(saida, len(pal), "quadros", sum(tempos) / 1000, "s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(PASTA / "tela_inicial_escuro_f.gif"))
