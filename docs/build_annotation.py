import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parents[2] / "InventorUA"


def load(name):
    return json.loads((ROOT / "models" / name).read_text(encoding="utf-8"))


def pct(x):
    return f"{x * 100:.1f}".replace(".", ",")


card = load("sarman_v3_multires.json")
test = card["metrics"]["test"]
acc, acc30, acc_map = test["auto"]["accuracy"], test["auto_30m"]["accuracy"], test["map"]["accuracy"]
f1 = f"{test['auto']['macro_f1']:.2f}".replace(".", ",")
v2 = load("v2_evaluation.json")["test"]["auto"]["accuracy"]
seconds = load("map_evaluation.json")[card["name"]]["seconds"]
minutes = "півтори хвилини" if 75 <= seconds <= 105 else f"{seconds / 60:.0f} хв"

title = "КЛАСИФІКАЦІЯ ТИПІВ ЗЕМНОЇ ПОВЕРХНІ ЗА SAR-ДАНИМИ SENTINEL-1 ІЗ ВИКОРИСТАННЯМ ЗГОРТКОВИХ НЕЙРОННИХ МЕРЕЖ"
author = "Пугач Всеволод, Політехнічний ліцей НТУУ «КПІ», м. Київ"
paragraphs = [
    "Оптичні супутникові знімки втрачають інформативність через хмари, дим, туман і відсутність освітлення вночі. "
    "Радари із синтезованою апертурою (SAR) працюють у мікрохвильовому діапазоні та отримують дані за будь-якої "
    "погоди й у будь-який час доби. Тому SAR є надійним джерелом для постійного моніторингу лісів, водойм, "
    "сільськогосподарських угідь і забудови України.",

    "Мета роботи — створити програмний комплекс SARMAN, який автоматично визначає типи земної поверхні за "
    "радарними знімками Sentinel-1 за допомогою згорткової нейронної мережі (CNN) і працює зі свіжими супутниковими "
    "даними. Система розрізняє чотири класи: забудову, поля та луки, ліс і воду.",

    "SARMAN безпосередньо під’єднується до архіву Alaska Satellite Facility (NASA): знаходить нові прольоти "
    "Sentinel-1 над будь-якою областю, прогнозує наступний проліт і завантажує лише потрібні канали VV та VH. "
    "Сирі значення перетворюються на калібрований коефіцієнт зворотного розсіювання γ⁰ з видаленням теплового шуму. "
    "На вхід CNN подаються три фізично обґрунтовані канали: VV, VH та їхнє відношення VH/VV, яке підсилює "
    "об’ємне розсіювання в кронах дерев. Знімок ділиться на патчі 64×64 пікселі (640×640 м).",

    "Власний датасет створено на основі знімка Sentinel-1C Київщини: 4 424 патчі розмічено вручну, а навчальну "
    "вибірку розширено до 14 287 патчів напівавтоматичною розміткою за картою ESA WorldCover. Розроблено компактну "
    "CNN із пакетною нормалізацією та аугментацією, навчену на даних із кроком 10 і 30 м, що дає змогу обробляти "
    "як продукти GRD, так і OPERA RTC. Точність оцінено на окремих ділянках 10×10 км, які не використовувалися "
    "під час навчання.",

    f"Досягнуто точності {pct(acc)} % (macro-F1 = {f1}) на тестових ділянках; на тестових патчах із кроком 30 м "
    f"точність також становить {pct(acc30)} %. Порівняно з початковою версією моделі точність зросла з "
    f"{v2 * 100:.0f} % до {pct(acc)} %. Збіг повної карти з еталонною картою ESA WorldCover становить "
    f"{pct(acc_map)} %. Увесь знімок площею понад 40 000 км² класифікується приблизно за {minutes} на звичайному "
    "комп’ютері.",

    "Створено вебзастосунок українською та англійською мовами: інтерактивна карта класів на супутниковій підкладці, "
    "площі класів у км², виявлення змін між датами з повзунком «до/після», перевірка окремих патчів, порівняння "
    "з ESA WorldCover, автоматичний моніторинг нових прольотів та експорт результатів у GeoTIFF, PNG і CSV. "
    "Для цілодобового моніторингу передбачено консольний режим, який сам завантажує й класифікує кожен новий знімок.",

    "SARMAN можна застосовувати для оперативного картографування земного покриву, контролю стану лісів і водойм, "
    "виявлення наслідків повеней та оновлення карт землекористування незалежно від погоди й часу доби. Проєкт "
    "відповідає тематиці NASA Space Apps Challenge «Through the Radar Looking Glass» і має відкритий програмний код.",
]
keywords = ("Ключові слова: Sentinel-1, SAR, згорткові нейронні мережі, поляризації VV/VH, "
            "класифікація земного покриву, моніторинг.")

words = len(re.findall(r"\S+", " ".join([title, author, *paragraphs, keywords])))
OUT.mkdir(exist_ok=True)
stem = OUT / "Анотація_SARMAN_v3"
stem.with_suffix(".md").write_text(f"# {title}\n\n{author}\n\n" + "\n\n".join(paragraphs) + f"\n\n*{keywords}*\n",
                                   encoding="utf-8")

fonts = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("TimesUA", str(fonts / "times.ttf")))
pdfmetrics.registerFont(TTFont("TimesUABold", str(fonts / "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("TimesUAItalic", str(fonts / "timesi.ttf")))
heading = ParagraphStyle("Title", fontName="TimesUABold", fontSize=13, leading=16, alignment=TA_CENTER, spaceAfter=8)
byline = ParagraphStyle("Author", fontName="TimesUAItalic", fontSize=12, leading=15, alignment=TA_CENTER,
                        spaceAfter=12)
body = ParagraphStyle("Body", fontName="TimesUA", fontSize=12, leading=15, alignment=TA_JUSTIFY,
                      firstLineIndent=10 * mm, spaceAfter=4)
kw = ParagraphStyle("Keywords", parent=body, fontName="TimesUAItalic", firstLineIndent=0, spaceBefore=6)
doc = SimpleDocTemplate(str(stem.with_suffix(".pdf")), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=18 * mm, bottomMargin=16 * mm, title=title, author=author)
story = [Paragraph(escape(title), heading), Paragraph(escape(author), byline)]
story += [Paragraph(escape(p), body) for p in paragraphs]
story.append(Paragraph(escape(keywords), kw))
doc.build(story)

import pymupdf  # noqa: E402

with pymupdf.open(stem.with_suffix(".pdf")) as rendered:
    pages = len(rendered)
    qa = ROOT / "sar_data" / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    for i, page in enumerate(rendered):
        page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(qa / f"annotation-{i + 1}.png")
print(f"{words} words, {pages} page(s): {stem.with_suffix('.pdf')}")
