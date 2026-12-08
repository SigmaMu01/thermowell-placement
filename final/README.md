# Итоговые материалы

## Статья — `article/`

> **Черновик.** В тексте 14 мест с пометкой «[АВТОРАМ: …]» (макрос `\authornote` в `article.tex`): вопросы и данные,
> которые должны проверить или дописать авторы. В PDF они выделены красным, в Word — красным с жёлтой подсветкой.

| Файл | Что это |
|---|---|
| [`article/article.tex`](article/article.tex) | исходник статьи (XeLaTeX) |
| [`article/article.pdf`](article/article.pdf) | собранная статья |
| [`article/article.docx`](article/article.docx) | версия для Word, собрана из `.tex` через pandoc |
| [`article/build-docx.py`](article/build-docx.py) | скрипт сборки `.docx` |
| [`article/figures/`](article/figures/) | рисунки статьи (копии графиков из `reports/media/`) |

### Как собрать

Нужны XeLaTeX (TeX Live с `polyglossia`, `unicode-math`) и шрифт Liberation Serif; для Word — pandoc
и пакет `python-docx` (`pip install python-docx`).

```bash
cd final/article
xelatex article.tex
xelatex article.tex     # второй проход: номера рисунков, таблиц и ссылок
python3 build-docx.py   # article.docx; номера берёт из article.aux, поэтому только после xelatex
```

`build-docx.py` можно указать каталог сборки с `article.aux`, если xelatex запускался в другом месте:
`python3 build-docx.py <каталог>`. Промежуточные файлы (`*.aux`, `*.log`, `*.out`, `article-docx.tex`) в git не входят.

## Что ещё ляжет сюда

Финальные отчёты исследования. Промежуточные отчёты лежат в [`../reports/`](../reports/).
