src = open("app.py", encoding="utf-8").read()
pairs = [
    ("html, body, .stApp, .stApp * { font-family: 'Nunito', sans-serif; }",
     "html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input, .stApp textarea, .stApp [data-testid=\"stMarkdownContainer\"] { font-family: 'Nunito', sans-serif; }"),
    (".hero-title { font-size", ".stApp p.hero-title { font-size"),
    (".hero-sub { font-size", ".stApp p.hero-sub { font-size"),
]
for old, new in pairs:
    if old in src:
        src = src.replace(old, new)
        print("fixed:", old[:30])
    else:
        print("not found:", old[:30])
open("app.py", "w", encoding="utf-8").write(src)
