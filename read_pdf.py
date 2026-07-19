import pdfplumber, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
with pdfplumber.open(r'd:\tcc2\TCC1_Guilherme.pdf') as pdf:
    for i, page in enumerate(pdf.pages[34:], start=35):
        print(f'=== PAGINA {i} ===')
        t = page.extract_text()
        if t:
            print(t)
        print()
