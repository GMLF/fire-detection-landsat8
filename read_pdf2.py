import pdfplumber, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
with pdfplumber.open(r'd:\tcc2\TCC1_Guilherme.pdf') as pdf:
    print(f'Total de páginas: {len(pdf.pages)}')
    for i, page in enumerate(pdf.pages[:12], start=1):
        print(f'=== PAGINA {i} ===')
        t = page.extract_text()
        if t:
            print(t[:800])
        print()
