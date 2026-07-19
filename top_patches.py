import glob, rasterio, os

files = glob.glob(r'd:\tcc2\dataset\masks_custom\voting\*.tif')
results = []
for f in files:
    with rasterio.open(f) as src:
        n = int((src.read(1) >= 1).sum())
    if n > 500:
        results.append((n, f))

results.sort(reverse=True)
for n, f in results[:15]:
    print(f'{n:6d} px — {os.path.basename(f)}')
