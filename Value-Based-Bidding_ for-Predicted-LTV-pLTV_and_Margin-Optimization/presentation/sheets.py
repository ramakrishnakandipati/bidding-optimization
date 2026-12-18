import sys
from PIL import Image
from pathlib import Path
S = Path("C:/Users/RamaKrishna/AppData/Local/Temp/claude/s/116321995055/scratchpad/sheets"); S.mkdir(exist_ok=True)
for f in S.glob("*.png"): f.unlink()
files = sorted(Path("render").glob("s*.png"))
per = int(sys.argv[1]) if len(sys.argv) > 1 else 6
sel = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
if sel: files = [f for f in files if int(f.stem[1:]) in sel]
for k in range(0, len(files), per):
    chunk = files[k:k + per]
    cols = 2; rows = (len(chunk) + 1) // 2
    W, H = 800, 450
    sheet = Image.new("RGB", (cols * W + 10, rows * H + (rows - 1) * 6), "#888")
    for i, f in enumerate(chunk):
        im = Image.open(f).resize((W, H)); sheet.paste(im, ((i % 2) * (W + 10), (i // 2) * (H + 6)))
    sheet.save(S / f"sheet_{k//per+1:02d}_{chunk[0].stem}-{chunk[-1].stem}.png")
print(len(list(S.glob('*.png'))), "sheets")
