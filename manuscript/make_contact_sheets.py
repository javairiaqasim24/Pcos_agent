from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path(__file__).parent/'final_pages'; out=Path(__file__).parent/'qa_sheets';out.mkdir(exist_ok=True)
files=sorted(p.glob('*.png'))
for start in range(0,len(files),6):
    subset=files[start:start+6]; sheet=Image.new('RGB',(1800,2200),'#bbbbbb');d=ImageDraw.Draw(sheet);font=ImageFont.truetype('arialbd.ttf',22)
    for j,f in enumerate(subset):
        im=Image.open(f).convert('RGB');im.thumbnail((570,1000));x=(j%3)*600+15;y=(j//3)*1080+40
        sheet.paste(im,(x+(570-im.width)//2,y));d.text((x+285,y-28),f.stem,fill='black',font=font,anchor='ma')
    sheet.save(out/f'sheet_{start+1:02d}_{start+len(subset):02d}.png')
