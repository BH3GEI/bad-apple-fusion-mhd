# Contact sheet: N evenly spaced frames from a video. usage: python sheet.py video.mp4 cols rows out.jpg [first_frame_label]
import sys, subprocess, json
from PIL import Image, ImageDraw, ImageFont
v, cols, rows, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
lab0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
n = int(subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries',
                        'stream=nb_read_packets', '-of', 'csv=p=0', v], capture_output=True, text=True).stdout.strip())
k = cols * rows
idx = [int((i + 0.5) * n / k) for i in range(k)]
wh = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', v],
                    capture_output=True, text=True).stdout.strip().split(',')
th = 360; tw = int(round(th * int(wh[0]) / int(wh[1])))
sheet = Image.new('RGB', (cols * tw, rows * th))
font = ImageFont.load_default()
for j, i in enumerate(idx):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', f'select=eq(n\\,{i}),scale={tw}:{th}', '-frames:v', '1',
                        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    im = Image.frombytes('RGB', (tw, th), p)
    ImageDraw.Draw(im).text((8, 6), f'#{lab0 + i}', font=font, fill=(220, 220, 220))
    sheet.paste(im, ((j % cols) * tw, (j // cols) * th))
sheet.save(out, quality=90)
print(out, idx)
