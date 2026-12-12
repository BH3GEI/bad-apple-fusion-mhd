#!/bin/bash
# Compose the 3840x2160 master: 1440x1080 render -> 2880x2160 (lanczos) centred, static side panels, live readouts,
# original song slice at -14 LUFS. usage: compose.sh <run dir> <start frame> <end frame> <out 4k.mp4> <vbitrate e.g. 20M>
set -eu
cd "$(dirname $0)/.."
PY=${PY:-python}
RD=$(realpath $1); F0=$2; F1=$3; OUT=$(realpath -m $4); VB=$5; LAB=$PWD/out/label_4k.png
AUD=${AUD:-"../Bad Apple·Neon视觉对照/src/pv_audio.m4a"}
ls $RD/seg_*.mp4 | sort | sed "s|^|file '|; s|$|'|" > $RD/concat.txt
$PY src/overlay.py out/label_4k.png
$PY src/overlay.py --readouts $RD/telemetry.json $RD/readouts.rgba
T0=$($PY -c "print($F0/30)"); DUR=$($PY -c "print(($F1-$F0)/30)")
AF="atrim=start=$T0:duration=$DUR,asetpts=PTS-STARTPTS"
M=$(ffmpeg -hide_banner -i "$AUD" -af "$AF,loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json" -f null - 2>&1 | sed -n '/^{/,/^}/p')
g() { echo "$M" | $PY -c "import json,sys;print(json.load(sys.stdin)['$1'])"; }
LN="loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=$(g input_i):measured_TP=$(g input_tp):measured_LRA=$(g input_lra):measured_thresh=$(g input_thresh):offset=$(g target_offset):linear=true"
FCV="[0:v]scale=2880:2160:flags=lanczos,pad=3840:2160:480:0:black[v];[v][1:v]overlay=0:0[v2];[v2][2:v]overlay=3360:1290,format=yuv420p[vo]"
FC="$FCV;[3:a]$AF,$LN,aresample=48000[ao]"
COL=(-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv)
IN=(-f concat -safe 0 -i $RD/concat.txt -loop 1 -i $LAB -f rawvideo -pix_fmt rgba -s 480x820 -r 30 -i $RD/readouts.rgba -i "$AUD")
if [ "${ENC:-x264}" = nvenc ]; then
ffmpeg -v error -y "${IN[@]}" -filter_complex "$FC" -map '[vo]' -map '[ao]' -frames:v $(($F1-$F0)) -c:v h264_nvenc -preset p7 -tune hq -rc vbr -multipass fullres -b:v $VB -maxrate 25M -bufsize 40M -profile:v high "${COL[@]}" -c:a aac -b:a 320k -shortest -movflags +faststart $OUT
else
cd /tmp
ffmpeg -v error -y "${IN[@]}" -filter_complex "$FCV" -map '[vo]' -frames:v $(($F1-$F0)) -c:v libx264 -preset slow -b:v $VB -maxrate 25M -bufsize 40M "${COL[@]}" -pass 1 -passlogfile /tmp/fus4k -an -f mp4 /dev/null
ffmpeg -v error -y "${IN[@]}" -filter_complex "$FC" -map '[vo]' -map '[ao]' -frames:v $(($F1-$F0)) -c:v libx264 -preset slow -b:v $VB -maxrate 25M -bufsize 40M "${COL[@]}" -pass 2 -passlogfile /tmp/fus4k -c:a aac -b:a 320k -shortest -movflags +faststart $OUT
fi
cd $OLDPWD
ffmpeg -hide_banner -i $OUT -map 0:a -af ebur128=peak=true -f null - 2>&1 | sed -n '/Summary/,$p'
ls -la $OUT
