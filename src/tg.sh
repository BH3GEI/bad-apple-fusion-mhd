#!/bin/bash
# small phone copy: 2-pass H.264 at a fixed bitrate. usage: tg.sh in.mp4 out.mp4 <video kbps> [height]
in=$1; out=$2; vb=$3; h=${4:-1080}
cd /tmp && ffmpeg -v error -y -i "$in" -vf scale=-2:$h -c:v libx264 -preset slow -b:v ${vb}k -pass 1 -passlogfile /tmp/fustg -an -f mp4 /dev/null && \
ffmpeg -v error -y -i "$in" -vf scale=-2:$h -c:v libx264 -preset slow -b:v ${vb}k -pass 2 -passlogfile /tmp/fustg -c:a aac -b:a 128k -movflags +faststart "$out"
ls -la "$out"
