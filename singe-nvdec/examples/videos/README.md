# Videos

- `testsrc2.h264`: one second of FFmpeg's `testsrc2` test pattern at 320x180 and 30 frames per second, as an H.264 Annex B elementary stream, made with `ffmpeg -f lavfi -i testsrc2=size=320x180:rate=30 -t 1 -c:v libx264 -crf 30 -pix_fmt yuv420p -f h264 testsrc2.h264`.
