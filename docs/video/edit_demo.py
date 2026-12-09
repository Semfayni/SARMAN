import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "sar_data/video"
OUT = ROOT.parents[2] / "InventorUA"


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ], encoding="utf-8"))


def run(args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def stamp(seconds):
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    clips = json.loads((WORK / "clips.json").read_text(encoding="utf-8"))
    (WORK / "raw").mkdir(exist_ok=True)
    (WORK / "edited").mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    contact = Image.new("RGB", (1350, 900), "#0e1117")
    draw = ImageDraw.Draw(contact)
    font = ImageFont.truetype(str(ROOT / "docs/poster/fonts/Montserrat-Regular.ttf"), 18)
    elapsed = 0
    notes = ["# Таймінг відео SARMAN", "", "Відео без аудіодоріжки. Загальна тривалість 02:10. Формат MP4, 1920×1080, 30 кадрів/с.", "",
             "| Час | Сцена |", "|---|---|"]
    encoded = []
    for i, clip in enumerate(clips):
        raw = WORK / "raw" / f"{i + 1:02d}_{clip['key']}.mp4"
        if Path(clip["source"]).resolve() != raw.resolve():
            shutil.copyfile(clip["source"], raw)
        source_duration = float(probe(raw)["format"]["duration"])
        start = clip.get("start", 0)
        duration = min(clip.get("length", source_duration - start), source_duration - start)
        clip["duration"] = duration
        clip["raw"] = str(raw)
        shot = WORK / f"check_{clip['key']}.png"
        run(["-ss", start + duration * 0.6, "-i", raw, "-frames:v", 1, shot])
        with Image.open(shot) as image:
            image = image.convert("RGB")
            image.thumbnail((450, 253))
            x, y = i % 3 * 450, i // 3 * 300
            contact.paste(image, (x, y))
            draw.text((x + 8, y + 258), clip["title"], font=font, fill="white")
        print(f"{clip['key']}: {duration:.2f} s -> {clip['target']} s", flush=True)
        if not args.inspect:
            segment = WORK / "edited" / f"{i + 1:02d}_{clip['key']}.mp4"
            ratio = clip["target"] / duration
            filters = (f"setpts={ratio:.10f}*(PTS-STARTPTS),fps=30,"
                       f"scale=1920:1080:flags=lanczos,setsar=1,"
                       f"tpad=stop_mode=clone:stop_duration={clip['target']}")
            run(["-ss", start, "-t", duration, "-i", raw, "-an", "-vf", filters, "-t", clip["target"],
                 "-c:v", "libx264", "-preset", "fast", "-crf", 19,
                 "-pix_fmt", "yuv420p", "-threads", 4, "-movflags", "+faststart", segment])
            encoded.append(segment)
        notes.append(f"| {stamp(elapsed)}-{stamp(elapsed + clip['target'])} | {clip['title']} |")
        elapsed += clip["target"]
    contact.save(WORK / "raw_contact.png")
    (WORK / "clips.json").write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.inspect:
        return
    concat = WORK / "concat.txt"
    concat.write_text("\n".join("file '" + p.as_posix() + "'" for p in encoded), encoding="utf-8")
    output = OUT / "SARMAN_демонстрація_без_звуку.mp4"
    run(["-f", "concat", "-safe", 0, "-i", concat, "-an", "-c:v", "copy", "-movflags", "+faststart", output])
    notes += ["", "Запис показує роботу застосунку з вбудованим знімком Київщини та результати реального пошуку ASF.",
              "Під час монтажу змінено тривалість сцен для пауз під озвучення; це не вимірювання швидкодії застосунку."]
    (OUT / "Таймінг_відео_SARMAN.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    info = probe(output)
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    assert len(video) == 1 and not any(s["codec_type"] == "audio" for s in info["streams"])
    assert (video[0]["width"], video[0]["height"]) == (1920, 1080)
    assert abs(float(info["format"]["duration"]) - elapsed) < 0.2
    print(f"Verified: {output}, {elapsed} s, no audio, {output.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
