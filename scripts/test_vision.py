"""test_vision.py — DeepSeek-V4-Flash-Vision-Exp 图注链路冒烟测试。

生成一张测试图片（上半白=海冰、下半蓝=海洋），走 ingest_weekly 的真实图注
代码路径（rag.get_vision_client + base64 内联）生成图注，验证 key/模型/格式
是否可用。用法：
  python scripts/test_vision.py
"""
import struct
import sys
import zlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import config          # noqa: E402
import ingest_weekly   # noqa: E402


def _png_chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def make_test_png(path, w=200, h=120):
    """上半白色（海冰）、下半蓝色（海洋）的简单 RGB PNG。"""
    sig = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # filter type 0
        for _x in range(w):
            if y < h // 2:
                rows += bytes([250, 250, 250])   # 白 = 海冰
            else:
                rows += bytes([30, 90, 170])     # 蓝 = 海洋
    idat = zlib.compress(bytes(rows))
    png = (sig + _png_chunk(b"IHDR", ihdr)
           + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b""))
    path.write_bytes(png)
    return path


def main():
    print("== MIME 检测 ==")
    print(".png ->", ingest_weekly._detect_image_mime(Path("x.png")))
    print(".jpg ->", ingest_weekly._detect_image_mime(Path("x.jpg")))
    print(".tiff ->", ingest_weekly._detect_image_mime(Path("x.tiff")))

    import rag
    client, model = rag.get_vision_client()
    print("== vision client ==")
    print("model:", model, "| base_url:", client.base_url)

    img_dir = config.IMAGES_DIR / "test_vision"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = make_test_png(img_dir / "ocean_ice.png")

    md = """本文给出海冰与海洋的示意图。

![海冰与海洋](images/ocean_ice.png)

图上方为海冰，下方为开阔海洋。"""

    print("== 生成图注（真实 API 调用）==")
    cap = ingest_weekly._generate_image_caption(img, "A Test Paper on Sea Ice", md)
    print(cap)

    for f in img_dir.iterdir():
        f.unlink()
    img_dir.rmdir()
    print("== done ==")


if __name__ == "__main__":
    main()
