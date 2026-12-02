"""대회 원본 데이터 중 어선(PROB_4601) 학습 자료를 합치고 푼다.

레포 루트에서 한 번 실행한다(표준 라이브러리만 쓴다).

    python3 data/unpack.py

1. data/vessel/vessel_train_0928.zip.part-* 조각을 합쳐 zip을 만들고 sha256을 확인한다.
2. data/vessel/raw/ 에 원래 폴더 구조 그대로 푼다.
   주최 측 zip은 파일 이름을 CP949로 저장해서, macOS unzip 등으로 풀면 한글 이름이 깨질 수 있다.
3. 풀린 CSV 6개의 sha256을 확인하고, 합친 zip은 지운다(--keep-zip이면 남긴다).
"""
import hashlib
import shutil
import sys
import unicodedata
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VESSEL = HERE / "vessel"
ZIP = VESSEL / "vessel_train_0928.zip"
RAW = VESSEL / "raw"
ZIP_SHA256 = "286c97e3714a4b954d02ebcea447b8a8b6f647ef1c23111acfb756a103c95a20"
CSV_SHA256 = {
    "vpass_1월 데이터.csv": "800afffb3f107d02ee132645c76f7efe902d3189aab83d60b031d4dc195f1176",
    "vpass_2월 데이터.csv": "8eb284e7b9c374c2b679376652535eecf898e9241a668cae1d61c63a2b41b422",
    "vpass_3월 데이터.csv": "2765008e34544590c4692c125f92ba611c548a55f7816a866fb8df1f658550c0",
    "vpass_4월 데이터.csv": "013964713caf1cb9db2765e27f3205746748264236047f5a8cb14fc38fc9f3f1",
    "vpass_5월 데이터.csv": "b4eafc1494e8dc4aa4f72c6bf6d40efa63f29b2599ceafb2ca2eeb14ad960709",
    "vpass_6월 데이터.csv": "4976ed8540aa0a57c7b01a97369a36a9122923fa11e0e1654e5866502a7b3a0a",
}
CHUNK = 1 << 20


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def join_parts():
    parts = sorted(VESSEL.glob(ZIP.name + ".part-*"))
    if not parts:
        sys.exit(f"조각 파일이 없다: {VESSEL}/{ZIP.name}.part-*")
    print(f"조각 {len(parts)}개를 합친다 -> {ZIP}")
    with open(ZIP, "wb") as out:
        for part in parts:
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, CHUNK)


def member_name(info):
    # 이 zip은 이름을 CP949로 저장하고, 유니코드 이름을 확장 필드에 따로 넣었다.
    # 파이썬 3.12 이상은 확장 필드를 읽어 바로 한글 이름을 주고(cp437로 되돌릴 수 없음),
    # 그보다 낮은 판은 CP949 바이트를 cp437로 읽은 이름을 준다.
    name = info.filename
    if not info.flag_bits & 0x800:
        try:
            raw = name.encode("cp437")
        except UnicodeEncodeError:
            raw = None
        if raw is not None:
            for enc in ("utf-8", "cp949"):
                try:
                    name = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    pass
    return unicodedata.normalize("NFC", name)


def extract():
    root = RAW.resolve()
    with zipfile.ZipFile(ZIP) as z:
        for info in z.infolist():
            target = (RAW / member_name(info)).resolve()
            if root not in target.parents and target != root:
                sys.exit(f"레포 밖을 가리키는 경로라 멈춘다: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {target.relative_to(root)}")
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)


def main():
    if not ZIP.exists() or sha256(ZIP) != ZIP_SHA256:
        join_parts()
    got = sha256(ZIP)
    if got != ZIP_SHA256:
        sys.exit(f"zip sha256이 다르다: {got} (기대값 {ZIP_SHA256}). 조각을 다시 받아라.")
    print(f"zip 확인 완료, {RAW}에 푼다")
    extract()
    found = {unicodedata.normalize("NFC", p.name): p for p in RAW.rglob("*.csv")}
    bad = [n for n, want in CSV_SHA256.items() if n not in found or sha256(found[n]) != want]
    if bad:
        sys.exit(f"CSV sha256 확인 실패: {bad}")
    print(f"CSV {len(CSV_SHA256)}개 sha256 확인 완료")
    if "--keep-zip" not in sys.argv:
        ZIP.unlink()


if __name__ == "__main__":
    main()
