from pathlib import Path
from p1_create_raw_keypoints import download_youtube, extract_3d_keypoints

ROOT = Path(__file__).resolve().parent.parent

URLS = {
    "arm_wave": [
        "https://www.youtube.com/shorts/GOogD8oAMUM",
        "https://www.youtube.com/shorts/4KZa5QrrlrA",
        "https://www.youtube.com/shorts/AGbAtq2-kMs",
        "https://www.youtube.com/shorts/Seg1eeAQiOc",
        "https://www.youtube.com/shorts/xebXGmgjAdk",
        "https://www.youtube.com/shorts/NLp2PRRbWAo",
    ],
    "body_wave": [
        "https://www.youtube.com/shorts/_6cSEMWnVa0",
        "https://www.youtube.com/shorts/vppQLI1t-8o",
        "https://www.youtube.com/shorts/Gu2gbeTFLCE",
        "https://www.youtube.com/shorts/BKuK2G4uScU",
        "https://www.youtube.com/shorts/CC2MKAMjdD4",
    ],
    "spin": [
        "https://www.youtube.com/shorts/JploZTHVH1w",
        "https://www.youtube.com/shorts/lKBLl-hNmWM",
        "https://www.youtube.com/shorts/gznb2ECeJOo",
        "https://www.youtube.com/shorts/oyTZySDWPow",
        "https://www.youtube.com/shorts/9SxxCt5EikE",
    ],
    "step_touch": [
        "https://www.youtube.com/shorts/mj9gVaRn5PA",
        "https://www.youtube.com/shorts/ymi5vweJLwI",
        "https://www.youtube.com/shorts/QHhpB94J32o",
        "https://www.youtube.com/shorts/dR-uo2r1tc8",
        "https://www.youtube.com/shorts/jSW51HNqrcs",
        "https://www.youtube.com/shorts/cmJOn27fbM4",
    ],
}

def main():
    out_root = ROOT / "data" / "raw_keypoints"
    for cls, urls in URLS.items():
        out_dir = out_root / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{cls}] 총 {len(urls)}개 다운로드 및 추출 시작 ===")
        for idx, url in enumerate(urls):
            out_file = out_dir / f"{cls}_{idx+1}.npz"
            if out_file.exists():
                print(f"  스킵 (이미 존재함): {out_file.name}")
                continue
            try:
                vid_path, _ = download_youtube(url)
                extract_3d_keypoints(vid_path, dir_path=str(out_dir), name=f"{cls}_{idx+1}")
            except Exception as e:
                print(f"  에러 발생 ({cls}_{idx+1} - {url}): {e}")

    print("\n전체 다운로드 및 키포인트 추출 완료!")

if __name__ == "__main__":
    main()