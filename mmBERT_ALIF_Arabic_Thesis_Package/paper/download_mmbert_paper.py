"""
Run this script once on a machine with internet access (or inside Antigravity terminal)
to download the official mmBERT paper PDF from arXiv directly into this folder.
"""
import os
import urllib.request

PAPERS = {
    "mmBERT_arXiv_2509.06888.pdf": "https://arxiv.org/pdf/2509.06888.pdf",
}

def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    for filename, url in PAPERS.items():
        dest = os.path.join(out_dir, filename)
        print(f"Downloading {url} -> {dest} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
            f.write(resp.read())
        print(f"Saved: {dest} ({os.path.getsize(dest) / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
