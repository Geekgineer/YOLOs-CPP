#!/usr/bin/env python3
"""Compile every C++ snippet in the Markdown files, so the docs cannot drift from the API.

Snippets without a main() are wrapped in a function, with the variables in CONTEXT
already declared. Put <!-- not compiled --> on the line above a snippet that is a
declaration listing or a template rather than code to paste.

Usage: python3 scripts/check_doc_snippets.py <onnxruntime include dir> [OpenCV include dir]
"""

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER = "<!-- not compiled -->"
SNIPPET = re.compile(r"^```(?:cpp|c\+\+)\n(.*?)^```", re.S | re.M)

HEADERS = """#include <opencv2/opencv.hpp>
#include <chrono>
#include <filesystem>
#include <iostream>
#include "yolos/yolos.hpp"
"""

CONTEXT = """
extern cv::Mat frame, image, mask, depth, firstDepth;
extern std::vector<cv::Mat> images;
extern yolos::det::YOLODetector detector;
extern yolos::BoundingBox box;
extern std::vector<yolos::BoundingBox> boxes;
extern std::vector<yolos::KeyPoint> keypoints;
extern std::vector<float> scores;
extern std::vector<int> classIds;
extern std::vector<int64_t> inputShape;
extern std::string label;
extern cv::Scalar color;
extern float alpha, confThreshold, iouThreshold;
extern int x, y;
extern Ort::MemoryInfo memoryInfo;
"""


def to_source(code):
    if "int main(" in code:
        return code
    lines = code.split("\n")
    includes = [line for line in lines if line.startswith("#include")]
    body = [line for line in lines if not line.startswith("#include")]
    return "\n".join([HEADERS, *includes, CONTEXT, "void snippet() {", *body, "}", ""])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    includes = [ROOT / "include", ROOT / "examples", *sys.argv[1:]]
    if len(sys.argv) == 2:
        includes.append("/usr/include/opencv4")
    command = [os.environ.get("CXX", "c++"), "-std=c++17", "-fsyntax-only", "-w"]
    command += [f"-I{path}" for path in includes]

    files = subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT, text=True).split()
    snippets, skipped = [], 0
    for name in files:
        text = (ROOT / name).read_text(encoding="utf-8")
        for match in SNIPPET.finditer(text):
            if text[: match.start()].rstrip().endswith(MARKER):
                skipped += 1
            else:
                line = text.count("\n", 0, match.start()) + 1
                snippets.append((f"{name}:{line}", match.group(1)))
    if not snippets:
        sys.exit("No snippets found")

    with tempfile.TemporaryDirectory() as tmp:

        def check(item):
            index, (where, code) = item
            source = Path(tmp) / f"{index}.cpp"
            source.write_text(to_source(code), encoding="utf-8")
            result = subprocess.run([*command, str(source)], capture_output=True, text=True)
            return where, result.returncode, result.stderr

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            failed = [r for r in pool.map(check, enumerate(snippets)) if r[1] != 0]

    for where, _, stderr in failed:
        errors = [line.split("error: ", 1)[1] for line in stderr.splitlines() if "error: " in line]
        print(f"{where}: {' | '.join(errors[:3]) or stderr.strip()[:300]}")
    print(f"{len(snippets) - len(failed)} of {len(snippets)} snippets compile, {skipped} marked as not compiled")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
