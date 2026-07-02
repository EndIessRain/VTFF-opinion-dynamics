# -*- coding: utf-8 -*-
"""
merge_fig4.py
-------------
将 Fig_Updated_Final.pdf 的左半图 (A) 与
Fig4_Scaling_and_Dynamics.pdf 的右半图 (B) 合并为一张 PDF。

使用 matplotlib 读取 PDF 渲染为高分辨率位图后拼合，
确保输出质量与矢量图视觉一致。
"""

import matplotlib
matplotlib.use('Agg')  # 无头模式，避免弹窗
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread
import subprocess
import os
import sys

base_dir = os.path.dirname(os.path.abspath(__file__))

FILE_A = os.path.join(base_dir, 'Fig_Updated_Final.pdf')
FILE_B = os.path.join(base_dir, 'Fig4_Scaling_and_Dynamics.pdf')
OUTPUT  = os.path.join(base_dir, 'Fig4_Combined.pdf')

DPI = 300  # 渲染分辨率

def pdf_to_image(pdf_path, dpi=300):
    """将单页 PDF 渲染为 numpy array (通过临时 PNG)"""
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    page = doc[0]
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    
    import numpy as np
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    doc.close()
    return img

def main():
    try:
        import fitz
    except ImportError:
        print("[ERROR] PyMuPDF not installed. Run: pip install PyMuPDF")
        sys.exit(1)
    
    for f in [FILE_A, FILE_B]:
        if not os.path.exists(f):
            print(f"[ERROR] File not found: {f}")
            sys.exit(1)
    
    print(f"[1/4] Rendering {os.path.basename(FILE_A)} at {DPI} dpi...")
    img_a_full = pdf_to_image(FILE_A, DPI)
    
    print(f"[2/4] Rendering {os.path.basename(FILE_B)} at {DPI} dpi...")
    img_b_full = pdf_to_image(FILE_B, DPI)
    
    h_a, w_a = img_a_full.shape[:2]
    h_b, w_b = img_b_full.shape[:2]
    
    img_left  = img_a_full[:, :w_a // 2, :]   # 左半
    img_right = img_b_full[:, w_b // 2:, :]    # 右半
    
    print(f"[3/4] Panel A: {img_left.shape[1]}x{img_left.shape[0]} px | "
          f"Panel B: {img_right.shape[1]}x{img_right.shape[0]} px")
    
    import numpy as np
    
    h_left, w_left = img_left.shape[:2]
    h_right, w_right = img_right.shape[:2]
    
    target_h = max(h_left, h_right)
    
    if h_left != target_h:
        from PIL import Image
        pil_img = Image.fromarray(img_left)
        new_w = int(w_left * target_h / h_left)
        pil_img = pil_img.resize((new_w, target_h), Image.LANCZOS)
        img_left = np.array(pil_img)
    
    if h_right != target_h:
        from PIL import Image
        pil_img = Image.fromarray(img_right)
        new_w = int(w_right * target_h / h_right)
        pil_img = pil_img.resize((new_w, target_h), Image.LANCZOS)
        img_right = np.array(pil_img)
    
    fig_w_inches = (img_left.shape[1] + img_right.shape[1]) / DPI
    fig_h_inches = target_h / DPI
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w_inches, fig_h_inches),
                                     gridspec_kw={
                                         'width_ratios': [img_left.shape[1], img_right.shape[1]],
                                         'wspace': 0
                                     })
    
    ax1.imshow(img_left)
    ax1.axis('off')
    
    ax2.imshow(img_right)
    ax2.axis('off')
    
    print(f"[4/4] Saving to {os.path.basename(OUTPUT)}...")
    fig.savefig(OUTPUT, format='pdf', bbox_inches='tight', pad_inches=0.02, dpi=DPI)
    plt.close(fig)
    
    size_kb = os.path.getsize(OUTPUT) / 1024
    print(f"[OK] Saved: {OUTPUT} ({size_kb:.0f} KB)")

if __name__ == "__main__":
    main()
