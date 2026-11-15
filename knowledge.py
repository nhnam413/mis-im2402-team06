import re
from pathlib import Path

import pandas as pd

DUONG_DAN = Path(__file__).parent / "data" / "knowledge_base.csv"


def tach_tu(text):
    """Tách từ đơn giản để so khớp câu hỏi tiếng Việt."""
    return set(re.findall(r"[a-zA-ZÀ-ỹ0-9]+", str(text).lower()))


def tim_cau_tra_loi(cau_hoi):
    if not DUONG_DAN.exists():
        return ""

    du_lieu = pd.read_csv(DUONG_DAN, encoding="utf-8-sig")
    tu_khoa_hoi = tach_tu(cau_hoi)

    diem_cao_nhat = 0
    cau_tra_loi_tot_nhat = ""

    for _, dong in du_lieu.iterrows():
        tu_khoa_du_lieu = tach_tu(dong.get("tu_khoa", ""))
        diem = len(tu_khoa_hoi & tu_khoa_du_lieu)

        if diem > diem_cao_nhat:
            diem_cao_nhat = diem
            cau_tra_loi_tot_nhat = str(dong.get("cau_tra_loi", ""))

    # Ngưỡng đơn giản cho bản demo; cần kiểm thử và cải thiện sau.
    if diem_cao_nhat < 1:
        return ""

    return cau_tra_loi_tot_nhat
