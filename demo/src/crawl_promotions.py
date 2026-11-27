from __future__ import annotations
"""Thu thập bài trong chuyên mục khuyến mãi Jollibee: python src/crawl_promotions.py

Không đoán thời hạn. Giữ start_date/end_date trống nếu trang không ghi rõ.
Sau khi xác minh ngày với nguồn chính thức, người quản trị mới sửa
start_date, end_date, verified_dates=true trong data/promotions.jsonl.
"""
import json
import re
import sys
import hashlib
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
try:
    from bs4 import BeautifulSoup
except ImportError:
    raise SystemExit("Cần cài: python -m pip install beautifulsoup4")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "promotions.jsonl"
CATEGORY = "https://jollibee.com.vn/blog/category/khuyen-mai"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; StudentResearchBot/1.0)"}


def fetch(url):
    response = requests.get(url, headers=HEADERS, timeout=20)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def publication_date(soup):
    for selector in ('meta[property="article:published_time"]', 'meta[name="date"]', 'time[datetime]'):
        tag = soup.select_one(selector)
        value = (tag.get("content") or tag.get("datetime") or "") if tag else ""
        if re.match(r"\d{4}-\d{2}-\d{2}", value):
            return value[:10]
    text = clean(soup.get_text(" ",strip=True))
    m = re.search(r"(?:Posted:|Đăng ngày:)\s*([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})",text,re.I)
    if m:
        from datetime import datetime
        try:
            return datetime.strptime(" ".join(m.groups()), "%B %d %Y").date().isoformat()
        except ValueError: pass
    return ""


def collect_urls(soup):
    urls=set()
    for a in soup.select('a[href*="/blog/post/"]'):
        url=urljoin(CATEGORY, a.get('href','')).split('#')[0].split('?')[0]
        if urlparse(url).netloc=='jollibee.com.vn' and '/blog/post/' in url:
            urls.add(url)
    return sorted(urls)


def main():
    previous={}
    if OUT.exists():
        for line in OUT.read_text(encoding='utf8').splitlines():
            if not line.strip(): continue
            try:
                r=json.loads(line)
                if r.get('source_url'): previous[r['source_url']]=r
            except json.JSONDecodeError: pass
    try:
        soup=fetch(CATEGORY)
        urls=collect_urls(soup)
    except requests.RequestException as exc:
        print(f'Không tải được trang: {exc}. File cũ được giữ nguyên.')
        return 1
    if not urls:
        print('Không thấy liên kết bài viết; website có thể đã thay đổi. Không xóa dữ liệu cũ.')
        return 1
    added=0
    for url in urls[:40]:
        try:
            page=fetch(url)
        except requests.RequestException as exc:
            print('Bỏ qua do lỗi mạng:',url,exc)
            continue
        h=page.select_one('h1')
        title=clean(h.get_text(' ',strip=True)) if h else ''
        body=page.select_one('.post-content, .post-content-entry, .blog-post-content, article') or page
        description=clean(body.get_text(' ',strip=True))[:700]
        if not title or not description: continue
        # Trang chuyên mục có bài giới thiệu món mới; chỉ lấy bài có dấu hiệu ưu đãi cụ thể.
        normalized=(title+' '+description).lower()
        if not any(word in normalized for word in ('deal', 'ưu đãi', 'giảm giá', 'giảm ', 'mã khuyến mãi', 'combo chỉ', 'khuyến mãi')):
            continue
        published=publication_date(page)
        old=previous.get(url,{})
        item={
            'id':old.get('id') or hashlib.sha1(url.encode()).hexdigest()[:16],
            'type':'promotion','label':'promotion','title':title,'description':description,
            'source_url':url,'published_at':published or old.get('published_at',''),
            'start_date':old.get('start_date',''),'end_date':old.get('end_date',''),
            'verified_dates':old.get('verified_dates',False),
            'checked_at':date.today().isoformat(),
            'date_note':old.get('date_note','Ngày đăng bài không được tính là ngày bắt đầu. Chưa xác minh thời hạn.')
        }
        if url not in previous: added+=1
        previous[url]=item
    if not previous:
        print('Không thu được khuyến mãi nào; không ghi file rỗng.')
        return 1
    OUT.parent.mkdir(parents=True,exist_ok=True)
    # An toàn: ghi tạm rồi đổi file; không xóa các bản ghi từng có.
    tmp=OUT.with_suffix('.jsonl.tmp')
    tmp.write_text(''.join(json.dumps(previous[k],ensure_ascii=False)+'\n' for k in sorted(previous)),encoding='utf8')
    tmp.replace(OUT)
    print(f'Đã lưu {len(previous)} bài vào {OUT} (mới: {added}).')
    print('Lưu ý: ngày đăng bài KHÔNG phải thời hạn áp dụng. Chưa xác minh => bot không nói đang khuyến mãi.')
    return 0

if __name__=='__main__': sys.exit(main())
