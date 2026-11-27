from __future__ import annotations

"""Thu thập và chuẩn hóa dữ liệu cho chatbot."""

import argparse
import io
import json
import logging
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.step_02_chatbot import (
    STYLE_DIALOGUES,
    SYSTEM_PROMPT,
    KnowledgeRecord,
    clean_text,
    deduplicate,
    get_settings,
    load_records,
    menu_reply,
    normalize_key,
    save_records,
    stable_id,
)

LOGGER = logging.getLogger("jollibee.ingest")
MENU_URL = "https://help.jollibee.com.vn/hc/vi/articles/17575951266831"
STORES_URL = "https://help.jollibee.com.vn/hc/vi/articles/14378093877775"
MENU_API_URL = (
    "https://help.jollibee.com.vn/api/v2/help_center/vi/articles/17575951266831.json"
)
STORES_API_URL = (
    "https://help.jollibee.com.vn/api/v2/help_center/vi/articles/14378093877775.json"
)
HELP_API_URL = (
    "https://help.jollibee.com.vn/api/v2/help_center/vi/articles.json?per_page=100"
)
PROMOTIONS_URL = "https://jollibee.com.vn/blog/category/khuyen-mai"
CATALOG_CATEGORIES = {
    "Món mới món ngon": "https://jollibee.com.vn/mon-moi-mon-ngon.html",
    "Gà giòn vui vẻ": "https://jollibee.com.vn/ga-gion-vui-ve.html",
    "Mì Ý Jolly": "https://jollibee.com.vn/mi-y-sot-bo-bam.html",
    "Gà sốt cay": "https://jollibee.com.vn/ga-sot-cay.html",
    "Burger/Cơm": "https://jollibee.com.vn/burger-com.html",
    "Phần ăn phụ": "https://jollibee.com.vn/phan-an-phu.html",
    "Món tráng miệng": "https://jollibee.com.vn/mon-trang-mieng.html",
    "Thức uống": "https://jollibee.com.vn/thuc-uong.html",
}
STATIC_PAGES = [
    "https://jollibee.com.vn/dich-vu",
    "https://jollibee.com.vn/dich-vu/kid-party",
    "https://jollibee.com.vn/dich-vu/big-order",
]
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/131.0 Safari/537.36 "
    "JollibeeDemoChatbot/1.0"
)
SIZE_RE = re.compile(r"\b(vừa|lớn|nhỏ|cúp|regular|reg|jumbo)\b", re.IGNORECASE)
QUANTITY_RE = re.compile(r"^0*(\d+)\s*(?:x\s*)?(.+)$", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def parse_price(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        amount = int(value)
        return amount * 1000 if 0 < amount < 1000 else amount
    digits = re.sub(r"[^0-9]", "", clean_text(value))
    if not digits:
        return None
    amount = int(digits)
    return amount * 1000 if 0 < amount < 1000 else amount


def _composition_text(title: str, description: str = "") -> str:
    candidate = clean_text(description) or clean_text(title)
    if ":" in candidate:
        prefix, remainder = candidate.split(":", 1)
        if "combo" in normalize_key(prefix) or "+" in remainder:
            candidate = remainder
    return clean_text(re.sub(r"\(\s*mới\s*\)", "", candidate, flags=re.IGNORECASE))


def parse_combo_components(text: str) -> list[dict[str, object]]:
    """Tách chuỗi thành phần combo thành dữ liệu có cấu trúc."""
    composition = _composition_text(text)
    if "+" not in composition:
        return []
    components: list[dict[str, object]] = []
    for raw_part in re.split(r"\s*\+\s*", composition):
        raw_text = clean_text(raw_part.strip(" .,:;-"))
        if not raw_text:
            continue
        match = QUANTITY_RE.match(raw_text)
        quantity = int(match.group(1)) if match else 1
        item_text = clean_text(match.group(2) if match else raw_text)
        size_match = SIZE_RE.search(item_text)
        size = size_match.group(1).casefold() if size_match else ""
        if size == "reg" or size == "regular":
            size = "vừa"
        name = clean_text(SIZE_RE.sub("", item_text).strip(" ()-"))
        components.append(
            {
                "quantity": quantity,
                "name": name or item_text,
                "size": size,
                "dish_id": None,
                "raw_text": raw_text,
            }
        )
    return components


def classify_menu_label(title: str, category: str, description: str = "") -> str:
    normalized_title = normalize_key(title)
    normalized_category = normalize_key(category)
    if normalized_category in {"bbcs", "combo ban chay", "mon moi mon ngon"}:
        return "combo"
    if normalized_title.startswith("combo ") or normalized_title == "combo":
        return "combo"
    components = parse_combo_components(description or title)
    normalized_components = normalize_key(description or title)
    beverage_terms = {"nuoc", "pepsi", "7up", "mirinda", "cacao", "tra", "ep"}
    if len(components) >= 3 and any(
        term in normalized_components.split() for term in beverage_terms
    ):
        return "combo"
    return "dish"


def is_new_product(title: str, category: str = "") -> bool:
    text = normalize_key(f"{title} {category}")
    return "moi" in text.split() or normalize_key(category) == "mon moi mon ngon"


def _dish_key(name: str, size: str = "") -> str:
    text = clean_text(name).split("+", 1)[0]
    text = re.sub(r"^0*\d+\s*", "", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    return normalize_key(f"{text} {size}")


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.7",
        }
    )
    retries = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def _get(session: requests.Session, url: str) -> requests.Response:
    response = session.get(url, timeout=(10, 35))
    response.raise_for_status()
    return response


def _page_updated_at(soup: BeautifulSoup) -> str:
    time_node = soup.find("time")
    if time_node:
        return clean_text(
            time_node.get("datetime") or time_node.get_text(" ", strip=True)
        )
    text = soup.get_text(" ", strip=True)
    match = re.search(
        r"Ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", text, re.IGNORECASE
    )
    if match:
        day, month, year = match.groups()
        return f"{year}-{int(month):02d}-{int(day):02d}"
    return utc_now()


def parse_menu_html(html: str, source_url: str = MENU_URL) -> list[KnowledgeRecord]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise ValueError("Không tìm thấy bảng thực đơn chính thức")
    updated_at = _page_updated_at(soup)
    records: list[KnowledgeRecord] = []
    current_category = "Thực đơn"
    for row in table.find_all("tr"):
        cells = [
            clean_text(cell.get_text(" ", strip=True))
            for cell in row.find_all(["th", "td"])
        ]
        if not cells or not cells[0].isdigit():
            continue
        if len(cells) >= 4:
            _, category, name, price_text = cells[:4]
            current_category = category or current_category
        elif len(cells) == 3:
            _, name, price_text = cells
        else:
            continue
        price = parse_price(price_text)
        if not name:
            continue
        label = classify_menu_label(name, current_category)
        components = parse_combo_components(name) if label == "combo" else []
        content = f"Nhóm: {current_category}. Sản phẩm: {name}."
        if price is not None:
            content += f" Giá bán: {price:,} VNĐ."
        records.append(
            KnowledgeRecord(
                id=stable_id("menu", source_url, name),
                type="menu",
                title=name,
                content=content,
                source_url=source_url,
                category=current_category,
                updated_at=updated_at,
                price_vnd=price,
                label=label,
                is_new=is_new_product(name, current_category),
                components=components,
                metadata={
                    "source_kind": "official_help_center",
                    "source_urls": [source_url],
                },
            )
        )
    if not records:
        raise ValueError("Bảng thực đơn không có dòng dữ liệu")
    return records


def parse_stores_html(html: str, source_url: str = STORES_URL) -> list[KnowledgeRecord]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise ValueError("Không tìm thấy bảng cửa hàng chính thức")
    updated_at = _page_updated_at(soup)
    records: list[KnowledgeRecord] = []
    for row in table.find_all("tr"):
        cells = [
            clean_text(cell.get_text(" ", strip=True))
            for cell in row.find_all(["th", "td"])
        ]
        if len(cells) < 7 or cells[0].casefold().startswith("tên cửa hàng"):
            continue
        name, address, phone, open_time, close_time, region, province = cells[:7]
        if not name or not address:
            continue
        content = clean_text(
            f"Địa chỉ: {address}. Điện thoại: {phone}. Giờ mở cửa: {open_time}. "
            f"Giờ đóng cửa: {close_time}. Khu vực: {region}. Tỉnh/thành phố: {province}."
        )
        records.append(
            KnowledgeRecord(
                id=stable_id("store", source_url, name),
                type="store",
                title=name,
                content=content,
                source_url=source_url,
                category=province,
                updated_at=updated_at,
                label="address",
                metadata={
                    "address": address,
                    "phone": phone,
                    "open_time": open_time,
                    "close_time": close_time,
                    "region": region,
                    "province": province,
                    "source_kind": "official_web",
                },
            )
        )
    if not records:
        raise ValueError("Bảng cửa hàng không có dòng dữ liệu")
    return records


def help_center_records(session: requests.Session) -> list[KnowledgeRecord]:
    records: list[KnowledgeRecord] = []
    next_url: str | None = HELP_API_URL
    pages = 0
    while next_url and pages < 10:
        payload = _get(session, next_url).json()
        for article in payload.get("articles", []):
            if article.get("id") in {17575951266831, 14378093877775}:
                continue
            title = clean_text(article.get("title"))
            body = BeautifulSoup(article.get("body") or "", "html.parser").get_text(
                " ", strip=True
            )
            body = clean_text(body)
            url = clean_text(article.get("html_url"))
            if not title or not body or not url:
                continue
            records.append(
                KnowledgeRecord(
                    id=stable_id("faq", url, title),
                    type="faq",
                    title=title,
                    content=body[:12000],
                    source_url=url,
                    category="Help Center",
                    updated_at=clean_text(article.get("updated_at")),
                    label="faq",
                    metadata={
                        "source_kind": "official_api",
                        "article_id": article.get("id"),
                    },
                )
            )
        next_url = payload.get("next_page")
        pages += 1
    return records


def _main_text(soup: BeautifulSoup) -> tuple[str, str]:
    for node in soup.select("script, style, noscript, svg, form, nav, footer, header"):
        node.decompose()
    main = (
        soup.select_one("article, main, .page-content, .blog-detail, .content")
        or soup.body
        or soup
    )
    heading = main.find(["h1", "h2"]) or soup.find("title")
    title = clean_text(
        heading.get_text(" ", strip=True) if heading else "Thông tin Jollibee"
    )
    return title, clean_text(main.get_text(" ", strip=True))


def static_page_record(
    session: requests.Session, url: str, record_type: str = "service"
) -> KnowledgeRecord:
    response = _get(session, url)
    soup = BeautifulSoup(response.text, "html.parser")
    title, content = _main_text(soup)
    return KnowledgeRecord(
        id=stable_id(record_type, url, title),
        type=record_type,
        title=title,
        content=content[:12000],
        source_url=url,
        category="Dịch vụ" if record_type == "service" else "Khuyến mãi",
        updated_at=_page_updated_at(soup),
        label=record_type,
        metadata={"source_kind": "official_web"},
    )


def promotion_records(
    session: requests.Session, limit: int = 15
) -> list[KnowledgeRecord]:
    response = _get(session, PROMOTIONS_URL)
    soup = BeautifulSoup(response.text, "html.parser")
    links: list[str] = []
    for anchor in soup.select('a[href*="/blog/post/"]'):
        href = anchor.get("href")
        if not isinstance(href, str):
            continue
        url = urljoin(PROMOTIONS_URL, href)
        if url not in links:
            links.append(url)
    return [static_page_record(session, url, "promotion") for url in links[:limit]]


def _json_ld_products(soup: BeautifulSoup) -> list[dict[str, object]]:
    products: list[dict[str, object]] = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            payload = json.loads(script.string or "")
        except (TypeError, json.JSONDecodeError):
            continue
        queue = payload if isinstance(payload, list) else [payload]
        for item in queue:
            if not isinstance(item, dict):
                continue
            graph = item.get("@graph")
            if isinstance(graph, list):
                queue.extend(graph)
            item_type = item.get("@type")
            if item_type == "Product" or (
                isinstance(item_type, list) and "Product" in item_type
            ):
                products.append(item)
    return products


def parse_catalog_category_html(
    html: str, category: str, source_url: str
) -> list[KnowledgeRecord]:
    """Đọc các product card trên category page của catalog đặt món."""
    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select(
        "li.product-item, .products-grid .product-item-info, .product-items .product-item"
    )
    records: list[KnowledgeRecord] = []
    seen_urls: set[str] = set()
    for card in cards:
        link = card.select_one("a.product-item-link, .product-item-name a, a[href]")
        title_node = card.select_one(
            ".product-item-name-text, .product-item-name, [itemprop='name']"
        )
        title = clean_text(
            link.get_text(" ", strip=True)
            if link is not None
            else title_node.get_text(" ", strip=True)
            if title_node is not None
            else ""
        )
        href = link.get("href") if link is not None else None
        if not isinstance(href, str):
            action_node = card.select_one("[data-mage-init*='popup-product-view']")
            action_config = (
                clean_text(action_node.get("data-mage-init")) if action_node else ""
            )
            action_match = re.search(r'"action"\s*:\s*"([^"]+)"', action_config)
            href = action_match.group(1) if action_match else None
        info_node = card.select_one(".product-item-info")
        product_id = clean_text(
            (info_node.get("data-id") if info_node else None)
            or card.get("data-product-item")
        )
        if not isinstance(href, str) and product_id:
            href = f"#product-{product_id}"
        if not title or not isinstance(href, str):
            continue
        product_url = urljoin(source_url, href)
        if product_url in seen_urls:
            continue
        seen_urls.add(product_url)
        description_node = card.select_one(
            ".product-item-description, .product-item-details .description, "
            ".product-item-details [itemprop='description']"
        )
        description = clean_text(
            description_node.get_text(" ", strip=True) if description_node else ""
        )
        prices = [
            price
            for node in card.select(".price")
            if (price := parse_price(node.get_text(" ", strip=True))) is not None
        ]
        price_min = min(prices) if prices else None
        price_max = max(prices) if prices else None
        label = classify_menu_label(title, category, description)
        component_source = description or title
        components = (
            parse_combo_components(component_source) if label == "combo" else []
        )
        content = clean_text(
            f"Nhóm catalog: {category}. Sản phẩm: {title}. "
            f"{description}."
            + (
                f" Giá từ {price_min:,} đến {price_max:,} VNĐ."
                if price_min is not None
                and price_max is not None
                and price_max > price_min
                else f" Giá bán: {price_min:,} VNĐ."
                if price_min is not None
                else ""
            )
        )
        records.append(
            KnowledgeRecord(
                id=stable_id("menu", product_url, title),
                type="menu",
                title=title,
                content=content,
                source_url=product_url,
                category=category,
                price_vnd=price_min,
                label=label,
                is_new=is_new_product(title, category),
                components=components,
                metadata={
                    "source_kind": "official_catalog",
                    "source_urls": [product_url, source_url],
                    "catalog_category": category,
                    "catalog_category_url": source_url,
                    "catalog_product_id": product_id,
                    "composition": description,
                    "price_min_vnd": price_min,
                    "price_max_vnd": price_max,
                    "crawled_at": utc_now(),
                },
            )
        )

    if records:
        return records

    for product in _json_ld_products(soup):
        title = clean_text(product.get("name"))
        product_url = clean_text(product.get("url")) or source_url
        if not title:
            continue
        description = clean_text(product.get("description"))
        offers = product.get("offers")
        offer_list = offers if isinstance(offers, list) else [offers]
        prices = [
            price
            for offer in offer_list
            if isinstance(offer, dict)
            and (price := parse_price(offer.get("price"))) is not None
        ]
        price_min = min(prices) if prices else None
        price_max = max(prices) if prices else None
        label = classify_menu_label(title, category, description)
        records.append(
            KnowledgeRecord(
                id=stable_id("menu", product_url, title),
                type="menu",
                title=title,
                content=clean_text(f"Nhóm catalog: {category}. {description}"),
                source_url=product_url,
                category=category,
                price_vnd=price_min,
                label=label,
                is_new=is_new_product(title, category),
                components=(
                    parse_combo_components(description or title)
                    if label == "combo"
                    else []
                ),
                metadata={
                    "source_kind": "official_catalog",
                    "source_urls": [product_url, source_url],
                    "catalog_category": category,
                    "catalog_category_url": source_url,
                    "composition": description,
                    "price_min_vnd": price_min,
                    "price_max_vnd": price_max,
                    "sku": clean_text(product.get("sku")),
                    "crawled_at": utc_now(),
                },
            )
        )
    return records


def enrich_catalog_record(record: KnowledgeRecord, html: str) -> None:
    """Bổ sung SKU và mô tả từ product detail mà không ghi đè giá chuẩn."""
    soup = BeautifulSoup(html, "html.parser")
    sku_node = soup.select_one(
        ".product.attribute.sku .value, [itemprop='sku'], [data-th='SKU']"
    )
    sku = clean_text(sku_node.get_text(" ", strip=True) if sku_node else "")
    description_node = soup.select_one(
        ".product.attribute.description .value, [itemprop='description']"
    )
    description = clean_text(
        description_node.get_text(" ", strip=True) if description_node else ""
    )
    for product in _json_ld_products(soup):
        sku = sku or clean_text(product.get("sku"))
        description = description or clean_text(product.get("description"))
    if sku:
        record.metadata["sku"] = sku
    if description:
        record.metadata["composition"] = description
        if record.label == "combo":
            components = parse_combo_components(description)
            if components:
                record.components = components


def catalog_menu_records(
    session: requests.Session,
) -> tuple[list[KnowledgeRecord], list[str]]:
    records: list[KnowledgeRecord] = []
    errors: list[str] = []
    for category, category_url in CATALOG_CATEGORIES.items():
        category_records: list[KnowledgeRecord] = []
        last_error = "không tìm thấy product card"
        with _session() as category_session:
            for attempt in range(3):
                try:
                    response = _get(category_session, category_url)
                    category_records = parse_catalog_category_html(
                        response.text, category, category_url
                    )
                    if category_records:
                        break
                except (requests.RequestException, ValueError) as exc:
                    last_error = str(exc)
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
        if not category_records:
            errors.append(f"{category}: {last_error}")
            continue
        records.extend(category_records)

    unique: dict[str, KnowledgeRecord] = {}
    for record in records:
        unique.setdefault(record.source_url, record)
    for record in unique.values():
        if "#product-" in record.source_url:
            continue
        try:
            enrich_catalog_record(record, _get(session, record.source_url).text)
            time.sleep(0.05)
        except requests.RequestException as exc:
            errors.append(f"{record.source_url}: {exc}")
    return list(unique.values()), errors


def _menu_merge_key(record: KnowledgeRecord) -> str:
    composition = clean_text(record.metadata.get("composition"))
    value = _composition_text(record.title, composition)
    value = value.replace("Mỳ", "Mì").replace("mỳ", "mì")
    value = re.sub(r"\b(reg|regular)\b", "vừa", value, flags=re.IGNORECASE)
    return normalize_key(value)


def merge_menu_records(
    help_records: list[KnowledgeRecord], catalog_records: list[KnowledgeRecord]
) -> list[KnowledgeRecord]:
    merged = list(help_records)
    by_title = {normalize_key(record.title): record for record in merged}
    by_composition = {_menu_merge_key(record): record for record in merged}
    for catalog in catalog_records:
        target = by_title.get(normalize_key(catalog.title)) or by_composition.get(
            _menu_merge_key(catalog)
        )
        if target is None:
            merged.append(catalog)
            by_title[normalize_key(catalog.title)] = catalog
            by_composition[_menu_merge_key(catalog)] = catalog
            continue

        if normalize_key(catalog.title) != normalize_key(target.title):
            aliases = [*target.aliases, catalog.title]
            target.aliases = list(dict.fromkeys(alias for alias in aliases if alias))
        source_urls = [
            target.source_url,
            *target.metadata.get("source_urls", []),
            catalog.source_url,
            *catalog.metadata.get("source_urls", []),
        ]
        target.metadata.update(catalog.metadata)
        target.metadata["source_kind"] = "official_merged"
        target.metadata["source_urls"] = list(dict.fromkeys(source_urls))
        target.label = "combo" if "combo" in {target.label, catalog.label} else "dish"
        target.is_new = target.is_new or catalog.is_new
        if catalog.components and not target.components:
            target.components = catalog.components
        if target.label == "combo" and catalog.components:
            target.components = catalog.components
    return merged


def link_combo_components(records: list[KnowledgeRecord]) -> None:
    dish_ids: dict[str, str] = {}
    for record in records:
        if record.label != "dish":
            continue
        keys = {_dish_key(record.title)}
        keys.update(_dish_key(alias) for alias in record.aliases)
        for key in keys:
            if key:
                dish_ids.setdefault(key, record.id)

    for record in records:
        if record.label != "combo":
            continue
        for component in record.components:
            name = clean_text(component.get("name"))
            size = clean_text(component.get("size"))
            component["dish_id"] = dish_ids.get(_dish_key(name, size))


def crawl_official_records() -> tuple[list[KnowledgeRecord], dict[str, int], list[str]]:
    session = _session()
    records: list[KnowledgeRecord] = []
    counts: dict[str, int] = {}
    crawl_errors: list[str] = []

    menu_article = _get(session, MENU_API_URL).json()["article"]
    menu = parse_menu_html(str(menu_article.get("body", "")))
    for record in menu:
        record.updated_at = (
            clean_text(menu_article.get("updated_at")) or record.updated_at
        )
    try:
        catalog_menu, catalog_errors = catalog_menu_records(session)
    except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
        catalog_menu = []
        catalog_errors = [str(exc)]
    menu = merge_menu_records(menu, catalog_menu)
    link_combo_components(menu)
    records.extend(menu)
    counts["menu"] = len(menu)
    counts["catalog_menu"] = len(catalog_menu)
    crawl_errors.extend(catalog_errors)

    stores_article = _get(session, STORES_API_URL).json()["article"]
    stores = parse_stores_html(str(stores_article.get("body", "")))
    for record in stores:
        record.updated_at = (
            clean_text(stores_article.get("updated_at")) or record.updated_at
        )
    records.extend(stores)
    counts["store"] = len(stores)

    faq = help_center_records(session)
    records.extend(faq)
    counts["faq"] = len(faq)

    services: list[KnowledgeRecord] = []
    for url in STATIC_PAGES:
        try:
            services.append(static_page_record(session, url))
        except requests.RequestException as exc:
            LOGGER.warning("Không tải được trang dịch vụ %s: %s", url, exc)
    records.extend(services)
    counts["service"] = len(services)

    try:
        promotions = promotion_records(session)
    except requests.RequestException as exc:
        LOGGER.warning("Không tải được khuyến mãi: %s", exc)
        promotions = []
    records.extend(promotions)
    counts["promotion"] = len(promotions)
    return records, counts, crawl_errors


def build_knowledge_base(output_path: Path) -> dict[str, object]:
    official_records, crawl_counts, catalog_errors = crawl_official_records()
    menu = [record for record in official_records if record.type == "menu"]
    link_combo_components(menu)
    final_records = deduplicate(official_records)
    save_records(output_path, final_records)
    return {
        "output": str(output_path),
        "records": len(final_records),
        "menu_source": "official_web",
        "crawl_counts": crawl_counts,
        "crawl_error": "",
        "catalog_errors": catalog_errors,
    }


def build_persona_dataset(knowledge_path: Path) -> dict[str, object]:
    """Generate grounded synthetic conversations, separate from runtime knowledge."""
    records = load_records(knowledge_path)
    if not records:
        raise ValueError("Chưa có dữ liệu tri thức để tạo hội thoại")
    rows = []
    for index, (question, answer) in enumerate(STYLE_DIALOGUES):
        rows.append(
            {
                "id": f"style-{index}",
                "synthetic": True,
                "source_ids": [],
                "source_urls": [],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    for record in records:
        if record.label not in {"dish", "combo"}:
            continue
        for index, question in enumerate(record.questions):
            rows.append(
                {
                    "id": f"{record.id}-{index}",
                    "synthetic": True,
                    "source_ids": [record.id],
                    "source_urls": [record.source_url],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Thông tin món: {record.content}\nThành phần: {json.dumps(record.components, ensure_ascii=False)}\nCâu hỏi: {question}",
                        },
                        {"role": "assistant", "content": menu_reply(record)},
                    ],
                }
            )
    output = knowledge_path.parent / "persona_dialogues.jsonl"
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    return {"output": str(output), "conversations": len(rows), "synthetic": True}


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Tạo một file tri thức duy nhất cho chatbot Jollibee"
    )
    parser.add_argument("--output", type=Path, default=get_settings().knowledge_file)
    parser.add_argument(
        "--persona",
        action="store_true",
        help="Tạo dataset hội thoại từ JSONL hiện có, không crawl lại",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = (
        build_persona_dataset(args.output)
        if args.persona
        else build_knowledge_base(args.output)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
