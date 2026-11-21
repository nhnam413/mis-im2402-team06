from src.step_01_ingest import (
    classify_menu_label,
    link_combo_components,
    merge_menu_records,
    parse_catalog_category_html,
    parse_combo_components,
    parse_menu_html,
    parse_stores_html,
)
from src.step_02_chatbot import KnowledgeRecord


def test_parse_menu_html() -> None:
    html = """
    <html><body><p>Ngày 10 tháng 11 năm 2026</p><table>
    <tr><th>STT</th><th>NHÓM</th><th>TÊN SẢN PHẨM</th><th>GIÁ BÁN</th></tr>
    <tr><td>1</td><td>GÀ</td><td>1 Miếng gà</td><td>33,000</td></tr>
    <tr><td>2</td><td>2 Miếng gà</td><td>66,000</td></tr>
    <tr><td>3</td><td>Combo: 1 Miếng gà + 1 Khoai vừa + 1 Nước ngọt vừa</td><td>53,000</td></tr>
    </table></body></html>
    """
    records = parse_menu_html(html, "https://example.test/menu")
    assert [record.price_vnd for record in records] == [33000, 66000, 53000]
    assert records[1].category == "GÀ"
    assert records[2].label == "combo"
    assert len(records[2].components) == 3


def test_parse_stores_html() -> None:
    html = """
    <html><body><table>
    <tr><th>Tên cửa hàng</th><th>Địa chỉ</th><th>SĐT</th><th>Mở</th><th>Đóng</th><th>Vùng</th><th>Tỉnh</th></tr>
    <tr><td>JBVN001</td><td>191 Quang Trung</td><td>0283</td><td>8:30</td><td>21:00</td><td>HCM</td><td>TP.HCM</td></tr>
    </table></body></html>
    """
    records = parse_stores_html(html, "https://example.test/stores")
    assert len(records) == 1
    assert records[0].metadata["open_time"] == "8:30"
    assert records[0].label == "address"


def test_combo_components_include_quantity_size_and_link() -> None:
    components = parse_combo_components(
        "Combo: 2 Miếng gà giòn vui vẻ + 1 Mì Ý Jolly vừa + 1 Pepsi vừa"
    )
    assert components[0]["quantity"] == 2
    assert components[1]["name"] == "Mì Ý Jolly"
    assert components[1]["size"] == "vừa"

    dish = KnowledgeRecord(
        id="dish-mi",
        type="menu",
        label="dish",
        title="1 Mì Ý Jolly vừa",
        content="Mì Ý Jolly vừa",
        source_url="https://example.test/dish",
    )
    combo = KnowledgeRecord(
        id="combo-1",
        type="menu",
        label="combo",
        title="Combo Mì Ý",
        content="Combo Mì Ý",
        source_url="https://example.test/combo",
        components=components,
    )
    link_combo_components([dish, combo])
    assert combo.components[1]["dish_id"] == "dish-mi"


def test_catalog_parser_and_help_center_price_precedence() -> None:
    html = """
    <ul class="products-grid product-items">
      <li class="product-item">
        <span class="product-item-name-text">Combo Mới</span>
        <span class="js-quickview-trigger"
              data-mage-init='{"popup-product-view":{"action":"/combo-moi.html"}}'></span>
        <div class="product-item-description">1 Burger gà + 1 Khoai vừa + 1 Pepsi vừa</div>
        <span class="price">69,000 ₫</span><span class="price">85,000 ₫</span>
      </li>
    </ul>
    """
    catalog = parse_catalog_category_html(
        html, "Món mới món ngon", "https://jollibee.com.vn/menu"
    )
    assert len(catalog) == 1
    assert catalog[0].label == "combo"
    assert catalog[0].is_new
    assert catalog[0].metadata["price_max_vnd"] == 85000

    help_record = KnowledgeRecord(
        id="help-combo",
        type="menu",
        label="combo",
        title="Combo Mới",
        content="Giá chuẩn Help Center",
        source_url="https://help.example/combo",
        price_vnd=69000,
        components=parse_combo_components("1 Burger gà + 1 Khoai vừa + 1 Pepsi vừa"),
    )
    merged = merge_menu_records([help_record], catalog)
    assert len(merged) == 1
    assert merged[0].price_vnd == 69000
    assert merged[0].metadata["price_max_vnd"] == 85000


def test_catalog_parser_keeps_simple_product_without_detail_url() -> None:
    html = """
    <ul class="products-grid product-items">
      <li class="item product product-item" data-product-item="1930006">
        <div class="product-item-info" data-id="623">
          <span class="product-item-name-text">Khoai Tây Chiên Vừa</span>
          <div class="product-item-description">Khoai tây chiên cỡ vừa</div>
          <span class="price">25,000 ₫</span>
        </div>
      </li>
    </ul>
    """
    records = parse_catalog_category_html(
        html, "Phần ăn phụ", "https://jollibee.com.vn/phan-an-phu.html"
    )
    assert len(records) == 1
    assert records[0].source_url.endswith("#product-623")
    assert records[0].metadata["catalog_product_id"] == "623"
    assert records[0].label == "dish"


def test_menu_label_does_not_treat_sauce_as_combo() -> None:
    assert (
        classify_menu_label(
            "2 Miếng gà giòn vui vẻ + 2 Tương chua ngọt", "GÀ GIÒN VUI VẺ"
        )
        == "dish"
    )
