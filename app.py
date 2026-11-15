from flask import Flask, render_template, request, jsonify
from knowledge import tim_cau_tra_loi

app = Flask(__name__)


@app.route("/")
def trang_chu():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    du_lieu = request.get_json(silent=True) or {}
    cau_hoi = str(du_lieu.get("message", "")).strip()

    if not cau_hoi:
        return jsonify({"reply": "Bạn vui lòng nhập câu hỏi nhé!"})

    tra_loi = tim_cau_tra_loi(cau_hoi)

    if not tra_loi:
        tra_loi = (
            "Xin lỗi, mình chưa tìm thấy thông tin phù hợp. "
            "Bạn vui lòng liên hệ cửa hàng Jollibee để được hỗ trợ nhé!"
        )

    return jsonify({"reply": tra_loi})


if __name__ == "__main__":
    app.run(debug=True)
