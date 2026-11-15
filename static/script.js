const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const chatBox = document.getElementById("chat-box");
const sendButton = document.getElementById("send-button");

function themTinNhan(noiDung, loai) {
    const message = document.createElement("div");
    message.className = "message " + loai;
    message.textContent = noiDung;
    chatBox.appendChild(message);
    chatBox.scrollTop = chatBox.scrollHeight;
}

async function guiTinNhan() {
    const cauHoi = input.value.trim();

    if (!cauHoi || sendButton.disabled) return;

    themTinNhan(cauHoi, "user");
    input.value = "";
    sendButton.disabled = true;

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ message: cauHoi })
        });

        if (!response.ok) {
            throw new Error("Lỗi máy chủ");
        }

        const data = await response.json();
        themTinNhan(data.reply, "bot");
    } catch (error) {
        themTinNhan(
            "Không thể kết nối máy chủ. Bạn hãy thử lại nhé!",
            "bot"
        );
    } finally {
        sendButton.disabled = false;
        input.focus();
    }
}

form.addEventListener("submit", function(event) {
    event.preventDefault();
    guiTinNhan();
});

function chonCauHoi(cauHoi) {
    input.value = cauHoi;
    guiTinNhan();
}
