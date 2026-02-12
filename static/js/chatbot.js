document.addEventListener("DOMContentLoaded", () => {
  const chatIcon = document.querySelector(".chat_icon");
  const chatBox = document.querySelector(".chat_box");
  const chatMessages = document.getElementById("chat_messages");
  const chatInput = document.getElementById("chat_input");
  const chatSend = document.getElementById("chat_send");

  if (!chatIcon || !chatBox || !chatMessages || !chatInput || !chatSend) {
    return;
  }

  chatIcon.addEventListener("click", () => {
    chatBox.classList.toggle("active");
  });

  const appendMessage = (text, type) => {
    const bubble = document.createElement("div");
    bubble.className = `chat_bubble ${type}`;
    bubble.textContent = text;
    chatMessages.appendChild(bubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  };

  const sendMessage = async () => {
    const message = chatInput.value.trim();
    if (!message) return;

    appendMessage(message, "user");
    chatInput.value = "";

    try {
      const response = await fetch("/chatbot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message })
      });

      if (!response.ok) {
        appendMessage("Sorry, something went wrong. Please try again.", "bot");
        return;
      }

      const data = await response.json();
      appendMessage(data.response || "I'm here to help.", "bot");
    } catch (error) {
      appendMessage("Sorry, I couldn't connect right now.", "bot");
    }
  };

  chatSend.addEventListener("click", sendMessage);
  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      sendMessage();
    }
  });
});
