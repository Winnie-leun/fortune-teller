const intro = document.getElementById("intro");
const errorBox = document.getElementById("error");
const formView = document.getElementById("form-view");
const chatView = document.getElementById("chat-view");
const readingForm = document.getElementById("reading-form");
const startButton = document.getElementById("start");
const profileLine = document.getElementById("profile-line");
const modePill = document.getElementById("mode-pill");
const log = document.getElementById("log");
const chatForm = document.getElementById("chat-form");
const messageBox = document.getElementById("message");
const sendButton = document.getElementById("send");
const restartButton = document.getElementById("restart");
const birthInput = document.getElementById("birth");

let sessionId = null;
let busy = false;

birthInput.max = new Date().toISOString().slice(0, 10);

function showError(message) {
  errorBox.hidden = !message;
  errorBox.textContent = message || "";
}

function errorMessage(data, fallback) {
  if (!data) return fallback;
  if (typeof data.error === "string") return data.error;
  if (typeof data.detail === "string") return data.detail;
  return fallback;
}

async function postJson(url, payload) {
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (_error) {
    throw new Error("The server could not be reached.");
  }
  const text = await response.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch (_error) {
      data = { error: text };
    }
  }
  if (!response.ok) {
    throw new Error(errorMessage(data, "The reading failed."));
  }
  return data;
}

function addBubble(role, text, pending) {
  const bubble = document.createElement("div");
  bubble.className = "msg " + role + (pending ? " pending" : "");
  bubble.textContent = text;
  log.appendChild(bubble);
  log.scrollTop = log.scrollHeight;
  return bubble;
}

function showMode(mode) {
  const demo = mode !== "model";
  modePill.textContent = demo ? "Demo mode · no model loaded" : "Fine-tuned model";
  modePill.className = "pill " + (demo ? "demo" : "live");
}

readingForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  busy = true;
  showError("");
  startButton.disabled = true;
  const originalLabel = startButton.textContent;
  try {
    let loadingLabel = "Opening the reading…";
    try {
      const health = await fetch("/health").then((response) => response.json());
      if (health && health.demo_mode === false) loadingLabel = "Loading the model…";
    } catch (_error) {
      loadingLabel = "Opening the reading…";
    }
    startButton.textContent = loadingLabel;
    const formData = new FormData(readingForm);
    const data = await postJson("/start", {
      name: formData.get("name"),
      gender: formData.get("gender"),
      birth: formData.get("birth"),
      concern: formData.get("concern"),
    });
    if (!data.session_id || !data.reply) {
      throw new Error("The server sent an incomplete reply.");
    }
    sessionId = data.session_id;
    const profile = data.profile || {};
    profileLine.textContent = [profile.name, profile.sign, profile.element, profile.concern]
      .filter(Boolean)
      .join(" · ");
    showMode(data.mode);
    log.replaceChildren();
    addBubble("assistant", data.reply);
    intro.hidden = true;
    formView.hidden = true;
    chatView.hidden = false;
    messageBox.focus();
  } catch (error) {
    showError(error.message);
  } finally {
    busy = false;
    startButton.disabled = false;
    startButton.textContent = originalLabel;
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !sessionId) return;
  const typed = messageBox.value.trim();
  if (!typed) return;
  busy = true;
  showError("");
  messageBox.disabled = true;
  sendButton.disabled = true;
  messageBox.value = "";
  const userBubble = addBubble("user", typed);
  const pending = addBubble("assistant", "Reading the stars…", true);
  try {
    const data = await postJson("/chat", { sid: sessionId, message: typed });
    if (!data.reply) throw new Error("The server sent an incomplete reply.");
    pending.classList.remove("pending");
    pending.textContent = data.reply;
    if (data.mode) showMode(data.mode);
    log.scrollTop = log.scrollHeight;
  } catch (error) {
    userBubble.remove();
    pending.remove();
    messageBox.value = typed;
    showError(error.message);
  } finally {
    busy = false;
    messageBox.disabled = false;
    sendButton.disabled = false;
    messageBox.focus();
  }
});

messageBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

restartButton.addEventListener("click", () => {
  sessionId = null;
  log.replaceChildren();
  chatView.hidden = true;
  formView.hidden = false;
  intro.hidden = false;
  showError("");
  readingForm.reset();
  birthInput.max = new Date().toISOString().slice(0, 10);
});
