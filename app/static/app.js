const messages = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const queryInput = document.getElementById("query");
const sendButton = document.getElementById("send-button");
const newChatButton = document.getElementById("new-chat");
const statusElement = document.getElementById("status");


let threadId = "";
let isRunning = false;

function addMessage(role, context) {
    const container = document.createElement("div");
    container.className = `message ${role}`;

    const label = document.createElement("span")
    label.className = "message-label"
    label.textContent = role === "user" ? "You": "CommerceOps AI";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = context;

    container.appendChild(label);
    container.appendChild(bubble);

    messages.append(container);
    messages.scrollTop = messages.scrollHeight;
}

function resetInspector() {
    document.getElementById("delegations").textContent = "0";
    document.getElementById("iterations").textContent = "0";
    document.getElementById("latency").textContent = "—";
    document.getElementById("workers").textContent =
        "No investigations yet.";
    document.getElementById("input-status").textContent =
        "No request yet.";
    document.getElementById("input-pii").textContent = "—";
    document.getElementById("output-pii").textContent = "—";
    document.getElementById("stop-reason").textContent = "—";
}

function newConversation() {
    if(isRunning) {
        return;
    }

    threadId = crypto.randomUUID();

    document.getElementById("thread-id").textContent = threadId;

    messages.replaceChildren();

    resetInspector();

    addMessage(
        "assistant",
        "Hello! I can help you with orders, shipping. " +
        "products, refunds and payment concerns."
    );

    statusElement.textContent = "Ready";
    queryInput.value = "";
    queryInput.focus();
}

function updateInspector(data, elapsed) {

    document.getElementById("delegations").textContent =
        data.delegations ?? 0;

    document.getElementById("iterations").textContent =
        data.iterations ?? 0;

    document.getElementById("latency").textContent =
        `${elapsed.toFixed(2)}s`;

    document.getElementById("input-status").textContent =
        data.input_allowed === true
            ? "Allowed"
            : data.input_allowed === false
                ? "Blocked"
                : "Status unavailable";

    document.getElementById("input-pii").textContent =
        (data.pii_entities ?? []).join(", ") ||
        "None reported";

    document.getElementById("output-pii").textContent =
        Array.isArray(data.output_pii_entities)
            ? data.output_pii_entities.join(", ") ||
              "None reported"
            : "Metadata unavailable";

    document.getElementById("stop-reason").textContent =
        data.stop_reason ??
        data.output_reason ??
        data.input_reason ??
        "None";

    const workerList = document.getElementById("workers");

    workerList.replaceChildren();

    const workers = data.workers ?? [];

    if (workers.length === 0) {
        workerList.textContent = "No workers executed.";
        return;
    }

    for (const worker of workers) {

        const card = document.createElement("div");

        card.className = "worker";

        if (worker.status === "failed" ||
            worker.status === "incomplete") {
            card.classList.add(worker.status);
        }

        const name = document.createElement("strong");

        name.textContent = worker.worker.toUpperCase();

        const details = document.createElement("small");

        details.textContent =
            `${worker.status} · ` +
            `${worker.iterations ?? 0} iterations`;

        card.appendChild(name);
        card.appendChild(details);

        workerList.appendChild(card);
    }
}

async function sendMessage(event) {
    
    event.preventDefault();

    const query = queryInput.value.trim();

    if(!query || isRunning) {
        return;
    }

    isRunning = true;

    sendButton.disabled = true;
    newChatButton.disabled = true;
    queryInput.disabled = true;

    addMessage("user", query);
    queryInput.value = "";

    resetInspector();

    statusElement.textContent = "Investigating...";

    const started = performance.now();

    try {
        const response = await fetch("/api/run", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                thread_id: threadId,
                query: query
            })
        });

        if (!response.ok) {
            throw new Error(
                `HTTP error: ${response.status}`
            );
        }

        const data = await response.json();

        const elapsed = (performance.now() - started) / 1000;

        addMessage("assistant", data.response);

        updateInspector(data, elapsed);

        statusElement.textContent =
            data.input_allowed === true
                ? "Completed"
                : data.input_allowed === false
                    ? "Blocked"
                    : "Status unavailable";
    } catch(error) {
        console.error("Request failed:", error.name);

        addMessage(
            "assistant",
            "Unable to retrieve a response: " +
            "Please check the server and try again."
        );

        statusElement.textContent = "Request failed";
    } finally {
        isRunning = false;
        
        sendButton.disabled = false;
        newChatButton.disabled = false;
        queryInput.disabled = false;

        queryInput.focus();
    }
}

chatForm.addEventListener(
    "submit",
    sendMessage
);

newChatButton.addEventListener(
    "click",
    newConversation
);

document.querySelectorAll(".example")
    .forEach(button => {
        button.addEventListener("click", () => {

            if (isRunning) {
                return;
            }

            queryInput.value = button.dataset.query;

            queryInput.focus();
        })
    })

queryInput.addEventListener("keydown", event => {
    if (
        event.key === "Enter" &&
        !event.shiftKey &&
        !event.isComposing
    ) {
        event.preventDefault();

        if(!isRunning) {
            chatForm.requestSubmit();
        }
    }
})

newConversation();