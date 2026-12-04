const USER_STORAGE_KEY = "docrag.currentUser";

let currentUser = null;
let currentDocumentId = "";
let currentKnowledgeBaseId = "";
let currentConversationId = "";
let documents = [];
let knowledgeBases = [];
let knowledgeBaseDocuments = [];
let selectedKnowledgeBaseDocumentIds = new Set();
let conversations = [];
let answeringConversationId = null;
const deletingConversations = new Set();

function $(id) {
  return document.getElementById(id);
}

function getApiBase() {
  return window.location.origin;
}

function setStatus(id, message, type = "info") {
  const box = $(id);
  if (!box) return;
  box.textContent = message;
  box.className = `status show ${type}`;
}

function clearStatus(id) {
  const box = $(id);
  if (!box) return;
  box.textContent = "";
  box.className = "status";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatDate(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

async function parseResponse(response) {
  const text = await response.text();
  let data;

  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || "响应不是 JSON 格式" };
  }

  if (!response.ok) {
    const detailMessage =
      typeof data.detail === "object"
        ? data.detail?.message
        : data.detail;

    const message =
      data.message ||
      detailMessage ||
      `请求失败，状态码：${response.status}`;
    throw new Error(message);
  }

  return data;
}

function buildUrl(path, params = {}) {
  const url = new URL(`${getApiBase()}${path}`);
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      url.searchParams.set(key, value);
    }
  });
  return url;
}

function saveCurrentUser(user) {
  currentUser = user;
  localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
}

function loadSavedUser() {
  const raw = localStorage.getItem(USER_STORAGE_KEY);
  if (!raw) return null;

  try {
    return JSON.parse(raw);
  } catch {
    localStorage.removeItem(USER_STORAGE_KEY);
    return null;
  }
}

function requireUser() {
  if (!currentUser || !currentUser.user_id || !currentUser.access_token) {
    throw new Error("请先登录或注册用户。");
  }
  return currentUser;
}

async function authorizedFetch(input, options = {}) {
  const user = requireUser();
  const headers = new Headers(options.headers || {});
  headers.set("Authorization", `Bearer ${user.access_token}`);
  return fetch(input, { ...options, headers });
}

function showAuthView() {
  $("authView").classList.remove("hidden");
  $("appView").classList.add("hidden");
}

function showAppView() {
  $("authView").classList.add("hidden");
  $("appView").classList.remove("hidden");
  renderActiveUser();
}

function renderActiveUser() {
  if (!currentUser) return;
  $("activeUserName").textContent = currentUser.username;
  $("activeUserType").textContent = currentUser.default_user_type || "general";
  $("activeUserAvatar").textContent = currentUser.username.slice(0, 1).toUpperCase();
  $("answerUserType").value = currentUser.default_user_type || "general";
}

async function authenticateUser(path, payload) {
  const response = await fetch(`${getApiBase()}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  return parseResponse(response);
}

async function completeAuthentication(authResult) {
  resetUserWorkspace();
  saveCurrentUser({
    ...authResult.user,
    access_token: authResult.access_token,
  });
  showAppView();
  await loadKnowledgeBases();
  await loadDocuments();
  await loadConversations();
  ResearchUI.loadHistory();
}

function readCredentials() {
  return {
    username: $("usernameInput").value.trim(),
    password: $("passwordInput").value,
    defaultUserType: $("userTypeInput").value,
  };
}

function setAuthButtonsDisabled(disabled) {
  $("authButton").disabled = disabled;
  $("registerButton").disabled = disabled;
}

async function handleAuthSubmit(event) {
  event.preventDefault();
  clearStatus("authStatus");

  const { username, password } = readCredentials();

  if (!username || password.length < 8) {
    setStatus("authStatus", "请输入用户名和至少 8 位密码。", "error");
    return;
  }

  setAuthButtonsDisabled(true);

  try {
    const result = await authenticateUser("/auth/login", {
      username,
      password,
    });
    await completeAuthentication(result);
  } catch (error) {
    setStatus("authStatus", error.message, "error");
  } finally {
    setAuthButtonsDisabled(false);
  }
}

async function handleRegister() {
  clearStatus("authStatus");
  const { username, password, defaultUserType } = readCredentials();
  if (!username || password.length < 8) {
    setStatus("authStatus", "请输入用户名和至少 8 位密码。", "error");
    return;
  }

  setAuthButtonsDisabled(true);
  try {
    const result = await authenticateUser("/auth/register", {
      username,
      password,
      default_user_type: defaultUserType,
    });
    await completeAuthentication(result);
  } catch (error) {
    setStatus("authStatus", error.message, "error");
  } finally {
    setAuthButtonsDisabled(false);
  }
}

function resetUserWorkspace() {
  ResearchUI.reset();
  currentDocumentId = "";
  currentKnowledgeBaseId = "";
  currentConversationId = "";
  documents = [];
  knowledgeBases = [];
  knowledgeBaseDocuments = [];
  selectedKnowledgeBaseDocumentIds = new Set();
  conversations = [];

  $("pdfFile").value = "";
  $("answerConversationId").value = "";
  $("searchDocumentId").value = "";
  $("answerQuery").value = "";
  $("searchQuery").value = "";
  $("answerResult").innerHTML = "";
  $("searchResult").innerHTML = "";
  $("documentList").innerHTML = "";
  $("knowledgeBaseList").innerHTML = "";
  $("knowledgeBaseDocumentList").innerHTML = "";
  $("conversationList").innerHTML = "";

  [
    "searchStatus",
    "answerStatus",
    "documentStatus",
    "conversationStatus",
    "knowledgeBaseStatus",
    "knowledgeBaseDocumentStatus",
  ].forEach(clearStatus);

  $("newDocumentConversationButton").classList.add("hidden");
  $("newKnowledgeBaseConversationButton").classList.add("hidden");
  $("emptyState").classList.remove("hidden");
  updateContextText(null);
}

function logout() {
  localStorage.removeItem(USER_STORAGE_KEY);
  currentUser = null;
  resetUserWorkspace();
  showAuthView();
}

async function loadKnowledgeBases() {
  const user = requireUser();
  clearStatus("knowledgeBaseStatus");

  try {
    const url = buildUrl("/knowledge-bases", {
      user_id: user.user_id,
      limit: 50,
    });
    const response = await authorizedFetch(url);
    const data = await parseResponse(response);
    knowledgeBases = Array.isArray(data) ? data : [];
    renderKnowledgeBaseList();
  } catch (error) {
    knowledgeBases = [];
    renderKnowledgeBaseList();
    setStatus("knowledgeBaseStatus", error.message, "error");
  }
}

function renderKnowledgeBaseList() {
  ResearchUI.syncContext();
  const target = $("knowledgeBaseList");
  if (!knowledgeBases.length) {
    target.innerHTML = '<p class="empty-list">还没有知识库。</p>';
    return;
  }

  target.innerHTML = knowledgeBases
    .map((knowledgeBase) => {
      const activeClass =
        knowledgeBase.kb_id === currentKnowledgeBaseId ? " active" : "";
      return `
        <button
          class="knowledge-base-item${activeClass}"
          type="button"
          data-kb-id="${escapeHtml(knowledgeBase.kb_id)}"
        >
          <span class="knowledge-base-title">${escapeHtml(knowledgeBase.name)}</span>
          <span class="knowledge-base-meta">${escapeHtml(knowledgeBase.description || "暂无描述")}</span>
        </button>
      `;
    })
    .join("");
}

async function handleCreateKnowledgeBase() {
  const user = requireUser();
  const name = $("knowledgeBaseName").value.trim();
  const description = $("knowledgeBaseDescription").value.trim();
  const button = $("createKnowledgeBaseButton");

  if (!name) {
    setStatus("knowledgeBaseStatus", "请输入知识库名称。", "error");
    return;
  }

  button.disabled = true;
  clearStatus("knowledgeBaseStatus");
  try {
    const response = await authorizedFetch(`${getApiBase()}/knowledge-bases`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: user.user_id,
        name,
        description,
      }),
    });
    const knowledgeBase = await parseResponse(response);
    $("knowledgeBaseName").value = "";
    $("knowledgeBaseDescription").value = "";
    await loadKnowledgeBases();
    await selectKnowledgeBase(knowledgeBase.kb_id);
    setStatus("knowledgeBaseStatus", "知识库创建完成。", "success");
    $("createKnowledgeBasePanel").open = false;
  } catch (error) {
    setStatus("knowledgeBaseStatus", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function selectKnowledgeBase(kbId) {
  $("knowledgeBaseDocumentsPanel").open = true;
  const knowledgeBase = knowledgeBases.find((item) => item.kb_id === kbId);
  currentKnowledgeBaseId = kbId;
  knowledgeBaseDocuments = [];
  currentDocumentId = "";
  currentConversationId = "";
  selectedKnowledgeBaseDocumentIds = new Set();
  $("searchDocumentId").value = "";
  $("answerConversationId").value = "";
  $("answerResult").innerHTML = "";
  $("newDocumentConversationButton").classList.add("hidden");
  $("newKnowledgeBaseConversationButton").classList.remove("hidden");
  $("emptyState").classList.remove("hidden");
  renderKnowledgeBaseList();
  renderKnowledgeBaseDocuments();
  renderDocumentList();
  updateContextText({
    title: knowledgeBase?.name || "当前知识库",
    kb_id: kbId,
  });
  await loadKnowledgeBaseDocuments(kbId);
  await loadConversations();
}

async function loadKnowledgeBaseDocuments(kbId = currentKnowledgeBaseId) {
  const user = requireUser();
  clearStatus("knowledgeBaseDocumentStatus");
  if (!kbId) {
    knowledgeBaseDocuments = [];
    renderKnowledgeBaseDocuments();
    return;
  }

  try {
    const url = buildUrl(
      `/knowledge-bases/${encodeURIComponent(kbId)}/documents`,
      { user_id: user.user_id, limit: 100 }
    );
    const response = await authorizedFetch(url);
    const data = await parseResponse(response);
    if (kbId !== currentKnowledgeBaseId) return;
    knowledgeBaseDocuments = Array.isArray(data) ? data : [];
    const availableIds = new Set(
      knowledgeBaseDocuments.map((document) => document.document_id)
    );
    selectedKnowledgeBaseDocumentIds = new Set(
      [...selectedKnowledgeBaseDocumentIds].filter((id) => availableIds.has(id))
    );
    renderKnowledgeBaseDocuments();
  } catch (error) {
    if (kbId !== currentKnowledgeBaseId) return;
    knowledgeBaseDocuments = [];
    renderKnowledgeBaseDocuments();
    setStatus("knowledgeBaseDocumentStatus", error.message, "error");
  }
}

function renderKnowledgeBaseDocuments() {
  ResearchUI.syncContext();
  const target = $("knowledgeBaseDocumentList");
  if (!currentKnowledgeBaseId) {
    target.innerHTML = '<p class="empty-list">请先选择知识库。</p>';
    return;
  }
  if (!knowledgeBaseDocuments.length) {
    target.innerHTML = '<p class="empty-list">当前知识库还没有文档。</p>';
    return;
  }

  target.innerHTML = knowledgeBaseDocuments
    .map((document) => {
      const checked = selectedKnowledgeBaseDocumentIds.has(document.document_id)
        ? " checked"
        : "";
      return `
        <div class="knowledge-base-document-item">
          <label>
            <input
              type="checkbox"
              data-kb-document-id="${escapeHtml(document.document_id)}"
              ${checked}
            />
            <span>
              <strong>${escapeHtml(document.filename || "未命名文档")}</strong>
              <small>${escapeHtml(document.language || "unknown")}</small>
            </span>
          </label>
          <button type="button" class="knowledge-base-document-remove"
            data-remove-kb-document="${escapeHtml(document.document_id)}"
            aria-label="从知识库移除 ${escapeHtml(document.filename || "未命名文档")}">移除</button>
        </div>
      `;
    })
    .join("");
}

async function removeKnowledgeBaseDocument(button) {
  const kbId = currentKnowledgeBaseId;
  const documentId = button.dataset.removeKbDocument;
  const document = knowledgeBaseDocuments.find((item) => item.document_id === documentId);
  if (!kbId || !document || button.disabled) return;
  if (!window.confirm(`从当前知识库移除「${document.filename || "未命名文档"}」？原 PDF 会保留。`)) return;

  const user = requireUser();
  button.disabled = true;
  clearStatus("knowledgeBaseDocumentStatus");
  try {
    const url = buildUrl(
      `/knowledge-bases/${encodeURIComponent(kbId)}/documents/${encodeURIComponent(documentId)}`,
      { user_id: user.user_id }
    );
    const response = await authorizedFetch(url, { method: "DELETE" });
    await parseResponse(response);
    if (kbId !== currentKnowledgeBaseId) return;
    knowledgeBaseDocuments = knowledgeBaseDocuments.filter((item) => item.document_id !== documentId);
    selectedKnowledgeBaseDocumentIds.delete(documentId);
    renderKnowledgeBaseDocuments();
    setStatus("knowledgeBaseDocumentStatus", "已从当前知识库移除。", "success");
  } catch (error) {
    if (kbId === currentKnowledgeBaseId) {
      setStatus("knowledgeBaseDocumentStatus", error.message, "error");
    }
  } finally {
    button.disabled = false;
  }
}

async function loadDocuments() {
  const user = requireUser();
  clearStatus("documentStatus");

  try {
    const url = buildUrl(
      `/users/${encodeURIComponent(user.user_id)}/documents`,
      { limit: 50 }
    );
    const response = await authorizedFetch(url);
    const data = await parseResponse(response);
    documents = Array.isArray(data) ? data : [];
    renderDocumentList();
  } catch (error) {
    documents = [];
    renderDocumentList();
    setStatus("documentStatus", error.message, "error");
  }
}

function renderDocumentList() {
  const target = $("documentList");

  if (!documents.length) {
    target.innerHTML = '<p class="empty-list">还没有历史文档。</p>';
    return;
  }

  target.innerHTML = documents
    .map((document) => {
      const activeClass =
        document.document_id === currentDocumentId
          ? " active"
          : "";
      return `
        <button
          class="document-item${activeClass}"
          type="button"
          data-document-id="${escapeHtml(document.document_id)}"
        >
          <span class="document-title">${escapeHtml(document.filename || "未命名文档")}</span>
          <span class="document-meta">
            ${escapeHtml(document.language || "unknown")}
            · ${escapeHtml(formatDate(document.updated_at))}
          </span>
        </button>
      `;
    })
    .join("");
}

async function selectDocument(documentId) {
  ResearchUI.showChat();
  const document = documents.find(
    (item) => item.document_id === documentId
  );

  currentDocumentId = documentId;
  currentKnowledgeBaseId = "";
  currentConversationId = "";
  knowledgeBaseDocuments = [];
  selectedKnowledgeBaseDocumentIds = new Set();
  $("searchDocumentId").value = documentId;
  $("answerConversationId").value = "";
  $("answerResult").innerHTML = "";
  $("answerQuery").value = "";
  $("newDocumentConversationButton").classList.remove("hidden");
  $("newKnowledgeBaseConversationButton").classList.add("hidden");
  $("emptyState").classList.remove("hidden");
  renderDocumentList();
  renderKnowledgeBaseList();
  renderKnowledgeBaseDocuments();
  updateContextText({
    title: document?.filename || "当前文档",
  });
  await loadConversations();
  const hasRelatedConversation = conversations.some(
    (conversation) => conversation.document_id === documentId
  );
  if (
    !hasRelatedConversation
    && !$("conversationStatus").classList.contains("show")
  ) {
    setStatus(
      "conversationStatus",
      "该文档暂无历史会话，可点击“基于所选文档新建对话”。",
      "info"
    );
  }
}

async function createConversation(userId, scope, title) {
  const payload = {
    user_id: userId,
    title,
    ...scope,
  };
  const response = await authorizedFetch(`${getApiBase()}/conversations`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
  return parseResponse(response);
}

async function loadConversations() {
  const user = requireUser();
  clearStatus("conversationStatus");

  try {
    const params = {
      user_id: user.user_id,
      limit: 50,
    };

    const url = buildUrl("/conversations", params);
    const response = await authorizedFetch(url);

    conversations = await parseResponse(response);
    renderConversationList();
  } catch (error) {
    conversations = [];
    renderConversationList();
    setStatus("conversationStatus", error.message, "error");
  }
}

function renderConversationList() {
  const target = $("conversationList");

  if (!conversations.length) {
    target.innerHTML = '<p class="empty-list">还没有历史会话。上传 PDF 后会自动创建。</p>';
    return;
  }

  target.innerHTML = conversations
    .map((conversation) => {
      const activeClass = conversation.conversation_id === currentConversationId ? " active" : "";
      return `
        <div class="history-row"><button class="conversation-item${activeClass}" type="button" data-conversation-id="${escapeHtml(conversation.conversation_id)}">
          <span class="conversation-title">${escapeHtml(conversation.title || "新会话")}</span>
          <span class="conversation-meta">${escapeHtml(formatDate(conversation.updated_at))}</span>
          <span class="conversation-doc">${escapeHtml(
            conversation.kb_id
              ? `知识库：${getKnowledgeBaseName(conversation.kb_id)}`
              : `文档：${getDocumentName(conversation.document_id)}`
          )}</span>
        </button><button type="button" class="history-delete" data-delete-conversation="${escapeHtml(conversation.conversation_id)}" aria-label="删除会话：${escapeHtml(conversation.title || "新会话")}" title="删除会话">×</button></div>
      `;
    })
    .join("");
}

async function deleteConversation(conversationId) {
  if (deletingConversations.has(conversationId)) return;
  if (answeringConversationId === conversationId) {
    setStatus("conversationStatus", "请等待当前回答结束后再删除会话。", "error");
    return;
  }
  if (!window.confirm("删除这段会话及其消息和引用？此操作不可撤销。")) return;
  const owner = currentUser?.user_id;
  deletingConversations.add(conversationId);
  try {
    const response = await authorizedFetch(`${getApiBase()}/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
    if (response.status !== 404) await parseResponse(response);
    if (currentUser?.user_id !== owner) return;
    conversations = conversations.filter((item) => item.conversation_id !== conversationId);
    if (currentConversationId === conversationId) {
      currentConversationId = "";
      $("answerConversationId").value = "";
      $("answerResult").replaceChildren();
      $("emptyState").classList.remove("hidden");
      updateContextText();
    }
    clearStatus("conversationStatus");
    renderConversationList();
  } catch (error) {
    if (currentUser?.user_id === owner) setStatus("conversationStatus", `删除失败：${error.message}`, "error");
  } finally {
    deletingConversations.delete(conversationId);
  }
}

async function selectConversation(conversationId) {
  ResearchUI.showChat();
  const user = requireUser();
  const conversation = conversations.find((item) => item.conversation_id === conversationId);
  $("answerUserType").value =
  conversation?.user_type ||
  currentUser.default_user_type ||
  "general";
  currentConversationId = conversationId;
  currentDocumentId = conversation?.document_id || "";
  currentKnowledgeBaseId = conversation?.kb_id || "";
  if (currentKnowledgeBaseId) $("knowledgeBaseDocumentsPanel").open = true;
  selectedKnowledgeBaseDocumentIds = new Set(
    conversation?.selected_document_ids || []
  );
  $("newDocumentConversationButton").classList.toggle(
    "hidden",
    !currentDocumentId
  );
  $("newKnowledgeBaseConversationButton").classList.toggle(
    "hidden",
    !currentKnowledgeBaseId
  );
  $("answerConversationId").value = currentConversationId;
  $("searchDocumentId").value = currentDocumentId;
  if (currentKnowledgeBaseId) {
    await loadKnowledgeBaseDocuments(currentKnowledgeBaseId);
  } else {
    knowledgeBaseDocuments = [];
    renderKnowledgeBaseDocuments();
  }
  updateContextText(conversation);
  renderDocumentList();
  renderKnowledgeBaseList();
  renderConversationList();

  try {
    const url = buildUrl(`/conversations/${encodeURIComponent(conversationId)}/messages`, {
      user_id: user.user_id,
    });
    const response = await authorizedFetch(url);
    const messages = await parseResponse(response);
    if (currentConversationId !== conversationId || currentUser?.user_id !== user.user_id) return;
    renderMessages(messages);
  } catch (error) {
    setStatus("answerStatus", error.message, "error");
  }
}

function updateContextText(conversation) {
  updateComposerAvailability();
  if (!conversation && !currentDocumentId && !currentKnowledgeBaseId) {
    $("currentContextText").textContent = "先上传 PDF，或从左侧选择历史会话。";
    return;
  }

  const title = conversation?.title || "当前文档";
  if (conversation?.kb_id || currentKnowledgeBaseId) {
    const kbId = conversation?.kb_id || currentKnowledgeBaseId;
    const knowledgeBaseName = getKnowledgeBaseName(kbId);
    $("currentContextText").textContent =
      title === knowledgeBaseName
        ? `知识库：${knowledgeBaseName}`
        : `${title} · 知识库：${knowledgeBaseName}`;
    return;
  }
  $("currentContextText").textContent = title;
}

function updateComposerAvailability() {
  if (ResearchUI.isActive()) {
    ResearchUI.syncContext();
    return;
  }
  const hasConversation = Boolean(currentConversationId);
  $("answerQuery").disabled = !hasConversation;
  $("answerButton").disabled = !hasConversation;
  $("answerQuery").placeholder = hasConversation
    ? "输入问题，按 Enter 发送，Shift + Enter 换行"
    : "请先选择或新建会话";
}

function getKnowledgeBaseName(kbId) {
  return knowledgeBases.find((item) => item.kb_id === kbId)?.name || kbId;
}

function getDocumentName(documentId) {
  return documents.find((item) => item.document_id === documentId)?.filename
    || "未命名文档";
}

function renderMessages(messages) {
  const target = $("answerResult");
  target.innerHTML = "";

  if (!messages.length) {
    $("emptyState").classList.remove("hidden");
    return;
  }

  $("emptyState").classList.add("hidden");
  messages.forEach((message) => {
    appendMessage(message.role, message.content, message.sources || [], {
      taskType: message.task_type,
    });
  });
  scrollChatToBottom();
}

async function startBlankConversation() {
  ResearchUI.showChat();
  currentDocumentId = "";
  currentKnowledgeBaseId = "";
  currentConversationId = "";
  knowledgeBaseDocuments = [];
  selectedKnowledgeBaseDocumentIds = new Set();

  $("pdfFile").value = "";
  $("searchDocumentId").value = "";
  $("answerConversationId").value = "";
  $("answerResult").innerHTML = "";
  $("searchResult").innerHTML = "";
  $("answerQuery").value = "";
  $("searchQuery").value = "";
  $("answerUserType").value =
    currentUser?.default_user_type || "general";

  clearStatus("searchStatus");
  clearStatus("answerStatus");
  $("newDocumentConversationButton").classList.add("hidden");
  $("newKnowledgeBaseConversationButton").classList.add("hidden");
  $("emptyState").classList.remove("hidden");
  updateContextText(null);
  renderDocumentList();
  renderKnowledgeBaseList();
  renderKnowledgeBaseDocuments();
  await loadConversations();
}


async function startNewConversation() {
  if (!currentDocumentId) {
    setStatus("answerStatus", "请先上传并索引一个 PDF 文件。", "error");
    return;
  }

  try {
    const user = requireUser();
    const activeDocument = documents.find(
      (item) => item.document_id === currentDocumentId
    );
    const title = activeDocument?.filename
      ? activeDocument.filename.replace(/\.pdf$/i, "")
      : "新会话";
    const conversation = await createConversation(
      user.user_id,
      { document_id: currentDocumentId },
      title
    );
    $("answerUserType").value =
      conversation.user_type ||
      currentUser.default_user_type ||
      "general";
    currentConversationId = conversation.conversation_id;
    $("answerConversationId").value = currentConversationId;
    $("answerResult").innerHTML = "";
    $("answerQuery").value = "";
    $("emptyState").classList.remove("hidden");
    updateContextText(conversation);
    clearStatus("answerStatus");
    await loadConversations();
    $("answerQuery").focus();
  } catch (error) {
    setStatus("answerStatus", error.message, "error");
  }
}

async function startKnowledgeBaseConversation() {
  if (!currentKnowledgeBaseId) {
    setStatus(
      "knowledgeBaseDocumentStatus",
      "请先选择知识库。",
      "error"
    );
    return;
  }
  if (!knowledgeBaseDocuments.length) {
    setStatus(
      "knowledgeBaseDocumentStatus",
      "当前知识库没有可检索文档。",
      "error"
    );
    return;
  }

  const user = requireUser();
  const selectedIds = [...selectedKnowledgeBaseDocumentIds];
  const scope = { kb_id: currentKnowledgeBaseId };
  if (selectedIds.length) {
    scope.selected_document_ids = selectedIds;
  }

  try {
    const conversation = await createConversation(
      user.user_id,
      scope,
      getKnowledgeBaseName(currentKnowledgeBaseId)
    );
    currentConversationId = conversation.conversation_id;
    $("answerConversationId").value = currentConversationId;
    $("answerResult").innerHTML = "";
    $("answerQuery").value = "";
    $("emptyState").classList.remove("hidden");
    updateContextText(conversation);
    clearStatus("answerStatus");
    await loadConversations();
    $("answerQuery").focus();
  } catch (error) {
    setStatus("knowledgeBaseDocumentStatus", error.message, "error");
  }
}

function scrollChatToBottom() {
  const chatWindow = $("chatWindow");
  requestAnimationFrame(() => {
    chatWindow.scrollTop = chatWindow.scrollHeight;
  });
}

function renderMeta(targetId, data) {
  const target = $(targetId);
  const savedChunks = data["成功保存块数"] ?? "-";
  const totalChunks = data["总块数"] ?? "-";
  const totalPages = data["总页数"] ?? "-";

  target.innerHTML = `
    <div class="meta">
      <div class="meta-item">
        <span>文件名</span>
        <strong>${escapeHtml(data["文件名"] || "-")}</strong>
      </div>
      <div class="meta-item">
        <span>总页数</span>
        <strong>${escapeHtml(totalPages)}</strong>
      </div>
      <div class="meta-item">
        <span>文本块</span>
        <strong>${escapeHtml(savedChunks)} / ${escapeHtml(totalChunks)}</strong>
      </div>
    </div>
  `;
}

function getChunkText(chunk) {
  return chunk["文本块"] || chunk.text || chunk.document || "";
}

function getChunkMeta(chunk) {
  return chunk["元数据"] || chunk.metadata || {};
}

function getChunkDistance(chunk) {
  return chunk["距离"] ?? chunk.distance ?? "";
}

function renderSearchResults(targetId, chunks) {
  const target = $(targetId);

  if (!chunks || chunks.length === 0) {
    target.innerHTML = '<p class="hint">没有检索到相关内容。</p>';
    return;
  }

  target.innerHTML = chunks
    .map((chunk, index) => {
      const meta = getChunkMeta(chunk);
      const distance = getChunkDistance(chunk);
      const formattedDistance = typeof distance === "number" ? distance.toFixed(4) : distance;
      const sourceName = meta.filename || "未知文档";
      return `
        <div class="chunk">
          <div class="chunk-title">
            <span>${escapeHtml(sourceName)} · 第 ${escapeHtml(meta.page_number ?? "-")} 页 · 块 ${escapeHtml(meta.chunk_index ?? "-")}</span>
            <span>距离：${escapeHtml(formattedDistance || "-")}</span>
          </div>
          <p>${escapeHtml(getChunkText(chunk))}</p>
        </div>
      `;
    })
    .join("");
}

async function searchChunks() {
  const user = requireUser();
  const documentId = $("searchDocumentId").value.trim();
  const query = $("searchQuery").value.trim();
  const topK = $("searchTopK").value;
  const button = $("searchButton");

  if (!documentId || !query) {
    setStatus("searchStatus", "请填写 document_id 和问题。", "error");
    return;
  }

  clearStatus("searchStatus");
  $("searchResult").innerHTML = "";
  button.disabled = true;
  setStatus("searchStatus", "正在检索相关文本块。", "info");

  try {
    const url = buildUrl("/pdf/search", {
      user_id: user.user_id,
      document_id: documentId,
      query,
      n_results: topK,
    });
    const response = await authorizedFetch(url, { method: "POST" });
    const data = await parseResponse(response);

    setStatus("searchStatus", `检索完成，共找到 ${data.sources_count ?? 0} 条相关内容。`, "success");
    renderSearchResults("searchResult", data.sources || []);
  } catch (error) {
    setStatus("searchStatus", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

function appendMessage(role, content, sources = [], options = {}) {
  $("emptyState").classList.add("hidden");
  const isUser = role === "user";
  const sourceTargetId = `sources-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  const taskType = options.taskType;

  $("answerResult").insertAdjacentHTML(
    "beforeend",
    `
      <div class="message ${isUser ? "message-user" : "message-assistant"}">
        <div class="avatar ${isUser ? "user" : "assistant"}">${isUser ? "你" : "AI"}</div>
        <div class="message-content">
          <div class="message-role">${isUser ? "You" : "DocRAG Assistant"}</div>
          ${
            !isUser && taskType
              ? `<div class="message-meta"><span class="task-badge">任务类型：${escapeHtml(taskType)}</span></div>`
              : ""
          }
          <p>${escapeHtml(content)}</p>
          ${
            !isUser
              ? `
                <details class="sources-panel">
                  <summary>
                    <span>引用来源 · ${escapeHtml(sources.length)} 条</span>
                    <span class="sources-toggle">展开/收起</span>
                  </summary>
                  <div id="${sourceTargetId}" class="sources-body"></div>
                </details>
              `
              : ""
          }
        </div>
      </div>
    `
  );

  if (!isUser) {
    renderSearchResults(sourceTargetId, sources);
  }

  scrollChatToBottom();
}

async function answerQuestion() {
  if (ResearchUI.isActive()) {
    await ResearchUI.submit();
    return;
  }
  const user = requireUser();
  const conversationId = $("answerConversationId").value.trim();
  const query = $("answerQuery").value.trim();
  const topK = Number($("answerTopK").value);
  const button = $("answerButton");
  const userType = $("answerUserType").value;

  if (!conversationId || !query) {
    setStatus("answerStatus", "请先建立或选择会话，并输入问题。", "error");
    return;
  }

  clearStatus("answerStatus");
  button.disabled = true;
  answeringConversationId = conversationId;
  setStatus("answerStatus", "正在生成回答。", "info");

  try {
    const response = await authorizedFetch(`${getApiBase()}/conversations/${encodeURIComponent(conversationId)}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        user_id: user.user_id,
        query,
        history_limit: 6,
        n_results: topK,
        user_type: userType,
      }),
    });
    const data = await parseResponse(response);

    appendMessage("user", query);
    appendMessage("assistant", data.answer, data.sources || [], {
      taskType: data.task_type,
    });
    if ($("answerQuery").value.trim() === query) $("answerQuery").value = "";
    clearStatus("answerStatus");
    await loadConversations();
  } catch (error) {
    setStatus("answerStatus", error.message, "error");
  } finally {
    answeringConversationId = null;
    updateComposerAvailability();
  }
}

function bindEvents() {
  ResearchUI.init();
  const toggleMobileMenu = (open) => {
    $("sidebar").classList.toggle("is-open", open);
    $("sidebarBackdrop").classList.toggle("hidden", !open);
    $("mobileMenuButton").setAttribute("aria-expanded", String(open));
    $("mobileMenuButton").setAttribute("aria-label", open ? "关闭导航" : "打开导航");
  };
  $("mobileMenuButton").addEventListener("click", () => {
    toggleMobileMenu(!$("sidebar").classList.contains("is-open"));
  });
  $("sidebarBackdrop").addEventListener("click", () => toggleMobileMenu(false));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") toggleMobileMenu(false);
  });
  $("sidebar").addEventListener("click", (event) => {
    if (event.target.closest("[data-kb-id], [data-document-id], [data-conversation-id], #newConversationButton, #newDocumentConversationButton, #newKnowledgeBaseConversationButton")) {
      toggleMobileMenu(false);
    }
  });
  $("authForm").addEventListener("submit", handleAuthSubmit);
  $("registerButton").addEventListener("click", handleRegister);
  $("logoutButton").addEventListener("click", logout);
  $("newConversationButton").addEventListener("click", startBlankConversation);
  $("openUploadButton").addEventListener("click", () => {
    $("openPdfReviews").click();
  });
  $("createKnowledgeBaseButton").addEventListener(
    "click",
    handleCreateKnowledgeBase
  );
  $("searchButton").addEventListener("click", searchChunks);
  $("answerButton").addEventListener("click", answerQuestion);
  $("newDocumentConversationButton").addEventListener("click",startNewConversation);
  $("newKnowledgeBaseConversationButton").addEventListener(
    "click",
    startKnowledgeBaseConversation
  );
  $("knowledgeBaseList").addEventListener("click", (event) => {
    const item = event.target.closest("[data-kb-id]");
    if (!item) return;
    selectKnowledgeBase(item.dataset.kbId);
  });
  $("knowledgeBaseDocumentList").addEventListener("click", (event) => {
    const button = event.target.closest("[data-remove-kb-document]");
    if (button) void removeKnowledgeBaseDocument(button);
  });
  $("knowledgeBaseDocumentList").addEventListener("change", (event) => {
    const input = event.target.closest("[data-kb-document-id]");
    if (!input) return;
    const documentId = input.dataset.kbDocumentId;
    if (input.checked) {
      selectedKnowledgeBaseDocumentIds.add(documentId);
    } else {
      selectedKnowledgeBaseDocumentIds.delete(documentId);
    }
    ResearchUI.syncContext();
  });
  $("conversationList").addEventListener("click", (event) => {
    const remove = event.target.closest("[data-delete-conversation]");
    if (remove) { deleteConversation(remove.dataset.deleteConversation); return; }
    const item = event.target.closest("[data-conversation-id]");
    if (!item) return;
    selectConversation(item.dataset.conversationId);
  });
  $("documentList").addEventListener("click", (event) => {
    const item = event.target.closest("[data-document-id]");
    if (!item) return;
    selectDocument(item.dataset.documentId);
  });
  $("answerQuery").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      answerQuestion();
    }
  });
}

async function initApp() {
  bindEvents();
  const savedUser = loadSavedUser();

  if (!savedUser?.user_id) {
    showAuthView();
    return;
  }

  currentUser = savedUser;
  try {
    const response = await authorizedFetch(`${getApiBase()}/auth/me`);
    const user = await parseResponse(response);
    saveCurrentUser({
      ...user,
      access_token: savedUser.access_token,
    });
    showAppView();
    await loadKnowledgeBases();
    await loadDocuments();
    await loadConversations();
    ResearchUI.loadHistory();
  } catch {
    logout();
  }
}

window.addEventListener("beforeunload", () => {
  ResearchUI.stopPolling();
});

initApp();
