
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  GraduationCap,
  Plus,
  MessageSquare,
  Send,
  Menu,
  BookOpen,
  FileText,
  Sparkles,
  UserRound,
  Bot,
  PanelLeftClose,
  Trash2,
  UploadCloud,
  ShieldCheck,
  RefreshCw,
  FileCheck2,
  X,
  Moon,
  Sun,
  Copy,
  Check,
} from "lucide-react";

import "./App.css";

const API_URL = (import.meta.env.VITE_API_URL || "https://uniassist-15yb.onrender.com").replace(/\/+$/, "");

const suggestions = [
  {
    icon: BookOpen,
    title: "Academic information",
    description: "Ask about academic rules and regulations.",
    question: "What are the academic rules at RGUKT?",
  },
  {
    icon: FileText,
    title: "Examination details",
    description: "Find examination schedules and guidelines.",
    question: "When are the semester examinations?",
  },
  {
    icon: GraduationCap,
    title: "Faculty information",
    description: "Find department faculty details.",
    question: "Show me the CSE department faculty details.",
  },
  {
    icon: Sparkles,
    title: "Scholarships",
    description: "Explore student scholarships and benefits.",
    question: "What scholarships are available for students?",
  },
];


function MarkdownCodeBlock({ children }) {
  const [copied, setCopied] = useState(false);
  const codeElement = children?.props;
  const codeText = String(codeElement?.children ?? "");
  const language = codeElement?.className?.replace("language-", "") || "code";

  const copyCode = async () => {
    try {
      await navigator.clipboard.writeText(codeText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch (error) {
      console.error("Could not copy code:", error);
    }
  };

  return (
    <div className="markdown-code-block">
      <div className="markdown-code-header">
        <span>{language}</span>
        <button type="button" onClick={copyCode} className="copy-code-button">
          {copied ? <Check size={14} /> : <Copy size={14} />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  );
}

function FormattedMessage({ content }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        pre: ({ children }) => <MarkdownCodeBlock>{children}</MarkdownCodeBlock>,
        code: ({ className, children }) => {
          const isBlock = Boolean(className) || String(children).includes("\\n");
          return isBlock
            ? <code className={className}>{children}</code>
            : <code className="inline-code">{children}</code>;
        },
        a: ({ href, children }) => (
          <a href={href} target="_blank" rel="noreferrer">{children}</a>
        ),
        table: ({ children }) => (
          <div className="markdown-table-wrap">
            <table>{children}</table>
          </div>
        ),
      }}
    >
      {content || ""}
    </ReactMarkdown>
  );
}

function App() {
  const [conversations, setConversations] = useState(() => {
    try {
      return JSON.parse(
        localStorage.getItem("uniassist_conversations") || "[]"
      );
    } catch {
      return [];
    }
  });

  const [activeThreadId, setActiveThreadId] = useState(
    () => localStorage.getItem("uniassist_active_thread") || null
  );

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [deletingThreadId, setDeletingThreadId] = useState(null);
  const [adminMode, setAdminMode] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("uniassist_theme") || "light");
  const [adminToken, setAdminToken] = useState(() => sessionStorage.getItem("uniassist_admin_token") || "");
  const [adminAuthenticated, setAdminAuthenticated] = useState(() => !!sessionStorage.getItem("uniassist_admin_token"));
  const [adminDocuments, setAdminDocuments] = useState([]);
  const [adminFile, setAdminFile] = useState(null);
  const [adminBusy, setAdminBusy] = useState(false);
  const [adminNotice, setAdminNotice] = useState("");
  const [pendingUpload, setPendingUpload] = useState(null);

  const bottomRef = useRef(null);

  useEffect(() => {
    localStorage.setItem("uniassist_theme", theme);
  }, [theme]);

  const activeConversation = conversations.find(
    (conversation) => conversation.threadId === activeThreadId
  );

  const messages = activeConversation?.messages || [];

  // Persist conversation list
  useEffect(() => {
    localStorage.setItem(
      "uniassist_conversations",
      JSON.stringify(conversations)
    );
  }, [conversations]);

  // Persist selected conversation
  useEffect(() => {
    if (activeThreadId) {
      localStorage.setItem("uniassist_active_thread", activeThreadId);
    } else {
      localStorage.removeItem("uniassist_active_thread");
    }
  }, [activeThreadId]);

  // Automatically scroll to the latest message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "auto",
      block: "end",
    });
  }, [activeThreadId, conversations]);

  // Update or create a conversation
  const updateConversation = (threadId, title, updateMessages) => {
    setConversations((previous) => {
      const exists = previous.some(
        (conversation) => conversation.threadId === threadId
      );

      if (exists) {
        return previous
          .map((conversation) =>
            conversation.threadId === threadId
              ? {
                  ...conversation,
                  messages: updateMessages(conversation.messages),
                  updatedAt: Date.now(),
                }
              : conversation
          )
          .sort((a, b) => b.updatedAt - a.updatedAt);
      }

      return [
        {
          threadId,
          title: title.slice(0, 55),
          messages: updateMessages([]),
          updatedAt: Date.now(),
        },
        ...previous,
      ];
    });
  };

  // Start a new conversation
  const startNewChat = () => {
    if (isLoading) return;

    setActiveThreadId(null);
    setInput("");
  };

  // Open an existing conversation
  const openConversation = (threadId) => {
    if (isLoading) return;

    setActiveThreadId(threadId);
    setInput("");
  };

  // Delete a conversation from the UI and backend
  const deleteConversation = async (threadId) => {
    if (isLoading || deletingThreadId) return;

    const confirmed = window.confirm(
      "Are you sure you want to delete this conversation?"
    );

    if (!confirmed) return;

    setDeletingThreadId(threadId);

    try {
      const response = await fetch(
        `${API_URL}/conversations/${encodeURIComponent(threadId)}`,
        { method: "DELETE" }
      );

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(
          errorData.detail || "Could not delete the conversation."
        );
      }

      setConversations((previous) =>
        previous.filter(
          (conversation) => conversation.threadId !== threadId
        )
      );

      if (activeThreadId === threadId) {
        setActiveThreadId(null);
        setInput("");
      }
    } catch (error) {
      console.error("Conversation deletion error:", error);
      window.alert(error.message);
    } finally {
      setDeletingThreadId(null);
    }
  };

  // Send message with token streaming
  const sendMessage = async (text = input) => {
    const question = text.trim();

    if (!question || isLoading) return;

    const threadId = activeThreadId || crypto.randomUUID();

    setActiveThreadId(threadId);
    setInput("");
    setIsLoading(true);

    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
    };

    const assistantId = crypto.randomUUID();

    updateConversation(threadId, question, (previousMessages) => [
      ...previousMessages,
      userMessage,
      {
        id: assistantId,
        role: "assistant",
        content: "",
      },
    ]);

    try {
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question,
          thread_id: threadId,
        }),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(
          errorData.detail || "Unable to process your question."
        );
      }

      if (!response.body) {
        throw new Error("Streaming is not supported by this browser.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      let completeAnswer = "";

      while (true) {
        const { value, done } = await reader.read();

        if (done) break;

        completeAnswer += decoder.decode(value, { stream: true });

        setConversations((previous) =>
          previous.map((conversation) =>
            conversation.threadId === threadId
              ? {
                  ...conversation,
                  messages: conversation.messages.map((message) =>
                    message.id === assistantId
                      ? { ...message, content: completeAnswer }
                      : message
                  ),
                  updatedAt: Date.now(),
                }
              : conversation
          )
        );
      }

      completeAnswer += decoder.decode();

      if (completeAnswer) {
        setConversations((previous) =>
          previous.map((conversation) =>
            conversation.threadId === threadId
              ? {
                  ...conversation,
                  messages: conversation.messages.map((message) =>
                    message.id === assistantId
                      ? { ...message, content: completeAnswer }
                      : message
                  ),
                }
              : conversation
          )
        );
      }

      if (!completeAnswer.trim()) {
        throw new Error("The assistant returned an empty response.");
      }
    } catch (error) {
      console.error("UniAssist error:", error);

      setConversations((previous) =>
        previous.map((conversation) =>
          conversation.threadId === threadId
            ? {
                ...conversation,
                messages: conversation.messages.map((message) =>
                  message.id === assistantId
                    ? {
                        ...message,
                        content: `Sorry, I couldn't process your question. ${error.message}`,
                      }
                    : message
                ),
              }
            : conversation
        )
      );
    } finally {
      setIsLoading(false);
    }
  };

  const adminHeaders = () => ({ Authorization: `Bearer ${adminToken}` });

  const loadAdminDocuments = async () => {
    if (!adminToken) return;
    setAdminBusy(true);
    setAdminNotice("");
    try {
      const response = await fetch(`${API_URL}/admin/documents`, { headers: adminHeaders() });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || "Could not load documents.");
      setAdminDocuments(data.documents || []);
      setAdminAuthenticated(true);
      sessionStorage.setItem("uniassist_admin_token", adminToken);
    } catch (error) {
      setAdminAuthenticated(false);
      setAdminNotice(error.message);
    } finally {
      setAdminBusy(false);
    }
  };

  const openAdmin = () => {
    setAdminMode(true);
    setAdminNotice("");
    if (adminToken) loadAdminDocuments();
  };

  const adminLogin = async () => {
    await loadAdminDocuments();
  };

  const adminLogout = () => {
    sessionStorage.removeItem("uniassist_admin_token");
    setAdminToken("");
    setAdminAuthenticated(false);
    setAdminDocuments([]);
    setPendingUpload(null);
    setAdminNotice("You have been logged out of document management.");
  };

  const uploadAdminDocument = async () => {
    if (!adminFile || adminBusy) return;
    setAdminBusy(true);
    setAdminNotice("");
    setPendingUpload(null);
    try {
      const formData = new FormData();
      formData.append("file", adminFile);
      const response = await fetch(`${API_URL}/admin/documents/upload`, {
        method: "POST",
        headers: adminHeaders(),
        body: formData,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || "Upload failed.");
      const uploadMessage = data.message || "Upload checked.";
      setPendingUpload(data.status === "pending_approval" ? data.pending : null);
      setAdminFile(null);
      const inputElement = document.getElementById("admin-pdf-input");
      if (inputElement) inputElement.value = "";

      // Refresh the document list first. loadAdminDocuments() clears
      // the notice, so show the upload result after the refresh.
      if (data.status === "duplicate") {
        await loadAdminDocuments();
      }
      setAdminNotice(uploadMessage);
    } catch (error) {
      setAdminNotice(error.message);
    } finally {
      setAdminBusy(false);
    }
  };

  const decidePendingUpload = async (decision) => {
    if (!pendingUpload || adminBusy) return;
    setAdminBusy(true);
    setAdminNotice("");
    try {
      const endpoint = decision === "approve" ? "approve" : "reject";
      const response = await fetch(`${API_URL}/admin/documents/${pendingUpload.pending_id}/${endpoint}`, {
        method: decision === "approve" ? "POST" : "DELETE",
        headers: adminHeaders(),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || "Could not complete this action.");
      const resultMessage = data.message || "Completed.";
      setPendingUpload(null);
      await loadAdminDocuments();
      setAdminNotice(resultMessage);
    } catch (error) {
      setAdminNotice(error.message);
    } finally {
      setAdminBusy(false);
    }
  };

  return (
    <div className={`app-container theme-${theme}`}>
      {/* Sidebar */}
      <aside
        className={`sidebar ${
          sidebarOpen ? "sidebar-open" : "sidebar-closed"
        }`}
      >
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-icon">
              <GraduationCap size={25} />
            </div>

            {sidebarOpen && (
              <div className="brand-text">
                <h2>UniAssist</h2>
                <span>RGUKT Srikakulam</span>
              </div>
            )}
          </div>

          <button
            className="icon-button sidebar-toggle"
            onClick={() => setSidebarOpen(false)}
            title="Close sidebar"
          >
            <PanelLeftClose size={19} />
          </button>
        </div>

        {sidebarOpen && (
          <>
            <button
              className="new-chat-button"
              onClick={startNewChat}
              disabled={isLoading}
            >
              <Plus size={19} />
              <span>New conversation</span>
            </button>

            <div className="sidebar-section">
              <p className="section-label">WORKSPACE</p>

              <button className="sidebar-link active">
                <MessageSquare size={18} />
                <span>Chat assistant</span>
              </button>

              <button className="sidebar-link">
                <BookOpen size={18} />
                <span>University knowledge</span>
              </button>
            </div>

            <div className="sidebar-section recent-section">
              <p className="section-label">RECENT CONVERSATIONS</p>

              {conversations.length > 0 ? (
                conversations.map((conversation) => (
                  <div
                    key={conversation.threadId}
                    className={`history-row ${
                      activeThreadId === conversation.threadId
                        ? "history-row-active"
                        : ""
                    }`}
                  >
                    <button
                      className="history-item"
                      onClick={() =>
                        openConversation(conversation.threadId)
                      }
                      disabled={isLoading || !!deletingThreadId}
                      title={conversation.title}
                    >
                      <MessageSquare size={16} />
                      <span>{conversation.title}</span>
                    </button>

                    <button
                      className="delete-chat-button"
                      onClick={() =>
                        deleteConversation(conversation.threadId)
                      }
                      disabled={isLoading || !!deletingThreadId}
                      title="Delete conversation"
                      aria-label={`Delete ${conversation.title}`}
                    >
                      {deletingThreadId === conversation.threadId ? (
                        <span className="delete-spinner">...</span>
                      ) : (
                        <Trash2 size={15} />
                      )}
                    </button>
                  </div>
                ))
              ) : (
                <p className="empty-history">
                  Your conversations will appear here.
                </p>
              )}
            </div>

            <div className="sidebar-bottom">
              <div className="university-card">
                <div className="university-card-icon">
                  <GraduationCap size={20} />
                </div>

                <div>
                  <strong>RGUKT Srikakulam</strong>
                  <span>University Assistant</span>
                </div>
              </div>

              <div className="sidebar-footer">
                <span className="status-dot"></span>
                AI assistant
                <span className="version-label">UniAssist</span>
              </div>
            </div>
          </>
        )}
      </aside>

      {/* Main content */}
      <main className="main-content">
        <header className="topbar">
          {!sidebarOpen && (
            <button
              className="icon-button"
              onClick={() => setSidebarOpen(true)}
              title="Open sidebar"
            >
              <Menu size={21} />
            </button>
          )}

          <div className="topbar-title">
            <span className="mobile-brand">UniAssist</span>
            <span className="topbar-subtitle">
              University Knowledge Assistant
            </span>
          </div>

          <div className="topbar-right">
            <button
              className="theme-toggle-button"
              onClick={() => setTheme((current) => current === "light" ? "dark" : "light")}
              title={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
              aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
            >
              {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
              <span>{theme === "light" ? "Dark mode" : "Light mode"}</span>
            </button>
            <button className={`admin-entry-button ${adminMode ? "selected" : ""}`} onClick={() => adminMode ? setAdminMode(false) : openAdmin()} title="Admin document management">
              <ShieldCheck size={16} /> <span>{adminMode ? "Back to chat" : "Admin"}</span>
            </button>
            <div className="online-indicator">
              <span className="status-dot"></span>
              <span>Ready to help</span>
            </div>

            <div className="avatar">
              <UserRound size={19} />
            </div>
          </div>
        </header>

        {adminMode ? (
          <section className="chat-area admin-area">
            <div className="admin-dashboard">
              <div className="admin-heading-row">
                <div>
                  <p className="admin-eyebrow">UNIASSIST CONTROL CENTER</p>
                  <h1>Document management</h1>
                  <p className="admin-description">Upload university PDFs, review possible duplicates and approve new document versions.</p>
                </div>
                {adminAuthenticated && <button className="admin-logout-button" onClick={adminLogout}>Log out</button>}
              </div>

              {!adminAuthenticated ? (
                <div className="admin-panel admin-login-panel">
                  <ShieldCheck size={30} />
                  <h2>Administrator access</h2>
                  <p>Enter the admin token configured in the backend .env file.</p>
                  <input type="password" value={adminToken} onChange={(event) => setAdminToken(event.target.value)} placeholder="Admin token" autoComplete="current-password" />
                  <button className="admin-primary-button" onClick={adminLogin} disabled={!adminToken.trim() || adminBusy}>{adminBusy ? "Checking..." : "Sign in"}</button>
                </div>
              ) : (
                <>
                  <div className="admin-stats-row">
                    <div className="admin-stat-card"><span>Registered documents</span><strong>{adminDocuments.length}</strong></div>
                    <div className="admin-stat-card"><span>Upload limit</span><strong>30 MB</strong></div>
                    <div className="admin-stat-card"><span>Embedding model</span><strong>MiniLM · 384D</strong></div>
                  </div>

                  <div className="admin-panel">
                    <div className="admin-panel-title"><UploadCloud size={20} /><div><h2>Upload a university PDF</h2><p>PDF only. Exact duplicates are rejected; possible updates require your approval.</p></div></div>
                    <div className="admin-upload-row">
                      <input id="admin-pdf-input" type="file" accept="application/pdf,.pdf" onChange={(event) => setAdminFile(event.target.files?.[0] || null)} />
                      <button className="admin-primary-button" onClick={uploadAdminDocument} disabled={!adminFile || adminBusy}>{adminBusy ? "Processing..." : "Check and upload"}</button>
                    </div>
                    {adminFile && <p className="admin-file-selected">Selected: {adminFile.name}</p>}
                  </div>

                  {pendingUpload && (
                    <div className="admin-panel admin-review-panel">
                      <div className="admin-panel-title"><FileCheck2 size={20} /><div><h2>Administrator approval required</h2><p>{pendingUpload.filename}</p></div></div>
                      <div className="admin-review-details">
                        <span>Detected type: <strong>{pendingUpload.decision === "replacement" ? "Possible version update" : pendingUpload.decision === "similar_new_document" ? "Similar document" : "New document"}</strong></span>
                        <span>Chunks extracted: <strong>{pendingUpload.chunk_count}</strong></span>
                        {pendingUpload.similarity !== null && pendingUpload.similarity !== undefined && <span>Text similarity: <strong>{(pendingUpload.similarity * 100).toFixed(1)}%</strong></span>}
                        {pendingUpload.similar_document && <span>Compared with: <strong>{pendingUpload.similar_document}</strong></span>}
                        <span>Version after approval: <strong>{pendingUpload.version}</strong></span>
                      </div>
                      <p className="admin-warning-text">Approving will generate embeddings and write the document's chunks to PostgreSQL. Replacements affect only this document ID.</p>
                      <div className="admin-action-row">
                        <button className="admin-primary-button" onClick={() => decidePendingUpload("approve")} disabled={adminBusy}>{adminBusy ? "Working..." : "Approve and ingest"}</button>
                        <button className="admin-secondary-button" onClick={() => decidePendingUpload("reject")} disabled={adminBusy}>Reject upload</button>
                      </div>
                    </div>
                  )}

                  {adminNotice && <div className="admin-notice">{adminNotice}</div>}

                  <div className="admin-panel">
                    <div className="admin-panel-title"><FileText size={20} /><div><h2>Registered documents</h2><p>Documents tracked by the incremental ingestion registry.</p></div><button className="admin-refresh-button" onClick={loadAdminDocuments} disabled={adminBusy}><RefreshCw size={16} /> Refresh</button></div>
                    {adminDocuments.length ? (
                      <div className="admin-document-list">
                        {adminDocuments.map((doc) => (
                          <div className="admin-document-row" key={doc.document_id}>
                            <div className="admin-document-icon"><FileText size={18} /></div>
                            <div className="admin-document-main"><strong>{doc.document_name}</strong><small>Version {doc.version} · {doc.status}</small></div>
                            <span className="admin-status-pill">{doc.status}</span>
                          </div>
                        ))}
                      </div>
                    ) : <p className="admin-empty-state">No documents are registered yet.</p>}
                  </div>
                </>
              )}
            </div>
          </section>
        ) : (
        <>
        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-icon">
                <GraduationCap size={36} />
                <span className="welcome-sparkle">
                  <Sparkles size={17} />
                </span>
              </div>

              <div className="welcome-heading">
                <p className="welcome-eyebrow">
                  YOUR UNIVERSITY COMPANION
                </p>

                <h1>
                  Welcome to <span>UniAssist</span>
                </h1>

                <p className="welcome-description">
                  Your intelligent university assistant for
                  RGUKT Srikakulam. Get reliable information
                  from university documents.
                </p>
              </div>

              <div className="suggestion-heading">
                <span>EXPLORE WHAT YOU CAN ASK</span>
                <Sparkles size={15} />
              </div>

              <div className="suggestion-grid">
                {suggestions.map((item) => {
                  const Icon = item.icon;

                  return (
                    <button
                      className="suggestion-card"
                      key={item.title}
                      onClick={() => sendMessage(item.question)}
                      disabled={isLoading}
                    >
                      <div className="suggestion-icon">
                        <Icon size={20} />
                      </div>
                      <strong>{item.title}</strong>
                      <p>{item.description}</p>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="messages-container">
              {messages.map((message) => (
                <div
                  key={message.id}
                  className={`message-row ${message.role}`}
                >
                  <div className={`message-avatar ${message.role}`}>
                    {message.role === "assistant" ? (
                      <Bot size={19} />
                    ) : (
                      <UserRound size={19} />
                    )}
                  </div>

                  <div className="message-body">
                    <div className="message-author">
                      {message.role === "assistant" ? "UniAssist" : "You"}
                    </div>

                    <div className={`message-content ${message.role === "assistant" ? "assistant-markdown" : "user-plain-text"}`}>
                      {message.role === "assistant" ? (
                        <FormattedMessage content={message.content} />
                      ) : (
                        message.content
                      )}
                    </div>
                  </div>
                </div>
              ))}

              {isLoading && (
                <div className="message-row assistant">
                  <div className="message-avatar assistant">
                    <Bot size={19} />
                  </div>

                  <div className="message-body">
                    <div className="message-author">UniAssist</div>
                    <div className="loading-text">
                      <span className="loading-dot"></span>
                      Searching university documents...
                    </div>
                  </div>
                </div>
              )}

              {/* Scroll target: always after the latest message */}
              <div ref={bottomRef} />
            </div>
          )}
        </section>

        <footer className="chat-footer">
          <div className="input-wrapper">
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (
                  event.key === "Enter" &&
                  !event.shiftKey
                ) {
                  event.preventDefault();
                  sendMessage();
                }
              }}
              placeholder="Ask anything about RGUKT..."
              rows={1}
              disabled={isLoading}
            />

            <button
              className="send-button"
              onClick={() => sendMessage()}
              disabled={!input.trim() || isLoading}
              title="Send message"
            >
              <Send size={19} />
            </button>
          </div>

          <p className="footer-note">
            <Sparkles size={12} />
            UniAssist answers using university documents.
            Always verify important information with
            official university notices.
          </p>
        </footer>
        </>
        )}
      </main>
    </div>
  );
}

export default App;
