import { useEffect, useState } from "react";
import {
  Activity, BrainCircuit, MessageSquare, Network, ScanText,
  Send, Sparkles, Cpu, BookOpen, Menu, CircleHelp, Zap
} from "lucide-react";

const API = "http://127.0.0.1:8000";

const lessons = [
  ["01", "Tokenization", "Split text into smaller units called tokens."],
  ["02", "Embeddings", "Represent tokens as numerical vectors."],
  ["03", "Positional information", "Give the model information about token order."],
  ["04", "Self-attention", "Let each token weigh information from other positions."],
  ["05", "Feed-forward network", "Transform each position's representation."],
  ["06", "Next-token prediction", "Train a model to predict the next token."]
];

function App() {
  const [page, setPage] = useState("Overview");
  const [health, setHealth] = useState("Checking");
  const [geminiReady, setGeminiReady] = useState(false);
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [text, setText] = useState("Transformers learn relationships between tokens.");
  const [tokens, setTokens] = useState(null);
  const [attention, setAttention] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API}/api/system/status`)
      .then((r) => r.json())
      .then((data) => {
        setHealth("Online");
        setGeminiReady(Boolean(data.gemini_configured));
      })
      .catch(() => setHealth("Offline"));
  }, []);

  async function sendMessage(event) {
    event.preventDefault();
    const value = message.trim();
    if (!value || busy) return;
    const next = [...messages, { role: "user", content: value }];
    setMessages(next);
    setMessage("");
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: value, history: messages })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The request failed.");
      setMessages([...next, { role: "assistant", content: data.reply }]);
    } catch (err) {
      setError(err.message || "Could not reach the backend.");
    } finally {
      setBusy(false);
    }
  }

  async function runTokenizer() {
    setError("");
    try {
      const response = await fetch(`${API}/api/tokenize`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Tokenization failed.");
      setTokens(data);
    } catch (err) { setError(err.message); }
  }

  async function runAttention() {
    setError("");
    try {
      const response = await fetch(`${API}/api/attention`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Attention calculation failed.");
      setAttention(data);
    } catch (err) { setError(err.message); }
  }

  const nav = [
    ["Overview", Activity], ["AI Chat", MessageSquare],
    ["Transformer Lab", BrainCircuit], ["Tokenizer Lab", ScanText],
    ["Attention Visualizer", Network], ["Learning Path", BookOpen]
  ];

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-icon"><BrainCircuit size={22}/></div><div><b>TRANSFORMER</b><span>GPT AI STUDIO</span></div></div>
        <div className="workspace-label">WORKSPACE</div>
        <nav>{nav.map(([name, Icon]) => <button key={name} className={page === name ? "nav-item active" : "nav-item"} onClick={() => {setPage(name); setError("");}}><Icon size={17}/><span>{name}</span></button>)}</nav>
        <div className="sidebar-bottom"><div className="mini-status"><span className={health === "Online" ? "dot" : "dot muted"}/><span>Backend {health}</span></div><p>Learn the architecture.<br/>Build your understanding.</p></div>
      </aside>

      <main className="main">
        <header className="topbar"><div className="crumb"><span>AI STUDIO</span><b>/</b>{page}</div><div className="top-right"><span className="status-pill"><i className={health === "Online" ? "dot" : "dot muted"}/>{health}</span><span className="avatar">T</span></div></header>
        <div className="content">
          {error && <div className="alert">{error}</div>}

          {page === "Overview" && <>
            <section className="hero"><div className="hero-copy"><div className="eyebrow"><Sparkles size={14}/> YOUR TRANSFORMER LEARNING WORKSPACE</div><h1>Understand the mind<br/>behind <em>GPT.</em></h1><p>Explore the building blocks of modern language models, from the first token to self-attention and text generation.</p><button className="primary" onClick={() => setPage("Learning Path")}>Start learning <Zap size={16}/></button></div><div className="hero-art"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="core"><BrainCircuit size={66}/></div><span className="node n1">TOKENS</span><span className="node n2">ATTENTION</span><span className="node n3">GPT</span></div></section>
            <div className="section-heading"><div><span className="eyebrow">STUDIO MODULES</span><h2>Explore your workspace</h2></div></div>
            <div className="module-grid">
              <Module icon={MessageSquare} title="AI Chat" desc="Ask questions and learn with Gemini." onClick={() => setPage("AI Chat")} tag={geminiReady ? "API READY" : "SETUP REQUIRED"}/>
              <Module icon={ScanText} title="Tokenizer Lab" desc="Inspect tokens, vocabulary and token IDs." onClick={() => setPage("Tokenizer Lab")} tag="INTERACTIVE"/>
              <Module icon={Network} title="Attention Visualizer" desc="Explore causal self-attention weights." onClick={() => setPage("Attention Visualizer")} tag="INTERACTIVE"/>
              <Module icon={BrainCircuit} title="Transformer Lab" desc="Learn the architecture step by step." onClick={() => setPage("Transformer Lab")} tag="LEARN"/>
            </div>
            <div className="notice"><CircleHelp size={18}/><div><b>Learning model vs. production GPT</b><p>The visual labs are educational demonstrations. They do not contain trained GPT weights. AI Chat connects to Gemini when you configure your API key.</p></div></div>
          </>}

          {page === "AI Chat" && <section className="panel chat-panel"><div className="panel-title"><div><span className="eyebrow">GEMINI ASSISTANT</span><h2>AI Learning Chat</h2><p>Ask about Transformers, GPT, Python, or machine learning.</p></div><span className={geminiReady ? "tag good" : "tag"}>{geminiReady ? "GEMINI CONFIGURED" : "API KEY NEEDED"}</span></div><div className="chat-messages">{messages.length === 0 && <div className="empty-chat"><div className="empty-icon"><Sparkles/></div><h3>What would you like to understand?</h3><p>Try: “Explain self-attention with a simple example.”</p></div>}{messages.map((m,i)=><div className={m.role === "user" ? "bubble user" : "bubble assistant"} key={i}><b>{m.role === "user" ? "YOU" : "GEMINI"}</b><p>{m.content}</p></div>)}{busy && <div className="bubble assistant"><b>GEMINI</b><p>Thinking…</p></div>}</div><form className="chat-form" onSubmit={sendMessage}><input value={message} onChange={e=>setMessage(e.target.value)} placeholder="Ask a question about AI…" disabled={busy}/><button className="send" disabled={busy || !message.trim()}><Send size={17}/></button></form><p className="footnote">AI can make mistakes. Verify important information.</p></section>}

          {["Tokenizer Lab","Attention Visualizer"].includes(page) && <section className="panel"><div className="panel-title"><div><span className="eyebrow">INTERACTIVE EXPERIMENT</span><h2>{page}</h2><p>{page === "Tokenizer Lab" ? "See how a simple tokenizer splits a sentence into tokens." : "Explore how token positions assign weights to earlier context."}</p></div></div><label className="field-label">INPUT TEXT</label><textarea value={text} onChange={e=>setText(e.target.value)} rows={3}/><div className="button-row"><button className="primary" onClick={page === "Tokenizer Lab" ? runTokenizer : runAttention}>{page === "Tokenizer Lab" ? "Tokenize text" : "Calculate attention"} <Zap size={15}/></button><button className="secondary" onClick={()=>{setText("The quick brown fox learns language.");setTokens(null);setAttention(null);}}>Reset example</button></div>
            {page === "Tokenizer Lab" && tokens && <div className="result-block"><div className="result-head"><h3>Token output</h3><span className="tag">{tokens.token_count} TOKENS</span></div><div className="token-list">{tokens.tokens.map((t,i)=><span className="token" key={i}><small>{tokens.token_ids[i]}</small>{t}</span>)}</div><h3>Vocabulary</h3><pre>{JSON.stringify(tokens.vocabulary,null,2)}</pre><p className="footnote">{tokens.note}</p></div>}
            {page === "Attention Visualizer" && attention && <div className="result-block"><h3>Attention weight matrix</h3><p className="footnote">{attention.explanation}</p><div className="matrix-wrap"><table className="matrix"><thead><tr><th>Q ↓ / K →</th>{attention.tokens.map((t,i)=><th key={i}>{t}</th>)}</tr></thead><tbody>{attention.attention_matrix.map((row,i)=><tr key={i}><th>{attention.tokens[i]}</th>{row.map((v,j)=><td key={j} style={{background: v === 0 ? "rgba(255,255,255,.025)" : `rgba(55,184,255,${Math.min(.85,v*2.5)})`}}>{v.toFixed(2)}</td>)}</tr>)}</tbody></table></div><p className="footnote">Causal masking blocks future positions. Values are illustrative, not trained model parameters.</p></div>}
          </section>}

          {page === "Transformer Lab" && <><div className="section-heading"><div><span className="eyebrow">THE ARCHITECTURE</span><h2>Inside a Transformer</h2><p className="muted">A simplified decoder-only GPT flow.</p></div></div><div className="architecture">{["Input text","Tokenizer","Token embeddings + positional information","Masked multi-head self-attention","Feed-forward network","Output probabilities","Next-token prediction"].map((step,i)=><div className="arch-step" key={step}><span>{String(i+1).padStart(2,"0")}</span><b>{step}</b>{i!==6 && <div className="down">↓</div>}</div>)}</div><div className="notice"><BookOpen size={18}/><div><b>Core idea</b><p>A Transformer repeatedly updates token representations using attention and feed-forward layers. GPT is a decoder-only Transformer trained to predict the next token.</p></div></div></>}

          {page === "Learning Path" && <><div className="section-heading"><div><span className="eyebrow">YOUR ROADMAP</span><h2>Learn GPT from the foundations</h2><p className="muted">Follow these concepts in order. Each step builds on the previous one.</p></div></div><div className="lesson-list">{lessons.map(([n,title,desc])=><div className="lesson" key={n}><span>{n}</span><div><b>{title}</b><p>{desc}</p></div><span className="lesson-arrow">↗</span></div>)}</div></>}
          <footer>TRANSFORMER GPT AI STUDIO <span>Educational project • Built for learning</span></footer>
        </div>
      </main>
    </div>
  );
}

function Module({icon: Icon,title,desc,onClick,tag}) {
  return <button className="module-card" onClick={onClick}><div className="module-icon"><Icon size={20}/></div><span className="tag">{tag}</span><h3>{title}</h3><p>{desc}</p><span className="module-link">Open module ↗</span></button>;
}

export default App;
